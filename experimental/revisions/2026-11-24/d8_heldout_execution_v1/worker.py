"""D8 test-only bank extraction, scoring, read-only commit verification and replay."""
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch

from bound import all_conditions,array,checked,child,commit,contract,digest,need,population,put,read,record,roster,sha
import numerics as n

ARMS=('early_clean','early_robust','late_clean','late_robust','adaptive_dropout')


def guard():
    if 'D8_DEADLINE_EPOCH' in os.environ:
        need(time.time()<float(os.environ['D8_DEADLINE_EPOCH']),'flush deadline reached')


def selected(folder,models,p,seed,device):
    key=str(seed)
    temp=models['temperatures_by_seed'][key]
    control=models['matched_late_by_seed'][key]
    clean=models['models'][key+'/late_clean']
    freeze=read(checked(child(folder,'freeze.json'),clean['freeze']))
    cal=read(checked(child(folder,'temperature.json'),temp['file']))
    need(cal['seed']==seed==temp['seed']==freeze['base']['seed'] and cal['role']==temp['role']=='temp_fit' and cal['split']=='train','calibration role or seed')
    need(cal['ids_sha256']==temp['membership_order'] and cal['targets_sha256']==temp['ordered_targets'] and temp['label_order']==p['label_order_identity'],'calibration members')
    need(cal['producer']['sha256']==temp['producer_sha256']==clean['selected']['sha256'] and temp['producer_epoch']==clean['selected_epoch'],'producer calibration chain')
    need(freeze['deterministic_control']==control['record'] and digest(control['record'])==control['identity'] and
         control['record']['producer']==cal['producer'] and control['record']['temperature_binding']==freeze['temperature'] and
         not control['record']['uses_temperature_in_predictions'],'deterministic control')
    temps=[cal[k]['temperature'] for k in ['image','text']]
    need(temps==[temp['image'],temp['text']] and np.isfinite(temps).all() and min(temps)>0,'temperature values')
    loaded={}
    for arm in ARMS:
        m=models['models'][key+'/'+arm]
        pick=freeze['selections'][arm]
        adaptive=arm=='adaptive_dropout'
        architecture='full Adaptive' if adaptive else ('Early' if arm.startswith('early') else 'joint Late')
        need(m['arm']==arm==pick['arm'] and m['seed']==seed and m['architecture']==architecture and m['role']==('gate_fit' if adaptive else 'head_fit') and m['label_order']==p['label_order_identity'] and m['label_count']==p['outputs'],'model identity')
        need(m['selected_epoch']==pick['selected_epoch'] and 1<=m['selected_epoch']<=20 and pick['selected']['sha256']==m['selected']['sha256'] and pick['selected']['bytes']==m['selected']['bytes'],'selected checkpoint')
        need(freeze['base']['role_sha256']==m['role_manifest_sha256'] and freeze['base']['source']['model_pins.json']==m['pins_sha256'],'role or encoder')
        need(m['freeze']==clean['freeze'] and (not adaptive or (m['producer_sha256']==temp['producer_sha256'] and m['temperature_sha256']==temp['file']['sha256'])),'frozen model context')
        path=checked(child(folder,arm+'.pt'),m['selected'])
        ck=torch.load(path,map_location='cpu',weights_only=False)
        binding=dict(freeze['base'])
        if adaptive:
            binding.update(frozen_producer=cal['producer'],temperatures=freeze['temperature'])
        need(ck['bindings']==binding and ck['seed']==seed and ck['arm']==arm and ck['epoch']==m['selected_epoch'] and ck['validation_output']==pick['validation_selected_output'],'serialized model provenance')
        module=n.Adaptive() if adaptive else (n.Early() if arm.startswith('early') else n.Joint(seed))
        module.load_state_dict(ck['model'],strict=True)
        need(n.state_digest(module)==ck['model_state_sha256'] and all(torch.isfinite(t).all().item() for t in module.parameters()),'serialized model state')
        loaded[arm]=module.eval().requires_grad_(False).to(device)
    need(n.state_digest(loaded['late_clean'])==freeze['producer_state_sha256'],'frozen producer weights')
    return loaded,torch.tensor(temps,dtype=torch.float64,device=device)


def inputs_at(base,v,inventory_sha):
    folder=base/'data'
    manifest=read(checked(folder/'inputs.json',{'sha256':inventory_sha}))
    expected={'images.bin','rows.json','population.json'}|{'conditions/'+k+'.json' for k in v['conditions']}
    need(set(manifest['files'])==expected and manifest['original_sources']==v['raw'],'staged allowlist')
    for name,ref in manifest['files'].items():
        checked(child(folder,name),ref)
    pop=read(folder/'population.json')
    p=v['population']
    population(pop['ids'],pop['targets'],pop['basis'],pop['label_order'],p)
    need(digest(pop['labels'])==p['label_order_identity'] or pop['labels']==read(checked(base/'label_map.json',p['labels']))['labels'],'ordered label names')
    raw=read(folder/'rows.json')
    ids=pop['ids']
    need(set(raw)==set(ids) and digest([raw[i]['text'] for i in ids])==manifest['ordered_text_sha256'],'raw text binding')
    cur=0
    for sid in ids:
        row=raw[sid]
        need(set(row)=={'text','image_offset','image_sha256','image_bytes'} and row['image_offset']==cur and row['image_bytes']>0,'image member table')
        cur+=row['image_bytes']
    need(cur==(folder/'images.bin').stat().st_size,'image blob extent')
    conditions=all_conditions(v,ids,lambda k,r:folder/'conditions'/(k+'.json'))
    return pop,raw,conditions


def requests(recipe,ids,condition):
    name=recipe['variant']
    if name=='clean':
        return [(sid,'clean','clean',0) for sid in ids]
    family,level=name.rsplit('_',1)
    return [(sid,family,level,r['random_seed']) for sid,r in zip(ids,condition,strict=True)]


def extract(base,v,pop,raw,conditions):
    from encoding import EncoderCache,load_models
    from feature_store import Measurements,encode_image
    directory=base/'features'
    directory.mkdir()
    ev=Measurements(directory,float(os.environ['D8_DEADLINE_EPOCH']))
    cache=EncoderCache(raw,load_models(),ev)
    hashes={k:n.state_digest(m) for k,m in [('image',cache.visual),('text',cache.bert)]}
    for m in (cache.visual,cache.bert):
        m.requires_grad_(False)
        need(not m.training,'encoder mode')
    index={}
    with (base/'data/images.bin').open('rb') as blob:
        for name,bank in v['banks'].items():
            recipe=bank['recipe']
            mod=recipe['modality']
            req=requests(recipe,pop['ids'],conditions[recipe['variant']])
            shards=[]
            for start in range(0,len(req),512):
                guard()
                batch=req[start:start+512]
                blocks=[]
                for i in range(0,len(batch),recipe['batch']):
                    block=batch[i:i+recipe['batch']]
                    tensor=encode_image(cache,raw,blob,block,name) if mod=='image' else cache.block('text',block,name)
                    blocks.append(tensor.numpy())
                data=np.concatenate(blocks)
                array(data,len(batch),recipe['width'])
                path=child(directory,name+'/'+str(start)+'.npy')
                commit(path,lambda f:np.save(f,data,allow_pickle=False))
                shards.append(dict(start=start,count=len(batch),requests=digest(batch),path=path.relative_to(directory).as_posix(),**record(path)))
                ev.completed(shards[-1])
            index[name]=dict(recipe=bank['planned_identity'],shards=shards)
    need(hashes=={k:n.state_digest(m) for k,m in [('image',cache.visual),('text',cache.bert)]},'encoder mutation')
    need(set(cache.checked)=={'image','text'},'missing repeat checks')
    put(directory/'index.json',index)
    put(directory/'complete.json',dict(index=record(directory/'index.json'),repeat_checks=ev.details,encoder_states=hashes))


def banks_at(directory,v,pop,conditions):
    idx=read(checked(directory/'index.json',read(directory/'complete.json')['index']))
    need(set(idx)==set(v['banks']),'bank set')
    result={}
    for name,bank in v['banks'].items():
        rec=idx[name]
        recipe=bank['recipe']
        req=requests(recipe,pop['ids'],conditions[recipe['variant']])
        need(rec['recipe']==digest(recipe)==bank['planned_identity'] and [s['start'] for s in rec['shards']]==list(range(0,len(req),512)),'shard coverage')
        pieces=[]
        for s in rec['shards']:
            guard()
            start=s['start']
            sub=req[start:start+512]
            need(s['path']==name+'/'+str(start)+'.npy' and s['count']==len(sub) and s['requests']==digest(sub),'ordered bank requests')
            a=np.load(checked(child(directory,s['path']),s),allow_pickle=False)
            array(a,len(sub),recipe['width'])
            pieces.append(a)
        result[name]=np.concatenate(pieces)
    return result


def route(v,pop,conditions,banks,name,independent):
    ids=pop['ids']
    row=conditions[name]
    pos={sid:i for i,sid in enumerate(ids)}
    plan=v['conditions'][name]
    mask=np.array([[r['availability'][m] for m in ('image','text')] for r in row],dtype=bool)
    need(mask.shape==(len(ids),2) and (mask==[plan['availability'][m] for m in ('image','text')]).all() and mask.any(1).all(),'mask or row count')
    streams=[]
    for m in ('image','text'):
        spec=plan['route'][m]
        if independent:
            from feature_store import slot
            key=m+'/'+slot(name,m)
            ix=[pos[r['source_sample_id_if_swapped'] if name=='wrong_'+m else r['sample_id']] for r in row]
        else:
            key=spec['bank']
            ix=[pos[r['source_sample_id_if_swapped']] for r in row] if spec['lookup']=='registered_donor' else np.arange(len(ids))
        need((spec['lookup']=='registered_donor')==(name=='wrong_'+m) and key==spec['bank'] and spec['available']==plan['availability'][m],'incorrect modality route')
        streams.append(torch.from_numpy(banks[key][ix]))
    return *streams,torch.from_numpy(mask)


def predict(arm,modules,temps,data,device,replay):
    need(torch.is_inference_mode_enabled() and not torch.is_grad_enabled() and all(not m.training and all(not p.requires_grad for p in m.parameters()) for m in modules.values()),'unfrozen execution')
    outputs=[]
    states={a:m.state_dict() for a,m in modules.items()}
    batch=256 if arm in ['matched_late','adaptive_dropout'] else 64
    for start in range(0,len(data[0]),batch):
        args=[x[start:start+batch].to(device) for x in data]
        out=n.independent_forward(arm,states,temps,*args) if replay else n.forward(arm,modules.get(arm),modules['late_clean'],temps,*args)
        outputs.append(out.cpu().numpy())
    result=np.concatenate(outputs)
    array(result,len(data[0]),142)
    return result


def store_cell(folder,r,x,source,approved):
    need(approved.get(r["cell_id"])==r,"unregistered cell")
    array(x,source['count'],142)
    stem=child(folder,r['cell_id'])
    stem.mkdir(parents=True,exist_ok=False)
    pred=x.argmax(1).astype('int32')
    for name,a in [('output',x),('decisions',pred)]:
        commit(stem/(name+'.npy'),lambda f:np.save(f,a,allow_pickle=False))
    put(stem/'receipt.json',dict(binding=r,source=source,output=record(stem/'output.npy'),decisions=record(stem/'decisions.npy')))


def reopen(folder,r,source,approved):
    need(approved.get(r["cell_id"])==r,"unregistered cell")
    p=child(folder,r['cell_id'])
    rec=read(p/'receipt.json')
    need(rec['binding']==r and rec['source']==source,'conflicting cell provenance')
    x=np.load(checked(p/'output.npy',rec['output']),allow_pickle=False)
    pred=np.load(checked(p/'decisions.npy',rec['decisions']),allow_pickle=False)
    array(x,source['count'],142)
    need(pred.dtype==np.int32 and np.array_equal(pred,x.argmax(1)),'decisions')
    return x


def scores(base,conf,v,model,rows,pop,conditions,replay,device):
    features=banks_at(base/'features',v,pop,conditions)
    folder=base/'outputs'
    if not replay:folder.mkdir(exist_ok=False)
    src=dict(count=len(pop['ids']),ordered_inputs=sha(base/'data/inputs.json'),banks=sha(base/'features/index.json'),
             worker=sha(Path(__file__)),runtime=v['runtime']['sha256'],pins=v['encoder_pins']['sha256'],contract=sha(base/'contract/MANIFEST.json'),
             deployment=sha(base/'deploy.sha256'),population=sha(base/'data/population.json'))
    approved={r["cell_id"]:r for r in rows}
    seen=[]
    diffs=[]
    for seed in conf['seeds']:
        modules,temps=selected(base/'selected'/str(seed),model,v['population'],seed,device)
        before={a:n.state_digest(m) for a,m in modules.items()}
        for r in [r for r in rows if int(r['seed'])==seed]:
            guard()
            data=route(v,pop,conditions,features,r['condition'],replay)
            x=predict(r['arm'],modules,temps,data,device,replay)
            if replay:
                ref=reopen(folder,r,src,approved)
                diff=float(np.max(np.abs(x-ref)))
                need(np.allclose(x,ref,atol=1e-6,rtol=1e-5) and np.array_equal(x.argmax(1),ref.argmax(1)),'independent forward mismatch: '+r['cell_id'])
                diffs.append(dict(cell=r['cell_id'],max_abs=diff,exact_argmax=True))
            else:store_cell(folder,r,x,src,approved)
            seen.append(r['cell_id'])
        need(before=={a:n.state_digest(m) for a,m in modules.items()},'evaluation state changed')
    expected=[r['cell_id'] for r in rows]
    need(seen==expected and set(expected)=={p.parent.relative_to(folder).as_posix() for p in folder.rglob('receipt.json')},'missing or unexpected output')
    put(base/('forward_replay.json' if replay else 'primary.json'),dict(cells=len(seen),ids_sha256=digest(seen),deltas=diffs,optimizer_updates=0,calibration_fits=0))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['extract','score','replay','admit','verify-commits'])
    a=parser.parse_args()
    base=Path.cwd()
    conf,v,model,rows=contract(base/'contract')
    if a.mode=='admit':
        from synthetic import admission
        admission(base,conf,v,model,rows)
        return
    if a.mode=='verify-commits':
        from audit_commits import inspect
        inspect(base,rows,v)
        return
    need(torch.cuda.is_available() and torch.cuda.device_count()==1 and os.environ['SLURM_CPUS_PER_TASK']=='4','allocation')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    pop,raw,conditions=inputs_at(base,v,(base/'data.sha256').read_text().split()[0])
    with torch.inference_mode():
        if a.mode=='extract':extract(base,v,pop,raw,conditions)
        else:scores(base,conf,v,model,rows,pop,conditions,a.mode=='replay','cuda')


if __name__=='__main__':
    main()

