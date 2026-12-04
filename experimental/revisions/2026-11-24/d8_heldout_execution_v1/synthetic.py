"""Exercise worker admission using fabricated rows/features and authenticated selected weights."""
from copy import deepcopy
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from bound import checked,child,commit,digest,need,open_condition,population,put,read,record,roster,sha
from worker import ARMS,selected,predict,reopen,store_cell


def admission(base,conf,v,model,rows):
    torch.set_num_threads(1)
    rejected=[]
    def reject(name,run):
        try:run()
        except (ValueError,RuntimeError,FileExistsError,KeyError):
            rejected.append(name)
        else:raise RuntimeError('false acceptance: '+name)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        f=Path(tmp)
        ids=['fabricated-A','fabricated-B','fabricated-C']
        y=[0,2,0];basis=[0,2];code='synthetic-codebook'
        pop=dict(count=3,outputs=142,ordered_ids_sha256=digest(ids),ordered_targets_sha256=digest(y),scoring_basis=basis,basis_sha256=digest(basis),label_order_identity=code)
        population(ids,y,basis,code,pop)
        for name,args in [('order',(ids[::-1],y,basis,code)),('duplicate ids',([ids[0]]*3,y,basis,code)),('targets',(ids,[2,0,0],basis,code)),('basis',(ids,y,[2],code)),('codebook',(ids,y,basis,'other'))]:
            reject(name,lambda:population(*args,pop))
        def manifest(change=None):
            name='wrong_image';family='wrong_image';level='severe'
            h=dict(condition_id=name,affected_modality='image',application_stage='input',corruption_type=family,severity=level,severity_ordinal=1,severity_value=None,availability=dict(image=True,text=True))
            payload=[]
            for i,sid in enumerate(ids):
                donor=ids[(i+1)%3]
                seed=int(digest(dict(protocol='corruption-seed-v1',sample_id=sid,corruption_family=family,severity=level,global_seed=42))[:16],16)&((1<<63)-1)
                r={k:x for k,x in h.items() if k!='condition_id'}
                r.update(sample_id=sid,base_split='test',condition=name,random_seed=seed,source_sample_id_if_swapped=donor,donor_provenance=dict(target_sample_id=sid,source_sample_id_if_swapped=donor,split_manifest_hash='split',zero_overlap=True,corruption_seed=seed))
                payload.append(r)
            if change:change(payload)
            obj=dict(dataset='fashion',base_split='test',condition=h,global_corruption_seed=42,population_identity_sha256='split',split_identity_sha256='split',rows=payload,row_count=3)
            fp=digest(obj);obj['corruption_fingerprint_sha256']=fp
            p=f/'condition.json';p.write_text(json.dumps(obj))
            ref=dict(condition_manifest_sha256=sha(p),realization_seed=42,corruption_fingerprint_sha256=fp,sample_count=3,ordered_id_digest=digest(ids),availability=h['availability'],donor_mapping_sha256=digest([[sid,ids[(i+1)%3]] for i,sid in enumerate(ids)]))
            return p,ref
        def cond(change=None,name='wrong_image'):
            p,ref=manifest(change)
            return open_condition(p,name,ref,ids,'split')
        cond()
        reject('wrong condition',lambda:cond(name='wrong_text'))
        for key,value in [('availability',dict(image=False,text=True)),('base_split','train'),('source_sample_id_if_swapped',ids[0]),('random_seed',1),('sample_id','external')]:
            reject('row '+key,lambda:cond(lambda rr:rr[0].update({key:value})))
        reject('source hash',lambda:checked(f/'condition.json',{'sha256':'0'*64}))
        reject('path traversal',lambda:child(f,'../elsewhere'))
        reference={r['cell_id']:r for r in rows}
        ordered=list(reference)
        for name,bad in [('missing cell',rows[:-1]),('duplicate cell',rows[:-1]+rows[:1]),('extra cell',rows+rows[:1])]:
            reject(name,lambda:roster(bad,ordered))
        r=rows[0];source={'count':3,'population':'synthetic'}
        x=np.zeros((3,142),'float32')
        out=f/'outputs';out.mkdir()
        reject('second writer',lambda:out.mkdir(exist_ok=False))
        reject('unapproved commit',lambda:store_cell(out,{**r,'cell_id':'unapproved'},x,source,reference))
        for invalid in [x[:2],x.astype('float64'),x+np.float32(np.nan)]:
            reject('invalid output '+str(len(rejected)),lambda:store_cell(out,r,invalid,source,reference))
        store_cell(out,r,x,source,reference)
        need(np.array_equal(reopen(out,r,source,reference),x),'valid readback')
        reject('duplicate commit',lambda:store_cell(out,r,x,source,reference))
        reject('context conflict',lambda:reopen(out,r,{**source,'population':'different'},reference))
        (out/r['cell_id']/'decisions.npy').write_bytes(b'damaged')
        reject('committed payload mutation',lambda:reopen(out,r,source,reference))
    for seed in conf['seeds']:
        folder=base/'selected'/str(seed)
        modules,temp=selected(folder,model,v['population'],seed,'cpu')
        with torch.inference_mode():
            gen=torch.Generator().manual_seed(731)
            data=(torch.randn((3,2048),generator=gen),torch.randn((3,768),generator=gen),torch.tensor([[1,1],[0,1],[1,0]],dtype=torch.bool))
            for arm in conf['arms']:
                a=predict(arm,modules,temp,data,'cpu',False)
                b=predict(arm,modules,temp,data,'cpu',True)
                need(np.allclose(a,b,atol=1e-6,rtol=1e-5) and np.array_equal(a.argmax(1),b.argmax(1)),'synthetic numerical replay')
        reject('gradient context '+str(seed),lambda:predict('early_clean',modules,temp,data,'cpu',False))
    for key,value in [('seed',211),('arm','late_robust'),('architecture','Early'),('role','head_fit'),('selected_epoch',0),('producer_sha256','bad'),('temperature_sha256','bad'),('pins_sha256','bad')]:
        bad=deepcopy(model);bad['models']['101/adaptive_dropout'][key]=value
        reject('model '+key,lambda:selected(base/'selected/101',bad,v['population'],101,'cpu'))
    bad=deepcopy(model);bad['models']['101/early_clean']['selected']=model['models']['211/early_clean']['selected']
    reject('wrong checkpoint',lambda:selected(base/'selected/101',bad,v['population'],101,'cpu'))
    bad=deepcopy(model);bad['temperatures_by_seed']['101']['image']+=0.01
    reject('wrong temperature scalar',lambda:selected(base/'selected/101',bad,v['population'],101,'cpu'))
    print(json.dumps(dict(positive_selected_states=25,paired_synthetic_forwards=30,rejected=rejected,real_test_rows=0,optimizer_updates=0,calibration_fits=0),sort_keys=True))

