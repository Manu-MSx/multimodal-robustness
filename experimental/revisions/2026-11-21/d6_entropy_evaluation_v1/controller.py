"""One writer for the frozen validation and held-out stages."""
import contextlib
import csv
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import sys
import uuid
from pathlib import Path

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
PRE=OUT.parent/'d6_entropy_preflight'
PRIOR=ROOT/'results/supervisor_revisions/2026-11-20/d6_final_seed_evaluation_v1'
sys.path.insert(0,str(ROOT/'src'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def dump(obj):return (json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
def immutable(p,obj):
    raw=dump(obj)
    if p.exists():
        if p.read_bytes()!=raw:raise ValueError(f'Existing record differs: {p}')
        return
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name('.'+p.name+'.'+uuid.uuid4().hex)
    with tmp.open('xb') as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def check(ok,msg):
    if not ok:raise ValueError(msg)
@contextlib.contextmanager
def ownership(directory):
    import socket
    lock=directory/'active_writer'
    lock.mkdir()
    try:
        immutable(lock/'owner.json',dict(host=socket.gethostname(),pid=os.getpid()))
        yield
    finally:
        (lock/'owner.json').unlink(missing_ok=True)
        lock.rmdir()
def save_tensor(p,arrays):
    import torch
    tmp=p.with_name('.'+p.name+'.'+uuid.uuid4().hex)
    with tmp.open('xb') as f:
        with gzip.GzipFile(filename='',fileobj=f,mode='wb',compresslevel=1,mtime=0) as g:
            torch.save(arrays,g)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def load_tensor(p):
    import torch
    with gzip.open(p,'rb') as f:
        return torch.load(io.BytesIO(f.read()),map_location='cpu',weights_only=True)
def verify_deploy(pin):
    p=OUT/'deployment.json'
    check(sha(p)==pin,'deployment hash')
    dep=read(p)
    for n,h in dep['files'].items():check(sha(OUT/n)==h,n)
    for n,h in dep['external_files'].items():check(sha(ROOT/n)==h,n)
    return dep
def runtime():
    import model_eval
    _,env=model_eval.t4_runtime()
    env.update(packages={k:importlib.metadata.version(k) for k in ('pyarrow','scipy','scikit-learn','pandas','PyYAML','torch','numpy','torchvision','transformers','tokenizers','Pillow')},platform=platform.platform(),python_full=sys.version)
    return env
def freeze_validation(commits,contract):
    check(len(commits)==15 and sum(c['examples'] for c in commits)==87945,'validation completeness')
    selected={}
    entries={}
    for c in commits:
        rel=c['path']; p=OUT/rel
        check(sha(p)==c['commit_sha256'],'validation commit identity')
        m=read(p)
        check(m['contract_sha256']==contract and m['phase']=='validation' and m['audit']['status']=='PASS','unaudited validation')
        check(sha(p.parent/'predictions.pt.gz')==m['prediction_sha256'],'validation tensor identity')
        entries[rel]=dict(commit_sha256=c['commit_sha256'],prediction_sha256=m['prediction_sha256'],input_receipt_sha256=m['input_receipt_sha256'])
        if m['dataset']=='mmimdb':selected[str(m['seed'])]=m['threshold']
    check(set(selected)=={'101','211','307','401','503'} and len(entries)==15,'threshold roster')
    return dict(state='AUDITED',contract_sha256=contract,example_contexts=87945,validation_commits=entries,thresholds=selected)
def run(pin):
    import torch
    import model_eval
    from inputs.resource import load_split
    from audit.replay import primary_score,audit_cell
    from audit.panel import build_panel
    dep=verify_deploy(pin)
    with (OUT/'roster.csv').open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
    check(len(rows)==15,'roster')
    contexts={(r['dataset'],r['seed']):model_eval.prepare_context(r,ROOT) for r in rows}
    check(len(contexts)==15,'context uniqueness')
    contract=dict(deployment_sha256=pin,runtime=runtime(),contexts=[contexts[r['dataset'],r['seed']].receipt for r in rows],scoring=dep['scoring'],model_training_runs=0,temperature_fits=0,prior_test_visibility=True)
    metadata_digest=hashlib.sha256(json.dumps(contract['contexts'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    check(metadata_digest==dep['context_receipts_sha256'],'all-context receipt differs from independently prepared metadata')
    immutable(OUT/'contract.json',contract)
    contract_sha=sha(OUT/'contract.json')
    commits={'validation':[],'test':[]}
    selected={}
    panel_cells=[]
    freeze_path=OUT/'validation_freeze.json'
    def gate():
        expected=freeze_validation(commits['validation'],contract_sha)
        check(read(freeze_path)==expected,'Persisted validation freeze conflict')
        check(sha(OUT/'contract.json')==contract_sha and read(OUT/'contract.json')==contract,'contract conflict')
        return sha(freeze_path)
    for phase in ('validation','test'):
        if phase=='test':
            immutable(freeze_path,freeze_validation(commits['validation'],contract_sha)); gate()
            selected=read(freeze_path)['thresholds']
            print('Audited validation freeze',sha(freeze_path),selected,flush=True)
        for ds in ('fashion','mmimdb','n24news'):
            data=load_split(ds,phase,ROOT,verify_validation_freeze=gate if phase=='test' else None)
            ip=OUT/'input_receipts'/phase/(ds+'.json')
            immutable(ip,data['audit'])
            inp=sha(ip)
            for r in (r for r in rows if r['dataset']==ds):
                seed=r['seed']; ctx=contexts[ds,seed]
                d=OUT/'cells'/phase/(ds+'__seed-'+seed)
                d.mkdir(parents=True,exist_ok=True)
                p=d/'commit.json';pred=d/'predictions.pt.gz'; rel=p.relative_to(OUT).as_posix()
                fixed=selected[seed] if phase=='test' and ds=='mmimdb' else None
                identity=dict(dataset=ds,seed=int(seed),phase=phase,contract_sha256=contract_sha,producer_run=r['producer_run'],checkpoint_sha256=r['checkpoint_sha256'],image_temperature_sha256=r['image_temperature_sha256'],text_temperature_sha256=r['text_temperature_sha256'],input_receipt_sha256=inp,validation_freeze_sha256=sha(freeze_path) if phase=='test' else None)
                journal=d/'prediction_receipt.json'
                if p.exists():
                    m=read(p)
                    check(all(m[k]==v for k,v in identity.items()) and sha(pred)==m['prediction_sha256'],'resume identity mismatch '+rel)
                if journal.exists():
                    j=read(journal)
                    check(j['identity']==identity and sha(pred)==j['sha256'],'saved prediction mismatch')
                if pred.exists():
                    arrays=load_tensor(pred)
                    check(arrays['identity']==identity,'saved tensor context')
                else:
                    check(not p.exists() and not journal.exists(),'missing committed prediction')
                    arrays=model_eval.evaluate_context(r,ROOT,data,phase,fixed,prepared=ctx)
                    guesses,metrics,threshold,trace=primary_score(arrays,dataset=ds,split=phase,primary_labels=data['primary_indices'],threshold=fixed)
                    arrays.update(identity=identity,predictions=torch.as_tensor(guesses).clone(),primary_metrics=metrics,selected_threshold=threshold,grid_trace=trace)
                    save_tensor(pred,arrays)
                    del arrays
                    arrays=load_tensor(pred)
                pred_hash=sha(pred)
                immutable(journal,dict(identity=identity,sha256=pred_hash,bytes=pred.stat().st_size))
                check(arrays['identity']==identity,'payload identity')
                metrics=arrays['primary_metrics'];threshold=arrays['selected_threshold'];trace=arrays['grid_trace']
                if phase=='test':check(threshold==fixed,'test threshold changed')
                source=model_eval.replay_source(ctx,arrays) if phase=='validation' else None
                audit=audit_cell(arrays,dataset=ds,split=phase,image_temperature=float(r['image_temperature']),text_temperature=float(r['text_temperature']),ids=data['ids'],targets=data['targets'],mask=data['mask'],primary_labels=data['primary_indices'],threshold=threshold,primary_metrics=metrics,primary_trace=trace,source_outputs=source)
                check(audit['status']=='PASS','independent replay')
                m=dict(**identity,examples=len(data['ids']),primary_labels=len(data['primary_indices']),threshold=threshold,metrics=metrics,trace=trace,prediction_sha256=pred_hash,prediction_bytes=pred.stat().st_size,audit=audit)
                immutable(p,m)
                commits[phase].append(dict(path=rel,commit_sha256=sha(p),examples=len(data['ids'])))
                if phase=='test':
                    panel_cells.append(dict(dataset=ds,seed=int(seed),producer_run=r['producer_run'],checkpoint_sha256=r['checkpoint_sha256'],score_source=p.relative_to(ROOT).as_posix(),threshold=threshold,macro_f1_primary=metrics['macro_f1_primary'],test_examples=len(data['ids']),primary_labels=len(data['primary_indices'])))
                print(phase,ds,seed,'committed',metrics['macro_f1_primary'],flush=True)
                del arrays,source
            del data
    check(len(commits['test'])==15 and sum(k['examples'] for k in commits['test'])==87250,'test completeness')
    build_panel(panel_cells,PRIOR/'audit/final_seed_scores.csv',PRIOR/'audit/final_panel.csv',OUT/'panel')
    immutable(OUT/'test_audit.json',dict(status='PASS',test_commits=commits['test'],test_example_contexts=87250,validation_freeze_sha256=gate(),contract_sha256=contract_sha))
    return dict(status='PASS',writer='released',validation_cells=15,validation_examples=87945,test_cells=15,test_examples=87250,contract_sha256=contract_sha,validation_freeze_sha256=sha(freeze_path),test_audit_sha256=sha(OUT/'test_audit.json'))
if __name__=='__main__':
    with ownership(OUT): result=run(sys.argv[1])
    immutable(OUT/'evaluator_exit.json',result)
    print('Writer exit',result,flush=True)

