"""Authenticated local and private staged inputs for the D8 test-only worker."""
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def need(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def checked(path, ref):
    path = Path(path)
    need(path.is_file() and ('bytes' not in ref or path.stat().st_size == ref['bytes']) and sha(path) == ref['sha256'], 'source identity: '+str(path))
    return path


def child(root, name):
    root = Path(root).resolve(strict=True)
    path = root/name
    need(not Path(name).is_absolute() and path.resolve().is_relative_to(root) and '..' not in Path(name).parts, 'path outside registered root')
    return path


def record(path):
    return {'bytes':path.stat().st_size, 'sha256':sha(path)}


def commit(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    need(not path.exists(), 'conflicting prior commit: '+str(path))
    pending=path.with_name(path.name+'.partial')
    with pending.open('xb') as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    # Atomic link refuses an occupied destination, including a concurrent writer.
    if os.name=='nt':
        os.rename(pending,path)  # Windows rename rejects an existing destination.
    else:
        os.link(pending,path)
        pending.unlink()
    if os.name=='posix':
        fd=os.open(path.parent,os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)


def put(path, obj):
    commit(path,lambda f:f.write((json.dumps(obj,sort_keys=True,ensure_ascii=True,allow_nan=False)+'\n').encode()))


def array(value, rows, width):
    need(value.shape==(rows,width) and value.dtype==np.float32 and np.isfinite(value).all(), 'invalid numerical output')


def population(ids,targets,basis,codebook,p):
    need(len(ids)==p['count']==len(set(ids)) and digest(ids)==p['ordered_ids_sha256'],'ordered IDs')
    need(len(targets)==len(ids) and all(type(i) is int and 0<=i<p['outputs'] for i in targets) and digest(targets)==p['ordered_targets_sha256'],'ordered targets')
    need(basis==sorted(set(targets))==p['scoring_basis'] and digest(basis)==p['basis_sha256'],'represented class basis')
    need(codebook==p['label_order_identity'],'output codebook')


def contract(directory):
    manifest=read(checked(directory/'MANIFEST.json',{'sha256':'7b371f3f03a1c47a2163c590d66df899233f1053eaf0104b1c0b18c6b33d8711'}))
    for ref in manifest['files']:
        checked(child(directory,ref['path']),ref)
    conf=read(directory/'contract.json')
    inputs=read(directory/'evaluation_inputs.json')
    models=read(directory/'model_bindings.json')
    with (directory/'roster.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    expected=[f'fashion/test/{s}/{a}/{c}' for s in conf['seeds'] for a in conf['arms'] for c in conf['conditions']]
    roster(rows,expected)
    for r in rows:
        seed,arm,n=r['seed'],r['arm'],r['condition']
        c=inputs['conditions'][n]
        model=models['matched_late_by_seed'][seed]['identity'] if arm=='matched_late' else models['models'][seed+'/'+arm]['selected']['sha256']
        need(r['model_or_control_sha256']==model and r['condition_manifest_sha256']==c['condition_manifest_sha256'],'cell binding')
        for m in ['image','text']:
            bank=inputs['banks'][c['route'][m]['bank']]
            need(r[m+'_bank_id']==bank['planned_identity']==digest(bank['recipe']) and int(r['mask_'+m])==int(c['availability'][m]),'bank/availability binding')
    return conf,inputs,models,rows


def roster(rows,expected):
    need([r['cell_id'] for r in rows]==expected and len(set(expected))==len(expected),'missing, duplicate or unapproved roster')


def open_condition(path,name,ref,ids,split_sha):
    meta=read(checked(path,{'sha256':ref['condition_manifest_sha256']}))
    fp=meta.pop('corruption_fingerprint_sha256')
    historical=json.dumps(meta,sort_keys=True,ensure_ascii=True,separators=(',',':'),allow_nan=False).encode('ascii')
    need(hashlib.sha256(historical).hexdigest()==fp==ref['corruption_fingerprint_sha256'],'corruption fingerprint')
    need(meta['dataset']=='fashion' and meta['base_split']=='test' and meta['condition']['condition_id']==name and meta['global_corruption_seed']==ref['realization_seed']==42 and meta['population_identity_sha256']==meta['split_identity_sha256']==split_sha,'condition definition')
    rows=meta['rows']
    need([r['sample_id'] for r in rows]==ids and len(rows)==meta['row_count']==ref['sample_count'] and digest(ids)==ref['ordered_id_digest'],'condition recipients')
    eligible=set(ids)
    swaps=[]
    for r in rows:
        sid=r['sample_id']
        seed=int(digest(dict(protocol='corruption-seed-v1',sample_id=sid,corruption_family=r['corruption_type'],severity=r['severity'],global_seed=42))[:16],16)&((1<<63)-1)
        need(r['base_split']=='test' and r['condition']==name and r['random_seed']==seed and
             all(r[k]==meta['condition'][k] for k in ('affected_modality','application_stage','corruption_type','severity','severity_ordinal','severity_value','availability')),'condition row binding')
        need(r['availability']==ref['availability']=={'image':name!='missing_image','text':name!='missing_text'},'availability semantics')
        donor=r['source_sample_id_if_swapped']
        if name in ('wrong_image','wrong_text'):
            prov=r['donor_provenance']
            need(donor in eligible and donor!=sid and prov['target_sample_id']==sid and prov['source_sample_id_if_swapped']==donor and prov['split_manifest_hash']==split_sha and prov['zero_overlap'] is True and prov['corruption_seed']==seed,'within-split donor provenance')
            swaps.append([sid,donor])
        else:
            need(donor is None,'unexpected donor')
    need((digest(swaps) if swaps else None)==ref['donor_mapping_sha256'],'donor identity')
    return rows


def all_conditions(inputs,ids,locate):
    out={n:open_condition(locate(n,r),n,r,ids,inputs['population']['split']['sha256']) for n,r in inputs['conditions'].items()}
    fields=('affected_modality','application_stage','corruption_type','random_seed','severity','severity_ordinal','severity_value')
    for comb,image,text in zip(out['combined_medium'],out['gaussian_noise_medium'],out['token_deletion_medium'],strict=True):
        need([{k:x[k] for k in fields} for x in comb['components']]==[{k:x[k] for k in fields} for x in (image,text)],'combined-medium components differ')
    return out

