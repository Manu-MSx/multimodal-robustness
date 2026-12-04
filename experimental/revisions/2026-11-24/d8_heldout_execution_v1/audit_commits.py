from pathlib import Path
from bound import digest,read,need,sha
from worker import reopen


def inspect(base,rows,v):
    folder=base/'outputs'
    allowed={r['cell_id']:r for r in rows}
    src=dict(count=v['population']['count'],ordered_inputs=sha(base/'data/inputs.json'),banks=sha(base/'features/index.json'),worker=sha(base/'worker.py'),runtime=v['runtime']['sha256'],pins=v['encoder_pins']['sha256'],contract=sha(base/'contract/MANIFEST.json'),deployment=sha(base/'deploy.sha256'),population=sha(base/'data/population.json'))
    seen=[]
    for p in sorted(folder.rglob('receipt.json')):
        name=p.parent.relative_to(folder).as_posix()
        need(name in allowed,'unapproved committed directory')
        reopen(folder,allowed[name],src,allowed)
        seen.append(name)
    if (base/'primary.json').exists():
        need(set(seen)==set(allowed) and read(base/'primary.json')['ids_sha256']==digest(list(allowed)),'incomplete finalized roster')
    print('Verified immutable commits:',len(seen),'of',len(rows))

