"""Inspect the candidate tensors and embedded provenance on CPU, without constructing a model."""
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
EXEC=OUT.with_name("d2_adequacy_execution_v1")
PLAN=OUT.with_name("d2_adequacy_plan_v1")

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def tensor(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def load(path):
    allowed=[np.ndarray,np.dtype,np._core.multiarray._reconstruct,type(np.dtype("uint32"))]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path,map_location="cpu",weights_only=True)

def main():
    torch.set_num_threads(1)
    check(sha(EXEC/"artifact_manifest.json")=="1222dcdfd4fb79af73a31988dbff6e3d1144a996c910bf4ce0e13e85a43b9621","accepted execution")
    check(sha(PLAN/"artifact_manifest.json")=="b2da77a3986bbdfa217c3fab4e5b7421ce3fbfa142fe02407e3cfc15f1409b58","accepted plan")
    plan=read(PLAN/"artifact_manifest.json")["files"]
    roster=PLAN/"proposed_roster.csv"
    check(sha(roster)==plan[roster.name]["sha256"],"roster")
    with roster.open(encoding="utf8") as f:
        rows={r["context_id"]:r for r in csv.DictReader(f)}
    states=[]
    for r in read(OUT/"revision_readback.json"):
        row=rows[r["context"]]
        n=r["target_epoch"]
        ref=OUT/r["path"]
        reference=EXEC/"preflight_inputs"/(row["parent_sha256"]+".pt")
        identity_path=ROOT/row["identity_path"]
        history_path=identity_path.with_name("training_history.json")
        check(sha(ref)==r["sha256"] and ref.stat().st_size==int(r["revision"]["size"]),"revision bytes")
        check(sha(reference)==row["parent_sha256"] and sha(identity_path)==row["identity_sha256"] and sha(history_path)==row["history_sha256"],"source SHA")
        ck=load(ref)
        parent=load(reference)
        history=read(history_path)
        ident=read(identity_path)
        check(ck["context_identity"]==ident==parent["context_identity"] and parent["completed_epoch"]==75 and
              ck["schema"]==parent["schema"]==dict(name="d2_sweep_checkpoint",version=1),"producer context and schema")
        check(ident["context"]["context_id"]==r["context"] and ck["held_out_test_accessed"] is False,"run identity")
        actual=ck["completed_epoch"]
        check(ck["history"]==history[:actual+1]==parent["history"][:actual+1],"embedded complete history")
        check([a["completed_epoch"] for a in ck["history"]]==list(range(actual+1)),"epoch sequence")
        best=max(ck["history"],key=lambda a:a["validation_macro_f1"])
        check((ck["best_epoch"],ck["best_validation_macro_f1"],ck["best_threshold"])==
              (best["completed_epoch"],best["validation_macro_f1"],best["validation_threshold"]),"recorded best")
        state=ck["model_state"]
        original=parent["model_state"]
        check(list(state)==list(original) and len(state)==8,"parameter order")
        fingerprints={}
        group,=ck["optimizer_state"]["param_groups"]
        ids=group["params"]
        check(ids==list(range(8)) and set(ids)==set(ck["optimizer_state"]["state"]),"optimizer order")
        for index,(name,value) in enumerate(state.items()):
            check(value.shape==original[name].shape and value.dtype==original[name].dtype==torch.float32 and torch.isfinite(value).all().item(),name)
            fingerprints[name]=dict(shape=list(value.shape),dtype=str(value.dtype),sha256=tensor(value))
            opt=ck["optimizer_state"]["state"][ids[index]]
            check(opt["step"].item()==171*actual and all(opt[k].shape==value.shape and torch.isfinite(opt[k]).all().item() for k in ("exp_avg","exp_avg_sq")),name+" moments")
        sch=ck["scheduler_state"]
        check(sch["last_epoch"]==actual and sch["T_max"]==100 and sch["_last_lr"]==[group["lr"]] and
              group["lr"]==history[actual]["learning_rate_after_epoch"] and math.isclose(group["lr"],.00005*(1+math.cos(math.pi*actual/100)),rel_tol=1e-12),"LR")
        check(set(ck["rng_state"])=={"numpy","python","torch_cpu","torch_cuda"},"RNG families")
        matches=(actual==n and ck["best_epoch"]==n and ck["best_validation_macro_f1"]==float(row["prefix_best_score"]) and ck["best_threshold"]==float(row["prefix_best_threshold"]))
        states.append(dict(context=r["context"],seed=r["seed"],requested_epoch=n,actual_completed_epoch=actual,
                           exact_selected_state=matches,revision_file=r["path"],revision_sha256=r["sha256"],revision_drive_id=r["revision"]["id"],
                           source_file_drive_id=r["file_id"],source_history_sha256=sha(history_path),source_identity_sha256=sha(identity_path),
                           trusted_epoch75_sha256=sha(reference),history_rows_verified=actual+1,optimizer_steps_per_parameter=171*actual,
                           saved_lr=group["lr"],best_epoch=best["completed_epoch"],validation_macro_f1=ck["best_validation_macro_f1"],
                           threshold=ck["best_threshold"],model_tensors=fingerprints))
        print(r["seed"],"actual",actual,"target",n,"exact",matches,"weight tensors",len(fingerprints),"F1",ck["best_validation_macro_f1"])
    text=(json.dumps(states,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    path=OUT/"verified_states.json"
    if path.exists():
        check(path.read_bytes()==text,"prior inspection")
    else:
        with path.open("xb") as f:
            f.write(text)

if __name__=="__main__":
    main()
