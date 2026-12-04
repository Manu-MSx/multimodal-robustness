"""Replay the approved D2 validation-only comparison on CPU, after all 46 journals close."""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent
REL = Path("results/supervisor_revisions/2026-11-21/d2_adequacy_execution_v1")
PILOT = REL.parents[1] / "2026-11-20/d2_budget_sensitivity_pilot_v1"
PLAN = REL.parent / "d2_adequacy_plan_v1"
PILOT_AUDIT = "f5ffeadebf1e8f1c3e32dcb8ccd9bcd332a1866fb9a47ced9a9d6c7e39e3e8e1"
PLAN_MANIFEST = "b2da77a3986bbdfa217c3fab4e5b7421ce3fbfa142fe02407e3cfc15f1409b58"
PILOT_SOURCE = "e8d8c3b8c3c76d5dfd030ad28fd837ea55c8165f31ce6b1225396670b1efa792"
pilot_file = OUT.parents[3] / PILOT / "audit_pilot.py"
if hashlib.sha256(pilot_file.read_bytes()).hexdigest() != PILOT_SOURCE:
    raise ValueError("Accepted pilot audit source does not match its binding")
spec = importlib.util.spec_from_file_location("verified_d2_pilot_audit", pilot_file)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

SEEDS = (101, 211, 307, 401, 503)
COEFS = (0., .01, .1, .3, 1.)
CAPS = (75, 100, 115, 125)
COMPARISONS = {"equal": (("archived",100),("candidate",100)),
               "combined": (("archived",100),("candidate",125)),
               "additional": (("candidate",100),("candidate",125))}
CHECK = old.require


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def source_inputs(project):
    plan = project / PLAN
    manifest = json.loads(old.checked_bytes(plan/"artifact_manifest.json",PLAN_MANIFEST))
    roster = csv_rows(old.checked_bytes(plan/"proposed_roster.csv", manifest["files"]["proposed_roster.csv"]["sha256"]))
    expected = {(d,s,c) for d in old.BATCHES for s in SEEDS for c in COEFS}
    CHECK(len(roster)==50 and {(r["dataset"],int(r["seed"]),float(r["coefficient"])) for r in roster}==expected,
          "Accepted roster grid")
    pilot = project/PILOT
    inventory = json.loads(old.checked_bytes(pilot/"authority/resume_inventory.json",old.REVIEW_INVENTORY_SHA))
    audit = json.loads(old.checked_bytes(pilot/"audit/audit_manifest.json",PILOT_AUDIT))
    CHECK(audit["status"]=="PASS" and audit["new_epochs_verified"]==200 and audit["optimizer_updates"]==52100
          and audit["held_out_test_accessed"] is False and audit["source_sha256"]==PILOT_SOURCE, "Pilot audit binding")
    data = {name:csv_rows(old.checked_bytes(pilot/"audit"/name,audit["files"][name]["sha256"]))
            for name in ("trajectories.csv","epoch_commits.csv","endpoints.csv")}
    data["manifest"] = audit
    return roster,{v["logical_context"]:v for v in inventory["runs"]},data


def archived(project,r,frozen):
    CHECK(r["history_sha256"]==frozen["history_sha256"] and r["parent_source_context"]==frozen["source_context"]
          and r["parent_sha256"]==frozen["checkpoints"]["periodic/epoch_075.pt"]["sha256"]
          and r["validation_order_sha256"]==frozen["validation_order_sha256"],"Archived lineage")
    history = json.loads(old.checked_bytes((project/r["identity_path"]).with_name("training_history.json"),r["history_sha256"]))
    prefix = old.peak(history,75)
    CHECK([x["completed_epoch"] for x in history]==list(range(101)) and old.peak(history,100)["completed_epoch"]==frozen["best_epoch"]
          and (prefix["completed_epoch"],prefix["validation_macro_f1"],prefix["validation_threshold"])==
          (int(r["prefix_best_epoch"]),float(r["prefix_best_score"]),float(r["prefix_best_threshold"]) if r["prefix_best_threshold"] else None),
          "Original history endpoints")
    return history


def task_loss(dataset, logits, target):
    z, y = np.asarray(logits,dtype=np.float64), np.asarray(target)
    if dataset=="fashion":
        maximum = z.max(axis=1)
        return float((maximum-z[np.arange(len(y)),y] + np.log(np.exp(z-maximum[:,None]).sum(axis=1))).mean())
    return float((np.maximum(z,0.) - z*y + np.log1p(np.exp(-np.abs(z)))).mean())


def replay(payload,row,dataset,context,order,reference):
    macro = old.validate_predictions(payload,row,dataset,context,order,reference)
    z, y = np.asarray(payload["logits"],dtype=np.float64), np.asarray(payload["targets"])
    loss = task_loss(dataset,z,y)
    for item in (row,payload):
        old.close(item["validation_task_loss"],loss,"Full validation CE/BCE",2e-6)
    trace = []
    if dataset=="mmimdb":
        p = np.empty_like(z)
        pos = z>=0
        p[pos] = 1/(1+np.exp(-z[pos]))
        tail = np.exp(z[~pos])
        p[~pos] = tail/(1+tail)
        for threshold,macro_f1 in zip(old.GRID,macro):
            pred = p>=threshold
            denom = pred.sum()+y.sum()
            micro_f1 = float(2*(pred*y).sum()/denom) if denom else 0.
            trace.append(dict(threshold=threshold,macro_f1=macro_f1,micro_f1=micro_f1))
    for record in (row,payload):
        actual = record["validation_threshold_trace"]
        CHECK(len(actual)==len(trace),"Validation threshold trace length")
        for got,want in zip(actual,trace):
            CHECK(got["threshold"]==want["threshold"],"Validation threshold trace order")
            for key in ("macro_f1","micro_f1"):
                old.close(got[key],want[key],key)
    return loss,trace


def descriptor(arm,epoch,digests):
    if epoch>75:
        scope,path,digest = "arm",f"epochs/{epoch:03d}/checkpoint.pt",digests[epoch]
    elif epoch==75:
        scope,path,digest = "parent",arm["parent_path"],arm["parent_sha256"]
    else:
        CHECK(epoch==int(arm["prefix_best_epoch"]), "Unknown pre-fork winner")
        digest=arm["exact_prefix_weight_sha256"] or None
        scope,path = ("prefix",arm["exact_prefix_weight_path"]) if digest else ("unavailable",None)
    return dict(scope=scope,path=path,sha256=digest,completed_epoch=epoch)


def cap_bindings(history,arm,digests):
    bindings = {}
    for cap in CAPS:
        best, last = old.peak(history,cap),history[cap]
        epoch = best["completed_epoch"]
        bindings[str(cap)] = dict(best_epoch=epoch,best_validation_macro_f1=best["validation_macro_f1"],
            selected_threshold=best["validation_threshold"],selected_checkpoint=descriptor(arm,epoch,digests),
            last_epoch=cap,last_validation_macro_f1=last["validation_macro_f1"],last_threshold=last["validation_threshold"],
            last_checkpoint=descriptor(arm,cap,digests))
    return bindings


def base(r):
    return dict(dataset=r["dataset"],seed=int(r["seed"]),coefficient=float(r["coefficient"]),
                source="reused pilot" if r["action"].startswith("reuse") else "new")


def curve(history,r,policy):
    arc = old.trajectory(history,r["dataset"],float(r["coefficient"]),policy)
    for h,row in zip(history,arc):
        row.pop("alignment_lambda")
        row.update(base(r), validation_task_loss=h.get("validation_task_loss"))
    return arc


def endpoints(r,frozen,archive,bindings,armroot):
    ident=base(r)
    best,last=old.peak(archive,100),archive[100]
    def archived_path(name):
        return (Path(r["parent_path"]).parents[1]/name).as_posix()
    row=dict(ident,policy="archived",cap=100,cap_updates=100*old.BATCHES[r["dataset"]],
             first_peak_epoch=best["completed_epoch"],selected_f1=best["validation_macro_f1"],
             selected_threshold=best["validation_threshold"],last_f1=last["validation_macro_f1"],
             last_threshold=last["validation_threshold"],selected_weight_scope="accepted archived inventory",
             selected_weight_path=archived_path("best.pt"),selected_weight_sha256=frozen["checkpoints"]["best.pt"]["sha256"],
             last_weight_path=archived_path("last.pt"),last_weight_sha256=frozen["checkpoints"]["last.pt"]["sha256"])
    rows=[row]
    for cap in CAPS:
        b=bindings[str(cap)]
        selected,final=b["selected_checkpoint"],b["last_checkpoint"]
        def path(d):
            return (armroot/d["path"]).as_posix() if d["scope"]=="arm" else d["path"]
        rows.append(dict(ident,policy="candidate",cap=cap,cap_updates=cap*old.BATCHES[r["dataset"]],
                         first_peak_epoch=b["best_epoch"],selected_f1=b["best_validation_macro_f1"],
                         selected_threshold=b["selected_threshold"],last_f1=b["last_validation_macro_f1"],
                         last_threshold=b["last_threshold"],selected_weight_scope=selected["scope"],
                         selected_weight_path=path(selected),selected_weight_sha256=selected["sha256"],
                         last_weight_path=path(final),last_weight_sha256=final["sha256"]))
    return rows


def reused(project,r,archive,pilot,frozen):
    aid=Path(r["pilot_result_path"]).parent.name
    result=json.loads(old.checked_bytes(project/r["pilot_result_path"],pilot["manifest"]["arm_result_sha256"][aid]))
    original=curve(archive,r,"archived")
    audited=[v for v in pilot["trajectories.csv"] if v["dataset"]==r["dataset"] and
             float(v["alignment_lambda"])==float(r["coefficient"]) and v["policy"]=="candidate"]
    CHECK([int(x["completed_epoch"]) for x in audited]==list(range(126)),"Pilot candidate trajectory")
    tail=[]
    for x in audited:
        row={k:(float(x[k]) if x[k] else None) for k in
             ("validation_macro_f1","validation_threshold","lr_used","lr_after",*old.LOSS,
              "raw_alignment_example_mean","weighted_alignment_example_mean")}
        epoch=int(x["completed_epoch"])
        row.update(base(r),policy="candidate",completed_epoch=epoch,
                   cumulative_optimizer_updates=int(x["cumulative_optimizer_updates"]),validation_task_loss=None)
        if epoch<=75:
            CHECK(all(row[k]==v for k,v in original[epoch].items() if k!="policy"),"Pilot common prefix")
        tail.append(row)
    digests={int(x["epoch"]):x["checkpoint.pt"] for x in pilot["epoch_commits.csv"] if x["arm_id"]==aid}
    CHECK(set(digests)==set(range(76,126)),"Pilot journal inventory")
    caps=cap_bindings(tail,r,digests)
    rows=endpoints(r,frozen,archive,caps,Path(r["pilot_result_path"]).parent)
    previous={int(x["cap"]):x for x in pilot["endpoints.csv"] if x["dataset"]==r["dataset"] and
              float(x["alignment_lambda"])==float(r["coefficient"]) and x["policy"]=="candidate"}
    for row in rows[1:]:
        prev=previous[row["cap"]]
        CHECK(all(float(prev[k])==row[k] for k in ("selected_f1","last_f1","first_peak_epoch"))
              and (prev["selected_weight_sha256"] or None)==row["selected_weight_sha256"]
              and all((float(prev[k]) if prev[k] else None)==row[k] for k in ("selected_threshold","last_threshold")),
              "Pilot selected/terminal evidence")
    CHECK(rows[-1]["selected_weight_sha256"]==result["selected_checkpoint"]["sha256"]==r["pilot_selected_weight_sha256"]
          and rows[-1]["selected_weight_path"]==r["pilot_selected_weight_path"]
          and rows[-1]["last_weight_sha256"]==result["last_checkpoint"]["sha256"],"Pilot result binding")
    return original+tail,rows


def audit_new(project,output,arm,r,frozen,archive,reference,contract_sha,preflight,complete):
    """Read one epoch's logits and checkpoint at a time. Every payload is hashed before loading."""
    aid,ctx = arm["arm_id"],arm["child_context_id"]
    dataset,c,steps = arm["dataset"],arm["alignment_lambda"],arm["steps_per_epoch"]
    token = r["context_id"].split("::")[-1].removeprefix("lambda-")
    CHECK(aid==f"{dataset}_seed_{r['seed']}_lambda_{token}" and ctx==f"d2-adequacy.v1::{dataset}::seed-{r['seed']}::lambda-{token}"
          and c==float(r["coefficient"]) and arm["seed"]==int(r["seed"]) and steps==old.BATCHES[dataset],"New arm identity")
    for key in ("parent_path","parent_sha256","identity_path","identity_sha256","history_sha256","exact_prefix_weight_path",
                "exact_prefix_weight_sha256","validation_order_sha256","train_order_sha256"):
        CHECK(arm[key]==r[key],f"{aid} frozen {key}")
    CHECK(arm["pair_initialization_sha256"]==r["initialization_sha256"] and arm["source_context"]==r["parent_source_context"]
          and arm["history_path"]==Path(r["identity_path"]).with_name("training_history.json").as_posix(),
          f"{aid} source and initialization")
    parent_path=project/arm["parent_path"]
    if not parent_path.is_file():
        parent_path=output/"preflight_inputs"/(arm["parent_sha256"]+".pt")
    parent=old.torch_payload(old.checked_bytes(parent_path,arm["parent_sha256"]))
    original_identity=json.loads(old.checked_bytes(project/arm["identity_path"],arm["identity_sha256"]))
    CHECK(parent["held_out_test_accessed"] is False and parent["completed_epoch"]==75 and parent["history"]==archive[:76]
          and parent["context_identity"]==original_identity, f"{aid} bound parent")
    schema=old.tensor_schema(parent["model_state"])
    root=output/"runs"/aid
    identity_bytes=(root/"identity.json").read_bytes()
    identity,identity_sha=json.loads(identity_bytes),old.sha(identity_bytes)
    CHECK(identity["context_id"]==ctx and identity["arm"]==arm and identity["parent_context_identity"]==original_identity
          and identity["parent_scheduler_state"]==parent["scheduler_state"] and identity["held_out_test_accessed"] is False
          and identity["execution_binding_sha256"]==preflight["execution_binding_sha256"] and identity["contract_sha256"]==contract_sha
          and identity["runner_sha256"]==old.sha((output/"runner.py").read_bytes()),f"{aid} child binding")
    del parent
    history=json.loads(old.checked_bytes(root/"prefix_history.json",identity["prefix_history_sha256"]))
    CHECK(history==archive[:76],f"{aid} prefix continuity")
    digests,checks,commits={},[],[]
    anchor=arm["parent_sha256"]
    dirs=sorted((root/"epochs").iterdir())
    CHECK([d.name for d in dirs]==[f"{e:03d}" for e in range(76,126)],f"{aid} epoch inventory")
    for epoch,d in enumerate(dirs,76):
        expected=dict(context_id=ctx,completed_epoch=epoch,identity_sha256=identity_sha,parent_sha256=arm["parent_sha256"],
                      previous_commit_sha256=anchor,reserved_optimizer_updates=steps)
        commit_bytes=(d/"commit.json").read_bytes()
        commit=json.loads(commit_bytes)
        hashes=commit["files"]
        CHECK(set(hashes)=={"row.json","validation.pt","checkpoint.pt","intent.json"} and set(p.name for p in d.iterdir())==
              set(hashes)|{"commit.json"} and commit==dict(expected,files=hashes)
              and json.loads(old.checked_bytes(d/"intent.json",hashes["intent.json"]))==expected,f"{aid}/{epoch} journal")
        row=json.loads(old.checked_bytes(d/"row.json",hashes["row.json"]))
        old.check_row(row,history,dataset,c)
        CHECK(row["attempted_optimizer_updates"]==steps and row["real_loss_called"] is True,f"{aid}/{epoch} attempts or InfoNCE")
        history.append(row)
        payload=old.torch_payload(old.checked_bytes(d/"validation.pt",hashes["validation.pt"]))
        CHECK(payload["schema"]==dict(name="d2_adequacy_validation_logits",version=1),f"{aid}/{epoch} validation format")
        loss,trace=replay(payload,row,dataset,ctx,r["validation_order_sha256"],reference)
        del payload
        checks.append(dict(arm_id=aid,epoch=epoch,validation_rows=len(reference),order_sha256=r["validation_order_sha256"],
                           targets_sha256=old.VAL_TARGET_SHA[dataset],validation_f1=row["validation_macro_f1"],
                           validation_task_loss_replayed=loss,validation_task_loss_logged=row["validation_task_loss"],
                           selected_threshold=row["validation_threshold"],threshold_trace_replayed=json.dumps(trace,separators=(",",":"))))
        ck=old.torch_payload(old.checked_bytes(d/"checkpoint.pt",hashes["checkpoint.pt"]))
        CHECK(ck["schema"]==dict(name="d2_adequacy_checkpoint",version=1),f"{aid}/{epoch} checkpoint format")
        # The new namespace uses the verified pilot payload layout and a distinct schema ID.
        old.check_checkpoint(dict(ck,schema=dict(name="d2_pilot_checkpoint",version=1)),identity,history,steps,schema)
        CHECK(list(ck["model_state"])==list(schema) and
              all(np.all(x["exp_avg_sq"].numpy()>=0) for x in ck["optimizer_state"]["state"].values()),f"{aid}/{epoch} moments/order")
        del ck
        anchor=old.sha(commit_bytes)
        digests[epoch]=hashes["checkpoint.pt"]
        commits.append(dict(arm_id=aid,epoch=epoch,attempted_updates=steps,committed_updates=row["optimizer_updates"],
                            commit_sha256=anchor,**hashes))
    bindings=cap_bindings(history,arm,digests)
    result=json.loads(old.checked_bytes(root/"result.json",complete["result_sha256"][aid]))
    final=bindings["125"]
    expected=dict(context_id=ctx,context_identity_sha256=identity_sha,dataset=dataset,seed=arm["seed"],alignment_lambda=c,
                  completed_epoch=125,state="complete",optimizer_updates=steps*50,best_epoch=final["best_epoch"],
                  best_validation_macro_f1=final["best_validation_macro_f1"],selected_threshold=final["selected_threshold"],
                  last_validation_macro_f1=final["last_validation_macro_f1"],last_threshold=final["last_threshold"],
                  selected_checkpoint=final["selected_checkpoint"],last_checkpoint=final["last_checkpoint"],
                  last_commit_sha256=anchor,held_out_test_accessed=False,caps=bindings)
    CHECK(all(result.get(k)==v for k,v in expected.items()) and result["attempted_optimizer_updates"]==steps*50,
          f"{aid} result/selection binding")
    for cap in CAPS:
        CHECK(old.read(root/f"cap_{cap:03d}.json")==bindings[str(cap)],f"{aid} persisted cap {cap}")
    return (curve(archive,r,"archived")+curve(history,r,"candidate"),
            endpoints(r,frozen,archive,bindings,root.relative_to(project)),checks,commits)


def gate(scope,dataset,seed,coefficient,comparison,shift):
    return dict(scope=scope,dataset=dataset,seed=seed,coefficient=coefficient,comparison=comparison,shift=shift,
                abs_shift=abs(shift),breach_0p0025=abs(shift)>.0025,breach_0p005=abs(shift)>.005,breach_0p010=abs(shift)>.010)


def contrasts(endpoints):
    idx={(r["dataset"],r["seed"],r["coefficient"],r["policy"],r["cap"]):r for r in endpoints}
    domains=[("archived",100),*[("candidate",cap) for cap in CAPS]]
    CHECK(len(idx)==len(endpoints)==250 and all((d,s,c,p,h) in idx for d in old.BATCHES for s in SEEDS for c in COEFS
                                               for p,h in domains),"Missing/duplicate endpoint")
    arms,pairs,gates=[],[],[]
    grouped=defaultdict(list)
    for ds in old.BATCHES:
        for seed in SEEDS:
            for c in COEFS:
                arm=lambda p: idx[(ds,seed,c,*p)]
                zero=lambda p: idx[(ds,seed,0.,*p)]
                late=arm(("candidate",125))["selected_f1"]-arm(("candidate",115))["selected_f1"]
                CHECK(late>=0,"Best-through-cap decreased")
                gates.append(gate("arm",ds,seed,c,"late_115_to_125",late))
                for comparison,(left,right) in COMPARISONS.items():
                    for endpoint in ("selected","last"):
                        k=endpoint+"_f1"
                        p0,p1=arm(left)[k],arm(right)[k]
                        shift=p1-p0
                        ident=dict(dataset=ds,seed=seed,coefficient=c,comparison=comparison,endpoint=endpoint)
                        arms.append(dict(ident,source=arm(right)["source"],from_score=p0,to_score=p1,shift=shift))
                        if endpoint=="selected":
                            gates.append(gate("arm",ds,seed,c,comparison,shift))
                        if c==0:
                            continue
                        z0,z1=zero(left)[k],zero(right)[k]
                        a,b=p0-z0,p1-z1
                        row=dict(ident,positive_source=arm(right)["source"],zero_source=zero(right)["source"],
                                 from_positive=p0,from_zero=z0,from_contrast=a,to_positive=p1,to_zero=z1,to_contrast=b,
                                 positive_shift=shift,zero_shift=z1-z0,shift=b-a,sign_change=np.sign(a)!=np.sign(b),
                                 effect_within_observed_drift=abs(b)<=abs(b-a))
                        pairs.append(row)
                        grouped[ds,c,comparison,endpoint].append(row)
                        if endpoint=="selected":
                            gates.append(gate("pair",ds,seed,c,comparison,b-a))
    groups=[]
    for (ds,c,comp,endpoint),rows in grouped.items():
        CHECK(tuple(x["seed"] for x in rows)==SEEDS,"Five matched seeds")
        stat=dict(dataset=ds,coefficient=c,comparison=comp,endpoint=endpoint,n=len(rows))
        for key in ("from_contrast","to_contrast","shift"):
            values=[x[key] for x in rows]
            stat[key+"_mean"]=statistics.mean(values)
            stat[key+"_sample_sd"]=statistics.stdev(values)
        stat["max_abs_individual_shift"]=max(abs(r["shift"]) for r in rows)
        stat["individual_sign_changes"]=sum(bool(r["sign_change"]) for r in rows)
        groups.append(stat)
    CHECK((len(arms),len(pairs),len(groups),len(gates))==(300,240,48,320),"Prespecified contrast grid")
    return arms,pairs,groups,gates


def late_summary(curves):
    grouped=defaultdict(list)
    for row in curves:
        grouped[row["dataset"],row["seed"],row["coefficient"],row["source"],row["policy"]].append(row)
    summaries=[]
    for (ds,s,c,source,policy),rows in grouped.items():
        for cap in ([100] if policy=="archived" else CAPS):
            window=rows[cap-9:cap+1]
            CHECK([v["completed_epoch"] for v in window]==list(range(cap-9,cap+1)),"Last-ten window")
            for key in ("validation_macro_f1","validation_task_loss",*old.LOSS,"raw_alignment_example_mean",
                        "weighted_alignment_example_mean"):
                vals=[r[key] for r in window if r[key] is not None]
                CHECK(len(vals) in (0,10),"Partial last-ten evidence")
                summaries.append(dict(dataset=ds,seed=s,coefficient=c,source=source,policy=policy,cap=cap,metric=key,
                                      first_epoch=cap-9,last_epoch=cap,measured_epochs=len(vals),
                                      mean=statistics.mean(vals) if vals else None,minimum=min(vals) if vals else None,
                                      maximum=max(vals) if vals else None,last_minus_first=vals[-1]-vals[0] if vals else None))
    return summaries


def plot(curves,dataset):
    """Self-contained SVG; each subplot scales both policies and all five seeds together."""
    colors=("#2166ac","#be4751","#168263","#9361a0","#a46b00")
    width,height=1050,822
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
         '<rect width="100%" height="100%" fill="white"/><g fill="#20252b" font-family="sans-serif">',
         f'<text x="22" y="30" font-size="22">{dataset} · validation and task loss after the epoch-75 fork</text>',
         '<text x="22" y="55" font-size="13">Solid = candidate. Dashed = archived. Missing validation losses have no line.</text>']
    for i,seed in enumerate(SEEDS):
        x=620+i*80
        svg.append(f'<text x="{x}" y="55" fill="{colors[i]}" font-size="14">{seed}</text>')
    metrics=("validation_macro_f1","task_loss","validation_task_loss")
    for j,title in enumerate(("Validation Macro-F1","Training task loss","Validation task loss")):
        svg.append(f'<text x="{110+310*j}" y="88" font-size="16">{title}</text>')
    grouped=defaultdict(list)
    for r in curves:
        if r["dataset"]==dataset and r["completed_epoch"]>=75:
            grouped[r["coefficient"],r["seed"],r["policy"]].append(r)
    for i,c in enumerate(COEFS):
        top=110+i*135
        svg.append(f'<text x="15" y="{top+55}" font-size="16">λ {c:g}</text>')
        for j,key in enumerate(metrics):
            x=110+j*310
            w,h=250,90
            series=[(s,policy,[(r["completed_epoch"],r[key]) for r in grouped[c,s,policy] if r[key] is not None])
                    for s in SEEDS for policy in ("archived","candidate")]
            vals=[v for _,_,points in series for _,v in points]
            if not vals:
                continue
            lo,hi=min(vals),max(vals)
            step=max(hi-lo,1e-5)
            svg.extend([f'<path d="M{x} {top}v{h}h{w}" stroke="#abb3bc" fill="none"/>',
                        f'<text x="{x}" y="{top-4}" font-size="10">{hi:.4f}</text>',
                        f'<text x="{x-5}" text-anchor="end" y="{top+h}" font-size="10">{lo:.4f}</text>'])
            for seed,policy,points in series:
                if not points: continue
                coords=" ".join(f"{x+(e-75)*w/50:.1f},{top+h-(v-lo)*h/step:.1f}" for e,v in points)
                dash=' stroke-dasharray="3 2"' if policy=="archived" else ""
                svg.append(f'<polyline points="{coords}" fill="none" stroke="{colors[SEEDS.index(seed)]}" stroke-width="1.4"{dash}/>')
            for e in (75,100,125):
                svg.append(f'<text x="{x+(e-75)*w/50}" text-anchor="middle" y="{top+h+15}" font-size="11">{e}</text>')
    svg.append('<text x="525" y="795" text-anchor="middle" font-size="14">Completed epoch</text></g></svg>')
    return "\n".join(svg).encode()


def findings(endpoints,pairs,groups,gates):
    missing=[r for r in endpoints if not r["selected_weight_sha256"] and
             ((r["policy"]=="candidate" and r["cap"] in (100,125)) or (r["policy"]=="archived" and r["cap"]==100))]
    breaches=[r for r in gates if r["breach_0p005"]]
    lines=["# D2 bounded optimization qualification","",
           f"Independent validation replay verified 2,300 new epochs and 599,150 attempted and completed optimizer updates. "
           f"The primary 0.005 diagnostic tolerance was exceeded on {len(breaches)} of 320 prespecified checks. "
           f"{len(missing)} of 150 primary selected endpoints lack exact recoverable weights.", "",
           "Each dataset contributes 23 new continuations and two previously audited seed-101 tails. "
           "Fashion used 402,500 new updates and MM-IMDb used 196,650. The four pilot tails contributed 52,100 prior updates. "
           "All 40 contrasts use the matching dataset and seed's genuine zero control. Two entire pairs were available before the rules were frozen. "
           "The remaining six positive pairs at seed 101 combine a new positive arm with the reused zero control.", "",
           "## Sensitivity by individual arm and seed","",
           "| Scope | Comparison | Checks | Maximum absolute shift | Breaches at .0025 | Breaches at .005 | Breaches at .010 |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for scope in ("arm","pair"):
        for comp in (*COMPARISONS,"late_115_to_125"):
            items=[r for r in gates if r["scope"]==scope and r["comparison"]==comp]
            if items:
                counts=[sum(r[k] for r in items) for k in ("breach_0p0025","breach_0p005","breach_0p010")]
                lines.append(f"| {scope} | {comp} | {len(items)} | {max(r['abs_shift'] for r in items):.6f} | "
                             + " | ".join(map(str,counts))+" |")
    lines+=["","Equal compares the two epoch-100 schedules at matched updates. Combined compares candidate 125 with archive 100. "
            "Additional compares candidate 125 with candidate 100 on the same schedule. The last 25 epochs add 8,750 updates per Fashion "
            "arm and 4,275 per MM-IMDb arm, plus 25 validation-selection opportunities. The late check measures selected gain from 115 to 125.",
            "", "## Five-seed selected positive-minus-zero contrasts","",
            "| Dataset | λ | Archive 100 mean ± SD | Candidate 100 mean ± SD | Candidate 125 mean ± SD | Max absolute equal-budget shift | Max absolute additional-budget shift |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    gidx={(g["dataset"],g["coefficient"],g["comparison"]):g for g in groups if g["endpoint"]=="selected"}
    for ds in old.BATCHES:
        for c in COEFS[1:]:
            equal,add=gidx[ds,c,"equal"],gidx[ds,c,"additional"]
            fmt=lambda r,p:f"{r[p+'_mean']:+.5f} ± {r[p+'_sample_sd']:.5f}"
            lines.append(f"| {ds} | {c:g} | {fmt(equal,'from_contrast')} | {fmt(equal,'to_contrast')} | "
                         f"{fmt(add,'to_contrast')} | {equal['max_abs_individual_shift']:.5f} | {add['max_abs_individual_shift']:.5f} |")
    lines+=["","Each SD is the sample SD across the five fixed seeds. All arm and contrast values, including terminal endpoints and signed shifts, "
            "are in [arm changes](arm_shifts.csv), [paired changes](paired_contrasts.csv) and [group summaries](group_summary.csv). "
            "The [gate register](gates.csv) identifies every breach by seed, coefficient and comparison.",""]
    for comp in COMPARISONS:
        rows=[r for r in pairs if r["comparison"]==comp and r["endpoint"]=="selected"]
        flips=[r for r in rows if r["sign_change"]]
        comparable=sum(bool(r["effect_within_observed_drift"]) for r in rows)
        lines.append(f"- {comp.capitalize()} changed {len(flips)} of 40 selected contrast signs. "
                     f"In {comparable} pairs the absolute candidate contrast was at most the observed absolute shift.")
    lines+=["","[Checkpoint bindings](endpoints.csv) distinguish scores with missing weights and retain their earliest winning epochs and thresholds. "
            "The 15 initially missing new-arm prefix weights were ineligible for recovery when their scores remained selected. "
            "Every tail checkpoint and validation output was reopened for the 46 new arms. The corresponding accepted pilot evidence supplies the other four arms.",
            "","[Fashion trajectories](fashion_curves.svg) and [MM-IMDb trajectories](mmimdb_curves.svg) show validation F1, training task loss and measured validation task loss. "
            "The [epoch table](trajectories.csv) also records raw/weighted InfoNCE means, example-weighted objectives and LR. "
            "The [last-ten summaries](last_ten.csv) show the mean, range and terminal change for each available loss and F1. "
            "Blank validation losses indicate unavailable measurements in the archived series or reused pilot readout.","",
            "## Manager disposition",""]
    if breaches or missing:
        lines.append("Keep the affected D2 comparisons open. The bounded closure criteria require every primary gate to pass and each primary selected model to be recoverable.")
    else:
        lines.append("The two targeted datasets meet the prespecified numerical and model-recovery conditions for a bounded closure recommendation. D2 remains open pending manager disposition.")
    lines+=["","The 0.005 diagnostic tolerance applies to this schedule intervention. Effects near the observed drift can remain unresolved even when individual checks pass. "
            "Validation deterioration after a selected maximum can coexist with successful learning. Prior test visibility, repeated use of the same outer validation set, "
            "and the retrospective reuse of four pilot arms limit interpretation. All 25 N24News early selections were retained on existing peak and overfitting evidence. "
            "Alternate early schedules remain untested. The bounded comparison cannot establish global convergence or generalize to additional seeds or schedules.",""]
    return "\n".join(lines).encode()


def check_final_accounting(exits, arms):
    expected_by_arm = {}
    for arm in arms:
        steps = old.BATCHES[arm["dataset"]]
        CHECK(steps == arm["steps_per_epoch"], "Per-arm update budget")
        expected_by_arm[arm["arm_id"]] = dict(committed_updates=50*steps, reserved_updates_upper_bound=50*steps)
    CHECK(len(arms) == len(expected_by_arm) == 46
          and sum(r["committed_updates"] for r in expected_by_arm.values()) == 599150, "Final accounting roster")
    expected = dict(committed_updates=599150, unresolved_reservations=[], reserved_updates_upper_bound=599150,
                    by_arm=expected_by_arm)
    CHECK(exits and exits[-1]["state"] == "complete" and exits[-1]["held_out_test_accessed"] is False
          and exits[-1]["optimizer_update_ceiling"] == 599150 and exits[-1]["accounting"] == expected,
          "Final recovery accounting")


def main(project,output):
    project,output=project.resolve(),output.resolve()
    CHECK(output==(project/REL).resolve(),"Designated audit namespace required")
    contract_bytes=(output/"contract.json").read_bytes()
    contract,contract_sha=json.loads(contract_bytes),old.sha(contract_bytes)
    protocol=contract["protocol"]
    CHECK(contract["plan_manifest_sha256"]==PLAN_MANIFEST and protocol["primary_diagnostic_tolerance"]==.005
          and protocol["descriptive_tolerances"]==[.0025,.01] and protocol["readout_caps"]==list(CAPS)
          and protocol["held_out_access"] is False,"Frozen protocol")
    roster,inventory,pilot=source_inputs(project)
    rows={r["context_id"]:r for r in roster}
    arms=contract["arms"]
    aids={a["arm_id"] for a in arms}
    CHECK(len(arms)==len(aids)==46 and {a["logical_context"] for a in arms}=={r["context_id"] for r in roster if int(r["new_epochs"])==50}
          and sorted(contract["reuse"],key=lambda x:x["context_id"])==sorted((r for r in roster if not int(r["new_epochs"])),key=lambda x:x["context_id"])
          and {p.name for p in (output/"runs").iterdir()}==aids,"Frozen 46/4 roster")
    preflight=old.read(output/"preflight.json")
    stable={k:v for k,v in preflight.items() if k not in ("status","execution_binding_sha256","capacity","host_memory_bytes")}
    binding=old.sha(json.dumps(stable,sort_keys=True,allow_nan=False,separators=(",",":")).encode())
    CHECK(preflight["status"]=="PASS" and preflight["held_out_test_accessed"] is False and preflight["contract_sha256"]==contract_sha
          and set(preflight["parents"])==aids and preflight["execution_binding_sha256"]==binding
          and old.sha((output/"deployment.json").read_bytes())==preflight["deployment_sha256"],"Full actual-state preflight")
    complete=old.read(output/"training_complete.json")
    CHECK(complete["state"]=="complete" and complete["optimizer_updates"]==complete["attempted_optimizer_updates"]==599150
          and (complete["new_continuations"],complete["reused_continuations"],complete["new_epochs"])==(46,4,2300)
          and complete["held_out_test_accessed"] is False and set(complete["result_sha256"])==aids
          and complete["execution_binding_sha256"]==binding, "Full completion and attempted update counts")
    ledger=output/"recovery_ledger"
    exits=[old.read(p) for p in sorted(ledger.glob("*.exit.json"))]
    check_final_accounting(exits, arms)
    references={ds:old.targets_for(project,ds) for ds in old.BATCHES}
    curves,caps,checked,commits=[],[],[],[]
    for arm in arms:
        r=rows[arm["logical_context"]]
        frozen=inventory[r["context_id"]]
        history=archived(project,r,frozen)
        trajectory,ends,predictions,files=audit_new(project,output,arm,r,frozen,history,references[r["dataset"]],
                                                   contract_sha,preflight,complete)
        curves.extend(trajectory)
        caps.extend(ends)
        checked.extend(predictions)
        commits.extend(files)
        print(f"Verified {arm['arm_id']} through epoch 125",flush=True)
    for r in contract["reuse"]:
        frozen=inventory[r["context_id"]]
        trajectory,ends=reused(project,r,archived(project,r,frozen),pilot,frozen)
        curves.extend(trajectory)
        caps.extend(ends)
    CHECK(len(curves)==50*(101+126) and len(checked)==len(commits)==2300,"Final curve and epoch counts")
    spend={ds:sum(x["attempted_updates"] for x in commits if x["arm_id"].startswith(ds+"_")) for ds in old.BATCHES}
    CHECK(spend=={"fashion":402500,"mmimdb":196650} and sum(x["committed_updates"] for x in commits)==599150,"Audited spend")
    shifts,pairs,groups,gates=contrasts(caps)
    tables={"endpoints.csv":caps,"trajectories.csv":curves,"last_ten.csv":late_summary(curves),
            "validation_rescore.csv":checked,"epoch_commits.csv":commits,"arm_shifts.csv":shifts,
            "paired_contrasts.csv":pairs,"group_summary.csv":groups,"gates.csv":gates}
    products={name:old.csv_bytes(data) for name,data in tables.items()}
    products["MANAGER_REPORT.md"]=findings(caps,pairs,groups,gates)
    for ds in old.BATCHES:
        products[ds+"_curves.svg"]=plot(curves,ds)
    out=output/"audit"
    out.mkdir(exist_ok=True)
    CHECK(out.resolve().parent==output and not out.is_symlink(),"Audit output path")
    for name,data in products.items():
        old.publish(out/name,data)
    manifest=dict(operational_status="PASS",d2_disposition="OPEN pending manager review",held_out_test_accessed=False,
                  new_arms=46,reused_arms=4,new_epochs_replayed=2300,pilot_epochs_reused=200,attempted_updates=599150,
                  completed_updates_by_dataset=spend,validation_predictions_replayed=sum(r["validation_rows"] for r in checked),
                  distinct_pairs=40,five_seed_groups=8,primary_checks=len(gates),primary_breaches=sum(r["breach_0p005"] for r in gates),
                  missing_primary_weight_endpoints=sum(r["cap"] in (100,125) and not r["selected_weight_sha256"] for r in caps),
                  source_sha256=old.sha(Path(__file__).read_bytes()),pilot_source_sha256=PILOT_SOURCE,
                  accepted_plan_manifest_sha256=PLAN_MANIFEST,accepted_pilot_audit_sha256=PILOT_AUDIT,
                  archive_inventory_sha256=old.REVIEW_INVENTORY_SHA,contract_sha256=contract_sha,execution_binding_sha256=binding,
                  preflight_sha256=old.sha((output/"preflight.json").read_bytes()),
                  training_complete_sha256=old.sha((output/"training_complete.json").read_bytes()),
                  files={name:dict(bytes=len(v),sha256=old.sha(v)) for name,v in products.items()})
    old.publish(out/"audit_manifest.json",old.json_bytes(manifest))
    print(f"Verified {out/'audit_manifest.json'}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",type=Path,required=True)
    parser.add_argument("--output-root",type=Path,required=True)
    args=parser.parse_args()
    main(args.project_root,args.output_root)
