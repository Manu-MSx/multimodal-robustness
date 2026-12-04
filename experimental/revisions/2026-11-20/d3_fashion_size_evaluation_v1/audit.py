"""Replay Fashion seed-101 test metrics from saved cell outputs on CPU. No model forward."""
import argparse
import ast
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent
SIZE = OUT.with_name("d3_fashion_size_comparison_v1")
HORIZON = OUT.with_name("d3_fashion_small_horizon_diagnostic_v1")
PRODUCER = OUT.with_name("d3_fashion_producer_qualification_v2")
SIZE_MANIFEST = "2ad342941c596f041493480d352f88f32b7d34b0e4de6c18aa6c926eeff990af"
CONTRACT_SHA = "63cb545d96b9f9601ba3d88532396bf1778ee754ac1ed579d7bbb6a6f8b806a3"
DECISION = "2c99dd8b5808999abe3d95a98db693809c5249f5011c3fe1ae7040cf279c81cf"
CHECKPOINT = dict(small="8566e00d37353e0ed018055a839678e395e52c409982ff361d689fd6064b1a62",
                  large="b7cccf65a1164da890a30dbf73a7d5d263cbba045a52e5961bbbc752eecef8d2",
                  late="60d284d789f9e149769f8b9227bea280f2a2227c224e41db1e2fae8de1ea500a")
METRIC_SOURCE = "e94c4b0e837fef4121cdaa13d44420c2f3c1d6fdd0082fa34853cac9d3a5186b"
LABEL_ID = "c1b66a2e6fa14732213acc31c8dcccaaadd43cfd58d5896764c801ce3e4bdf0c"
PRIMARY = tuple(i for i in range(142) if i not in (6,10,26,35,36,46,49,54,61,67,71,75,76,79,86,93,95,106,121,123,125,130))
ARMS = ("small","large","late")
CONDITIONS = ("clean","missing_image","missing_text",
              *(f"{kind}_{severity}" for kind in ("gaussian_noise","gaussian_blur","jpeg","token_deletion","truncation")
                for severity in ("mild","medium","severe")),
              "wrong_image","wrong_text","combined_medium")
CONTRASTS = (("large","small"),("small","late"),("large","late"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def raw(path):
    require(path.is_file() and not path.is_symlink(), f"missing or indirect payload {path}")
    return path.read_bytes()


def read(path):
    return json.loads(raw(path))


def verified(path,digest):
    data=raw(path)
    require(sha(data)==digest,f"SHA-256 mismatch at {path}")
    return data


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def json_bytes(value):
    return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def csv_bytes(rows):
    s=io.StringIO(newline="")
    writer=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return s.getvalue().encode()


def frozen_authority(project):
    pin_bytes=raw(OUT/"contract.sha256")
    pin=pin_bytes.decode().strip()
    require(pin==CONTRACT_SHA and pin_bytes==(pin+"\n").encode(),"pre-access contract fingerprint")
    contract=json.loads(verified(OUT/"contract.json",pin))
    require(contract["seed"]==101 and contract["test_count"]==3555 and contract["conditions"]==list(CONDITIONS)
            and contract["primary_labels"]==list(PRIMARY) and contract["metrics"]==["macro_f1"] and set(contract["arms"])==set(ARMS),
            "frozen Fashion-only metric, arms and evaluation scope")
    verified(OUT/"authority/D3_FASHION_SIZE_REVIEW_AND_EVALUATION_DECISION_2026-11-20.md",DECISION)
    for root,bindings in ((OUT/"authority",contract["authority_sha256"]),(OUT,contract["input_files_sha256"]),
                          (project,contract["release_sha256"]),(project,contract["source_sha256"])):
        for name,h in bindings.items():
            verified(root/name,h)
    verified(SIZE/"artifact_manifest.json",SIZE_MANIFEST)
    for arm,folder,rel in (("small",HORIZON,"run/horizon40/epochs/031/checkpoint.pt"),
                           ("large",SIZE,"run/large/epochs/038/checkpoint.pt"),("late",PRODUCER,"run/epochs/020/checkpoint.pt")):
        require(contract["arms"][arm]["checkpoint_path"]==(folder/rel).relative_to(project).as_posix()
                and contract["arms"][arm]["checkpoint_sha256"]==CHECKPOINT[arm],"frozen selected checkpoint")
        verified(folder/rel,CHECKPOINT[arm])
    source=ast.parse(verified(project/"src/robust_mm/evaluation/task_metrics.py",METRIC_SOURCE))
    literal=next(ast.literal_eval(n.value) for n in source.body if isinstance(n,ast.Assign)
                 and isinstance(n.targets[0],ast.Name) and n.targets[0].id=="FASHION_TEST_PRIMARY_LABELS")
    require(tuple(literal)==PRIMARY and len(literal)==120,"original Fashion primary test basis")
    verified(project/"results/matched_baseline_controls/packet059a_production.py",
             "5657d6261803459690829f8e08cc8846434cec44429fee0eb2b27d0b241a3ccb")
    return contract,pin


def metrics(logits,decisions,targets):
    z=np.asarray(logits)
    p,y=np.asarray(decisions),np.asarray(targets)
    require(z.shape==(len(y),142) and z.dtype==np.float32 and np.isfinite(z).all(),"142 finite FP32 outputs")
    require(y.dtype==np.int64 and y.shape==(z.shape[0],) and np.logical_and(y>=0,y<142).all(),"test targets")
    require(p.dtype==np.int64 and p.shape==y.shape and np.array_equal(p,z.argmax(1)),"saved 142-way decisions")
    confusion=np.bincount(142*y+p,minlength=142**2).reshape(142,142)
    denom=confusion.sum(0)+confusion.sum(1)
    f1=np.divide(2.*np.diag(confusion),denom,out=np.zeros(142),where=denom!=0)
    return math.fsum(f1[list(PRIMARY)])/len(PRIMARY)


def late_rule(image,text,availability,stored):
    """Check every saved log mixture against a direct CPU implementation in float64."""
    image,text,availability,stored=map(np.asarray,(image,text,availability,stored))
    require(image.shape==text.shape==stored.shape and image.dtype==text.dtype==stored.dtype==np.float32 and
            image.ndim==2 and image.shape[1]==142 and np.isfinite(image).all() and np.isfinite(text).all()
            and np.isfinite(stored).all() and availability.shape==(len(image),2) and availability.dtype==np.bool_
            and availability.any(1).all(),"Late branch outputs or availability")
    def softmax(x):
        x=x.astype(np.float64)
        p=np.exp(x-x.max(1,keepdims=True))
        return p/p.sum(1,keepdims=True)
    mixture=(availability[:,:1]*softmax(image)+availability[:,1:]*softmax(text))/availability.sum(1,keepdims=True)
    expected=np.log(np.maximum(1e-15,mixture))
    # T4's FP32 exp, reductions, log and FP32-quantized output differ from a CPU double evaluation.
    # Apply the same small per-element allowance across all arms/conditions, before observing results.
    bound=8*np.finfo(np.float32).eps*(1+np.abs(expected))
    error=np.abs(stored.astype(np.float64)-expected)
    require(np.all(error<=bound),"saved Late scores differ from raw-softmax availability-weighted rule")
    return float(error.max())


def summarize(scores):
    require(set(scores)==set(CONDITIONS) and all(set(s)==set(ARMS) for s in scores.values()),"complete 63-cell roster")
    clean=scores["clean"]
    require(all(math.isfinite(v) and 0<v<=1 for v in clean.values()),"positive own-clean retention denominators")
    rows=[]
    for condition in CONDITIONS:
        values=scores[condition]
        require(all(math.isfinite(v) and 0<=v<=1 for v in values.values()),"finite absolute scores")
        ret={a:v/clean[a] for a,v in values.items()}
        r=dict(condition=condition)
        for a in ARMS:
            r[f"{a}_macro_f1"]=values[a]
            r[f"{a}_retention"]=ret[a]
        for a,b in CONTRASTS:
            r[f"{a}_minus_{b}_macro_f1"]=values[a]-values[b]
            r[f"{a}_minus_{b}_retention"]=ret[a]-ret[b]
        rows.append(r)
    averages=[]
    for a in ARMS:
        absolute=math.fsum(r[f"{a}_macro_f1"] for r in rows[1:])/20
        retention=math.fsum(r[f"{a}_retention"] for r in rows[1:])/20
        require(math.isclose(absolute/clean[a],retention,rel_tol=2e-15),"own-clean ratio arithmetic")
        averages.append(dict(arm=a,clean_macro_f1=clean[a],mean_stressed_macro_f1=absolute,mean_retention=retention))
    between=[]
    arm_means={r["arm"]:r for r in averages}
    for a,b in CONTRASTS:
        between.append(dict(contrast=f"{a}_minus_{b}",
                            **{key:arm_means[a][key]-arm_means[b][key] for key in
                               ("clean_macro_f1","mean_stressed_macro_f1","mean_retention")}))
    return rows,averages,between


def report(rows,averages,between):
    contrast=between[0]
    lines=["# Fashion size comparison on clean and stressed test inputs","",
           f"At seed 101, large-minus-small clean Macro-F1 was **{contrast['clean_macro_f1']:+.6f}**. Across the 20 stressed "
           f"conditions, the mean absolute F1 difference was **{contrast['mean_stressed_macro_f1']:+.6f}** and the mean "
           f"retention difference was **{contrast['mean_retention']:+.6f}**.","",
           "| Frozen arm | Clean Macro-F1 | Mean stressed Macro-F1 | Mean retention |",
           "|---|---:|---:|---:|"]
    names=dict(small="Adaptive small, block 31",large="Adaptive large, block 38",late="Matched Late")
    for a in averages:
        lines.append(f"| {names[a['arm']]} | {a['clean_macro_f1']:.6f} | {a['mean_stressed_macro_f1']:.6f} | {a['mean_retention']:.6f} |")
    lines+=["","| Contrast | Clean F1 difference | Mean stressed F1 difference | Mean retention difference |",
            "|---|---:|---:|---:|"]
    for c in between:
        lines.append(f"| {c['contrast'].replace('_minus_',' − ').title()} | {c['clean_macro_f1']:+.6f} | "
                     f"{c['mean_stressed_macro_f1']:+.6f} | {c['mean_retention']:+.6f} |")
    lines+=["","Each retention value divides that arm’s stressed Macro-F1 by its own clean Macro-F1. Values above 1 indicate "
            "that the stressed score exceeded the clean score. A higher clean denominator can lower retention even when the "
            "absolute stressed score improves. Each stressed condition has weight 1/20 in both means.","",
            "### Individual conditions","","| Condition | Small F1 | Large F1 | Late F1 | Small retention | Large retention | Late retention |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        vals=[r[f"{arm}_{metric}"] for metric in ("macro_f1","retention") for arm in ARMS]
        lines.append("| "+r["condition"].replace("_"," ")+" | "+" | ".join(f"{v:.6f}" for v in vals)+" |")
    lines+=["","| Condition | Large − small F1 | Small − Late F1 | Large − Late F1 | Large − small retention | Small − Late retention | Large − Late retention |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        vals=[r[f"{a}_minus_{b}_{metric}"] for metric in ("macro_f1","retention") for a,b in CONTRASTS]
        lines.append("| "+r["condition"].replace("_"," ")+" | "+" | ".join(f"{v:+.6f}" for v in vals)+" |")
    lines+=["","### Evaluation and interpretation","",
            "All three arms used the same 3,555 ordered test items, targets, condition-specific input realizations, availability "
            "masks and donor assignments. Each decision took argmax over all 142 outputs. Macro-F1 used the original fixed "
            "120 test classes. Independent CPU replay checked all 63 task cells and 223,965 decisions from saved outputs, "
            "including all 21 matched Late cells. Late averaged raw branch softmax probabilities over available modalities. "
            "Adaptive used the two frozen temperatures for its gate features. [Full-precision scores and contrasts](audit/condition_scores.csv)","",
            "The larger arm added 3,200 fusion-training examples and expanded direct class support from 128 to 136. It used "
            "40 repetitions per member versus 60 or 61 in the smaller arm at the same 6,000-update budget. These changes are "
            "part of the size contrast. The producer’s first peak occurred at its cap, and the large arm retained a late-improvement "
            "flag. Validation on the small arm informed the learning rate and horizon. Both checkpoints were fixed before this evaluation.","",
            "These results provide post-hoc, single-seed Fashion sensitivity evidence. The test population was visible in earlier "
            "work. The scores do not establish statistical significance, clean non-inferiority, general convergence, or the cause of "
            "the historical Adaptive gap. The original confirmatory H4 conclusions stand. The ordinary-baseline comparisons for "
            "three datasets await writing. Larger-share evidence here covers Fashion only. D1 broad adequacy and D2 full-grid "
            "convergence remain partial. D6 and manuscript integration remain pending. Stop for manager review.",""]
    return "\n".join(lines).encode()


def plan_availability(condition):
    return (condition!="missing_image",condition!="missing_text")


def paired_payload(saved,arm,condition,ids,y):
    require(list(saved["sample_ids"])==ids,"saved ordered test membership")
    observed=np.asarray(saved["targets"])
    require(observed.dtype==np.int64 and np.array_equal(observed,y),"saved test targets")
    mask=np.asarray(saved["availability"])
    require(mask.dtype==np.bool_ and mask.shape==(len(ids),2) and np.all(mask==plan_availability(condition)),
            "condition availability or row alignment")
    branch={}
    for mod in ("image","text"):
        z=np.asarray(saved[f"{mod}_logits"])
        require(z.shape==(len(ids),142) and z.dtype==np.float32 and np.isfinite(z).all(),f"{mod} branch outputs")
        branch[mod]=z
    z=np.asarray(saved["fused_log_probabilities" if arm=="late" else "logits"])
    if arm=="late":
        late_rule(branch["image"],branch["text"],mask,z)
    score=metrics(z,saved["predictions"],observed)
    return score,{k:sha(t.tobytes()) for k,t in branch.items()}


def load_pt(data,checkpoint=False):
    import torch
    return torch.load(io.BytesIO(data),map_location="cpu",weights_only=not checkpoint)


def source_models(project,contract,pin):
    model_bytes=raw(OUT/"selected_models.json")
    facts=json.loads(model_bytes)
    pair=OUT.with_name("d3_fashion_small_lr_qualification_v1")
    prior_manifest=json.loads(verified(pair/"artifact_manifest.json","c8905891479d1b490d3a8188720db00a055b802ba1e67bbaf7e6fb800cf34dbe"))
    prior_files={r["path"]:r["sha256"] for r in prior_manifest["entries"]}
    accepted=json.loads(verified(pair/"preflight.json",prior_files["preflight.json"]))
    require(facts["contract_sha256"]==pin and facts["training_updates"]==facts["calibration_refits"]==0
            and facts["historical_batch_size"]==256 and facts["environment"]==accepted["environment"]
            and facts["environment"]["gpu"]=="Tesla T4" and facts["environment"]["default_dtype"]=="torch.float32"
            and facts["package_versions"]==accepted["package_versions"]==contract["source_runtime_versions"] and facts["producer_checkpoint_sha256"]==CHECKPOINT["late"]
            and facts["temperature_sha256"]==contract["temperature_sha256"] and set(facts["arms"])==set(ARMS),"bound inference runtime")
    verified(project/"results/final/packet061_production.py",facts["original_evaluator_sha256"])
    for mod in ("image","text"):
        path=f"calibration/{mod}_temperature.json"
        require(contract["temperature_sha256"][mod]==prior_files[path],"frozen branch temperature")
        verified(pair/path,prior_files[path])
    for arm,record in facts["arms"].items():
        p=contract["arms"][arm]["checkpoint_path"]
        require(record["checkpoint_path"]==p and record["checkpoint_sha256"]==CHECKPOINT[arm]
                and record["completed_epoch"]=={"small":31,"large":38,"late":20}[arm],"selected arm context")
        checkpoint=load_pt(verified(project/p,CHECKPOINT[arm]),True)
        hashes={k:sha(np.asarray(t).tobytes()) for k,t in checkpoint["model_state"].items()}
        if arm=="late":
            hashes={k.replace("_head.","_pathway."):h for k,h in hashes.items()}
        require(record["state_tensors"]==hashes and all(hashes[k]==h for k,h in accepted["frozen_state_tensors"].items()),
                f"{arm} checkpoint and frozen parameter bytes")
    return sha(model_bytes)


def committed(dest):
    names={"identity.json","predictions.pt","metrics.json"}
    require(not dest.is_symlink() and {f.name for f in dest.iterdir()}==names|{"commit.json"},"incomplete cell")
    c=raw(dest/"commit.json")
    rec=json.loads(c)
    require(rec["state"]=="complete" and set(rec["files"])==set(rec["sizes"])==names,"cell journal")
    body={k:verified(dest/k,rec["files"][k]) for k in names}
    require(all(len(v)==rec["sizes"][k] for k,v in body.items()),"committed cell byte counts")
    return body,sha(c)


def replay_cell(arm,condition,expected,ids,y,donors):
    body,stamp=committed(OUT/"cells"/condition/arm)
    identity=json.loads(body["identity.json"])
    require(identity==expected,"arm, condition, model or input identity")
    identity_sha=sha(body["identity.json"])
    saved=load_pt(body["predictions.pt"])
    require(saved["identity_sha256"]==identity_sha and np.array_equal(saved["traces"]["availability"],saved["availability"])
            and np.array_equal(np.asarray(saved["donor_indices"]),np.asarray(donors)),"prediction identity, donors or native availability trace")
    f1,branches=paired_payload(saved,arm,condition,ids,y)
    m=json.loads(body["metrics.json"])
    require(m["identity_sha256"]==identity_sha and m["primary_metric_name"]=="macro_f1"
            and m["authority_metric_name"]=="macro_f1_primary" and m["metrics"]=={"macro_f1":m["primary_value"]}
            and m["sample_count"]==len(y) and m["representation"]==("fused_log_probabilities" if arm=="late" else "logits")
            and m["label_space_identity"]==LABEL_ID and math.isclose(m["primary_value"],f1,rel_tol=0,abs_tol=1e-12)
            and m["branch_logits_sha256"]=={f"{k}_logits":h for k,h in branches.items()},"published primary metric or branch hashes")
    return f1,branches,stamp


def publish(products,check):
    if not check:
        (OUT/"audit").mkdir(exist_ok=True)
    require((OUT/"audit").is_dir() and not (OUT/"audit").is_symlink(),"audit directory")
    for name,body in products.items():
        path=OUT/name
        if check or path.exists():
            require(raw(path)==body,f"independent replay differs from {name}")
        else:
            with path.open("xb") as f:
                f.write(body)


def compact(value):
    return sha(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode())


def condition_authority(project,condition,plan,ids,y):
    manifest=json.loads(verified(project/plan["condition_manifest_path"],plan["condition_manifest_sha256"]))
    desc=manifest["condition"]
    require(manifest["dataset"]=="fashion" and manifest["base_split"]=="test" and desc["condition_id"]==condition
            and manifest["global_corruption_seed"]==42 and manifest["corruption_fingerprint_sha256"]==plan["corruption_fingerprint_sha256"]
            and [r["sample_id"] for r in manifest["rows"]]==ids and desc["severity"]==plan["severity"]
            and desc["severity_value"]==plan["severity_value"] and desc["component_condition_ids"]==plan["component_condition_ids"],
            f"{condition} frozen condition, severity and member order")
    masks=[[r["availability"]["image"],r["availability"]["text"]] for r in manifest["rows"]]
    expected=plan_availability(condition)
    require(all(tuple(row)==expected for row in masks) and tuple(plan["availability"])==expected
            and compact(masks)==plan["ordered_masks_sha256"],"row-level availability")
    donors=[r["source_sample_id_if_swapped"] for r in manifest["rows"]]
    if condition in ("wrong_image","wrong_text"):
        loc={k:i for i,k in enumerate(ids)}
        indices=[loc[d] for d in donors]
        require(plan["donor_indices"]==indices and plan["donor_modality"]==condition.removeprefix("wrong_")
                and all(i!=j and y[i]!=y[j] for i,j in enumerate(indices))
                and plan["donor_mapping_sha256"]==compact(list(zip(ids,donors,strict=True))),"frozen donor correspondence")
    else:
        require(all(d is None for d in donors) and plan["donor_indices"]==[] and plan["donor_modality"] is None
                and plan["donor_mapping_sha256"] is None,"unexpected donor")


def input_authority(project,contract,pin):
    info=json.loads(verified(OUT/contract["input_contract_path"],contract["input_contract_sha256"]))
    ids=info["sample_ids"]
    y=np.asarray(info["targets"],dtype=np.int64)
    require(info["primary_labels"]==list(PRIMARY) and info["primary_metric"]=="macro_f1_primary" and info["output_dimension"]==142
            and info["dataset"]=="fashion" and info["split"]=="test" and info["model_seed"]==101 and info["global_corruption_seed"]==42
            and info["conditions"]==list(CONDITIONS) and set(info["plans"])==set(CONDITIONS)
            and len(ids)==len(set(ids))==len(y)==3555 and set(y)==set(PRIMARY) and len(info["caches"])==17
            and info["ordered_ids_sha256"]==compact(ids)==contract["ordered_test_ids_sha256"]
            and info["targets_sha256"]==compact(info["targets"])==contract["ordered_test_targets_sha256"]
            and info["label_space_identity"]==LABEL_ID,"frozen ordered test membership and class basis")
    label=json.loads(verified(project/info["label_map_path"],info["label_map_sha256"]))
    require(info["label_order"]==label["labels"] and label["mapping_sha256"]==LABEL_ID,"142-label order")
    split=csv.DictReader(io.StringIO(verified(project/info["split_manifest_path"],info["split_manifest_sha256"]).decode("utf-8-sig")))
    original=[(r["sample_id"],label["label_to_index"][r["label"]]) for r in split if r["split"]=="test"]
    require(original==list(zip(ids,info["targets"],strict=True)),"observed ordered test split and original targets")
    for f,h in info["sources_sha256"].items():
        verified(project/f,h)
    for f,h in info["authority_files_sha256"].items():
        verified(OUT/"authority/inputs"/f,h)
    g=read(OUT/"input_preflight.json")
    require(g["status"]=="PASS" and g["contract_sha256"]==pin and g["input_contract_sha256"]==contract["input_contract_sha256"]
            and g["implementation_sha256"]==sha(raw(OUT/"input_contract.py")) and g["ordered_ids_sha256"]==info["ordered_ids_sha256"]
            and g["targets_sha256"]==info["targets_sha256"] and set(g["condition_bindings"])==set(CONDITIONS) and
            set(g["observed_caches"])==set(info["caches"]) and
            g["execution_binding_sha256"]==compact({k:v for k,v in g.items() if k!="execution_binding_sha256"}),"input preflight")
    for key,c in info["caches"].items():
        prior=json.loads(verified(OUT/"authority/inputs/source"/c["manifest_path"],c["manifest_sha256"]))
        observed=g["observed_caches"][key]
        require(prior["cache_key"]==key and prior["ordered_sample_ids"]==ids and prior["identity"]==c["identity"]
                and prior["shards"]==c["shards"] and observed["manifest_sha256"]==c["manifest_sha256"]
                and observed["shards"]=={s["file_name"]:s["sha256"] for s in c["shards"]}
                and len(bytes.fromhex(observed["feature_sha256"]))==32,"observed serialized shard bytes and cache manifest")
    for condition,plan in info["plans"].items():
        condition_authority(project,condition,plan,ids,y)
        binding=g["condition_bindings"][condition]
        expect=dict(condition=condition,input_contract_sha256=contract["input_contract_sha256"],ordered_ids_sha256=info["ordered_ids_sha256"],
                    targets_sha256=info["targets_sha256"],**{k:plan[k] for k in ("condition_manifest_sha256","ordered_masks_sha256",
                    "donor_mapping_sha256","image_key","text_key")})
        for mod,width in (("image",2048),("text",768)):
            key=plan[f"{mod}_key"]
            expect[f"{mod}_manifest_sha256"]=info["caches"][key]["manifest_sha256"]
            h=binding[f"realized_{mod}_sha256"]
            require(len(bytes.fromhex(h))==32,"realized embedding identity")
            if condition==f"missing_{mod}":
                require(h==sha(bytes(len(ids)*width*4)),"absent representation must be zero")
            elif plan["donor_modality"]!=mod:
                require(h==g["observed_caches"][key]["feature_sha256"],"realized input and consumed cache differ")
        require(all(binding[k]==v for k,v in expect.items()),"condition realization or paired model inputs")
    return info,g,ids,y


def main(project,output,check=False):
    require(output==OUT and project==OUT.parents[3],"unexpected evaluation path")
    contract,pin=frozen_authority(project)
    models_digest=source_models(project,contract,pin)
    info,gate,ids,y=input_authority(project,contract,pin)
    root=OUT/"cells"
    require(not root.is_symlink() and {p.name for p in root.iterdir()}==set(CONDITIONS),"all 21 committed condition directories")
    scores,commits={},{}
    for condition in CONDITIONS:
        parent=root/condition
        require(not parent.is_symlink() and {p.name for p in parent.iterdir()}==set(ARMS),f"three committed arms for {condition}")
        scores[condition]={}
        branches=None
        for arm in ARMS:
            identity=dict(dataset="fashion",split="test",seed=101,condition=condition,arm=arm,checkpoint_sha256=CHECKPOINT[arm],
                          contract_sha256=pin,producer_checkpoint_sha256=CHECKPOINT["late"],temperature_sha256=contract["temperature_sha256"],
                          model_bindings_sha256=models_digest,input_binding=gate["condition_bindings"][condition],
                          execution_binding_sha256=gate["execution_binding_sha256"],primary_labels=list(PRIMARY),batch_size=256,sample_count=len(ids))
            f1,observed,stamp=replay_cell(arm,condition,identity,ids,y,info["plans"][condition]["donor_indices"])
            require(branches is None or branches==observed,"matched raw image/text output tensors")
            branches=observed
            scores[condition][arm]=f1
            commits[f"{condition}/{arm}"]=stamp
    complete=read(OUT/"evaluation_complete.json")
    require(complete==dict(state="complete",cells=63,commits_sha256=commits,contract_sha256=pin,model_bindings_sha256=models_digest,
            training_updates=0,calibration_refits=0),"complete 63-cell execution binding")
    conditions,summary,between=summarize(scores)
    diagnostic=dict(arms=summary,contrasts=between,primary_metric="macro_f1",primary_labels=list(PRIMARY),
                    number_of_nonclean_conditions=20,mean_condition_weight=.05,denominator="each arm's own clean Macro-F1",
                    late_rule="log(clamp_min(availability-weighted mean of raw branch softmax probabilities, 1e-15))",
                    training_updates=0,small_validation_selected_recipe=True,producer_first_peak_at_cap=True,
                    large_late_gain_flag=True,prior_test_visibility=True,disposition="STOP_FOR_MANAGER_REVIEW")
    products={"MANAGER_REPORT.md":report(conditions,summary,between),"audit/condition_scores.csv":csv_bytes(conditions),
              "audit/arm_summary.csv":csv_bytes(summary),"audit/diagnostics.json":json_bytes(diagnostic)}
    names=("audit.py","test_audit.py","contract.json","contract.sha256","selected_models.json","input_preflight.json",
           "evaluation_complete.json","input_contract.py","runner.py",contract["input_contract_path"])
    manifest=dict(status="PASS",disposition="STOP_FOR_MANAGER_REVIEW",task_cells_rescored=len(commits),condition_count=len(conditions),
                  arm_count=len(summary),ordered_test_items=len(ids),test_rows_rescored=len(commits)*len(ids),
                  fixed_test_primary_classes=len(PRIMARY),matched_late_cells_verified=21,observed_caches_verified=len(info["caches"]),
                  optimizer_updates=0,temperature_refits=0,inference_during_replay=False,downstream_authorized=False,
                  contract_sha256=pin,selected_models_sha256=models_digest,evaluation_commit_digests=commits,
                  inputs={f:sha(raw(OUT/f)) for f in names},products={k:dict(bytes=len(b),sha256=sha(b)) for k,b in products.items()})
    products["audit/audit_manifest.json"]=json_bytes(manifest)
    publish(products,check)
    print(json.dumps({k:manifest[k] for k in ("status","task_cells_rescored","condition_count","arm_count","test_rows_rescored")}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",type=Path,required=True)
    parser.add_argument("--output-root",type=Path,required=True)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    main(args.project_root.resolve(),args.output_root.resolve(),args.check)
