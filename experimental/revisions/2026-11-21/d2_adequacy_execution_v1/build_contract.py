"""Bind the manager-approved roster to the accepted training and validation machinery."""
import csv
import hashlib
import json
import sys
from pathlib import Path

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
PLAN=OUT.with_name("d2_adequacy_plan_v1")
PILOT=ROOT/"results/supervisor_revisions/2026-11-20/d2_budget_sensitivity_pilot_v1"
Q=ROOT/"results/supervisor_revisions/2026-11-18/priority4/d2_alignment_qualification"
SWEEP=Q/"five_seed_alignment_sweep_v1"
AUTH={
    "D2_ADEQUACY_PLAN_REVIEW_AND_EXECUTION_2026-11-21.md":"c1e19bdf1468dfe1b836f055e2f1ad35bbc292fb713f2d5accea8e1e542ae271",
    "ACTIVE_SUPERVISOR_REVISION_ORDER_2026-11-20.md":"5194321e5fabc3d6444034fea2d9afd59f1607426f016200587bd77864dad05b",
    "ACTIVE_SUPERVISOR_REVISION_ORDER_before_D2_adequacy_execution_2026-11-21.md":"e1402a371f275ead734f3b3fcda0dbaede777f51a7e55c5f36ee7d01e5830e09"}
PILOT_MANIFEST="c1a198ddff31374f4c40595205f0fd9575e01e4a021c269a7b17ce38342a8340"
PLAN_MANIFEST="b2da77a3986bbdfa217c3fab4e5b7421ce3fbfa142fe02407e3cfc15f1409b58"

def require(ok,detail):
    if not ok:
        raise ValueError(detail)

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def rel(path):
    return path.relative_to(ROOT).as_posix()

def retain(path,value):
    data=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if path.exists():
        require(path.read_bytes()==data,path)
    else:
        with path.open("xb") as f:
            f.write(data)

def build():
    authority={"authority/"+n:h for n,h in AUTH.items()}
    for n,h in authority.items():
        require(sha(OUT/n)==h,n)
    require(sha(PLAN/"artifact_manifest.json")==PLAN_MANIFEST, "planning release")
    require(sha(PILOT/"artifact_manifest.json")==PILOT_MANIFEST, "pilot release")
    old=read(PILOT/"contract.json")
    pins=old["project_input_sha256"].copy()
    def pin(path,h):
        key=rel(path)
        if path.is_file():
            require(sha(path)==h,key)
        require(pins.get(key,h)==h,key)
        pins[key]=h
    for n,v in read(PLAN/"artifact_manifest.json")["files"].items():
        pin(PLAN/n,v["sha256"])
    pin(PLAN/"artifact_manifest.json",PLAN_MANIFEST)
    pin(PILOT/"artifact_manifest.json",PILOT_MANIFEST)
    idx={v["path"]:v["sha256"] for v in read(PILOT/"artifact_manifest.json")["entries"]}
    pilot_inputs=["contract.json","pilot_runner.py","pilot_gate.py","audit_pilot.py","preflight.json","training_complete.json","audit/audit_manifest.json","audit/endpoints.csv","audit/trajectories.csv","audit/epoch_commits.csv","authority/resume_inventory.json","authority/review_manifest.json"]
    for n in pilot_inputs:
        pin(PILOT/n,idx[n])
    with (PLAN/"proposed_roster.csv").open(encoding="utf8") as stream:
        rows=list(csv.DictReader(stream))
    arms,reuse=[],[]
    inits={(v["dataset"],v["seed"]):v for v in read(SWEEP/"production_preflight.json")["pair_initializations"]}
    for row in rows:
        if not int(row["new_updates"]):
            reuse.append(row)
            continue
        seed=int(row["seed"])
        ds=row["dataset"]
        logical=row["context_id"]
        token=logical.split("::lambda-")[1]
        init=inits[(ds,seed)]
        init_path=(Q if seed==101 else SWEEP)/"pair_initializations"/Path(init["path"]).name
        require(init["sha256"]==row["initialization_sha256"],logical)
        pin(init_path,init["sha256"])
        identity=ROOT/row["identity_path"]
        hp=identity.with_name("training_history.json")
        pin(identity,row["identity_sha256"])
        pin(hp,row["history_sha256"])
        if row["exact_prefix_weight_path"]:
            pin(ROOT/row["exact_prefix_weight_path"],row["exact_prefix_weight_sha256"])
        arms.append(dict(arm_id=f"{ds}_seed_{seed}_lambda_{token}",
            child_context_id=logical.replace("d2-sweep.v1","d2-adequacy.v1"),dataset=ds,seed=seed,
            alignment_lambda=float(row["coefficient"]),logical_context=logical,source_context=row["parent_source_context"],
            steps_per_epoch=int(row["updates_per_epoch"]),parent_path=row["parent_path"],parent_sha256=row["parent_sha256"],
            parent_bytes=int(row["parent_bytes"]),history_path=rel(hp),history_sha256=row["history_sha256"],
            identity_path=row["identity_path"],identity_sha256=row["identity_sha256"],
            pair_initialization_sha256=init["sha256"],pair_initialization_path=rel(init_path),
            prefix_best_epoch=int(row["prefix_best_epoch"]),prefix_best_score=float(row["prefix_best_score"]),
            prefix_best_threshold=float(row["prefix_best_threshold"]) if row["prefix_best_threshold"] else None,
            prefix_best_weights_available=bool(row["exact_prefix_weight_path"]),
            exact_prefix_weight_path=row["exact_prefix_weight_path"],exact_prefix_weight_sha256=row["exact_prefix_weight_sha256"],
            result_path=rel(identity.with_name("result.json")),train_order_sha256=row["train_order_sha256"],
            validation_order_sha256=row["validation_order_sha256"]))
    require(len(arms)==len({a["arm_id"] for a in arms})==46 and len(reuse)==4 and sum(a["steps_per_epoch"]*50 for a in arms)==599150,"roster")
    schedule=dict(old["schedule"],updates=599150)
    protocol=dict(old["protocol"],primary_diagnostic_tolerance=.005,descriptive_tolerances=[.0025,.01],
        stop="All 46 authorized new tails through 125 then independent validation audit and manager review. Stop on integrity, accounting or capacity failure.")
    return dict(schema="d2_adequacy_execution_v1",project_input_sha256=pins,authority_sha256=authority,
        plan_manifest_sha256=PLAN_MANIFEST,pilot_manifest_sha256=PILOT_MANIFEST,
        import_source_paths=old["import_source_paths"],historical_environment=old["historical_environment"],
        datasets=old["datasets"],arms=arms,reuse=reuse,protocol=protocol,schedule=schedule,
        expected_new_updates_by_dataset={"fashion":402500,"mmimdb":196650},
        required_free_bytes=30766876969,capacity_check="same-mix extrapolation from 1,000 pilot journal files; monitor actual space during production",
        historical_package_versions=read(PILOT/"preflight.json")["package_versions"],
        gates=["each arm and paired contrast absolute shift at C100-A100, C125-A100 and C125-C100","each arm C125-C115 best-score gain"])

if __name__=="__main__":
    retain(OUT/"contract.json",build())
    print(sha(OUT/"contract.json"))
