"""Assemble the immutable four-arm contract from accepted training and validation records."""
import hashlib
import json
import math
import shutil
from pathlib import Path

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[3]
REVIEW = OUT.parent / "d2_convergence_review"
AUTH = OUT / "authority"
Q = PROJECT / "results/supervisor_revisions/2026-11-18/priority4/d2_alignment_qualification"
S = Q / "five_seed_alignment_sweep_v1"
R = Q / "real_infonce_lambda0_qualification_v1"
REVIEW_HASH = "e9d17aa6af7b9c1072ea75eb6ffa857dc9f7f11bdadfda344cfdbf384f1f2173"
DECISION_HASH = "2f79b4c6f607898dae8312f5f25e3c794d103daa37c1dcfbcd7e9fc52de1f359"
ARMS = [("fashion", "0", 0.0), ("fashion", "0p01", 0.01), ("mmimdb", "0", 0.0), ("mmimdb", "1", 1.0)]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def digest(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=True, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()).hexdigest()


def ids_digest(ids):
    return hashlib.sha256("".join(str(i) + "\n" for i in ids).encode()).hexdigest()


def require(condition, name):
    if not condition:
        raise ValueError(name)


def rel(p):
    return p.relative_to(PROJECT).as_posix()


def freeze_targets(dataset, ids):
    import pyarrow.parquet as pq
    path = PROJECT / "data/processed" / dataset
    key = "target_vector" if dataset == "mmimdb" else "label_index"
    indices = read(path / "label_map.json")["historical_gmu_modeling_projection"]["raw_indices"] if dataset == "mmimdb" else None
    out = {}
    for split in ("train", "validation"):
        records = pq.read_table(path / "metadata.parquet", columns=["sample_id", "split", key], filters=[("split", "=", split)]).to_pylist()
        targets = {str(r["sample_id"]): [int(r[key][i]) for i in indices] if indices else int(r[key]) for r in records}
        require(len(targets) == len(records) and all(r["split"] == split for r in records), "target uniqueness and split")
        require(set(targets) == set(ids[split]), "metadata/cache membership")
        used = ids["head_fit"] if split == "train" else ids[split]
        out[split] = {"all_ordered_labels_sha256": digest([targets[k] for k in ids[split]]),
                      "used_ordered_labels_sha256": digest([targets[k] for k in used])}
    return out


def build():
    require(sha(REVIEW / "review_manifest.json") == REVIEW_HASH, "review")
    review_pins = {x["path"]: x["sha256"] for x in read(REVIEW / "review_manifest.json")["files"]}
    for name in ["review_manifest.json", "resume_inventory.json", "RESUME.md", "PROPOSAL.md", "evidence_inventory.json"]:
        expected = REVIEW_HASH if name == "review_manifest.json" else review_pins[name]
        require(sha(REVIEW / name) == expected, name)
        if not (AUTH / name).exists():
            shutil.copyfile(REVIEW / name, AUTH / name)
        require(sha(AUTH / name) == expected, name)
    require(sha(AUTH / "D2_CONVERGENCE_MANAGER_DECISION_2026-11-20.md") == DECISION_HASH, "decision")
    evidence = {x["path"]: x["sha256"] for x in read(AUTH / "evidence_inventory.json")["files"]}
    runs = {r["logical_context"]: r for r in read(AUTH / "resume_inventory.json")["runs"]}
    pre = read(S / "production_preflight.json")
    pins = {}
    def pin(p, expected=None):
        registered = evidence.get(rel(p))
        if expected and registered:
            require(expected == registered, rel(p))
        h = expected or registered or sha(p)
        if p.exists():
            require(sha(p) == h, rel(p))
        pins[rel(p)] = h
        return h

    for root, names in [(Q, "training_source_record.json d2_qualification_runtime.py d2_alignment_correction_v2.py d2_artifact_manifest.json"),
                        (R, "approved_protocol_decision.json artifact_manifest.json persistence_audit.json context_inventory.json checkpoint_inventory.json training_source_record.json production_preflight.json d2_real_infonce_qualification.py"),
                        (S, "execution_contract.json context_inventory.json artifact_manifest.json scientific_binding_audit.json production_preflight.json training_source_record.json checkpoint_inventory.json d2_alignment_sweep.py")]:
        for name in names.split():
            pin(root / name)
    for item in read(Q / "training_source_record.json")["source_files"] + read(Q / "training_source_record.json")["frozen_authorities"]:
        if "n24news" not in item["path"]:
            pin(PROJECT / item["path"], item["sha256"])
    modules = ["robust_mm", "robust_mm.config", "robust_mm.config.paths", "robust_mm.data", "robust_mm.data.schema",
               "robust_mm.data.missingness", "robust_mm.data.transforms", "robust_mm.models", "robust_mm.models.early_fusion",
               "robust_mm.evaluation", "robust_mm.evaluation.task_metrics", "robust_mm.encoders", "robust_mm.encoders.cache",
               "robust_mm.encoders.image_encoder", "robust_mm.encoders.text_encoder", "robust_mm.training", "robust_mm.training.roles"]
    sources = {}
    for mod in modules:
        path = PROJECT / "src" / mod.replace(".", "/")
        path = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
        pin(path)
        sources[mod] = rel(path)
    arms, datasets = [], {}
    for ds, token, lam in ARMS:
        logical = f"d2-sweep.v1::{ds}::seed-101::lambda-{token}"
        r = runs[logical]
        folder = Q / r["source_records"]
        ck = r["checkpoints"]["periodic/epoch_075.pt"]
        hp, ip, rp = [folder / name for name in ("training_history.json", "context_identity.json", "result.json")]
        pin(hp, r["history_sha256"])
        pin(ip, r["context_identity_sha256"])
        pin(rp)
        history = read(hp)
        ident = read(ip)
        init = next(x for x in pre["pair_initializations"] if x["dataset"] == ds and x["seed"] == 101)
        init_path = Q / "pair_initializations" / Path(init["path"]).name
        pin(init_path, r["pair_initialization_sha256"])
        if lam == 0:
            pin(S / "runs" / logical.replace("::", "__") / "reuse_binding.json")
        parent = Q / ck["path"]
        best = max(history[:76], key=lambda v: v["validation_macro_f1"])
        a = dict(arm_id=f"{ds}_lambda_{token}", child_context_id=f"d2-budget-pilot.v1::{ds}::seed-101::lambda-{token}",
                 dataset=ds, alignment_lambda=lam, seed=101, logical_context=logical, source_context=r["source_context"],
                 steps_per_epoch=r["optimizer_steps_per_epoch"], parent_path=rel(parent), parent_sha256=ck["sha256"],
                 parent_bytes=ck["bytes"], history_path=rel(hp), history_sha256=r["history_sha256"], identity_path=rel(ip),
                 identity_sha256=r["context_identity_sha256"], result_path=rel(rp), pair_initialization_path=rel(init_path),
                 pair_initialization_sha256=init["sha256"], prefix_best_epoch=best["completed_epoch"],
                 prefix_best_score=best["validation_macro_f1"], prefix_best_threshold=best["validation_threshold"],
                 prefix_best_weights_available=best["completed_epoch"] == 75)
        arms.append(a)
        if ds in datasets:
            require(r["training_order_sha256"] == datasets[ds]["head_order_sha256"] and r["validation_order_sha256"] == datasets[ds]["validation_order_sha256"], ds)
            continue
        rolep = AUTH / "roles" / f"{ds}.json"
        require(sha(rolep) == ident["role_manifest_sha256"], "role file")
        ids = {"head_fit": [x["sample_id"] for x in read(rolep)["assignments"] if x["role"] == "head_fit"]}
        cache_records = {}
        for mod in ("image", "text"):
            cache_records[mod] = {}
            for split in ("train", "validation"):
                key = ident["cache_digests"][mod][split]
                cache = AUTH / "cache_manifests" / f"{key}.json"
                man = read(cache)
                require(man["cache_key"] == key and man["identity"]["dataset"] == ds and man["identity"]["split"] == split, key)
                require(ids.setdefault(split, man["ordered_sample_ids"]) == man["ordered_sample_ids"], "cache orders")
                cache_records[mod][split] = {"key": key, "manifest_sha256": sha(cache),
                                              "shards": len(man["shards"]), "rows": len(ids[split])}
        require(ids_digest(ids["head_fit"]) == r["training_order_sha256"] and ids_digest(ids["validation"]) == r["validation_order_sha256"], ds)
        pin(PROJECT / "data/processed" / ds / "label_map.json")
        datasets[ds] = {"caches":cache_records, "head_order_sha256":r["training_order_sha256"],
                        "validation_order_sha256":r["validation_order_sha256"], "role_sha256":sha(rolep),
                        "labels":freeze_targets(ds, ids), "tail_size": len(ids["head_fit"]) % 64}
    documents = ["ACTIVE_SUPERVISOR_REVISION_ORDER_2026-11-20.md", "ACTIVE_SUPERVISOR_REVISION_ORDER_before_D2_pilot_2026-11-20.md",
                 "D2_CONVERGENCE_MANAGER_DECISION_2026-11-20.md", "PROPOSAL.md", "RESUME.md", "review_manifest.json",
                 "evidence_inventory.json", "resume_inventory.json"]
    authorities = [AUTH / name for name in documents] + [AUTH / "roles" / f"{ds}.json" for ds in datasets]
    authorities += [AUTH / "cache_manifests" / (item["key"] + ".json") for d in datasets.values()
                    for splits in d["caches"].values() for item in splits.values()]
    return dict(schema="d2_budget_sensitivity_pilot_contract_v1", arms=arms, datasets=datasets,
                authority_sha256={p.relative_to(OUT).as_posix():sha(p) for p in authorities},
                project_input_sha256=pins, import_source_paths=sources, historical_environment=pre["runtime"],
                schedule={"fork_epoch":75,"first_epoch":76,"last_epoch":125,"updates":52100,"epochs_per_arm":50,
                          "post_epoch_lr":{str(e):1e-4*(1+math.cos(math.pi*(75+(e-75)/2)/100))/2 for e in range(75,126)}},
                protocol={"batch_size":64,"shuffle":False,"drop_last":False,"temperature":0.07,"projection_dimension":256,
                          "optimizer":"AdamW","betas":[0.9,0.999],"eps":1e-8,"weight_decay":0.01,"amsgrad":False,
                          "objective":"task + lambda * genuine symmetric InfoNCE on every batch",
                          "fashion_task":"cross_entropy", "mmimdb_task":"binary_cross_entropy_with_logits",
                          "selection":"earliest strictly highest outer-validation Macro-F1 over shared prefix and child tail",
                          "fashion_metric":"original validation Macro-F1 via argmax and fixed primary label space",
                          "mmimdb_threshold_grid":[0.3,0.4,0.5,0.6,0.7],"mmimdb_grid_tie":"first",
                          "readout_caps":[75,100,115,125],"equal_budget":"candidate 100 vs archive 100",
                          "unequal_budget":"candidate 125 vs archive 100","held_out_access":False,
                          "stop":"four branches then persistence/validation audit and manager review"})


if __name__ == "__main__":
    contract = build()
    raw = (json.dumps(contract, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path = OUT / "contract.json"
    if path.exists():
        require(path.read_bytes() == raw, "immutable contract differs")
    else:
        path.write_bytes(raw)
    print(f"{len(contract['arms'])} arms, {len(contract['project_input_sha256'])} project inputs, contract {sha(path)}")

