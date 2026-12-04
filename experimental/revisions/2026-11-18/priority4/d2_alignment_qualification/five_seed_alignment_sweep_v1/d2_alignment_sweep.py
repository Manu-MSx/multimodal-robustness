"""Controlled five-seed D2 alignment sweep under the frozen recipe-B protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
QUAL_ROOT = HERE.parent / "real_infonce_lambda0_qualification_v1"
QUAL_SOURCE = QUAL_ROOT / "d2_real_infonce_qualification.py"
QUAL_MANIFEST_SHA256 = "30dfd8a75a4e8b5fc9c0ab4ab7cc459ae676261898ca3ddd46e4291da709a1dd"
PERSISTENCE_AUDIT_SHA256 = "749c57ba3970b30135ba49748e54f98f85b246d9b4bc91dc24abbcbbf40e684f"
PERSISTENCE_HANDOFF_SHA256 = "82a0234d7d39d502e34c673cdcbb8826af29f0753ae9aad7808401d089cf58ec"
SEEDS = (101, 211, 307, 401, 503)
LAMBDAS = (0.0, 0.01, 0.1, 0.3, 1.0)
DATASETS = ("fashion", "mmimdb", "n24news")
TEMPERATURE = 0.07
EPOCH_CAP = 100
LEARNING_RATE = 1e-4
BATCH_SIZE = 64


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


Q = _load(QUAL_SOURCE, "d2_real_infonce_qualification")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def atomic_json(path: Path, value) -> str:
    return Q.atomic_json(path, value)


def lambda_token(value: float) -> str:
    return {0.0: "0", 0.01: "0p01", 0.1: "0p1", 0.3: "0p3", 1.0: "1"}[float(value)]


def context_id(dataset: str, seed: int, value: float) -> str:
    return f"d2-sweep.v1::{dataset}::seed-{seed}::lambda-{lambda_token(value)}"


def run_dir(output_root: Path, cid: str) -> Path:
    return output_root / "runs" / cid.replace("::", "__")


def pair_identity(dataset: str, seed: int) -> str:
    return Q.ORIGINAL.pair_identity({
        "dataset": dataset, "recipe": "B", "seed": seed,
        "learning_rate": LEARNING_RATE, "epoch_cap": EPOCH_CAP,
        "batch_size": BATCH_SIZE, "drop_last": False, "shuffle": False,
    })


def build_contract() -> dict:
    return {
        "schema": {"name": "d2_five_seed_alignment_sweep_contract", "version": 1},
        "classification": "post_hoc_validation_only_controlled_lambda_sweep",
        "recipe": "B",
        "recipe_selection_basis": "higher seed-101 outer-validation score on each dataset; post-hoc and not convergence evidence",
        "learning_rate": LEARNING_RATE,
        "epoch_cap": EPOCH_CAP,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "scheduler": "CosineAnnealingLR(T_max=100,eta_min=0)",
        "batch_size": BATCH_SIZE,
        "shuffle": False,
        "drop_last": False,
        "alignment_loss": "genuine symmetric InfoNCE",
        "temperature": TEMPERATURE,
        "projection_dimension": 256,
        "minimum_valid_pairs": 2,
        "objective": "task_loss + alignment_lambda * raw_symmetric_infonce",
        "seeds": list(SEEDS),
        "lambdas": list(LAMBDAS),
        "datasets": list(DATASETS),
        "expected_logical_contexts": 75,
        "expected_new_runs": 72,
        "expected_reuse_bindings": 3,
        "selection": "outer-validation Macro-F1 only; MM-IMDb threshold selected from each run's own validation logits",
        "held_out_test_access": "FORBIDDEN",
        "fallback_recipe_or_epoch_search": "FORBIDDEN",
        "scope_limit": "not a Packet 054 replication and cannot isolate the historical performance-gap cause",
    }


def build_inventory() -> dict:
    contexts = []
    for dataset in DATASETS:
        for seed in SEEDS:
            for value in LAMBDAS:
                reuse = seed == 101 and value == 0.0
                contexts.append({
                    "context_id": context_id(dataset, seed, value),
                    "dataset": dataset,
                    "seed": seed,
                    "alignment_lambda": value,
                    "recipe": "B",
                    "learning_rate": LEARNING_RATE,
                    "epoch_cap": EPOCH_CAP,
                    "batch_size": BATCH_SIZE,
                    "shuffle": False,
                    "drop_last": False,
                    "temperature": TEMPERATURE,
                    "projection_dimension": 256,
                    "fitting_role": "head_fit",
                    "execution": "reuse" if reuse else "train",
                    "reuse_context_id": f"d2-real::{dataset}::seed-101::recipe-B::real-infonce-lambda-zero" if reuse else None,
                })
    return {
        "schema": {"name": "d2_five_seed_alignment_sweep_inventory", "version": 1},
        "expected_contexts": 75,
        "new_contexts": 72,
        "reuse_bindings": 3,
        "contexts": contexts,
    }


def publish_contracts(output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    atomic_json(output_root / "execution_contract.json", build_contract())
    atomic_json(output_root / "context_inventory.json", build_inventory())
    atomic_json(output_root / "SCOPE.json", {
        "current_task": "D2 five-seed alignment training and outer-validation sweep",
        "durable_namespace": str(output_root),
        "protected_qualification_manifest_sha256": QUAL_MANIFEST_SHA256,
        "protected_persistence_audit_sha256": PERSISTENCE_AUDIT_SHA256,
        "held_out_access": "FORBIDDEN",
        "stop_conditions": ["non-finite values", "identity mismatch", "broken resume", "integrity failure", "manager review after completion"],
    })
    atomic_json(output_root / "training_source_record.json", {
        "schema": {"name": "d2_five_seed_alignment_training_source", "version": 1},
        "runtime_source": {"path": Path(__file__).name, "sha256": sha256_file(Path(__file__))},
        "immutable_dependencies": [
            {"path": str(QUAL_SOURCE), "sha256": sha256_file(QUAL_SOURCE)},
            {"path": str(Q.ORIGINAL_RUNTIME_PATH), "sha256": sha256_file(Q.ORIGINAL_RUNTIME_PATH)},
            {"path": str(Q.CORRECTION_PATH), "sha256": sha256_file(Q.CORRECTION_PATH)},
            {"path": str(QUAL_ROOT / "artifact_manifest.json"), "sha256": sha256_file(QUAL_ROOT / "artifact_manifest.json")},
            {"path": str(QUAL_ROOT / "persistence_audit.json"), "sha256": sha256_file(QUAL_ROOT / "persistence_audit.json")},
        ],
        "positive_lambda_authority": "manager authorization for this new sweep namespace",
        "held_out_test_access": "FORBIDDEN",
    })


def _accepted_reuse(dataset: str) -> tuple[Path, dict, dict]:
    cid = f"d2-real::{dataset}::seed-101::recipe-B::real-infonce-lambda-zero"
    d = run_dir(QUAL_ROOT, cid)
    result = json.loads((d / "result.json").read_text())
    identity = json.loads((d / "context_identity.json").read_text())
    if result["state"] != "complete" or result["completed_epoch"] != 100:
        raise ValueError(f"accepted reuse incomplete: {cid}")
    if result["history_sha256"] != sha256_file(d / "training_history.json"):
        raise ValueError(f"accepted reuse history mismatch: {cid}")
    for field, rel in {
        "best_checkpoint_sha256": "checkpoints/best.pt",
        "last_checkpoint_sha256": "checkpoints/last.pt",
        "validation_best_sha256": "validation_best.pt",
        "validation_last_sha256": "validation_last.pt",
    }.items():
        if result[field] != sha256_file(d / rel):
            raise ValueError(f"accepted reuse binding mismatch: {cid} {field}")
    return d, result, identity


def _initialization_path(output_root: Path, dataset: str, seed: int) -> Path:
    if seed == 101:
        return QUAL_ROOT.parent / "pair_initializations" / f"{dataset}__recipe-B__seed-101.pt"
    return output_root / "pair_initializations" / f"{dataset}__recipe-B__seed-{seed}.pt"


def _ensure_initialization(project_root: Path, output_root: Path, dataset: str, seed: int, runtime) -> dict:
    path = _initialization_path(output_root, dataset, seed)
    expected_identity = pair_identity(dataset, seed)
    torch, np = runtime["torch"], runtime["np"]
    if path.is_file():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["pair_identity"] != expected_identity:
            raise ValueError(f"pair initialization identity mismatch: {dataset} seed {seed}")
    else:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        config = runtime["load_early_fusion_config"](project_root / "configs/models/early_fusion.yaml", dataset_id=dataset)
        model = runtime["EarlyFusionClassifier"](config, seed=seed)
        payload = {
            "schema": {"name": "d2_sweep_pair_initialization", "version": 1},
            "dataset": dataset, "seed": seed, "recipe": "B",
            "pair_identity": expected_identity,
            "model_state": model.state_dict(),
        }
        Q.atomic_torch_save(path, payload, runtime)
    return {"path": str(path), "sha256": sha256_file(path), "pair_identity": expected_identity}


def weighted_objective(task_loss, z_image, z_text, alignment_lambda: float):
    raw = Q.real_symmetric_infonce(z_image, z_text, temperature=TEMPERATURE)
    raw_value = float(raw.detach().cpu())
    if not math.isfinite(raw_value):
        raise ValueError("non-finite symmetric InfoNCE")
    total = task_loss + float(alignment_lambda) * raw
    return total, raw, raw_value


def _live_sweep_writers() -> list[dict]:
    """Return other live production writers for this sweep without trusting a stale lock."""
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    matches = []
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except (OSError, PermissionError):
            continue
        if "d2_alignment_sweep.py" in cmdline and "run-all" in cmdline:
            matches.append({"pid": int(entry.name), "command": cmdline.strip()})
    return sorted(matches, key=lambda row: row["pid"])


def preflight(project_root: Path, output_root: Path) -> dict:
    publish_contracts(output_root)
    if sha256_file(QUAL_ROOT / "artifact_manifest.json") != QUAL_MANIFEST_SHA256:
        raise ValueError("accepted qualification manifest mismatch")
    if sha256_file(QUAL_ROOT / "persistence_audit.json") != PERSISTENCE_AUDIT_SHA256:
        raise ValueError("accepted persistence audit mismatch")
    if sha256_file(QUAL_ROOT / "PERSISTENCE_HANDOFF.md") != PERSISTENCE_HANDOFF_SHA256:
        raise ValueError("accepted persistence handoff mismatch")
    if (output_root / "d2_alignment_sweep.writer.lock").exists() or Q._live_writers() or _live_sweep_writers():
        raise RuntimeError("competing D2 writer detected")
    runtime = Q.ORIGINAL._runtime_imports(project_root)
    probe = Q.ORIGINAL.runtime_probe(project_root, require_cuda=True)
    authority = Q.ORIGINAL._load_packet046_authority(project_root, runtime)
    bundles = {d: Q.ORIGINAL.load_validation_bundle(project_root, d, authority, runtime) for d in DATASETS}
    inits = []
    reuse = []
    for dataset in DATASETS:
        _, result, identity = _accepted_reuse(dataset)
        init = _ensure_initialization(project_root, output_root, dataset, 101, runtime)
        if init["sha256"] != identity["pair_initialization_sha256"]:
            raise ValueError(f"seed-101 reuse initialization mismatch: {dataset}")
        reuse.append({"dataset": dataset, "context_id": result["context_id"], "best_checkpoint_sha256": result["best_checkpoint_sha256"], "history_sha256": result["history_sha256"], "status": "PASS"})
        for seed in SEEDS:
            inits.append({"dataset": dataset, "seed": seed, **_ensure_initialization(project_root, output_root, dataset, seed, runtime)})
    torch = runtime["torch"]
    z1 = torch.randn(7, 256, device="cuda", requires_grad=True)
    z2 = torch.randn(7, 256, device="cuda", requires_grad=True)
    task = (z1.square().mean() + z2.square().mean())
    total, raw, raw_value = weighted_objective(task, z1, z2, 0.1)
    total.backward()
    smoke = {"raw_alignment_loss": raw_value, "weighted_alignment_loss": 0.1 * raw_value, "finite": math.isfinite(float(total.detach().cpu())), "tail_pairs": 7, "gradient_finite": bool(torch.isfinite(z1.grad).all() and torch.isfinite(z2.grad).all())}
    if not all((smoke["finite"], smoke["gradient_finite"])):
        raise ValueError("positive-lambda smoke failed")
    report = {
        "schema": {"name": "d2_five_seed_alignment_preflight", "version": 1},
        "status": "PASS", "runtime": probe, "contexts": 75, "new_runs": 72, "reuse_bindings": reuse,
        "pair_initializations": inits, "positive_lambda_smoke": smoke,
        "training_membership_counts": {d: len(bundles[d]["head_ids"]) for d in DATASETS},
        "validation_membership_counts": {d: len(bundles[d]["validation_ids"]) for d in DATASETS},
        "held_out_test_accessed": False,
    }
    atomic_json(output_root / "production_preflight.json", report)
    return report


def _save_validation(path: Path, row: dict, epoch: int, metric, threshold, ids, targets, logits, runtime):
    return Q.atomic_torch_save(path, {
        "schema": {"name": "d2_sweep_validation_logits", "version": 1},
        "context_id": row["context_id"], "completed_epoch": epoch,
        "validation_macro_f1": metric, "threshold": threshold,
        "sample_ids": tuple(ids), "targets": targets, "logits": logits,
        "held_out_test_accessed": False,
    }, runtime)


def _identity(row: dict, bundle: dict, output_root: Path, init: dict) -> dict:
    return {
        "schema": {"name": "d2_five_seed_alignment_context_identity", "version": 1},
        "context": row, "pair_identity": init["pair_identity"], "pair_initialization_sha256": init["sha256"],
        "runtime_source_sha256": sha256_file(Path(__file__)),
        "execution_contract_sha256": sha256_file(output_root / "execution_contract.json"),
        "context_inventory_sha256": sha256_file(output_root / "context_inventory.json"),
        "role_manifest_sha256": bundle["role_sha256"], "cache_digests": bundle["cache_digests"],
        "training_order_sha256": Q.ordered_text_sha256(bundle["head_ids"]),
        "validation_order_sha256": Q.ordered_text_sha256(bundle["validation_ids"]),
        "held_out_test_accessed": False,
    }


def _validate_history(history, completed: int, expected_batches: int):
    if [x["completed_epoch"] for x in history] != list(range(completed + 1)):
        raise ValueError("non-contiguous resume history")
    for row in history[1:]:
        if row["alignment_loss_calls"] != expected_batches:
            raise ValueError("alignment call coverage mismatch")
        for field in ("total_training_loss", "task_training_loss", "raw_alignment_loss_mean", "weighted_alignment_loss_mean", "validation_macro_f1"):
            if not math.isfinite(float(row[field])):
                raise ValueError(f"non-finite history field {field}")


def train_context(project_root: Path, output_root: Path, row: dict, bundle: dict, runtime) -> dict:
    d = run_dir(output_root, row["context_id"]); d.mkdir(parents=True, exist_ok=True)
    result_path = d / "result.json"; history_path = d / "training_history.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text()); history = json.loads(history_path.read_text())
        _validate_history(history, EPOCH_CAP, math.ceil(len(bundle["head_ids"]) / BATCH_SIZE)); return result
    init = _ensure_initialization(project_root, output_root, row["dataset"], row["seed"], runtime)
    identity = _identity(row, bundle, output_root, init); identity_path = d / "context_identity.json"
    if identity_path.is_file() and json.loads(identity_path.read_text()) != identity: raise ValueError("resume context identity mismatch")
    if not identity_path.is_file(): atomic_json(identity_path, identity)
    torch, np = runtime["torch"], runtime["np"]; device = torch.device("cuda:0")
    config = runtime["load_early_fusion_config"](project_root / "configs/models/early_fusion.yaml", dataset_id=row["dataset"])
    model = runtime["EarlyFusionClassifier"](config, seed=row["seed"])
    initial = torch.load(_initialization_path(output_root, row["dataset"], row["seed"]), map_location="cpu", weights_only=False)
    model.load_state_dict(initial["model_state"], strict=True); model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01, betas=(0.9,0.999), eps=1e-8, amsgrad=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCH_CAP, eta_min=0.0)
    criterion = torch.nn.BCEWithLogitsLoss() if row["dataset"] == "mmimdb" else torch.nn.CrossEntropyLoss()
    checkpoints = d / "checkpoints"; last_path = checkpoints / "last.pt"; completed = 0; history=[]; best_metric=best_epoch=best_threshold=None
    random.seed(row["seed"]); np.random.seed(row["seed"]); torch.manual_seed(row["seed"]); torch.cuda.manual_seed_all(row["seed"])
    expected_batches = math.ceil(len(bundle["head_ids"]) / BATCH_SIZE)
    if last_path.is_file():
        saved=torch.load(last_path,map_location="cpu",weights_only=False)
        if saved["context_identity"] != identity: raise ValueError("checkpoint identity mismatch")
        model.load_state_dict(saved["model_state"]); optimizer.load_state_dict(saved["optimizer_state"]); scheduler.load_state_dict(saved["scheduler_state"]); Q.ORIGINAL._restore_rng_state(saved["rng_state"],runtime)
        completed=saved["completed_epoch"]; history=list(saved["history"]); best_metric=saved["best_validation_macro_f1"]; best_epoch=saved["best_epoch"]; best_threshold=saved["best_threshold"]
        if json.loads(history_path.read_text()) != Q._json_ready(history): raise ValueError("checkpoint/history mismatch")
        _validate_history(history,completed,expected_batches)
    else:
        metric,threshold,logits,targets,_=Q.ORIGINAL._validate(model,bundle,device=device,runtime=runtime)
        best_metric,best_epoch,best_threshold=metric,0,threshold
        history=[{"completed_epoch":0,"total_training_loss":None,"task_training_loss":None,"raw_alignment_loss_mean":None,"weighted_alignment_loss_mean":None,"alignment_loss_calls":0,"validation_macro_f1":metric,"validation_threshold":threshold,"validation_improved":True,"learning_rate_after_epoch":LEARNING_RATE,"training_sample_count":len(bundle["head_ids"]),"validation_sample_count":len(bundle["validation_ids"]),"elapsed_seconds":0.0}]
        _save_validation(d/"validation_epoch0.pt",row,0,metric,threshold,bundle["validation_ids"],targets,logits,runtime); _save_validation(d/"validation_best.pt",row,0,metric,threshold,bundle["validation_ids"],targets,logits,runtime)
        atomic_json(history_path,history)
        checkpoint={"schema":{"name":"d2_sweep_checkpoint","version":1},"context_identity":identity,"completed_epoch":0,"best_epoch":0,"best_validation_macro_f1":metric,"best_threshold":threshold,"model_state":model.state_dict(),"optimizer_state":optimizer.state_dict(),"scheduler_state":scheduler.state_dict(),"rng_state":Q.ORIGINAL._rng_state(runtime),"history":history,"held_out_test_accessed":False}
        Q.atomic_torch_save(checkpoints/"best.pt",checkpoint,runtime)
    batches=Q.ORIGINAL.fixed_batches(bundle["head_ids"],batch_size=BATCH_SIZE); started=time.time()
    while completed < EPOCH_CAP:
        epoch=completed+1; model.train(True); total_sum=task_sum=0.0; consumed=0; raw_values=[]; weighted_values=[]; pair_counts=[]
        for ids in batches:
            image,text,availability,targets=Q.ORIGINAL._batch(bundle,ids,split="train",device=device,runtime=runtime); optimizer.zero_grad(set_to_none=True); out=model(image,text,availability_mask=availability); task=criterion(out.logits,targets); total,raw,raw_value=weighted_objective(task,out.z_image,out.z_text,row["alignment_lambda"]); total.backward(); optimizer.step()
            total_sum+=float(total.detach().cpu())*len(ids); task_sum+=float(task.detach().cpu())*len(ids); consumed+=len(ids); raw_values.append(raw_value); weighted_values.append(row["alignment_lambda"]*raw_value); pair_counts.append(len(ids))
        if len(raw_values)!=expected_batches or pair_counts[-1]<2: raise RuntimeError("alignment batch coverage mismatch")
        scheduler.step(); metric,threshold,logits,targets,_=Q.ORIGINAL._validate(model,bundle,device=device,runtime=runtime); improved=metric>float(best_metric)
        if improved: best_metric,best_epoch,best_threshold=metric,epoch,threshold
        completed=epoch; history.append({"completed_epoch":epoch,"total_training_loss":total_sum/consumed,"task_training_loss":task_sum/consumed,"raw_alignment_loss_mean":sum(raw_values)/len(raw_values),"weighted_alignment_loss_mean":sum(weighted_values)/len(weighted_values),"raw_alignment_loss_min":min(raw_values),"raw_alignment_loss_max":max(raw_values),"alignment_loss_calls":len(raw_values),"alignment_pair_count_total":sum(pair_counts),"full_batch_calls":sum(x==64 for x in pair_counts),"tail_batch_calls":sum(x!=64 for x in pair_counts),"tail_pair_count":pair_counts[-1],"validation_macro_f1":metric,"validation_threshold":threshold,"validation_improved":improved,"learning_rate_after_epoch":scheduler.get_last_lr()[0],"training_sample_count":len(bundle["head_ids"]),"validation_sample_count":len(bundle["validation_ids"]),"elapsed_seconds":time.time()-started})
        _save_validation(d/"validation_last.pt",row,epoch,metric,threshold,bundle["validation_ids"],targets,logits,runtime)
        ck={"schema":{"name":"d2_sweep_checkpoint","version":1},"context_identity":identity,"completed_epoch":epoch,"best_epoch":best_epoch,"best_validation_macro_f1":best_metric,"best_threshold":best_threshold,"model_state":model.state_dict(),"optimizer_state":optimizer.state_dict(),"scheduler_state":scheduler.state_dict(),"rng_state":Q.ORIGINAL._rng_state(runtime),"history":history,"held_out_test_accessed":False}
        Q.atomic_torch_save(last_path,ck,runtime)
        if improved: Q.atomic_torch_save(checkpoints/"best.pt",ck,runtime); _save_validation(d/"validation_best.pt",row,epoch,metric,threshold,bundle["validation_ids"],targets,logits,runtime)
        if epoch%5==0: Q.atomic_torch_save(checkpoints/"periodic"/f"epoch_{epoch:03d}.pt",ck,runtime)
        atomic_json(history_path,history); atomic_json(d/"run_state.json",{"status":"complete" if completed==EPOCH_CAP else "running","context_id":row["context_id"],"completed_epoch":completed,"epoch_cap":EPOCH_CAP,"best_epoch":best_epoch,"best_validation_macro_f1":best_metric,"updated_at_utc":datetime.now(timezone.utc).isoformat(),"held_out_test_accessed":False})
    _validate_history(history,EPOCH_CAP,expected_batches)
    best_payload=torch.load(d/"validation_best.pt",map_location="cpu",weights_only=False); last_payload=torch.load(d/"validation_last.pt",map_location="cpu",weights_only=False)
    result={"schema":{"name":"d2_five_seed_alignment_result","version":1},"context_id":row["context_id"],"dataset":row["dataset"],"seed":row["seed"],"alignment_lambda":row["alignment_lambda"],"state":"complete","completed_epoch":100,"best_epoch":best_epoch,"best_validation_macro_f1":best_metric,"last_validation_macro_f1":last_payload["validation_macro_f1"],"selected_threshold":best_threshold,"last_threshold":last_payload["threshold"],"history_sha256":sha256_file(history_path),"best_checkpoint_sha256":sha256_file(checkpoints/"best.pt"),"last_checkpoint_sha256":sha256_file(last_path),"validation_best_sha256":sha256_file(d/"validation_best.pt"),"validation_last_sha256":sha256_file(d/"validation_last.pt"),"validation_membership_identity":Q.ordered_text_sha256(bundle["validation_ids"]),"held_out_test_accessed":False}
    atomic_json(result_path,result); return result


def run_all(project_root: Path, output_root: Path) -> dict:
    inventory=json.loads((output_root/"context_inventory.json").read_text()); runtime=Q.ORIGINAL._runtime_imports(project_root); authority=Q.ORIGINAL._load_packet046_authority(project_root,runtime); bundles={d:Q.ORIGINAL.load_validation_bundle(project_root,d,authority,runtime) for d in DATASETS}
    lock=output_root/"d2_alignment_sweep.writer.lock"
    with Q.SingleWriterLock(lock,owner="run-all"):
        for position,row in enumerate(inventory["contexts"],1):
            atomic_json(output_root/"queue_state.json",{"status":"running","completed_logical_contexts":position-1,"total_contexts":75,"current_context_id":row["context_id"],"current_position":position,"updated_at_utc":datetime.now(timezone.utc).isoformat(),"held_out_test_accessed":False})
            if row["execution"]=="reuse":
                d,result,identity=_accepted_reuse(row["dataset"]); atomic_json(run_dir(output_root,row["context_id"])/"reuse_binding.json",{"status":"PASS","logical_context":row,"source_run":str(d),"source_result_sha256":sha256_file(d/"result.json"),"best_checkpoint_sha256":result["best_checkpoint_sha256"],"history_sha256":result["history_sha256"],"pair_initialization_sha256":identity["pair_initialization_sha256"],"held_out_test_accessed":False})
            else: train_context(project_root,output_root,row,bundles[row["dataset"]],runtime)
            atomic_json(output_root/"queue_state.json",{"status":"running" if position<75 else "complete","completed_logical_contexts":position,"total_contexts":75,"current_context_id":row["context_id"],"updated_at_utc":datetime.now(timezone.utc).isoformat(),"held_out_test_accessed":False})
    return {"status":"complete","logical_contexts":75,"new_runs":72,"reuse_bindings":3,"held_out_test_accessed":False}


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def _curve_svg(path: Path, summaries: list[dict]) -> None:
    width,height=1080,720; margin=70; panel_w=(width-2*margin)/3; colors={0.0:"#222222",0.01:"#377eb8",0.1:"#4daf4a",0.3:"#ff7f00",1.0:"#e41a1c"}
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">','<rect width="100%" height="100%" fill="white"/>','<style>text{font-family:Arial,sans-serif;font-size:12px}.title{font-size:16px;font-weight:bold}</style>']
    for pi,dataset in enumerate(DATASETS):
        x0=margin+pi*panel_w; y0=90; ph=500; pw=panel_w-35
        parts += [f'<text class="title" x="{x0+pw/2}" y="35" text-anchor="middle">{dataset}</text>',f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#555"/>']
        rows=[r for r in summaries if r["dataset"]==dataset]
        ymin=min(r["mean_best_validation_macro_f1"] for r in rows); ymax=max(r["mean_best_validation_macro_f1"] for r in rows); pad=max(0.01,(ymax-ymin)*0.2); ymin-=pad; ymax+=pad
        for row in rows:
            x=x0+(LAMBDAS.index(row["alignment_lambda"])/(len(LAMBDAS)-1))*pw; y=y0+ph-(row["mean_best_validation_macro_f1"]-ymin)/(ymax-ymin)*ph; c=colors[row["alignment_lambda"]]
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{c}"/><text x="{x:.2f}" y="{y-9:.2f}" text-anchor="middle">{row["mean_best_validation_macro_f1"]:.3f}</text><text x="{x:.2f}" y="{y0+ph+22}" text-anchor="middle">{row["alignment_lambda"]:g}</text>')
        parts.append(f'<text x="{x0+pw/2}" y="{y0+ph+48}" text-anchor="middle">alignment lambda</text>')
    parts.append('<text class="title" x="540" y="690" text-anchor="middle">Five-seed outer-validation Macro-F1 (mean; validation selection only)</text></svg>')
    path.write_text("\n".join(parts)+"\n",encoding="utf-8",newline="\n")


def _learning_curve_svg(path: Path, curve_rows: list[dict], field: str, title: str) -> None:
    """Plot seed-mean epoch trajectories while retaining the CSV as the numeric authority."""
    width,height=1200,780; margin=75; panel_w=(width-2*margin)/3
    colors={0.0:"#222222",0.01:"#377eb8",0.1:"#4daf4a",0.3:"#ff7f00",1.0:"#e41a1c"}
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">','<rect width="100%" height="100%" fill="white"/>','<style>text{font-family:Arial,sans-serif;font-size:12px}.title{font-size:16px;font-weight:bold}</style>']
    for pi,dataset in enumerate(DATASETS):
        x0=margin+pi*panel_w; y0=80; ph=570; pw=panel_w-35
        grouped={}
        for row in curve_rows:
            if row["dataset"]!=dataset or row.get(field) in (None,""):
                continue
            grouped.setdefault((float(row["alignment_lambda"]),int(row["completed_epoch"])),[]).append(float(row[field]))
        means={key:statistics.mean(values) for key,values in grouped.items()}
        values=list(means.values()); ymin=min(values); ymax=max(values); pad=max(1e-6,(ymax-ymin)*0.08); ymin-=pad; ymax+=pad
        parts += [f'<text class="title" x="{x0+pw/2}" y="35" text-anchor="middle">{dataset}</text>',f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#555"/>']
        for value in LAMBDAS:
            points=[]
            for epoch in range(0,101):
                key=(float(value),epoch)
                if key in means:
                    x=x0+(epoch/100)*pw; y=y0+ph-(means[key]-ymin)/(ymax-ymin)*ph; points.append(f'{x:.2f},{y:.2f}')
            if points:
                parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[value]}" stroke-width="1.6"/>')
        parts += [f'<text x="{x0+pw/2}" y="{y0+ph+28}" text-anchor="middle">epoch</text>',f'<text x="{x0-46}" y="{y0+ph/2}" transform="rotate(-90 {x0-46} {y0+ph/2})" text-anchor="middle">{field}</text>']
    lx=400
    for value in LAMBDAS:
        parts += [f'<line x1="{lx}" y1="710" x2="{lx+25}" y2="710" stroke="{colors[value]}" stroke-width="2"/>',f'<text x="{lx+31}" y="714">lambda={value:g}</text>']; lx+=115
    parts.append(f'<text class="title" x="600" y="755" text-anchor="middle">{title} (five-seed means; outer validation only)</text></svg>')
    path.write_text("\n".join(parts)+"\n",encoding="utf-8",newline="\n")


def finalize(project_root: Path, output_root: Path) -> dict:
    inventory=json.loads((output_root/"context_inventory.json").read_text()); checkpoint_entries=[]; payload_entries=[]; small_entries=[]; seed_rows=[]; curve_rows=[]; errors=[]
    for row in inventory["contexts"]:
        cid=row["context_id"]
        if row["execution"]=="reuse":
            source,result,identity=_accepted_reuse(row["dataset"]); history=json.loads((source/"training_history.json").read_text())
            binding=run_dir(output_root,cid)/"reuse_binding.json"
            if not binding.is_file(): errors.append(f"missing reuse binding {cid}"); continue
            seed_rows.append({"context_id":cid,"dataset":row["dataset"],"seed":row["seed"],"alignment_lambda":row["alignment_lambda"],"execution":"reuse","best_epoch":result["best_epoch"],"best_validation_macro_f1":result["best_validation_macro_f1"],"last_validation_macro_f1":result["last_validation_macro_f1"],"selected_threshold":result["selected_threshold"],"history_sha256":result["history_sha256"],"best_checkpoint_sha256":result["best_checkpoint_sha256"]})
            for h in history: curve_rows.append({"context_id":cid,"dataset":row["dataset"],"seed":row["seed"],"alignment_lambda":0.0,"execution":"reuse","completed_epoch":h["completed_epoch"],"task_training_loss":h.get("training_loss"),"raw_alignment_loss_mean":h.get("auxiliary_loss_mean"),"weighted_alignment_loss_mean":0.0 if h["completed_epoch"] else None,"validation_macro_f1":h["validation_macro_f1"],"validation_threshold":h.get("validation_threshold")})
            small_entries.append({"context_id":cid,"kind":"reuse_binding","path":str(binding.relative_to(output_root)).replace("\\","/"),"bytes":binding.stat().st_size,"sha256":sha256_file(binding)})
            continue
        d=run_dir(output_root,cid); required=["result.json","context_identity.json","run_state.json","training_history.json"]
        if any(not (d/n).is_file() for n in required): errors.append(f"missing run record {cid}"); continue
        result=json.loads((d/"result.json").read_text()); identity=json.loads((d/"context_identity.json").read_text()); state=json.loads((d/"run_state.json").read_text()); history=json.loads((d/"training_history.json").read_text())
        try: _validate_history(history,100,math.ceil(history[0]["training_sample_count"]/64))
        except Exception as exc: errors.append(f"{cid} history: {exc}")
        if state.get("status")!="complete" or result.get("state")!="complete" or result.get("completed_epoch")!=100: errors.append(f"incomplete {cid}")
        if identity.get("runtime_source_sha256")!=sha256_file(Path(__file__)): errors.append(f"source identity mismatch {cid}")
        if result.get("history_sha256")!=sha256_file(d/"training_history.json"): errors.append(f"history hash mismatch {cid}")
        for field,rel in {"best_checkpoint_sha256":"checkpoints/best.pt","last_checkpoint_sha256":"checkpoints/last.pt","validation_best_sha256":"validation_best.pt","validation_last_sha256":"validation_last.pt"}.items():
            if result.get(field)!=sha256_file(d/rel): errors.append(f"binding mismatch {cid} {field}")
        for kind,rel in (("best","checkpoints/best.pt"),("last","checkpoints/last.pt")):
            p=d/rel; checkpoint_entries.append({"context_id":cid,"kind":kind,"path":str(p.relative_to(output_root)).replace("\\","/"),"bytes":p.stat().st_size,"sha256":sha256_file(p)})
        periodic=sorted((d/"checkpoints/periodic").glob("epoch_*.pt"))
        if len(periodic)!=20: errors.append(f"periodic checkpoint count {cid}: {len(periodic)}")
        for p in periodic: checkpoint_entries.append({"context_id":cid,"kind":"periodic","path":str(p.relative_to(output_root)).replace("\\","/"),"bytes":p.stat().st_size,"sha256":sha256_file(p)})
        for kind,name in (("epoch0","validation_epoch0.pt"),("selected","validation_best.pt"),("last","validation_last.pt")):
            p=d/name; payload_entries.append({"context_id":cid,"kind":kind,"path":str(p.relative_to(output_root)).replace("\\","/"),"bytes":p.stat().st_size,"sha256":sha256_file(p)})
        for name in required:
            p=d/name; small_entries.append({"context_id":cid,"kind":name,"path":str(p.relative_to(output_root)).replace("\\","/"),"bytes":p.stat().st_size,"sha256":sha256_file(p)})
        if row["dataset"]=="mmimdb":
            import torch
            selected=torch.load(d/"validation_best.pt",map_location="cpu",weights_only=False)
            if selected["threshold"]!=result["selected_threshold"]: errors.append(f"MM-IMDb threshold mismatch {cid}")
        seed_rows.append({"context_id":cid,"dataset":row["dataset"],"seed":row["seed"],"alignment_lambda":row["alignment_lambda"],"execution":"train","best_epoch":result["best_epoch"],"best_validation_macro_f1":result["best_validation_macro_f1"],"last_validation_macro_f1":result["last_validation_macro_f1"],"selected_threshold":result["selected_threshold"],"history_sha256":result["history_sha256"],"best_checkpoint_sha256":result["best_checkpoint_sha256"]})
        for h in history: curve_rows.append({"context_id":cid,"dataset":row["dataset"],"seed":row["seed"],"alignment_lambda":row["alignment_lambda"],"execution":"train","completed_epoch":h["completed_epoch"],"task_training_loss":h.get("task_training_loss"),"raw_alignment_loss_mean":h.get("raw_alignment_loss_mean"),"weighted_alignment_loss_mean":h.get("weighted_alignment_loss_mean"),"validation_macro_f1":h["validation_macro_f1"],"validation_threshold":h.get("validation_threshold")})
    if len(seed_rows)!=75: errors.append(f"logical result count {len(seed_rows)}")
    summaries=[]
    for dataset in DATASETS:
        for value in LAMBDAS:
            group=[r for r in seed_rows if r["dataset"]==dataset and r["alignment_lambda"]==value]
            if len(group)!=5: errors.append(f"seed group count {dataset} {value}: {len(group)}"); continue
            best=[float(r["best_validation_macro_f1"]) for r in group]; last=[float(r["last_validation_macro_f1"]) for r in group]
            summaries.append({"dataset":dataset,"alignment_lambda":value,"seeds":"101|211|307|401|503","mean_best_validation_macro_f1":statistics.mean(best),"sample_sd_best_validation_macro_f1":statistics.stdev(best),"mean_last_validation_macro_f1":statistics.mean(last),"sample_sd_last_validation_macro_f1":statistics.stdev(last),"mean_best_minus_last":statistics.mean([a-b for a,b in zip(best,last)]),"boundary_selected_count":sum(int(r["best_epoch"] in (0,100)) for r in group),"training_adequacy":"complete_finite_validation_selected; not automatically convergence evidence"})
    _write_csv(output_root/"seed_level_results.csv",seed_rows,list(seed_rows[0]) if seed_rows else ["context_id"]); _write_csv(output_root/"five_seed_summary.csv",summaries,list(summaries[0]) if summaries else ["dataset"]); _write_csv(output_root/"learning_curves.csv",curve_rows,list(curve_rows[0]) if curve_rows else ["context_id"]); _curve_svg(output_root/"validation_summary.svg",summaries); _learning_curve_svg(output_root/"validation_learning_curves.svg",curve_rows,"validation_macro_f1","Validation learning curves"); _learning_curve_svg(output_root/"task_loss_learning_curves.svg",curve_rows,"task_training_loss","Task-loss learning curves"); _learning_curve_svg(output_root/"alignment_loss_learning_curves.svg",curve_rows,"raw_alignment_loss_mean","Raw InfoNCE learning curves")
    atomic_json(output_root/"checkpoint_inventory.json",{"status":"PASS" if not errors else "FAIL","new_entries":len(checkpoint_entries),"entries":checkpoint_entries,"reuse_checkpoints":3})
    atomic_json(output_root/"payload_inventory.json",{"status":"PASS" if not errors else "FAIL","new_entries":len(payload_entries),"entries":payload_entries,"reuse_payload_sets":3})
    atomic_json(output_root/"small_record_inventory.json",{"status":"PASS" if not errors else "FAIL","entries":small_entries})
    audit={"schema":{"name":"d2_five_seed_alignment_integrity_audit","version":1},"status":"PASS" if not errors else "FAIL","logical_contexts_verified":len(seed_rows),"new_runs_verified":sum(r["execution"]=="train" for r in seed_rows),"reuse_bindings_verified":sum(r["execution"]=="reuse" for r in seed_rows),"new_checkpoint_entries_verified":len(checkpoint_entries),"new_payload_entries_verified":len(payload_entries),"history_rows_verified":len(curve_rows),"held_out_test_accessed":False,"errors":errors}; atomic_json(output_root/"integrity_audit.json",audit)
    report=["# D2 five-seed alignment sweep — manager report","",f"Status: **{audit['status']}**","",f"Logical contexts: {len(seed_rows)}/75; new runs: {audit['new_runs_verified']}/72; accepted reuse bindings: {audit['reuse_bindings_verified']}/3.","","Recipe B was fixed post hoc from seed-101 outer-validation qualification. All checkpoint selection remained validation-only. N24News early peaks are retained rather than overwritten by last-epoch states. Completion is not claimed as universal convergence evidence.","","Held-out test data were not accessed. Packet 054 was not replicated, and no historical-gap cause is inferred.",""]
    (output_root/"MANAGER_REPORT.md").write_text("\n".join(report),encoding="utf-8",newline="\n"); (output_root/"RECOVERY_HANDOFF.md").write_text("# Recovery handoff\n\nReconcile `queue_state.json`, then each run's `run_state.json`, `training_history.json`, and `checkpoints/last.pt` before any resume. Completed result-bound runs and the three accepted reuse bindings must be skipped. Exactly one writer is permitted. Held-out access remains forbidden.\n",encoding="utf-8",newline="\n")
    manifest_names=["execution_contract.json","context_inventory.json","training_source_record.json","production_preflight.json","queue_state.json","seed_level_results.csv","five_seed_summary.csv","learning_curves.csv","validation_summary.svg","validation_learning_curves.svg","task_loss_learning_curves.svg","alignment_loss_learning_curves.svg","checkpoint_inventory.json","payload_inventory.json","small_record_inventory.json","integrity_audit.json","MANAGER_REPORT.md","RECOVERY_HANDOFF.md"]
    artifacts=[]
    for name in manifest_names:
        p=output_root/name
        if p.is_file(): artifacts.append({"path":name,"bytes":p.stat().st_size,"sha256":sha256_file(p)})
    atomic_json(output_root/"artifact_manifest.json",{"schema":{"name":"d2_five_seed_alignment_artifact_manifest","version":1},"status":audit["status"],"artifacts":artifacts,"large_run_artifacts":"remain at recorded durable paths","held_out_test_accessed":False})
    return {"status":audit["status"],"logical_contexts":len(seed_rows),"new_runs":audit["new_runs_verified"],"reuse_bindings":audit["reuse_bindings_verified"],"manifest_sha256":sha256_file(output_root/"artifact_manifest.json"),"errors":errors}


def main() -> int:
    p=argparse.ArgumentParser(); p.add_argument("action",choices=("publish-contracts","preflight","run-all","finalize","status")); p.add_argument("--project-root",type=Path,required=True); p.add_argument("--output-root",type=Path,default=HERE); a=p.parse_args(); root=a.project_root.resolve(); out=a.output_root.resolve()
    if a.action=="publish-contracts": publish_contracts(out); result={"status":"PASS","contract_sha256":sha256_file(out/"execution_contract.json"),"inventory_sha256":sha256_file(out/"context_inventory.json"),"source_sha256":sha256_file(out/"training_source_record.json")}
    elif a.action=="preflight": result=preflight(root,out)
    elif a.action=="run-all": result=run_all(root,out)
    elif a.action=="finalize": result=finalize(root,out)
    else:
        q=json.loads((out/"queue_state.json").read_text()) if (out/"queue_state.json").is_file() else {}; result={"queue":q,"writer_lock":(out/"d2_alignment_sweep.writer.lock").exists(),"live_qualification_writers":Q._live_writers(),"live_sweep_writers":_live_sweep_writers()}
    print(json.dumps(result,indent=2,sort_keys=True)); return 0


if __name__=="__main__": raise SystemExit(main())
