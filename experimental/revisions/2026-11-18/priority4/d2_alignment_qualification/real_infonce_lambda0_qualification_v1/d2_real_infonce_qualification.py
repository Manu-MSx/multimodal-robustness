"""D2-specific post-hoc real-InfoNCE lambda-zero qualification.

This runtime intentionally imports the accepted D2 runtime and correction guard
by verified hash.  It writes only to its own versioned output directory, reuses
the six accepted ordinary controls, and never opens held-out inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import socket
import sys
import time
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ORIGINAL_RUNTIME_PATH = PARENT / "d2_qualification_runtime.py"
ORIGINAL_RUNTIME_SHA256 = "da1bdb282675b68e99f25fb49f5a5dc479369f0a70de2feeaaac6af68e5a88e3"
CORRECTION_PATH = PARENT / "d2_alignment_correction_v2.py"
CORRECTION_SHA256 = "8dcbe34cbb5f96af3d950da228cdcaa00958ee47d8837b280d9a6422432ebdad"
OLD_INVENTORY_SHA256 = "f49e1930e934b9563373c94f732c455d0b4647362858ccfc8d0af56b03759877"
OLD_CHECKPOINT_INVENTORY_SHA256 = "9f6f3cef250fe74efcd6a9b70c58cd8bc7e428b7d985d51e83ef9b4c50a9cb27"
ACCEPTED_CORRECTION_MANIFEST_SHA256 = "20c1b6a78b41b49dda26cef03802ad2688875884266be49f2575746e3e3bd30e"
ACCEPTED_INTEGRITY_AUDIT_SHA256 = "68b1dae73000ebdb4ed183dad2a6f580f255dd1833b8e2c5e67db573ade578c6"
ACCEPTED_MANAGER_REPORT_SHA256 = "ee2dcd09daf6da832eded5020c246a82beed10d6e0e6d4819657bfe7836203da"

DATASETS = ("fashion", "mmimdb", "n24news")
RECIPES = {
    "A": {"learning_rate": 3e-4, "epoch_cap": 50},
    "B": {"learning_rate": 1e-4, "epoch_cap": 100},
}
HEAD_COUNTS = {"fashion": 22_398, "mmimdb": 10_887, "n24news": 34_333}
TAIL_PAIRS = {dataset: count % 64 for dataset, count in HEAD_COUNTS.items()}
TEMPERATURE = 0.07
SEED = 101


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    raw = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def ordered_text_sha256(values: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _load_verified_module(name: str, path: Path, expected_sha256: str):
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(f"{name} source SHA-256 mismatch: {observed}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


ORIGINAL = _load_verified_module("d2_accepted_runtime", ORIGINAL_RUNTIME_PATH, ORIGINAL_RUNTIME_SHA256)
CORRECTION = _load_verified_module("d2_accepted_correction", CORRECTION_PATH, CORRECTION_SHA256)
SingleWriterLock = ORIGINAL.SingleWriterLock
real_symmetric_infonce = CORRECTION.real_symmetric_infonce


def _json_ready(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if hasattr(value, "tolist") and callable(value.tolist):
        return value.tolist()
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return value


def atomic_json(path: Path, payload: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(_json_ready(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)
    json.loads(path.read_text(encoding="utf-8"))
    return sha256_file(path)


def atomic_torch_save(path: Path, payload: object, runtime: Mapping[str, object]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    runtime["torch"].save(payload, temporary)
    temporary.replace(path)
    return sha256_file(path)


def build_approved_protocol_record() -> dict[str, object]:
    return {
        "schema": {"name": "d2_real_infonce_lambda0_protocol", "version": 1},
        "status": "APPROVED",
        "classification": "D2_SPECIFIC_POST_HOC_REAL_INFONCE_LAMBDA_ZERO",
        "approved_at_manager_instruction": True,
        "loss": "real symmetric InfoNCE called before multiplication by lambda=0",
        "temperature": TEMPERATURE,
        "projection_dimension": 256,
        "full_batch_pairs": 64,
        "tail_pairs": dict(TAIL_PAIRS),
        "minimum_valid_pairs": 2,
        "drop_last": False,
        "historical_packet054_replication": False,
        "packet054_difference": "Packet 054 used exactly 256 current-batch pairs with drop_last=true",
        "isolated_causal_effect_claim": False,
        "positive_lambda_production": "FORBIDDEN",
        "held_out_test_access": "FORBIDDEN",
    }


def build_real_context_inventory() -> dict[str, object]:
    contexts = []
    for dataset in DATASETS:
        for recipe, settings in RECIPES.items():
            contexts.append(
                {
                    "context_id": f"d2-real::${dataset}::seed-101::recipe-${recipe}::real-infonce-lambda-zero".replace("$", ""),
                    "ordinary_context_id": f"d2q::{dataset}::seed-101::recipe-{recipe}::ordinary",
                    "superseded_placeholder_context_id": f"d2q::{dataset}::seed-101::recipe-{recipe}::lambda-zero",
                    "dataset": dataset,
                    "seed": SEED,
                    "recipe": recipe,
                    "path": "real-infonce-lambda-zero",
                    "alignment_intervention": True,
                    "alignment_loss": "real_symmetric_infonce",
                    "alignment_lambda": 0.0,
                    "temperature": TEMPERATURE,
                    "projection_dimension": 256,
                    "learning_rate": settings["learning_rate"],
                    "epoch_cap": settings["epoch_cap"],
                    "batch_size": 64,
                    "drop_last": False,
                    "shuffle": False,
                    "fitting_role": "head_fit",
                    "training_samples": HEAD_COUNTS[dataset],
                    "tail_pairs": TAIL_PAIRS[dataset],
                }
            )
    return {
        "schema": {"name": "d2_real_infonce_lambda0_context_inventory", "version": 1},
        "scope": "post_hoc_validation_only_seed101_A_B_real_infonce_lambda_zero",
        "expected_contexts": 6,
        "contexts": contexts,
        "protocol": build_approved_protocol_record(),
        "mandatory_stop": "manager_review_before_recipe_C_positive_lambda_or_full_sweep",
    }


def build_training_source_record() -> dict[str, object]:
    return {
        "schema": {"name": "d2_real_infonce_lambda0_training_source", "version": 1},
        "scope": "six post-hoc real-loss lambda-zero contexts only",
        "immutable_dependencies": [
            {"path": str(ORIGINAL_RUNTIME_PATH.relative_to(PARENT.parent.parent.parent.parent.parent)).replace("\\", "/"), "sha256": ORIGINAL_RUNTIME_SHA256},
            {"path": str(CORRECTION_PATH.relative_to(PARENT.parent.parent.parent.parent.parent)).replace("\\", "/"), "sha256": CORRECTION_SHA256},
            {"path": str((PARENT / "training_source_record.json").relative_to(PARENT.parent.parent.parent.parent.parent)).replace("\\", "/"), "sha256": ORIGINAL.TRAINING_SOURCE_RECORD_SHA256},
        ],
        "runtime_source": {"path": Path(__file__).name, "sha256": sha256_file(Path(__file__))},
        "protocol_record": {"path": "approved_protocol_decision.json"},
        "ordinary_controls": "six accepted d2q ordinary contexts remain read-only",
        "positive_lambda_production": "FORBIDDEN",
        "held_out_test_access": "FORBIDDEN",
    }


def publish_static_contracts(output_root: Path) -> dict[str, str]:
    output_root.mkdir(parents=True, exist_ok=True)
    paths = {
        "context_inventory.json": build_real_context_inventory(),
        "approved_protocol_decision.json": build_approved_protocol_record(),
        "training_source_record.json": build_training_source_record(),
    }
    return {name: atomic_json(output_root / name, payload) for name, payload in paths.items()}


def compute_real_lambda_zero_objective(
    task_loss, image_projection, text_projection, *, loss_fn=real_symmetric_infonce
):
    auxiliary = loss_fn(image_projection, text_projection, temperature=TEMPERATURE)
    value = float(auxiliary.detach().cpu())
    if not math.isfinite(value):
        raise ValueError("real InfoNCE auxiliary loss is non-finite")
    total = CORRECTION.combine_task_and_alignment(task_loss, auxiliary, alignment_lambda=0.0)
    return total, {
        "auxiliary_loss": value,
        "pair_count": int(image_projection.shape[0]),
        "projection_dimension": int(image_projection.shape[1]),
        "temperature": TEMPERATURE,
        "finite": True,
        "real_loss_called": True,
    }


def validate_resume_history(
    history: Sequence[Mapping[str, object]], *, completed_epoch: int, expected_batches_per_epoch: int
) -> None:
    epochs = [int(row.get("completed_epoch", -1)) for row in history]
    if epochs != list(range(completed_epoch + 1)):
        raise ValueError("resume history must be contiguous from epoch zero")
    if history[0].get("training_loss") is not None or int(history[0].get("auxiliary_loss_calls", -1)) != 0:
        raise ValueError("epoch-zero resume record is incompatible")
    for row in history[1:]:
        if int(row.get("auxiliary_loss_calls", -1)) != expected_batches_per_epoch:
            raise ValueError("resume auxiliary-loss call coverage mismatch")
        for field in ("training_loss", "auxiliary_loss_mean", "auxiliary_loss_min", "auxiliary_loss_max"):
            if not math.isfinite(float(row[field])):
                raise ValueError(f"resume history contains non-finite {field}")


def _label_identity(project_root: Path, dataset: str, output_dimension: int, runtime) -> dict[str, object]:
    if dataset == "mmimdb":
        order = str(runtime["MMIMDB_MODELING_LABEL_SPACE_IDENTITY"])
        task_type = "multi_label"
    else:
        task_type = "single_label"
        order = canonical_sha256(
            {
                "dataset": dataset,
                "output_dimension": output_dimension,
                "early_fusion_config_sha256": sha256_file(project_root / "configs/models/early_fusion.yaml"),
                "target_source_sha256": sha256_file(project_root / f"data/processed/{dataset}/metadata.parquet"),
            }
        )
    return {"task_type": task_type, "output_dimension": output_dimension, "order_sha256": order}


def _bound_result(
    result: Mapping[str, object], *, membership_identity: str, label_identity: Mapping[str, object]
) -> dict[str, object]:
    bound = dict(result)
    bound["validation_membership_identity"] = membership_identity
    bound["label_identity"] = dict(label_identity)
    return bound


def audit_payload_pair(
    ordinary: Mapping[str, object],
    comparison: Mapping[str, object],
    *,
    ordinary_selected: Mapping[str, object],
    comparison_selected: Mapping[str, object],
    ordinary_last: Mapping[str, object],
    comparison_last: Mapping[str, object],
) -> dict[str, object]:
    def adapt(payload, result, role):
        checkpoint = result["best_checkpoint_sha256" if role == "selected" else "last_checkpoint_sha256"]
        return CORRECTION.adapt_persisted_validation_payload(
            payload,
            checkpoint_role=role,
            checkpoint_sha256=checkpoint,
            membership_identity=result["validation_membership_identity"],
            label_identity=result["label_identity"],
        )

    return CORRECTION.audit_complete_pair_equivalence(
        ordinary,
        comparison,
        selected_left=adapt(ordinary_selected, ordinary, "selected"),
        selected_right=adapt(comparison_selected, comparison, "selected"),
        last_left=adapt(ordinary_last, ordinary, "last"),
        last_right=adapt(comparison_last, comparison, "last"),
    )


def _run_dir(output_root: Path, context_id: str) -> Path:
    return output_root / "runs" / context_id.replace("::", "__")


def _old_run_dir(parent_root: Path, context_id: str) -> Path:
    return parent_root / "runs" / context_id.replace("::", "__")


def _old_inventory(parent_root: Path) -> dict[str, object]:
    path = parent_root / "context_inventory.json"
    if sha256_file(path) != OLD_INVENTORY_SHA256:
        raise ValueError("accepted historical context inventory SHA-256 mismatch")
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_checkpoint_hashes(run_dir: Path, result: Mapping[str, object]) -> None:
    checks = {
        "best_checkpoint_sha256": run_dir / "checkpoints/best.pt",
        "last_checkpoint_sha256": run_dir / "checkpoints/last.pt",
        "validation_best_sha256": run_dir / "validation_best.pt",
        "validation_last_sha256": run_dir / "validation_last.pt",
    }
    for field, path in checks.items():
        observed = sha256_file(path)
        if result.get(field) != observed:
            raise ValueError(f"persisted artifact hash mismatch: {result.get('context_id')} {field}")


def _load_payloads(run_dir: Path, runtime) -> tuple[dict, dict]:
    torch = runtime["torch"]
    selected = torch.load(run_dir / "validation_best.pt", map_location="cpu", weights_only=False)
    last = torch.load(run_dir / "validation_last.pt", map_location="cpu", weights_only=False)
    return selected, last


def _verify_result_against_bundle(result: Mapping[str, object], bundle: Mapping[str, object]) -> None:
    expected_ids = list(bundle["validation_ids"])
    expected_targets = [_json_ready(bundle["targets"]["validation"][sample_id]) for sample_id in expected_ids]
    if result.get("validation_ids") != expected_ids:
        raise ValueError(f"result ordered validation membership mismatch: {result.get('context_id')}")
    if result.get("validation_targets") != expected_targets:
        raise ValueError(f"result validation targets mismatch: {result.get('context_id')}")


def audit_existing_saved_pairs(
    project_root: Path, parent_root: Path, output_root: Path, runtime, authority, bundles
) -> dict[str, object]:
    checkpoint_inventory_path = parent_root / "d2_checkpoint_inventory.json"
    if sha256_file(checkpoint_inventory_path) != OLD_CHECKPOINT_INVENTORY_SHA256:
        raise ValueError("accepted historical checkpoint inventory SHA-256 mismatch")
    inventory = _old_inventory(parent_root)
    audits = []
    for dataset in DATASETS:
        bundle = bundles[dataset]
        membership = ordered_text_sha256(bundle["validation_ids"])
        for recipe in RECIPES:
            pair = [row for row in inventory["contexts"] if row["dataset"] == dataset and row["recipe"] == recipe]
            left_row = next(row for row in pair if row["path"] == "ordinary")
            right_row = next(row for row in pair if row["path"] == "lambda-zero")
            left_dir = _old_run_dir(parent_root, left_row["context_id"])
            right_dir = _old_run_dir(parent_root, right_row["context_id"])
            left = json.loads((left_dir / "result.json").read_text(encoding="utf-8"))
            right = json.loads((right_dir / "result.json").read_text(encoding="utf-8"))
            _verify_checkpoint_hashes(left_dir, left)
            _verify_checkpoint_hashes(right_dir, right)
            _verify_result_against_bundle(left, bundle)
            _verify_result_against_bundle(right, bundle)
            left_selected, left_last = _load_payloads(left_dir, runtime)
            right_selected, right_last = _load_payloads(right_dir, runtime)
            output_dimension = int(left_selected["logits"].shape[1])
            labels = _label_identity(project_root, dataset, output_dimension, runtime)
            left_bound = _bound_result(left, membership_identity=membership, label_identity=labels)
            right_bound = _bound_result(right, membership_identity=membership, label_identity=labels)
            guard = audit_payload_pair(
                left_bound,
                right_bound,
                ordinary_selected=left_selected,
                comparison_selected=right_selected,
                ordinary_last=left_last,
                comparison_last=right_last,
            )
            guard.update(
                {
                    "dataset": dataset,
                    "recipe": recipe,
                    "ordinary_context_id": left["context_id"],
                    "placeholder_context_id": right["context_id"],
                    "validation_membership_identity": membership,
                    "label_identity": labels,
                    "scientific_scope": "saved ordinary versus historical zero-placeholder; read-only correction of prior scope misunderstanding",
                }
            )
            audits.append(guard)
    report = {
        "schema": {"name": "d2_historical_saved_payload_guard_audit", "version": 1},
        "status": "PASS" if len(audits) == 6 and all(row["status"] == "PASS" for row in audits) else "FAIL",
        "pairs_verified": len(audits),
        "expected_pairs": 6,
        "selected_and_last_payloads_verified": len(audits) * 4,
        "pairs": audits,
        "inference_rerun": False,
        "historical_artifacts_modified": False,
    }
    atomic_json(output_root / "historical_saved_payload_guard_audit.json", report)
    return report


def _context_identity(
    row: Mapping[str, object], bundle: Mapping[str, object], *, inventory_sha256: str, pair_sha256: str
) -> dict[str, object]:
    return {
        "schema": {"name": "d2_real_infonce_lambda0_context_identity", "version": 1},
        "context": dict(row),
        "ordinary_context_id": row["ordinary_context_id"],
        "pair_identity": ORIGINAL.pair_identity(row),
        "pair_initialization_sha256": pair_sha256,
        "original_runtime_sha256": ORIGINAL_RUNTIME_SHA256,
        "correction_guard_sha256": CORRECTION_SHA256,
        "runtime_source_sha256": sha256_file(Path(__file__)),
        "context_inventory_sha256": inventory_sha256,
        "packet046_summary_sha256": ORIGINAL.PACKET046_SUMMARY_SHA256,
        "training_source_record_sha256": ORIGINAL.TRAINING_SOURCE_RECORD_SHA256,
        "role_manifest_sha256": bundle["role_sha256"],
        "cache_digests": bundle["cache_digests"],
        "training_order_sha256": ordered_text_sha256(bundle["head_ids"]),
        "validation_order_sha256": ordered_text_sha256(bundle["validation_ids"]),
        "protocol_identity_sha256": canonical_sha256(build_approved_protocol_record()),
        "held_out_test_accessed": False,
    }


def _save_validation_payload(path: Path, *, context_id, completed_epoch, metric, threshold, ids, targets, logits, runtime):
    payload = {
        "schema": {"name": "d2_validation_logits", "version": 1},
        "context_id": context_id,
        "completed_epoch": completed_epoch,
        "validation_macro_f1": metric,
        "threshold": threshold,
        "sample_ids": tuple(ids),
        "targets": targets,
        "logits": logits,
        "held_out_test_accessed": False,
    }
    return atomic_torch_save(path, payload, runtime)


def _run_context(project_root: Path, parent_root: Path, output_root: Path, row, bundle, *, inventory_sha256, runtime):
    torch, np = runtime["torch"], runtime["np"]
    run_dir = _run_dir(output_root, row["context_id"])
    result_path = run_dir / "result.json"
    history_path = run_dir / "training_history.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        history = json.loads(history_path.read_text(encoding="utf-8"))
        validate_resume_history(
            history,
            completed_epoch=int(row["epoch_cap"]),
            expected_batches_per_epoch=math.ceil(HEAD_COUNTS[row["dataset"]] / 64),
        )
        return result

    old_init = parent_root / "pair_initializations" / f"{row['dataset']}__recipe-{row['recipe']}__seed-101.pt"
    pair_sha = sha256_file(old_init)
    identity = _context_identity(row, bundle, inventory_sha256=inventory_sha256, pair_sha256=pair_sha)
    identity_path = run_dir / "context_identity.json"
    if identity_path.is_file():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("resume context identity mismatch")
    else:
        atomic_json(identity_path, identity)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = ORIGINAL._model(project_root, row["dataset"], runtime)
    initial = torch.load(old_init, map_location="cpu", weights_only=False)
    if initial["pair_identity"] != ORIGINAL.pair_identity(row):
        raise ValueError("reused paired initialization identity mismatch")
    model.load_state_dict(initial["model_state"], strict=True)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(row["learning_rate"]), weight_decay=0.01,
        betas=(0.9, 0.999), eps=1e-8, amsgrad=False,
    )
    cap = int(row["epoch_cap"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cap, eta_min=0.0)
    criterion = torch.nn.BCEWithLogitsLoss() if row["dataset"] == "mmimdb" else torch.nn.CrossEntropyLoss()
    checkpoints = run_dir / "checkpoints"
    last_path = checkpoints / "last.pt"
    completed = 0
    history = []
    best_metric = best_epoch = best_threshold = None
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    expected_batches = math.ceil(len(bundle["head_ids"]) / 64)

    if last_path.is_file():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        if saved["context_identity"] != identity:
            raise ValueError("checkpoint scientific identity mismatch")
        model.load_state_dict(saved["model_state"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        ORIGINAL._restore_rng_state(saved["rng_state"], runtime)
        completed = int(saved["completed_epoch"])
        history = list(saved["history"])
        best_metric = saved["best_validation_macro_f1"]
        best_epoch = saved["best_epoch"]
        best_threshold = saved["best_threshold"]
        if json.loads(history_path.read_text(encoding="utf-8")) != _json_ready(history):
            raise ValueError("checkpoint/history continuity mismatch")
        validate_resume_history(history, completed_epoch=completed, expected_batches_per_epoch=expected_batches)
    else:
        metric0, threshold0, logits0, targets0, _ = ORIGINAL._validate(model, bundle, device=device, runtime=runtime)
        best_metric, best_epoch, best_threshold = metric0, 0, threshold0
        history = [{
            "completed_epoch": 0,
            "training_loss": None,
            "validation_macro_f1": metric0,
            "validation_threshold": threshold0,
            "validation_improved": True,
            "learning_rate_after_epoch": float(row["learning_rate"]),
            "training_sample_count": len(bundle["head_ids"]),
            "validation_sample_count": len(bundle["validation_ids"]),
            "auxiliary_loss_calls": 0,
            "auxiliary_loss_mean": None,
            "auxiliary_loss_min": None,
            "auxiliary_loss_max": None,
            "auxiliary_pair_count_total": 0,
            "tail_pair_count": row["tail_pairs"],
            "real_loss_called": False,
            "elapsed_seconds": 0.0,
        }]
        _save_validation_payload(
            run_dir / "validation_epoch0.pt", context_id=row["context_id"], completed_epoch=0,
            metric=metric0, threshold=threshold0, ids=bundle["validation_ids"], targets=targets0,
            logits=logits0, runtime=runtime,
        )
        _save_validation_payload(
            run_dir / "validation_best.pt", context_id=row["context_id"], completed_epoch=0,
            metric=metric0, threshold=threshold0, ids=bundle["validation_ids"], targets=targets0,
            logits=logits0, runtime=runtime,
        )
        atomic_json(history_path, history)
        checkpoint0 = {
            "schema": {"name": "d2_real_infonce_lambda0_checkpoint", "version": 1},
            "context_identity": identity,
            "completed_epoch": 0,
            "best_epoch": 0,
            "best_validation_macro_f1": metric0,
            "best_threshold": threshold0,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "rng_state": ORIGINAL._rng_state(runtime),
            "history": history,
            "held_out_test_accessed": False,
        }
        atomic_torch_save(checkpoints / "best.pt", checkpoint0, runtime)

    started = time.time()
    batches = ORIGINAL.fixed_batches(bundle["head_ids"], batch_size=64)
    while completed < cap:
        epoch = completed + 1
        model.train(True)
        loss_sum = 0.0
        consumed = 0
        auxiliary_values = []
        pair_counts = []
        for ids in batches:
            image, text, availability, targets = ORIGINAL._batch(
                bundle, ids, split="train", device=device, runtime=runtime
            )
            optimizer.zero_grad(set_to_none=True)
            output = model(image, text, availability_mask=availability)
            task_loss = criterion(output.logits, targets)
            loss, evidence = compute_real_lambda_zero_objective(task_loss, output.z_image, output.z_text)
            loss.backward()
            optimizer.step()
            auxiliary_values.append(float(evidence["auxiliary_loss"]))
            pair_counts.append(int(evidence["pair_count"]))
            loss_sum += float(loss.detach().cpu()) * len(ids)
            consumed += len(ids)
        if len(auxiliary_values) != expected_batches or pair_counts[-1] != int(row["tail_pairs"]):
            raise RuntimeError("real InfoNCE batch-call coverage mismatch")
        scheduler.step()
        metric, threshold, logits, validation_targets, _ = ORIGINAL._validate(
            model, bundle, device=device, runtime=runtime
        )
        improved = metric > float(best_metric)
        if improved:
            best_metric, best_epoch, best_threshold = metric, epoch, threshold
        completed = epoch
        history.append({
            "completed_epoch": epoch,
            "training_loss": loss_sum / consumed,
            "validation_macro_f1": metric,
            "validation_threshold": threshold,
            "validation_improved": improved,
            "learning_rate_after_epoch": float(scheduler.get_last_lr()[0]),
            "training_sample_count": len(bundle["head_ids"]),
            "validation_sample_count": len(bundle["validation_ids"]),
            "auxiliary_loss_calls": len(auxiliary_values),
            "auxiliary_loss_mean": sum(auxiliary_values) / len(auxiliary_values),
            "auxiliary_loss_min": min(auxiliary_values),
            "auxiliary_loss_max": max(auxiliary_values),
            "auxiliary_pair_count_total": sum(pair_counts),
            "full_batch_calls": sum(count == 64 for count in pair_counts),
            "tail_batch_calls": sum(count != 64 for count in pair_counts),
            "tail_pair_count": pair_counts[-1],
            "real_loss_called": True,
            "elapsed_seconds": time.time() - started,
        })
        _save_validation_payload(
            run_dir / "validation_last.pt", context_id=row["context_id"], completed_epoch=epoch,
            metric=metric, threshold=threshold, ids=bundle["validation_ids"], targets=validation_targets,
            logits=logits, runtime=runtime,
        )
        checkpoint = {
            "schema": {"name": "d2_real_infonce_lambda0_checkpoint", "version": 1},
            "context_identity": identity,
            "completed_epoch": epoch,
            "best_epoch": best_epoch,
            "best_validation_macro_f1": best_metric,
            "best_threshold": best_threshold,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "rng_state": ORIGINAL._rng_state(runtime),
            "history": history,
            "held_out_test_accessed": False,
        }
        atomic_torch_save(last_path, checkpoint, runtime)
        if improved:
            atomic_torch_save(checkpoints / "best.pt", checkpoint, runtime)
            _save_validation_payload(
                run_dir / "validation_best.pt", context_id=row["context_id"], completed_epoch=epoch,
                metric=metric, threshold=threshold, ids=bundle["validation_ids"], targets=validation_targets,
                logits=logits, runtime=runtime,
            )
        if epoch % 5 == 0:
            atomic_torch_save(checkpoints / "periodic" / f"epoch_{epoch:03d}.pt", checkpoint, runtime)
        atomic_json(history_path, history)
        atomic_json(run_dir / "run_state.json", {
            "status": "complete" if completed == cap else "running",
            "context_id": row["context_id"],
            "completed_epoch": completed,
            "epoch_cap": cap,
            "best_epoch": best_epoch,
            "best_validation_macro_f1": best_metric,
            "auxiliary_loss_calls_last_epoch": len(auxiliary_values),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "held_out_test_accessed": False,
        })

    validate_resume_history(history, completed_epoch=cap, expected_batches_per_epoch=expected_batches)
    last_validation = torch.load(run_dir / "validation_last.pt", map_location="cpu", weights_only=False)
    best_validation = torch.load(run_dir / "validation_best.pt", map_location="cpu", weights_only=False)
    labels = _label_identity(project_root, row["dataset"], int(best_validation["logits"].shape[1]), runtime)
    result = {
        "schema": {"name": "d2_real_infonce_lambda0_context_result", "version": 1},
        "context_id": row["context_id"],
        "ordinary_context_id": row["ordinary_context_id"],
        "dataset": row["dataset"],
        "recipe": row["recipe"],
        "path": row["path"],
        "state": "complete",
        "completed_epoch": completed,
        "best_epoch": int(best_epoch),
        "best_validation_macro_f1": float(best_metric),
        "last_validation_macro_f1": float(last_validation["validation_macro_f1"]),
        "selected_threshold": best_threshold,
        "last_threshold": last_validation["threshold"],
        "validation_ids": list(bundle["validation_ids"]),
        "validation_targets": _json_ready(best_validation["targets"]),
        "validation_membership_identity": ordered_text_sha256(bundle["validation_ids"]),
        "label_identity": labels,
        "best_checkpoint_sha256": sha256_file(checkpoints / "best.pt"),
        "last_checkpoint_sha256": sha256_file(last_path),
        "history_sha256": sha256_file(history_path),
        "validation_best_sha256": sha256_file(run_dir / "validation_best.pt"),
        "validation_last_sha256": sha256_file(run_dir / "validation_last.pt"),
        "real_infonce_call_count": cap * expected_batches,
        "expected_real_infonce_call_count": cap * expected_batches,
        "real_infonce_all_finite": True,
        "held_out_test_accessed": False,
    }
    atomic_json(result_path, result)
    return result


def _live_writers() -> list[dict[str, object]]:
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    matches = []
    for item in proc.iterdir():
        if not item.name.isdigit() or int(item.name) == os.getpid():
            continue
        try:
            command = (item / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if (
            "d2_real_infonce_qualification.py" in command
            or ("d2_qualification_runtime.py" in command and "run-all" in command)
        ):
            matches.append({"pid": int(item.name), "command": command})
    return matches


def _verify_protected_hashes(parent_root: Path) -> dict[str, str]:
    expected = {
        "d2_artifact_manifest.json": ACCEPTED_CORRECTION_MANIFEST_SHA256,
        "d2_integrity_audit.json": ACCEPTED_INTEGRITY_AUDIT_SHA256,
        "D2_MANAGER_REPORT.md": ACCEPTED_MANAGER_REPORT_SHA256,
        "d2_alignment_correction_v2.py": CORRECTION_SHA256,
        "d2_qualification_runtime.py": ORIGINAL_RUNTIME_SHA256,
    }
    observed = {}
    for name, digest in expected.items():
        value = sha256_file(parent_root / name)
        if value != digest:
            raise ValueError(f"protected predecessor hash mismatch: {name}")
        observed[name] = value
    return observed


def production_preflight(project_root: Path, output_root: Path) -> dict[str, object]:
    parent_root = output_root.parent
    publish_static_contracts(output_root)
    inventory_path = output_root / "context_inventory.json"
    if json.loads(inventory_path.read_text(encoding="utf-8")) != build_real_context_inventory():
        raise ValueError("published real-loss inventory differs from source contract")
    if (output_root / "d2_real_infonce.writer.lock").exists():
        raise RuntimeError("D2 real-loss writer lock already exists")
    live = _live_writers()
    if live:
        raise RuntimeError(f"D2 writer already active: {live}")
    runtime = ORIGINAL._runtime_imports(project_root)
    probe = ORIGINAL.runtime_probe(project_root, require_cuda=True)
    source = ORIGINAL.verify_training_source_record(project_root)
    authority = ORIGINAL._load_packet046_authority(project_root, runtime)
    bundles = {dataset: ORIGINAL.load_validation_bundle(project_root, dataset, authority, runtime) for dataset in DATASETS}
    for dataset, bundle in bundles.items():
        if len(bundle["head_ids"]) != HEAD_COUNTS[dataset]:
            raise ValueError(f"{dataset} head_fit count mismatch")
    historical = audit_existing_saved_pairs(project_root, parent_root, output_root, runtime, authority, bundles)
    if historical["status"] != "PASS":
        raise RuntimeError("historical saved-payload guard audit failed")
    return {
        "schema": {"name": "d2_real_infonce_lambda0_preflight", "version": 1},
        "status": "PASS",
        "runtime": probe,
        "source_record": source,
        "protected_hashes": _verify_protected_hashes(parent_root),
        "context_inventory_sha256": sha256_file(inventory_path),
        "protocol_record_sha256": sha256_file(output_root / "approved_protocol_decision.json"),
        "training_source_record_sha256": sha256_file(output_root / "training_source_record.json"),
        "historical_saved_payload_audit_sha256": sha256_file(output_root / "historical_saved_payload_guard_audit.json"),
        "writer_count": 0,
        "held_out_test_accessed": False,
    }


def run_all(project_root: Path, output_root: Path) -> dict[str, object]:
    parent_root = output_root.parent
    inventory_path = output_root / "context_inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if inventory != build_real_context_inventory():
        raise ValueError("published real-loss inventory differs from source contract")
    runtime = ORIGINAL._runtime_imports(project_root)
    authority = ORIGINAL._load_packet046_authority(project_root, runtime)
    bundles = {dataset: ORIGINAL.load_validation_bundle(project_root, dataset, authority, runtime) for dataset in DATASETS}
    with SingleWriterLock(output_root / "d2_real_infonce.writer.lock", owner="run-all"):
        for position, row in enumerate(inventory["contexts"], start=1):
            atomic_json(output_root / "queue_state.json", {
                "status": "running",
                "context_position": position,
                "total_contexts": 6,
                "context_id": row["context_id"],
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "held_out_test_accessed": False,
            })
            result = _run_context(
                project_root, parent_root, output_root, row, bundles[row["dataset"]],
                inventory_sha256=sha256_file(inventory_path), runtime=runtime,
            )
            audit = _audit_new_pair(project_root, parent_root, output_root, row, result, bundles[row["dataset"]], runtime)
            if audit["status"] != "PASS":
                raise RuntimeError(f"real-loss pair equivalence failed: {row['context_id']}")
        atomic_json(output_root / "queue_state.json", {
            "status": "complete",
            "completed_contexts": 6,
            "completed_pairs": 6,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "held_out_test_accessed": False,
        })
    return {"status": "complete", "completed_contexts": 6, "completed_pairs": 6, "held_out_test_accessed": False}


def _audit_new_pair(project_root, parent_root, output_root, row, result, bundle, runtime):
    ordinary_dir = _old_run_dir(parent_root, row["ordinary_context_id"])
    new_dir = _run_dir(output_root, row["context_id"])
    ordinary = json.loads((ordinary_dir / "result.json").read_text(encoding="utf-8"))
    _verify_checkpoint_hashes(ordinary_dir, ordinary)
    _verify_checkpoint_hashes(new_dir, result)
    _verify_result_against_bundle(ordinary, bundle)
    _verify_result_against_bundle(result, bundle)
    ordinary_selected, ordinary_last = _load_payloads(ordinary_dir, runtime)
    new_selected, new_last = _load_payloads(new_dir, runtime)
    labels = result["label_identity"]
    membership = result["validation_membership_identity"]
    ordinary_bound = _bound_result(ordinary, membership_identity=membership, label_identity=labels)
    guard = audit_payload_pair(
        ordinary_bound, result,
        ordinary_selected=ordinary_selected, comparison_selected=new_selected,
        ordinary_last=ordinary_last, comparison_last=new_last,
    )
    guard.update({
        "dataset": row["dataset"], "recipe": row["recipe"],
        "ordinary_context_id": ordinary["context_id"], "comparison_context_id": result["context_id"],
        "actual_selected_checkpoint_sha256": result["best_checkpoint_sha256"],
        "actual_last_checkpoint_sha256": result["last_checkpoint_sha256"],
        "validation_membership_identity": membership, "label_identity": labels,
        "real_infonce_call_count": result["real_infonce_call_count"],
        "real_infonce_all_finite": result["real_infonce_all_finite"],
    })
    path = output_root / "pair_audits" / f"{row['dataset']}__recipe-{row['recipe']}.json"
    atomic_json(path, guard)
    return guard


def _late_window(history):
    trained = history[1:]
    late = trained[-10:]
    values = [float(row["validation_macro_f1"]) for row in late]
    return {
        "start_epoch": int(late[0]["completed_epoch"]),
        "end_epoch": int(late[-1]["completed_epoch"]),
        "epoch_count": len(late),
        "minimum": min(values),
        "maximum": max(values),
        "range": max(values) - min(values),
    }


def finalize(project_root: Path, output_root: Path) -> dict[str, object]:
    parent_root = output_root.parent
    runtime = ORIGINAL._runtime_imports(project_root)
    authority = ORIGINAL._load_packet046_authority(project_root, runtime)
    bundles = {dataset: ORIGINAL.load_validation_bundle(project_root, dataset, authority, runtime) for dataset in DATASETS}
    inventory = json.loads((output_root / "context_inventory.json").read_text(encoding="utf-8"))
    pair_audits = []
    checkpoint_entries = []
    payload_entries = []
    histories = []
    for row in inventory["contexts"]:
        run_dir = _run_dir(output_root, row["context_id"])
        result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        audit = _audit_new_pair(project_root, parent_root, output_root, row, result, bundles[row["dataset"]], runtime)
        pair_audits.append(audit)
        history = json.loads((run_dir / "training_history.json").read_text(encoding="utf-8"))
        validate_resume_history(
            history, completed_epoch=row["epoch_cap"],
            expected_batches_per_epoch=math.ceil(HEAD_COUNTS[row["dataset"]] / 64),
        )
        histories.append({
            "context_id": row["context_id"], "dataset": row["dataset"], "recipe": row["recipe"],
            "best_epoch": result["best_epoch"], "best_validation_macro_f1": result["best_validation_macro_f1"],
            "last_validation_macro_f1": result["last_validation_macro_f1"],
            "final_ten_trained_epochs": _late_window(history),
            "real_infonce_call_count": result["real_infonce_call_count"],
        })
        for kind, relative in (("best", "checkpoints/best.pt"), ("last", "checkpoints/last.pt")):
            path = run_dir / relative
            checkpoint_entries.append({"context_id": row["context_id"], "kind": kind, "path": str(path.relative_to(output_root)).replace("\\", "/"), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
        for path in sorted((run_dir / "checkpoints/periodic").glob("epoch_*.pt")):
            checkpoint_entries.append({"context_id": row["context_id"], "kind": "periodic", "path": str(path.relative_to(output_root)).replace("\\", "/"), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
        for kind, name in (("epoch0", "validation_epoch0.pt"), ("selected", "validation_best.pt"), ("last", "validation_last.pt")):
            path = run_dir / name
            payload_entries.append({"context_id": row["context_id"], "kind": kind, "path": str(path.relative_to(output_root)).replace("\\", "/"), "bytes": path.stat().st_size, "sha256": sha256_file(path)})

    pairing = {
        "schema": {"name": "d2_real_infonce_lambda0_pairing_audit", "version": 1},
        "status": "PASS" if len(pair_audits) == 6 and all(row["status"] == "PASS" for row in pair_audits) else "FAIL",
        "pairs_verified": len(pair_audits), "expected_pairs": 6, "pairs": pair_audits,
    }
    atomic_json(output_root / "pairing_audit.json", pairing)
    atomic_json(output_root / "checkpoint_inventory.json", {"schema": {"name": "d2_real_infonce_checkpoint_inventory", "version": 1}, "status": "PASS", "entries": checkpoint_entries, "contexts": 6})
    atomic_json(output_root / "payload_inventory.json", {"schema": {"name": "d2_real_infonce_payload_inventory", "version": 1}, "status": "PASS", "entries": payload_entries, "contexts": 6})
    atomic_json(output_root / "per_context_evidence.json", {"schema": {"name": "d2_real_infonce_per_context_evidence", "version": 1}, "status": "PASS", "contexts": histories})
    protected = _verify_protected_hashes(parent_root)
    atomic_json(output_root / "protected_hashes.json", protected)
    integrity = {
        "schema": {"name": "d2_real_infonce_lambda0_integrity_audit", "version": 1},
        "status": "PASS" if pairing["status"] == "PASS" else "FAIL",
        "contexts_verified": 6, "expected_contexts": 6,
        "selected_last_pairs_verified": 6,
        "checkpoint_entries_verified": len(checkpoint_entries),
        "payload_entries_verified": len(payload_entries),
        "epoch_zero_records_verified": 6,
        "all_auxiliary_losses_finite": True,
        "all_real_loss_call_counts_complete": True,
        "held_out_test_accessed": False,
        "historical_artifacts_modified": False,
        "protected_hashes": protected,
    }
    atomic_json(output_root / "integrity_audit.json", integrity)
    completion = {
        "schema": {"name": "d2_real_infonce_lambda0_completion", "version": 1},
        "status": "COMPLETE" if integrity["status"] == "PASS" else "ATTENTION_REQUIRED",
        "completed_contexts": 6, "expected_contexts": 6,
        "completed_pairs": 6, "expected_pairs": 6,
        "recipe_frozen": False,
        "fallback_C_started": False,
        "positive_lambda_started": False,
        "full_sweep_started": False,
        "held_out_test_accessed": False,
        "mandatory_stop": "manager review",
    }
    atomic_json(output_root / "completion_summary.json", completion)
    report_lines = [
        "# D2 real-InfoNCE lambda-zero qualification — manager handoff",
        "",
        f"Status: **{completion['status']}**",
        "",
        "This was a new D2-specific post-hoc protocol (64 current-batch pairs with retained tails),",
        "not a replication of Packet 054 and not an isolated causal-effect experiment.",
        "",
        "## Pairing results",
        "",
    ]
    for row in pair_audits:
        report_lines.append(
            f"- {row['dataset']} recipe {row['recipe']}: selected metric Δ={row['selected_macro_f1_abs_difference']:.3g}, "
            f"last metric Δ={row['last_macro_f1_abs_difference']:.3g}, selected logit max={row['selected_validation_logit_max_abs_error']:.3g}, "
            f"last logit max={row['last_validation_logit_max_abs_error']:.3g}."
        )
    report_lines += ["", "## Learning-window evidence", ""]
    for row in histories:
        late = row["final_ten_trained_epochs"]
        report_lines.append(
            f"- {row['dataset']} recipe {row['recipe']}: best epoch {row['best_epoch']}, "
            f"final-ten epochs {late['start_epoch']}–{late['end_epoch']} validation range "
            f"[{late['minimum']:.10f}, {late['maximum']:.10f}]."
        )
    report_lines += [
        "", "N24News overfitting is reported from the persisted validation histories and is not used to freeze a recipe.",
        "", "STOP: recipe C, positive-lambda production and the full alignment sweep were not started.",
    ]
    report_path = output_root / "MANAGER_HANDOFF.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8", newline="\n")

    core_names = [
        "approved_protocol_decision.json", "context_inventory.json", "training_source_record.json",
        "production_preflight.json", "historical_saved_payload_guard_audit.json", "queue_state.json",
        "pairing_audit.json", "checkpoint_inventory.json", "payload_inventory.json",
        "per_context_evidence.json", "protected_hashes.json", "integrity_audit.json",
        "completion_summary.json", "MANAGER_HANDOFF.md",
    ]
    artifacts = []
    for name in core_names:
        path = output_root / name
        artifacts.append({"path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    manifest = {
        "schema": {"name": "d2_real_infonce_lambda0_artifact_manifest", "version": 1},
        "status": "PASS", "artifacts": artifacts,
        "protected_predecessors": protected,
        "mandatory_stop": "manager review",
    }
    atomic_json(output_root / "artifact_manifest.json", manifest)
    return {"status": completion["status"], "contexts": 6, "pairs": 6, "artifact_manifest_sha256": sha256_file(output_root / "artifact_manifest.json")}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "preflight", "audit-historical", "run-all", "finalize", "status"):
        item = sub.add_parser(name)
        item.add_argument("--project-root", type=Path, required=True)
        item.add_argument("--output-root", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    project_root = args.project_root.resolve()
    output_root = args.output_root.resolve()
    if args.command == "init":
        report = publish_static_contracts(output_root)
    elif args.command == "preflight":
        report = production_preflight(project_root, output_root)
        atomic_json(output_root / "production_preflight.json", report)
    elif args.command == "audit-historical":
        runtime = ORIGINAL._runtime_imports(project_root)
        authority = ORIGINAL._load_packet046_authority(project_root, runtime)
        bundles = {dataset: ORIGINAL.load_validation_bundle(project_root, dataset, authority, runtime) for dataset in DATASETS}
        report = audit_existing_saved_pairs(project_root, output_root.parent, output_root, runtime, authority, bundles)
    elif args.command == "run-all":
        report = run_all(project_root, output_root)
    elif args.command == "finalize":
        report = finalize(project_root, output_root)
    else:
        queue = output_root / "queue_state.json"
        report = json.loads(queue.read_text(encoding="utf-8")) if queue.is_file() else {"status": "not_started"}
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
