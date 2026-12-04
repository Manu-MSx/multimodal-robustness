"""Packet 055A production orchestration (evaluation only).

This driver reuses the frozen Packet 049 evaluator and Packet 050 contribution
implementation.  It owns only ``results/alignment_bridge`` and
``tables/alignment_bridge`` outputs.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
import uuid
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from packet055a_bridge import (
    DATASETS,
    H3_SEVERE_CONDITIONS,
    ROBUSTNESS_CONDITIONS,
    SPLITS,
    UTILISATION_CONDITIONS,
    AlignmentContext,
    audit_cell_coverage,
    compare_clean_inference,
    compute_h3_utilisation,
    sha256_file,
    validate_context_roster,
)


AUTHORITY_RELATIVE = (
    "thesis_task_packets_2026-08-30/packets/"
    "PACKET_055A_same_model_robustness_utilisation_evaluation.md"
)
EXPECTED_HASHES = {
    "packet055a_authority": "3a8a1da502d91d89516181e687f79f863334493b0ef83a308abf8b7b209e0ffd",
    "packet049_authority": "221b53a4878d6d1775acda4009ecc0476440025837e34a51db9d51174c079101",
    "packet050_authority": "64f617cf85ec26bf134fba6493a8c7284b89269f644d4adb44ae9811d98e71d6",
    "packet051_authority": "dccf46bfcd60a46ae135e4c5bff1301fcbe0ba415bde09edfa3ec565b0fc268c",
    "packet054_authority": "f6cdcdf5047dec40b9f49d3acdb788c99bf939a695fc1e3b6f87b9b6189d7507",
    "packet055_authority": "37f3fc8b87da513cc6876d0e3c26fed07d26fdf24837ead5bb932d892034b69e",
    "packet054_summary": "733f7b2130b3d54b3e58a21dab6d1d3e9a8ca06d046735aac3bf93bab53fc964",
    "packet054_audit": "8f3c2f040b5acf96ef009f2a88cb387bb3ed474f12fce42c7a4f5042a284abde",
    "packet054_freeze": "e6c7ec919793a7a077d46b6916a2519e221198e231390a83e9aee58b5de2036f",
    "packet055_summary": "b39a043371e7c2a91e8f1f17579ee5ecd9fc1cd9ecd3a2b2fc8cc3f344755a61",
    "packet055_audit": "f19df736ca942682e217bb78c7b9aee75cdc6903c44123eb399b3e8501a29716",
    "packet049_adoption": "186c75d4e29d18bacd6709b763ce1ed182cf6ae77275488d19416739749bf625",
    "packet050_contribution": "9564f615f7a8efcafb3513005e578d33aa54a19e527c198f64c23ba4017d036d",
}
SOURCE_PATHS = {
    "packet055a_authority": AUTHORITY_RELATIVE,
    "packet049_authority": "thesis_task_packets_2026-08-30/packets/PACKET_049_build_the_robustness_stress_test_runner_notebook.md",
    "packet050_authority": "thesis_task_packets_2026-08-30/packets/PACKET_050_implement_modality_contribution_and_collapse_diagnostics.md",
    "packet051_authority": "thesis_task_packets_2026-08-30/packets/PACKET_051_build_the_modality_utilisation_collapse_visualization_notebook.md",
    "packet054_authority": "thesis_task_packets_2026-08-30/packets/PACKET_054_build_the_alignment_lambda_sweep_notebook.md",
    "packet055_authority": "thesis_task_packets_2026-08-30/packets/PACKET_055_build_alignment_utility_robustness_visualizations.md",
    "packet054_summary": "results/alignment_sweep/packet054_production_summary.json",
    "packet054_audit": "results/alignment_sweep/packet054_integrity_audit.json",
    "packet054_freeze": "results/alignment_sweep/packet054_validation_freeze.json",
    "packet055_summary": "tables/alignment/packet055_analysis_summary.json",
    "packet055_audit": "tables/alignment/packet055_integrity_audit.json",
    "packet049_adoption": "results/stress_tests/packet049_cache_adoption_summary.json",
    "packet050_contribution": "src/robust_mm/evaluation/contribution.py",
}
RESULT_ROOT_RELATIVE = "results/alignment_bridge"
TABLE_ROOT_RELATIVE = "tables/alignment_bridge"
CONTEXT_ROOT_RELATIVE = "results/alignment_sweep/workspace/results/runs"
PACKET049_DRIVER_RELATIVE = "results/stress_tests/packet049_validation_driver.py"
# Packet 054 persisted its frozen validation/test predictions from batches of
# exactly 512.  Matching that evaluation shape avoids T4 GEMM accumulation
# drift and is part of the clean-equivalence reproduction contract.
BATCH_SIZE = 512


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{uuid.uuid4().hex}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{uuid.uuid4().hex}")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def artifact(root: Path, path: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def require_hash(root: Path, relative: str, expected: str) -> Path:
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"source identity mismatch: {relative} expected={expected} observed={observed}")
    return path


def activate_project_imports(root: Path) -> None:
    """Expose the frozen project package to this standalone Drive runner."""

    for path in (root / "src", root):
        value = str(path.resolve())
        if value not in sys.path:
            sys.path.insert(0, value)


def import_packet049(root: Path):
    path = root / PACKET049_DRIVER_RELATIVE
    spec = importlib.util.spec_from_file_location("packet049_driver_for_packet055a", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def enumerate_contexts(root: Path) -> tuple[AlignmentContext, ...]:
    records = []
    for path in sorted((root / CONTEXT_ROOT_RELATIVE).glob("*/packet054_context.json")):
        record = load_json(path)
        if record.get("schema", {}).get("name") == "packet054_context":
            records.append(record)
    return validate_context_roster(records)


def to_packet049_context(driver: Any, context: AlignmentContext):
    return driver.ModelContext(
        dataset=context.dataset,
        regime="clean",
        model="early_fusion",
        seed=context.seed,
        run_id=context.run_id,
        run_dir=str(Path(context.checkpoint_path).parent.parent.as_posix()),
        selected_checkpoint=context.checkpoint_path,
        selected_checkpoint_sha256=context.checkpoint_sha256,
        threshold=context.threshold,
        source_late_run_id=None,
        temperature_artifacts=(),
        derived=False,
        source_packet="packet054",
        raw=context.raw,
    )


def context_slug(context: AlignmentContext) -> str:
    token = f"{context.alignment_lambda:g}".replace(".", "p")
    return f"{context.dataset}__seed-{context.seed}__lambda-{token}__{context.run_id[-12:]}"


def runtime_record(root: Path) -> dict[str, Any]:
    disk = shutil.disk_usage(root)
    result = {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "drive_mounted": Path("/content/drive/MyDrive").is_dir(),
        "drive_free_bytes": int(disk.free),
    }
    if not result["cuda_available"]:
        raise RuntimeError("Packet 055A production requires the approved CUDA runtime")
    return result


def build_bundle(root: Path, driver: Any, split: str):
    adoption = load_json(root / SOURCE_PATHS["packet049_adoption"])
    cache_index = driver.build_cache_index(adoption, split=split)
    for dataset in DATASETS:
        for condition in ROBUSTNESS_CONDITIONS:
            driver.load_condition_manifest(root, dataset, condition, split=split)
    return driver.PreflightBundle(
        contexts=(),
        cache_index=cache_index,
        artifact_hashes={"packet049_adoption": EXPECTED_HASHES["packet049_adoption"]},
        runtime=runtime_record(root),
        split=split,
        test_contract_sha256=None,
    )


def frozen_source_paths(root: Path, contexts: Sequence[AlignmentContext]) -> list[Path]:
    paths = [root / relative for relative in SOURCE_PATHS.values()]
    for context in contexts:
        paths.extend(
            root / relative
            for relative in (
                context.config_path,
                context.checkpoint_path,
                context.validation_predictions_path,
                context.test_predictions_path,
            )
        )
    return paths


def preflight(root: Path) -> dict[str, Any]:
    root = root.resolve()
    activate_project_imports(root)
    observed = {}
    for name, relative in SOURCE_PATHS.items():
        path = require_hash(root, relative, EXPECTED_HASHES[name])
        observed[name] = artifact(root, path)
    driver = import_packet049(root)
    if tuple(driver.CONDITIONS) != ROBUSTNESS_CONDITIONS:
        raise ValueError("Packet 049 condition roster changed")
    contexts = enumerate_contexts(root)
    for context in contexts:
        require_hash(root, context.config_path, context.config_sha256)
        require_hash(root, context.checkpoint_path, context.checkpoint_sha256)
        require_hash(root, context.validation_predictions_path, context.validation_predictions_sha256)
        require_hash(root, context.test_predictions_path, context.test_predictions_sha256)
    bundles = {split: build_bundle(root, driver, split) for split in SPLITS}
    adoption = load_json(root / SOURCE_PATHS["packet049_adoption"])
    total_gate = adoption.get("total_gate") or {}
    if (total_gate.get("complete"), total_gate.get("required"), total_gate.get("passed")) != (102, 102, True):
        raise ValueError("Packet 049 cache adoption gate is not 102/102 PASS")
    snapshot = {
        str(path.relative_to(root).as_posix()): sha256_file(path)
        for path in frozen_source_paths(root, contexts)
    }
    payload = {
        "schema": {"name": "packet055a_preflight", "version": 1},
        "status": "PASS",
        "created_at": utc_now(),
        "authority": artifact(root, root / AUTHORITY_RELATIVE),
        "sources": observed,
        "model_contexts": len(contexts),
        "datasets": list(DATASETS),
        "seeds": [17, 23, 42],
        "lambdas": [0.0, 0.01, 0.1, 0.3, 1.0],
        "robustness_conditions": list(ROBUSTNESS_CONDITIONS),
        "utilisation_conditions": list(UTILISATION_CONDITIONS),
        "expected_robustness_cells": 1890,
        "expected_utilisation_cells": 1440,
        "cache_resources": 102,
        "runtime": bundles["validation"].runtime,
        "frozen_source_snapshot": snapshot,
        "safety": {
            "training": False,
            "embedding_generation": False,
            "threshold_fitting": False,
            "temperature_fitting": False,
            "packet056_started": False,
        },
    }
    target = root / RESULT_ROOT_RELATIVE / "preflight" / "packet055a_preflight.json"
    atomic_json(target, payload)
    return payload


def prediction_values(dataset: str, logits: torch.Tensor, threshold: float | None):
    if dataset == "mmimdb":
        probabilities = torch.sigmoid(logits)
        predictions = probabilities.ge(float(threshold)).to(torch.int64)
    else:
        probabilities = torch.softmax(logits, dim=1)
        predictions = probabilities.argmax(dim=1)
    return probabilities, predictions


def frame_array(frame: pd.DataFrame, column: str, dtype: str) -> np.ndarray:
    return np.asarray(frame[column].tolist(), dtype=dtype)


def clean_equivalence_record(
    root: Path,
    driver: Any,
    context: AlignmentContext,
    split: str,
    sample_ids: Sequence[str],
    targets: torch.Tensor,
    logits: torch.Tensor,
) -> dict[str, Any]:
    prediction_relative = (
        context.validation_predictions_path if split == "validation" else context.test_predictions_path
    )
    prediction_sha = (
        context.validation_predictions_sha256 if split == "validation" else context.test_predictions_sha256
    )
    prediction_path = require_hash(root, prediction_relative, prediction_sha)
    frame = pd.read_parquet(prediction_path)
    probabilities, predictions = prediction_values(context.dataset, logits, context.threshold)
    metric = driver.evaluate_logits(
        context.dataset, logits, targets, sample_ids, context.threshold, split=split
    )
    target_values = targets.cpu().numpy().tolist()
    frozen_target = frame_array(frame, "target", "float32" if context.dataset == "mmimdb" else "int64").tolist()
    frozen = {
        "sample_ids": frame["sample_id"].astype(str).tolist(),
        "targets": frozen_target,
        "logits": frame_array(frame, "logits", "float32").tolist(),
        "probabilities": frame_array(frame, "probabilities", "float32").tolist(),
        "predictions": frame_array(frame, "prediction", "int64").tolist(),
        "threshold": context.threshold,
        "primary_metric_name": metric.primary_metric_name,
        "primary_metric": float(context.raw[f"{split}_metric"]["primary_metric"]),
    }
    reproduced = {
        "sample_ids": list(sample_ids),
        "targets": target_values,
        "logits": logits.cpu().numpy().astype("float32", copy=False).tolist(),
        "probabilities": probabilities.cpu().numpy().astype("float32", copy=False).tolist(),
        "predictions": predictions.cpu().numpy().astype("int64", copy=False).tolist(),
        "threshold": context.threshold,
        "primary_metric_name": metric.primary_metric_name,
        "primary_metric": float(metric.metrics[metric.primary_metric_name]),
    }
    comparison = compare_clean_inference(frozen, reproduced)
    payload = {
        "schema": {"name": "packet055a_clean_equivalence", "version": 1},
        "state": "complete" if comparison["passed"] else "failed",
        "created_at": utc_now(),
        "model_identity": context.identity_string,
        "run_id": context.run_id,
        "dataset": context.dataset,
        "seed": context.seed,
        "alignment_lambda": context.alignment_lambda,
        "split": split,
        "sample_count": len(sample_ids),
        "checkpoint": {"path": context.checkpoint_path, "sha256": context.checkpoint_sha256},
        "source_predictions": artifact(root, prediction_path),
        "threshold": context.threshold,
        "comparison": comparison,
        "safety": {"trained": False, "fitted": False, "embeddings_regenerated": False},
    }
    path = root / TABLE_ROOT_RELATIVE / split / "clean_equivalence" / f"{context_slug(context)}.json"
    atomic_json(path, payload)
    if not comparison["passed"]:
        raise RuntimeError(f"clean equivalence failed closed: {context.identity_string} {split} {comparison['reasons']}")
    return payload


def contribution_identity(driver: Any, contribution: Any, context: AlignmentContext, label_count: int):
    from robust_mm.data.schema import TaskTargetKind

    kind = TaskTargetKind.MULTILABEL if context.dataset == "mmimdb" else TaskTargetKind.MULTICLASS
    threshold_identity = None
    if context.dataset == "mmimdb":
        threshold_identity = driver.canonical_sha256(
            {"dataset": context.dataset, "run_id": context.run_id, "threshold": context.threshold, "checkpoint": context.checkpoint_sha256}
        )
    return contribution.ContributionDiagnosticIdentity(
        target_kind=kind,
        label_count=label_count,
        checkpoint_identity=context.checkpoint_sha256,
        threshold=context.threshold,
        threshold_identity=threshold_identity,
        temperature_identity=f"checkpoint:{context.checkpoint_sha256}:no-temperature",
    )


def infer_removed(
    model: torch.nn.Module,
    tensors: Any,
    *,
    modality: str,
    identity: Any,
    contribution: Any,
    device: torch.device,
) -> torch.Tensor:
    outputs = []
    with torch.inference_mode():
        for start in range(0, tensors.image.shape[0], BATCH_SIZE):
            stop = min(start + BATCH_SIZE, tensors.image.shape[0])
            removed = contribution.remove_modality(
                tensors.image[start:stop],
                tensors.text[start:stop],
                tensors.availability[start:stop],
                modality=modality,
                identity=identity,
            )
            output = model(
                removed.image.to(device, non_blocking=True),
                removed.text.to(device, non_blocking=True),
                availability_mask=removed.availability_mask.to(device, non_blocking=True),
            )
            outputs.append(output.logits.detach().cpu())
    result = torch.cat(outputs)
    if not torch.isfinite(result).all().item():
        raise ValueError("removed-modality inference emitted non-finite logits")
    return result


def robustness_cell_path(root: Path, split: str, context: AlignmentContext, condition: str) -> Path:
    return root / RESULT_ROOT_RELATIVE / split / "robustness" / context.dataset / condition / context_slug(context) / "cell.json"


def utilisation_cell_path(root: Path, split: str, context: AlignmentContext, condition: str) -> Path:
    return root / RESULT_ROOT_RELATIVE / split / "utilisation" / context.dataset / condition / context_slug(context) / "cell.json"


def complete_cell_is_valid(root: Path, path: Path, identity: str) -> bool:
    if not path.is_file():
        return False
    payload = load_json(path)
    if payload.get("state") != "complete" or payload.get("cell_identity") != identity:
        return False
    for record in payload.get("artifacts", []):
        artifact_path = root / str(record.get("path"))
        if not artifact_path.is_file() or sha256_file(artifact_path) != record.get("sha256"):
            return False
    return True


def write_robustness_cell(
    root: Path,
    driver: Any,
    context: AlignmentContext,
    split: str,
    condition: str,
    manifest_sha: str,
    sample_ids: Sequence[str],
    targets: torch.Tensor,
    logits: torch.Tensor,
    image_entry: Any,
    text_entry: Any,
) -> dict[str, Any]:
    identity = driver.canonical_sha256(
        {
            "schema": "packet055a_robustness_cell",
            "version": 1,
            "model_identity": context.identity_string,
            "checkpoint": context.checkpoint_sha256,
            "split": split,
            "condition": condition,
            "condition_manifest_sha256": manifest_sha,
            "image_cache_key": image_entry.cache_key,
            "text_cache_key": text_entry.cache_key,
            "threshold": context.threshold,
        }
    )
    result_path = robustness_cell_path(root, split, context, condition)
    if complete_cell_is_valid(root, result_path, identity):
        return load_json(result_path)
    metric = driver.evaluate_logits(context.dataset, logits, targets, sample_ids, context.threshold, split=split)
    probabilities, predictions = prediction_values(context.dataset, logits, context.threshold)
    predictions_path = result_path.with_name("predictions.parquet")
    frame = pd.DataFrame(
        {
            "sample_id": list(sample_ids),
            "dataset": context.dataset,
            "split": split,
            "seed": context.seed,
            "alignment_lambda": context.alignment_lambda,
            "condition": condition,
            "logits": list(logits.numpy()),
            "probabilities": list(probabilities.numpy()),
            "prediction": list(predictions.numpy()),
            "target": list(targets.numpy()),
        }
    )
    atomic_parquet(predictions_path, frame)
    payload = {
        "schema": {"name": "packet055a_robustness_cell", "version": 1},
        "state": "complete",
        "cell_identity": identity,
        "created_at": utc_now(),
        "model_identity": context.identity_string,
        "dataset": context.dataset,
        "seed": context.seed,
        "alignment_lambda": context.alignment_lambda,
        "run_id": context.run_id,
        "split": split,
        "condition": condition,
        "sample_count": len(sample_ids),
        "ordered_sample_id_sha256": driver.canonical_sha256(list(sample_ids)),
        "checkpoint": {"path": context.checkpoint_path, "sha256": context.checkpoint_sha256},
        "config": {"path": context.config_path, "sha256": context.config_sha256},
        "threshold": context.threshold,
        "condition_manifest_sha256": manifest_sha,
        "image_cache_key": image_entry.cache_key,
        "text_cache_key": text_entry.cache_key,
        "primary_metric_name": metric.primary_metric_name,
        "primary_value": float(metric.metrics[metric.primary_metric_name]),
        "metrics": {key: float(value) for key, value in metric.metrics.items()},
        "artifacts": [artifact(root, predictions_path)],
        "safety": {"trained": False, "fitted": False, "embeddings_regenerated": False},
    }
    atomic_json(result_path, payload)
    return payload


def write_utilisation_cell(
    root: Path,
    driver: Any,
    contribution: Any,
    context: AlignmentContext,
    split: str,
    analysis_condition: str,
    source_condition: str,
    manifest_sha: str,
    sample_ids: Sequence[str],
    targets: torch.Tensor,
    tensors: Any,
    full_logits: torch.Tensor,
    model: torch.nn.Module,
    image_entry: Any,
    text_entry: Any,
    device: torch.device,
) -> dict[str, Any]:
    identity_record = contribution_identity(driver, contribution, context, int(full_logits.shape[1]))
    identity = driver.canonical_sha256(
        {
            "schema": "packet055a_utilisation_cell",
            "version": 1,
            "model_identity": context.identity_string,
            "checkpoint": context.checkpoint_sha256,
            "split": split,
            "analysis_condition": analysis_condition,
            "source_condition": source_condition,
            "condition_manifest_sha256": manifest_sha,
            "image_cache_key": image_entry.cache_key,
            "text_cache_key": text_entry.cache_key,
            "diagnostic_identity": identity_record.fingerprint_sha256,
        }
    )
    result_path = utilisation_cell_path(root, split, context, analysis_condition)
    if complete_cell_is_valid(root, result_path, identity):
        return load_json(result_path)
    if not bool(tensors.availability.all().item()):
        raise ValueError("utilisation requires a both-present starting condition")
    without_image = infer_removed(
        model, tensors, modality="image", identity=identity_record, contribution=contribution, device=device
    )
    without_text = infer_removed(
        model, tensors, modality="text", identity=identity_record, contribution=contribution, device=device
    )
    full_metric = driver.evaluate_logits(context.dataset, full_logits, targets, sample_ids, context.threshold, split=split)
    image_metric = driver.evaluate_logits(context.dataset, without_image, targets, sample_ids, context.threshold, split=split)
    text_metric = driver.evaluate_logits(context.dataset, without_text, targets, sample_ids, context.threshold, split=split)
    metric_name = full_metric.primary_metric_name
    full_value = float(full_metric.metrics[metric_name])
    image_value = float(image_metric.metrics[image_metric.primary_metric_name])
    text_value = float(text_metric.metrics[text_metric.primary_metric_name])
    signed = contribution.compute_signed_contributions(full_value, image_value, text_value)
    image_loss = contribution.sample_loss_contribution(full_logits, without_image, targets, target_kind=identity_record.target_kind)
    text_loss = contribution.sample_loss_contribution(full_logits, without_text, targets, target_kind=identity_record.target_kind)
    image_change = contribution.prediction_change(full_logits, without_image, identity=identity_record)
    text_change = contribution.prediction_change(full_logits, without_text, identity=identity_record)
    sample_path = result_path.with_name("sample_diagnostics.parquet")
    sample_frame = pd.DataFrame(
        {
            "sample_id": list(sample_ids),
            "full_loss": image_loss.full_loss.numpy(),
            "image_loss_contribution": image_loss.delta.numpy(),
            "text_loss_contribution": text_loss.delta.numpy(),
            "image_prediction_change": np.asarray(image_change.per_sample),
            "text_prediction_change": np.asarray(text_change.per_sample),
        }
    )
    numeric = sample_frame.drop(columns=["sample_id"]).to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or sample_frame["sample_id"].duplicated().any():
        raise ValueError("utilisation sample diagnostics are invalid")
    atomic_parquet(sample_path, sample_frame)
    payload = {
        "schema": {"name": "packet055a_utilisation_cell", "version": 1},
        "state": "complete",
        "cell_identity": identity,
        "created_at": utc_now(),
        "model_identity": context.identity_string,
        "dataset": context.dataset,
        "seed": context.seed,
        "alignment_lambda": context.alignment_lambda,
        "run_id": context.run_id,
        "split": split,
        "condition": analysis_condition,
        "source_condition": source_condition,
        "sample_count": len(sample_ids),
        "ordered_sample_id_sha256": driver.canonical_sha256(list(sample_ids)),
        "checkpoint": {"path": context.checkpoint_path, "sha256": context.checkpoint_sha256},
        "config": {"path": context.config_path, "sha256": context.config_sha256},
        "threshold": context.threshold,
        "condition_manifest_sha256": manifest_sha,
        "image_cache_key": image_entry.cache_key,
        "text_cache_key": text_entry.cache_key,
        "diagnostic_identity_sha256": identity_record.fingerprint_sha256,
        "epsilon": contribution.UTILIZATION_EPSILON,
        "primary_metric_name": metric_name,
        "full_metric": full_value,
        "without_image_metric": image_value,
        "without_text_metric": text_value,
        "c_image": float(signed.image),
        "c_text": float(signed.text),
        "utilization_u": float(signed.utilization),
        "image_loss_contribution_mean": float(image_loss.delta.mean()),
        "text_loss_contribution_mean": float(text_loss.delta.mean()),
        "image_prediction_change": float(image_change.aggregate),
        "text_prediction_change": float(text_change.aggregate),
        "artifacts": [artifact(root, sample_path)],
        "safety": {"trained": False, "fitted": False, "embeddings_regenerated": False},
    }
    atomic_json(result_path, payload)
    return payload


def analysis_condition(source_condition: str) -> str:
    return source_condition.replace("truncation_", "prefix_retention_")


def run_split(root: Path, split: str, *, only_dataset: str | None = None, smoke: bool = False) -> dict[str, Any]:
    if split not in SPLITS:
        raise ValueError(split)
    preflight(root)
    driver = import_packet049(root)
    from robust_mm.evaluation import contribution

    contexts = enumerate_contexts(root)
    bundle = build_bundle(root, driver, split)
    if split == "test":
        contract_path = root / TABLE_ROOT_RELATIVE / "validation" / "packet055a_test_phase_contract.json"
        if not contract_path.is_file() or load_json(contract_path).get("state") != "frozen":
            raise RuntimeError("held-out test is blocked until validation is complete and frozen")
    device = torch.device("cuda:0")
    dataset_order = (only_dataset,) if only_dataset else DATASETS
    robust_created = util_created = 0
    for dataset in dataset_order:
        dataset_contexts = [context for context in contexts if context.dataset == dataset]
        if smoke:
            dataset_contexts = [
                context for context in dataset_contexts if context.seed == 17 and context.alignment_lambda == 0.0
            ]
            source_conditions = ("clean", "gaussian_noise_mild")
        else:
            source_conditions = ROBUSTNESS_CONDITIONS
        models = []
        for context in dataset_contexts:
            model = driver.build_evaluation_model(root, to_packet049_context(driver, context)).to(device).eval()
            if any(parameter.requires_grad and parameter.grad is not None for parameter in model.parameters()):
                raise RuntimeError("evaluation model unexpectedly has gradients")
            models.append((context, model))
        try:
            for position, condition in enumerate(source_conditions, 1):
                manifest, manifest_sha, sample_ids, targets, tensors, image_entry, text_entry = driver._condition_inputs(
                    root, bundle, dataset, condition
                )
                for context, model in models:
                    logits = driver.infer_logits(model, tensors, device=device, batch_size=BATCH_SIZE)
                    if condition == "clean":
                        clean_equivalence_record(root, driver, context, split, sample_ids, targets, logits)
                    write_robustness_cell(
                        root, driver, context, split, condition, manifest_sha, sample_ids, targets, logits, image_entry, text_entry
                    )
                    robust_created += 1
                    if condition in {
                        "clean",
                        "gaussian_noise_mild",
                        "gaussian_noise_medium",
                        "gaussian_noise_severe",
                        "gaussian_blur_mild",
                        "gaussian_blur_medium",
                        "gaussian_blur_severe",
                        "jpeg_mild",
                        "jpeg_medium",
                        "jpeg_severe",
                        "token_deletion_mild",
                        "token_deletion_medium",
                        "token_deletion_severe",
                        "truncation_mild",
                        "truncation_medium",
                        "truncation_severe",
                    }:
                        write_utilisation_cell(
                            root,
                            driver,
                            contribution,
                            context,
                            split,
                            analysis_condition(condition),
                            condition,
                            manifest_sha,
                            sample_ids,
                            targets,
                            tensors,
                            logits,
                            model,
                            image_entry,
                            text_entry,
                            device,
                        )
                        util_created += 1
                del tensors, targets
                gc.collect()
                torch.cuda.empty_cache()
                print(
                    f"PACKET055A {split} dataset={dataset} condition={position}/{len(source_conditions)} "
                    f"robustness={robust_created} utilisation={util_created}",
                    flush=True,
                )
        finally:
            for _, model in models:
                del model
            models.clear()
            driver.release_memory()
    summary = aggregate_split(root, split, partial=smoke or only_dataset is not None)
    return summary


def load_cells(root: Path, split: str, category: str) -> list[dict[str, Any]]:
    base = root / RESULT_ROOT_RELATIVE / split / category
    rows = []
    for path in sorted(base.rglob("cell.json")) if base.is_dir() else ():
        row = load_json(path)
        if row.get("state") == "complete" and row.get("split") == split:
            rows.append(row)
    return rows


def aggregate_split(root: Path, split: str, *, partial: bool = False) -> dict[str, Any]:
    from robust_mm.evaluation.robustness import ConditionMetric, summarize_robustness

    contexts = enumerate_contexts(root)
    robust = load_cells(root, split, "robustness")
    utilisation = load_cells(root, split, "utilisation")
    robust_rows = [
        {
            "model_identity": row["model_identity"],
            "split": split,
            "dataset": row["dataset"],
            "seed": row["seed"],
            "alignment_lambda": row["alignment_lambda"],
            "condition": row["condition"],
            "primary_metric_name": row["primary_metric_name"],
            "primary_value": row["primary_value"],
            "cell_identity": row["cell_identity"],
            "state": row["state"],
        }
        for row in robust
    ]
    util_rows = [
        {
            "model_identity": row["model_identity"],
            "split": split,
            "dataset": row["dataset"],
            "seed": row["seed"],
            "alignment_lambda": row["alignment_lambda"],
            "condition": row["condition"],
            "full_metric": row["full_metric"],
            "without_image_metric": row["without_image_metric"],
            "without_text_metric": row["without_text_metric"],
            "c_image": row["c_image"],
            "c_text": row["c_text"],
            "utilization_u": row["utilization_u"],
            "cell_identity": row["cell_identity"],
            "state": row["state"],
        }
        for row in utilisation
    ]
    table_root = root / TABLE_ROOT_RELATIVE / split
    atomic_parquet(table_root / "robustness_cell_metrics.parquet", pd.DataFrame(robust_rows))
    atomic_parquet(table_root / "utilisation_cell_metrics.parquet", pd.DataFrame(util_rows))
    robustness_summaries = []
    for context in contexts:
        rows = [row for row in robust_rows if row["model_identity"] == context.identity_string]
        if len(rows) != len(ROBUSTNESS_CONDITIONS):
            if partial:
                continue
            raise ValueError(f"incomplete robustness context: {context.identity_string}")
        summary = summarize_robustness(
            ConditionMetric(
                dataset_id=context.dataset,
                model_id=f"alignment_lambda_{context.alignment_lambda:g}",
                training_regime="packet054_alignment",
                seed=context.seed,
                condition_id=row["condition"],
                task_score=float(row["primary_value"]),
                metric_name=row["primary_metric_name"],
            )
            for row in sorted(rows, key=lambda item: ROBUSTNESS_CONDITIONS.index(item["condition"]))
        )
        record = asdict(summary)
        record.update(model_identity=context.identity_string, alignment_lambda=context.alignment_lambda)
        robustness_summaries.append(record)
    utilisation_summaries = []
    for context in contexts:
        rows = [row for row in util_rows if row["model_identity"] == context.identity_string]
        if len(rows) != len(UTILISATION_CONDITIONS):
            if partial:
                continue
            raise ValueError(f"incomplete utilisation context: {context.identity_string}")
        mapping = {row["condition"]: float(row["utilization_u"]) for row in rows}
        record = compute_h3_utilisation(mapping)
        record.update(
            model_identity=context.identity_string,
            dataset=context.dataset,
            seed=context.seed,
            alignment_lambda=context.alignment_lambda,
        )
        utilisation_summaries.append(record)
    atomic_json(
        table_root / "robustness_summaries.json",
        {"split": split, "context_count": len(robustness_summaries), "summaries": robustness_summaries},
    )
    atomic_json(
        table_root / "utilisation_summaries.json",
        {"split": split, "context_count": len(utilisation_summaries), "summaries": utilisation_summaries},
    )
    complete = len(robust) == 945 and len(utilisation) == 720
    summary = {
        "schema": {"name": "packet055a_split_summary", "version": 1},
        "status": "complete" if complete else "running",
        "split": split,
        "completed_robustness_cells": len(robust),
        "expected_robustness_cells": 945,
        "completed_utilisation_cells": len(utilisation),
        "expected_utilisation_cells": 720,
        "clean_equivalence_records": len(list((table_root / "clean_equivalence").glob("*.json"))),
        "robustness_context_summaries": len(robustness_summaries),
        "utilisation_context_summaries": len(utilisation_summaries),
        "updated_at": utc_now(),
        "safety": {"trained": False, "fitted": False, "embeddings_regenerated": False},
    }
    atomic_json(root / RESULT_ROOT_RELATIVE / f"packet055a_{split}_summary.json", summary)
    return summary


def freeze_test_contract(root: Path) -> dict[str, Any]:
    validation = aggregate_split(root, "validation")
    if validation["status"] != "complete":
        raise RuntimeError("validation is incomplete")
    contexts = enumerate_contexts(root)
    equivalence = list((root / TABLE_ROOT_RELATIVE / "validation" / "clean_equivalence").glob("*.json"))
    if len(equivalence) != 45 or any(load_json(path).get("state") != "complete" for path in equivalence):
        raise RuntimeError("validation clean equivalence gate is incomplete")
    payload = {
        "schema": {"name": "packet055a_test_phase_contract", "version": 1},
        "state": "frozen",
        "created_at": utc_now(),
        "validation_summary": artifact(root, root / RESULT_ROOT_RELATIVE / "packet055a_validation_summary.json"),
        "model_identities": [context.identity_string for context in contexts],
        "checkpoints": {context.identity_string: context.checkpoint_sha256 for context in contexts},
        "thresholds": {context.identity_string: context.threshold for context in contexts},
        "robustness_conditions": list(ROBUSTNESS_CONDITIONS),
        "utilisation_conditions": list(UTILISATION_CONDITIONS),
        "h3_severe_conditions": list(H3_SEVERE_CONDITIONS),
        "epsilon": 1e-8,
        "test_cannot_change_contract": True,
    }
    payload["contract_sha256"] = canonical_sha(payload)
    path = root / TABLE_ROOT_RELATIVE / "validation" / "packet055a_test_phase_contract.json"
    atomic_json(path, payload)
    return payload


def final_audit(root: Path) -> dict[str, Any]:
    validation = aggregate_split(root, "validation")
    test = aggregate_split(root, "test")
    contexts = enumerate_contexts(root)
    robust = load_cells(root, "validation", "robustness") + load_cells(root, "test", "robustness")
    utilisation = load_cells(root, "validation", "utilisation") + load_cells(root, "test", "utilisation")
    coverage = audit_cell_coverage(
        [context.identity_string for context in contexts], robust, utilisation
    )
    equivalence_paths = list((root / TABLE_ROOT_RELATIVE / "validation" / "clean_equivalence").glob("*.json")) + list(
        (root / TABLE_ROOT_RELATIVE / "test" / "clean_equivalence").glob("*.json")
    )
    if len(equivalence_paths) != 90 or any(load_json(path).get("state") != "complete" for path in equivalence_paths):
        raise RuntimeError("clean equivalence audit is not 90/90")
    preflight_payload = load_json(root / RESULT_ROOT_RELATIVE / "preflight" / "packet055a_preflight.json")
    for relative, expected in preflight_payload["frozen_source_snapshot"].items():
        path = root / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"upstream source changed during Packet 055A: {relative}")
    mm_rows = [row for row in utilisation if row["dataset"] == "mmimdb"]
    mm_path = root / TABLE_ROOT_RELATIVE / "mmimdb_matched_diagnostic_evidence.parquet"
    atomic_parquet(mm_path, pd.DataFrame(mm_rows))
    summary = {
        "schema": {"name": "packet055a_final_summary", "version": 1},
        "status": "COMPLETE",
        "created_at": utc_now(),
        "model_contexts": 45,
        "clean_equivalence_records": 90,
        "robustness_cells": coverage["robustness_cells"],
        "utilisation_cells": coverage["utilisation_cells"],
        "validation": validation,
        "test": test,
        "mmimdb_diagnostic": artifact(root, mm_path),
        "remaining_blockers": [],
        "safety": {
            "training_steps": 0,
            "optimizer_steps": 0,
            "embedding_generation": 0,
            "threshold_refits": 0,
            "temperature_refits": 0,
            "packet049_to_055_modified": False,
            "packet056_started": False,
        },
    }
    summary_path = root / TABLE_ROOT_RELATIVE / "packet055a_final_summary.json"
    atomic_json(summary_path, summary)
    audit = {
        "schema": {"name": "packet055a_integrity_audit", "version": 1},
        "status": "PASS",
        "coverage": coverage,
        "clean_equivalence": {"complete": 90, "required": 90, "passed": True},
        "source_snapshot_unchanged": True,
        "summary": artifact(root, summary_path),
        "remaining_blockers": [],
    }
    audit_path = root / TABLE_ROOT_RELATIVE / "packet055a_integrity_audit.json"
    atomic_json(audit_path, audit)
    manifest_rows = []
    for base in (root / RESULT_ROOT_RELATIVE, root / TABLE_ROOT_RELATIVE):
        for path in sorted(base.rglob("*")):
            if path.is_file() and ".tmp." not in path.name:
                manifest_rows.append(artifact(root, path))
    manifest_path = root / TABLE_ROOT_RELATIVE / "packet055a_artifact_manifest.json"
    atomic_json(
        manifest_path,
        {"schema": {"name": "packet055a_artifact_manifest", "version": 1}, "artifacts": manifest_rows},
    )
    return {"summary": summary, "audit": audit, "manifest": artifact(root, manifest_path)}


def run_smoke(root: Path) -> dict[str, Any]:
    smoke_rows = []
    for dataset in DATASETS:
        result = run_split(root, "validation", only_dataset=dataset, smoke=True)
        smoke_rows.append({"dataset": dataset, "result": result})
    payload = {
        "schema": {"name": "packet055a_smoke", "version": 1},
        "status": "PASS",
        "created_at": utc_now(),
        "datasets": smoke_rows,
        "trained": False,
        "optimizer_steps": 0,
        "embeddings_regenerated": False,
    }
    atomic_json(root / RESULT_ROOT_RELATIVE / "packet055a_smoke_report.json", payload)
    return payload


def execute_all(root: Path) -> int:
    preflight(root)
    smoke_path = root / RESULT_ROOT_RELATIVE / "packet055a_smoke_report.json"
    if not smoke_path.is_file():
        run_smoke(root)
    run_split(root, "validation")
    freeze_test_contract(root)
    run_split(root, "test")
    final_audit(root)
    print("PACKET 055A: COMPLETE", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("preflight", "smoke", "run-validation", "run-test", "audit", "all"))
    parser.add_argument("--project-root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.project_root.resolve()
    if args.command == "preflight":
        print(json.dumps(preflight(root), indent=2, sort_keys=True))
        return 0
    if args.command == "smoke":
        print(json.dumps(run_smoke(root), indent=2, sort_keys=True))
        return 0
    if args.command == "run-validation":
        run_split(root, "validation")
        freeze_test_contract(root)
        return 0
    if args.command == "run-test":
        run_split(root, "test")
        return 0
    if args.command == "audit":
        print(json.dumps(final_audit(root), indent=2, sort_keys=True))
        return 0
    return execute_all(root)


if __name__ == "__main__":
    raise SystemExit(main())
