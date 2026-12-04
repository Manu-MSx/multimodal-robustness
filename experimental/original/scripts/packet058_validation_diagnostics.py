"""Packet 058 validation-only adaptive-gate diagnostic runner.

This thin runner reloads frozen Packet 057 validation-selected checkpoints and
applies the frozen Packet 049 validation interventions from cached embeddings.
It never opens held-out test inputs, runs an encoder, trains a model, or fits a
temperature/threshold.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from robust_mm.evaluation.gate_analysis import (
    CorrelationStatus,
    auxiliary_losses,
    condition_mean_weights,
    disagreement_asymmetry_relationships,
    gate_choice_agreement,
    reliability_weight_relationships,
    severity_metadata,
    spearman_result,
    validate_trace_frame,
)


ORIGINAL_AUTHORITY_SHA256 = "228d69e2ab712418389cf3a684993ba4a70a4d313b26e10ef68a4f4099f972cf"
AMENDED_AUTHORITY_SHA256 = "d7f338bd6e3c4d95cd32349a4ef0a5785b5d44b274d1cabb7720522909d46651"
FEATURE_SCHEMA_SHA256 = "a8a560d0b21ea4990ae8843fa5dd4b336cd96739618673e529483919976a569f"
PRODUCER_MANIFEST_SHA256 = "6525e06406e33cfd2cfa64d0856d5150b6fb1cb922b9ad0685e548f2f61111f0"
PACKET057_SOURCE_HASHES = {
    "results/adaptive_fusion/packet057_validation_freeze.json": "40cad3504687187f310c0e7784daa86925db54ea761184c5b166192fccafc884",
    "results/adaptive_fusion/packet057_production_summary.json": "81cf16595e7d0de77b5a74a995981b1d482100364deb09bad64738cbe7cd1c65",
    "results/adaptive_fusion/packet057_test_summary.json": "18a725e8b7b6ac8a23c0efae03e9aad9a317bd1faeafda5def73948763012068",
    "results/adaptive_fusion/packet057_final_integrity_audit.json": "71e6bf2a31ca745db2195a24f992f92aa4d8b3e5af747a66a4ae923a2ed18a3c",
}
PACKET049_ADOPTION_EXPECTED_SHA256 = "186c75d4e29d18bacd6709b763ce1ed182cf6ae77275488d19416739749bf625"
DATASETS = ("fashion", "mmimdb", "n24news")
REGIMES = ("clean", "modality_dropout", "robust_mixed_quality")
SEEDS = (17, 23, 42)
CONDITIONS = (
    "clean",
    "missing_image",
    "missing_text",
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
    "wrong_image",
    "wrong_text",
    "combined_medium",
)
SMOKE_CONDITIONS = (
    "clean",
    "missing_image",
    "gaussian_noise_mild",
    "gaussian_noise_medium",
    "gaussian_noise_severe",
)
OUTPUT_ROOT = Path("results/gate_diagnostics")


def canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def canonical_sha256(value: object) -> str:
    return sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical_bytes(payload) + b"\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return sha256(raw).hexdigest()


def atomic_parquet(path: Path, frame: pd.DataFrame) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256_file(path)


def _load_module(path: Path, name: str) -> ModuleType:
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module: {path}")
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def diagnostic_cell_identity(
    *,
    run_id: str,
    checkpoint_sha256: str,
    condition: str,
    condition_manifest_sha256: str,
    image_cache_key: str,
    text_cache_key: str,
) -> str:
    return canonical_sha256(
        {
            "schema": {"name": "packet058_diagnostic_cell_identity", "version": 1},
            "split": "validation",
            "run_id": run_id,
            "checkpoint_sha256": checkpoint_sha256,
            "condition": condition,
            "condition_manifest_sha256": condition_manifest_sha256,
            "image_cache_key": image_cache_key,
            "text_cache_key": text_cache_key,
            "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
            "producer_manifest_sha256": PRODUCER_MANIFEST_SHA256,
            "authority_sha256": AMENDED_AUTHORITY_SHA256,
        }
    )


def _condition_descriptor(condition: str) -> tuple[str, str | None, int | None]:
    metadata = severity_metadata(condition)
    if metadata is not None:
        return metadata.family, metadata.level, metadata.rank
    if condition == "clean":
        return "clean", None, None
    if condition.startswith("missing_"):
        return "missing", None, None
    if condition.startswith("wrong_"):
        return "semantic_conflict", None, None
    if condition == "combined_medium":
        return "combined", "medium", None
    raise ValueError(f"unknown Packet 049 condition: {condition}")


def trace_rows_from_batch(
    *,
    output: Any,
    targets: torch.Tensor,
    sample_ids: Sequence[str],
    context: Any,
    condition: str,
    checkpoint_sha256: str,
    feature_schema_sha256: str,
    producer_manifest_sha256: str,
    image_temperature: float,
    text_temperature: float,
) -> list[dict[str, object]]:
    if feature_schema_sha256 != FEATURE_SCHEMA_SHA256:
        raise ValueError("Packet 058 feature-schema identity differs")
    if producer_manifest_sha256 != PRODUCER_MANIFEST_SHA256:
        raise ValueError("Packet 058 producer-manifest identity differs")
    task_kind = "multilabel" if context.dataset == "mmimdb" else "multiclass"
    image_loss, text_loss = auxiliary_losses(
        task_kind,
        output.image_auxiliary_logits / float(image_temperature),
        output.text_auxiliary_logits / float(text_temperature),
        targets,
    )
    family, severity, rank = _condition_descriptor(condition)
    rows: list[dict[str, object]] = []
    image_predictions = torch.argmax(output.image_auxiliary_logits, dim=1) if task_kind == "multiclass" else None
    text_predictions = torch.argmax(output.text_auxiliary_logits, dim=1) if task_kind == "multiclass" else None
    for index, sample_id in enumerate(sample_ids):
        image_value = float(image_loss[index].detach().cpu())
        text_value = float(text_loss[index].detach().cpu())
        tied = image_value == text_value
        row: dict[str, object] = {
            "sample_id": str(sample_id),
            "dataset": str(context.dataset),
            "split": "validation",
            "regime": str(context.regime),
            "seed": int(context.seed),
            "condition": condition,
            "corruption_family": family,
            "severity": severity,
            "severity_rank": rank,
            "run_id": str(context.key),
            "checkpoint_sha256": checkpoint_sha256,
            "feature_schema_sha256": feature_schema_sha256,
            "producer_manifest_sha256": producer_manifest_sha256,
            "r_image": float(output.reliabilities[index, 0].detach().cpu()),
            "r_text": float(output.reliabilities[index, 1].detach().cpu()),
            "predictive_disagreement": float(output.predictive_disagreement[index].detach().cpu()),
            "m_image": bool(output.availability[index, 0].detach().cpu()),
            "m_text": bool(output.availability[index, 1].detach().cpu()),
            "gate_logit_image": float(output.gate_logits[index, 0].detach().cpu()),
            "gate_logit_text": float(output.gate_logits[index, 1].detach().cpu()),
            "alpha_image": float(output.alphas[index, 0].detach().cpu()),
            "alpha_text": float(output.alphas[index, 1].detach().cpu()),
            "image_loss": image_value,
            "text_loss": text_value,
            "lower_loss_modality": None if tied else ("image" if image_value < text_value else "text"),
            "loss_tie": tied,
        }
        if task_kind == "multiclass":
            target = int(targets[index].detach().cpu())
            row.update(
                image_auxiliary_prediction=int(image_predictions[index].detach().cpu()),
                text_auxiliary_prediction=int(text_predictions[index].detach().cpu()),
                image_auxiliary_correct=bool(image_predictions[index].detach().cpu() == target),
                text_auxiliary_correct=bool(text_predictions[index].detach().cpu() == target),
            )
        rows.append(row)
    return rows


def _source_snapshot(project_root: Path) -> dict[str, str]:
    authority = project_root / "thesis_task_packets_2026-08-30/packets/PACKET_058_implement_adaptive_gate_behavior_diagnostics.md"
    if sha256_file(authority) != AMENDED_AUTHORITY_SHA256:
        raise ValueError("amended Packet 058 authority SHA-256 differs")
    observed: dict[str, str] = {}
    for relative, expected in PACKET057_SOURCE_HASHES.items():
        path = project_root / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"frozen Packet 057 source differs: {relative}")
        observed[relative] = expected
    return observed


def _load_authorities(project_root: Path) -> tuple[ModuleType, ModuleType]:
    return (
        _load_module(project_root / "results/adaptive_fusion/packet057_production.py", "packet057_production_for_058"),
        _load_module(project_root / "results/stress_tests/packet049_validation_driver.py", "packet049_validation_for_058"),
    )


def _load_freeze(project_root: Path) -> tuple[dict[str, Any], str]:
    path = project_root / "results/adaptive_fusion/packet057_validation_freeze.json"
    digest = sha256_file(path)
    if digest != PACKET057_SOURCE_HASHES[path.relative_to(project_root).as_posix()]:
        raise ValueError("Packet 057 validation freeze identity differs")
    payload = json.loads(path.read_text("utf-8"))
    contexts = payload.get("contexts") or []
    keys = {(row["dataset"], row["regime"], int(row["seed"])) for row in contexts}
    expected = {(dataset, regime, seed) for dataset in DATASETS for regime in REGIMES for seed in SEEDS}
    if payload.get("state") != "VALIDATION_FREEZE_COMPLETE" or len(contexts) != 27 or keys != expected:
        raise ValueError("Packet 057 validation freeze coverage differs")
    return payload, digest


def _stress_bundle(project_root: Path, packet049: ModuleType) -> Any:
    adoption_path = project_root / "results/stress_tests/packet049_cache_adoption_summary.json"
    if sha256_file(adoption_path) != PACKET049_ADOPTION_EXPECTED_SHA256:
        raise ValueError("Packet 049 cache-adoption summary identity differs")
    adoption = json.loads(adoption_path.read_text("utf-8"))
    cache_index = packet049.build_cache_index(adoption, split="validation")
    if tuple(packet049.CONDITIONS) != CONDITIONS:
        raise ValueError("Packet 049 condition roster differs")
    for dataset in DATASETS:
        for condition in CONDITIONS:
            packet049.load_condition_manifest(project_root, dataset, condition, split="validation")
    return packet049.PreflightBundle(
        contexts=tuple(),
        cache_index=cache_index,
        artifact_hashes={"adoption": sha256_file(adoption_path)},
        runtime=packet049.runtime_record(project_root),
        split="validation",
        test_contract_sha256=None,
    )


def _context_bundle(project_root: Path, packet057: ModuleType, context: Any) -> dict[str, object]:
    from robust_mm.training.roles import load_training_role_manifest

    role_path = project_root / packet057.ROLE_PATHS[context.dataset]
    if sha256_file(role_path) != packet057.ROLE_HASHES[context.dataset]:
        raise ValueError("Packet 057 role-manifest identity differs")
    roles = load_training_role_manifest(role_path, expected_sha256=packet057.ROLE_HASHES[context.dataset])
    return {
        "producer_payload": packet057._producer_payload(project_root),
        "roles": roles,
    }


def _load_frozen_model(
    project_root: Path,
    packet057: ModuleType,
    context: Any,
    freeze_entry: Mapping[str, Any],
    device: torch.device,
) -> tuple[Any, dict[str, Any]]:
    bundle = _context_bundle(project_root, packet057, context)
    model, _ = packet057._build_model(project_root, context, bundle)
    checkpoint_path = project_root / str(freeze_entry["best_checkpoint_path"])
    if sha256_file(checkpoint_path) != freeze_entry["best_checkpoint_sha256"]:
        raise ValueError("Packet 057 best checkpoint identity differs")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    scientific_identity = checkpoint.get("scientific_identity", {})
    if scientific_identity.get("sha256") != freeze_entry["scientific_identity_sha256"]:
        raise ValueError("Packet 057 scientific identity differs")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device).eval(), dict(scientific_identity)


def _cell_directory(project_root: Path, context: Any, condition: str) -> Path:
    return project_root / OUTPUT_ROOT / "cells" / context.dataset / context.key / condition


def _compatible_cell(project_root: Path, result_path: Path, identity: str) -> bool:
    if not result_path.is_file():
        return False
    try:
        payload = json.loads(result_path.read_text("utf-8"))
        if payload.get("state") != "complete" or payload.get("cell_identity_sha256") != identity:
            return False
        for record in payload.get("artifacts") or []:
            path = project_root / str(record["path"])
            if not path.is_file() or sha256_file(path) != record["sha256"]:
                return False
        return True
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def _relationship_record(value: Any) -> dict[str, object]:
    row = asdict(value)
    if isinstance(row.get("status"), CorrelationStatus):
        row["status"] = row["status"].value
    elif hasattr(value, "status"):
        row["status"] = value.status.value
    return row


def single_relationship_record(
    values: Sequence[Any],
    frame: pd.DataFrame,
    *,
    relationship: str,
) -> dict[str, object]:
    """Serialize one stratum result, including an empty eligible population.

    Missing-modality conditions intentionally have no eligible rows for the
    unavailable modality (and no both-available rows for disagreement).  That
    is an undefined diagnostic population, not an execution error.
    """

    if len(values) > 1:
        raise ValueError("one diagnostic cell must contain exactly one stratum")
    if values:
        return _relationship_record(values[0])
    if frame.empty:
        raise ValueError("cannot identify an empty relationship without cell rows")
    first = frame.iloc[0]
    return {
        "dataset": str(first["dataset"]),
        "regime": str(first["regime"]),
        "seed": int(first["seed"]),
        "condition": str(first["condition"]),
        "n": 0,
        "rho": None,
        "status": CorrelationStatus.UNDEFINED_INSUFFICIENT_N.value,
        "undefined_reason": "no_eligible_observations",
        "relationship": relationship,
    }


def evaluate_cell(
    project_root: Path,
    *,
    packet049: ModuleType,
    stress_bundle: Any,
    context: Any,
    freeze_entry: Mapping[str, Any],
    model: Any,
    scientific_identity: Mapping[str, Any],
    condition: str,
    device: torch.device,
) -> dict[str, Any]:
    (
        _manifest,
        manifest_sha,
        sample_ids,
        targets,
        tensors,
        image_entry,
        text_entry,
    ) = packet049._condition_inputs(project_root, stress_bundle, context.dataset, condition)
    identity = diagnostic_cell_identity(
        run_id=context.key,
        checkpoint_sha256=str(freeze_entry["best_checkpoint_sha256"]),
        condition=condition,
        condition_manifest_sha256=manifest_sha,
        image_cache_key=image_entry.cache_key,
        text_cache_key=text_entry.cache_key,
    )
    directory = _cell_directory(project_root, context, condition)
    result_path = directory / "cell.json"
    if _compatible_cell(project_root, result_path, identity):
        return json.loads(result_path.read_text("utf-8"))
    if result_path.exists():
        raise ValueError(f"incompatible Packet 058 cell exists: {result_path}")

    rows: list[dict[str, object]] = []
    task_logits: list[torch.Tensor] = []
    batch_size = 256
    with torch.inference_mode():
        for start in range(0, len(sample_ids), batch_size):
            stop = min(start + batch_size, len(sample_ids))
            image = tensors.image[start:stop].to(device=device, dtype=torch.float32)
            text = tensors.text[start:stop].to(device=device, dtype=torch.float32)
            availability = tensors.availability[start:stop].to(device=device, dtype=torch.bool)
            target_batch = targets[start:stop].to(device)
            output = model(image, text, availability_mask=availability)
            task_logits.append(output.logits.detach().cpu())
            rows.extend(
                trace_rows_from_batch(
                    output=output,
                    targets=target_batch,
                    sample_ids=sample_ids[start:stop],
                    context=context,
                    condition=condition,
                    checkpoint_sha256=str(freeze_entry["best_checkpoint_sha256"]),
                    feature_schema_sha256=FEATURE_SCHEMA_SHA256,
                    producer_manifest_sha256=PRODUCER_MANIFEST_SHA256,
                    image_temperature=float(model.image_temperature.temperature),
                    text_temperature=float(model.text_temperature.temperature),
                )
            )
    frame = validate_trace_frame(pd.DataFrame(rows))
    logits = torch.cat(task_logits, dim=0)
    if not torch.isfinite(logits).all().item():
        raise ValueError("Packet 058 task logits contain non-finite values")

    image_rel = single_relationship_record(
        reliability_weight_relationships(frame, modality="image"),
        frame,
        relationship="r_image_vs_alpha_image",
    )
    text_rel = single_relationship_record(
        reliability_weight_relationships(frame, modality="text"),
        frame,
        relationship="r_text_vs_alpha_text",
    )
    disagreement = single_relationship_record(
        disagreement_asymmetry_relationships(frame),
        frame,
        relationship="predictive_disagreement_vs_gate_asymmetry",
    )
    gate_choice = gate_choice_agreement(frame)
    means = condition_mean_weights(frame).iloc[0].to_dict()
    trace_path = directory / "diagnostic_trace.parquet"
    trace_sha = atomic_parquet(trace_path, frame)
    metric = packet049.evaluate_logits(
        context.dataset,
        logits,
        targets,
        sample_ids,
        freeze_entry.get("mmimdb_validation_threshold"),
        split="validation",
    )
    discrepancy = None
    equivalence_pass = None
    if condition == "clean":
        discrepancy = abs(float(metric.metrics[metric.primary_metric_name]) - float(freeze_entry["validation_primary_macro_f1"]))
        equivalence_pass = discrepancy <= 1e-8
        if not equivalence_pass:
            raise ValueError(f"clean-equivalence failed for {context.key}: {discrepancy}")
    payload: dict[str, Any] = {
        "schema": {"name": "packet058_diagnostic_cell", "version": 1},
        "state": "complete",
        "cell_identity_sha256": identity,
        "dataset": context.dataset,
        "regime": context.regime,
        "seed": context.seed,
        "run_id": context.key,
        "condition": condition,
        "split": "validation",
        "sample_count": len(sample_ids),
        "best_checkpoint_path": freeze_entry["best_checkpoint_path"],
        "best_checkpoint_sha256": freeze_entry["best_checkpoint_sha256"],
        "scientific_identity_sha256": freeze_entry["scientific_identity_sha256"],
        "image_temperature_sha256": model.image_temperature.sha256,
        "text_temperature_sha256": model.text_temperature.sha256,
        "role_manifest_sha256": model.image_context.role_manifest_sha256,
        "split_manifest_sha256": scientific_identity["split_manifest_sha256"],
        "target_space_identity": model.image_context.label_space_identity,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
        "producer_manifest_sha256": PRODUCER_MANIFEST_SHA256,
        "condition_manifest_sha256": manifest_sha,
        "image_cache_key": image_entry.cache_key,
        "text_cache_key": text_entry.cache_key,
        "ordered_sample_ids_sha256": canonical_sha256(list(sample_ids)),
        "validation_primary_metric": metric.primary_metric_name,
        "validation_primary_value": float(metric.metrics[metric.primary_metric_name]),
        "clean_equivalence_discrepancy": discrepancy,
        "clean_equivalence_pass": equivalence_pass,
        "condition_means": {
            key: (None if pd.isna(value) else value.item() if hasattr(value, "item") else value)
            for key, value in means.items()
        },
        "image_reliability_relationship": image_rel,
        "text_reliability_relationship": text_rel,
        "disagreement_asymmetry_relationship": disagreement,
        "gate_choice": asdict(gate_choice),
        "artifacts": [
            {
                "path": trace_path.relative_to(project_root).as_posix(),
                "sha256": trace_sha,
                "bytes": trace_path.stat().st_size,
            }
        ],
        "completed_at": utc_now(),
        "training_performed": False,
        "held_out_test_accessed": False,
        "encoders_executed": False,
        "calibration_refit": False,
        "threshold_refit": False,
    }
    atomic_json(result_path, payload)
    return payload


def run_matrix(project_root: Path, *, smoke: bool) -> dict[str, Any]:
    source_hashes = _source_snapshot(project_root)
    packet057, packet049 = _load_authorities(project_root)
    freeze, freeze_sha = _load_freeze(project_root)
    entries = {str(row["run_id"]): row for row in freeze["contexts"]}
    stress_bundle = _stress_bundle(project_root, packet049)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    contexts = packet057.expected_contexts()
    if smoke:
        contexts = contexts[:1]
        conditions = SMOKE_CONDITIONS
    else:
        conditions = CONDITIONS
    records: list[dict[str, Any]] = []
    for context in contexts:
        freeze_entry = entries.get(context.key)
        if freeze_entry is None:
            raise ValueError(f"validation freeze lacks context: {context.key}")
        model, scientific_identity = _load_frozen_model(
            project_root, packet057, context, freeze_entry, device
        )
        try:
            for condition in conditions:
                record = evaluate_cell(
                    project_root,
                    packet049=packet049,
                    stress_bundle=stress_bundle,
                    context=context,
                    freeze_entry=freeze_entry,
                    model=model,
                    scientific_identity=scientific_identity,
                    condition=condition,
                    device=device,
                )
                records.append(record)
                print(
                    f"PACKET058 cell complete {len(records)}/{len(contexts) * len(conditions)} "
                    f"context={context.key} condition={condition}",
                    flush=True,
                )
        finally:
            model.to("cpu")
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    summary = {
        "schema": {"name": "packet058_smoke" if smoke else "packet058_execution", "version": 1},
        "state": "SMOKE_COMPLETE" if smoke else "EVIDENCE_COMPLETE",
        "authority_sha256": AMENDED_AUTHORITY_SHA256,
        "packet057_validation_freeze_sha256": freeze_sha,
        "packet057_source_hashes": source_hashes,
        "model_contexts": len(contexts),
        "conditions": len(conditions),
        "completed_cells": len(records),
        "expected_cells": len(contexts) * len(conditions),
        "training_performed": False,
        "held_out_test_accessed": False,
        "encoders_executed": False,
        "completed_at": utc_now(),
    }
    target = project_root / OUTPUT_ROOT / ("packet058_smoke.json" if smoke else "packet058_execution.json")
    atomic_json(target, summary)
    return summary


def _cell_records(project_root: Path) -> list[dict[str, Any]]:
    root = project_root / OUTPUT_ROOT / "cells"
    records = []
    for path in sorted(root.rglob("cell.json")) if root.is_dir() else ():
        payload = json.loads(path.read_text("utf-8"))
        if payload.get("state") == "complete":
            records.append(payload)
    return records


def _validate_completed_matrix(
    project_root: Path, records: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Validate persisted cells/traces without executing a model or encoder."""

    expected = {
        (dataset, regime, seed, condition)
        for dataset in DATASETS
        for regime in REGIMES
        for seed in SEEDS
        for condition in CONDITIONS
    }
    identities = {
        (str(row["dataset"]), str(row["regime"]), int(row["seed"]), str(row["condition"]))
        for row in records
    }
    if len(records) != 567 or identities != expected:
        raise ValueError(
            f"Packet 058 evidence matrix incomplete: records={len(records)} unique={len(identities)}"
        )

    availability = {
        "image_missing_alpha_violations": 0,
        "text_missing_alpha_violations": 0,
        "both_missing_accepted": 0,
        "alpha_normalization_violations": 0,
        "non_finite_gate_weights": 0,
        "non_finite_task_outputs": 0,
    }
    sample_rows = 0
    trace_paths: set[str] = set()
    undefined_relationships = 0
    gate_population_rows: list[dict[str, Any]] = []
    context_contracts: dict[str, set[tuple[Any, ...]]] = {}
    dataset_populations: dict[str, set[tuple[int, str]]] = {dataset: set() for dataset in DATASETS}

    for row in records:
        if row.get("state") != "complete" or row.get("split") != "validation":
            raise ValueError("Packet 058 cell is not a complete validation record")
        if row.get("feature_schema_sha256") != FEATURE_SCHEMA_SHA256:
            raise ValueError("Packet 058 feature-schema identity differs")
        if row.get("producer_manifest_sha256") != PRODUCER_MANIFEST_SHA256:
            raise ValueError("Packet 058 producer-manifest identity differs")
        if any(
            bool(row.get(field))
            for field in (
                "training_performed",
                "held_out_test_accessed",
                "encoders_executed",
                "calibration_refit",
                "threshold_refit",
            )
        ):
            raise ValueError("Packet 058 cell violates the validation-only safety contract")

        expected_identity = diagnostic_cell_identity(
            run_id=str(row["run_id"]),
            checkpoint_sha256=str(row["best_checkpoint_sha256"]),
            condition=str(row["condition"]),
            condition_manifest_sha256=str(row["condition_manifest_sha256"]),
            image_cache_key=str(row["image_cache_key"]),
            text_cache_key=str(row["text_cache_key"]),
        )
        if row.get("cell_identity_sha256") != expected_identity:
            raise ValueError("Packet 058 diagnostic-cell identity differs")

        contract = (
            row.get("best_checkpoint_sha256"),
            row.get("scientific_identity_sha256"),
            row.get("split_manifest_sha256"),
            canonical_sha256(row.get("target_space_identity")),
            row.get("feature_schema_sha256"),
            row.get("producer_manifest_sha256"),
        )
        context_contracts.setdefault(str(row["run_id"]), set()).add(contract)
        dataset_populations[str(row["dataset"])].add(
            (int(row["sample_count"]), str(row["ordered_sample_ids_sha256"]))
        )

        artifacts = row.get("artifacts")
        if not isinstance(artifacts, list) or len(artifacts) != 1:
            raise ValueError("Packet 058 cell must bind exactly one trace artifact")
        artifact = artifacts[0]
        relative = str(artifact["path"])
        if relative in trace_paths:
            raise ValueError("Packet 058 trace artifact path is duplicated")
        trace_paths.add(relative)
        trace_path = project_root / relative
        if not trace_path.is_file():
            raise ValueError(f"Packet 058 trace artifact is missing: {relative}")
        if trace_path.stat().st_size != int(artifact["bytes"]):
            raise ValueError(f"Packet 058 trace byte count differs: {relative}")
        if sha256_file(trace_path) != artifact["sha256"]:
            raise ValueError(f"Packet 058 trace SHA-256 differs: {relative}")

        frame = validate_trace_frame(pd.read_parquet(trace_path))
        if len(frame) != int(row["sample_count"]):
            raise ValueError(f"Packet 058 trace sample count differs: {relative}")
        if canonical_sha256(frame["sample_id"].astype(str).tolist()) != row["ordered_sample_ids_sha256"]:
            raise ValueError(f"Packet 058 ordered sample population differs: {relative}")
        scalar_bindings = {
            "dataset": row["dataset"],
            "regime": row["regime"],
            "seed": int(row["seed"]),
            "condition": row["condition"],
            "run_id": row["run_id"],
            "checkpoint_sha256": row["best_checkpoint_sha256"],
            "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
            "producer_manifest_sha256": PRODUCER_MANIFEST_SHA256,
        }
        for field, value in scalar_bindings.items():
            observed = set(frame[field].tolist())
            if observed != {value}:
                raise ValueError(f"Packet 058 trace binding differs for {field}: {relative}")

        image_missing = ~frame["m_image"]
        text_missing = ~frame["m_text"]
        availability["image_missing_alpha_violations"] += int(
            ((frame.loc[image_missing, "alpha_image"] != 0.0) | (frame.loc[image_missing, "alpha_text"] != 1.0)).sum()
        )
        availability["text_missing_alpha_violations"] += int(
            ((frame.loc[text_missing, "alpha_image"] != 1.0) | (frame.loc[text_missing, "alpha_text"] != 0.0)).sum()
        )
        availability["both_missing_accepted"] += int((image_missing & text_missing).sum())
        availability["alpha_normalization_violations"] += int(
            (~np.isclose(frame["alpha_image"] + frame["alpha_text"], 1.0, rtol=0.0, atol=1e-7)).sum()
        )
        availability["non_finite_gate_weights"] += int(
            (~np.isfinite(frame[["alpha_image", "alpha_text"]].to_numpy(dtype=float))).sum()
        )

        image_n = int(frame["m_image"].sum())
        text_n = int(frame["m_text"].sum())
        both_n = int((frame["m_image"] & frame["m_text"]).sum())
        both_frame = frame.loc[frame["m_image"] & frame["m_text"]]
        image_loss = both_frame["image_loss"].to_numpy(dtype=float)
        text_loss = both_frame["text_loss"].to_numpy(dtype=float)
        loss_tie = np.isclose(image_loss, text_loss, rtol=0.0, atol=0.0)
        gate_population_rows.append(
            {
                "dataset": row["dataset"],
                "regime": row["regime"],
                "seed": int(row["seed"]),
                "condition": row["condition"],
                "image_lower_loss_count": int(((image_loss < text_loss) & ~loss_tie).sum()),
                "text_lower_loss_count": int(((text_loss < image_loss) & ~loss_tie).sum()),
            }
        )
        if int(row["image_reliability_relationship"]["n"]) != image_n:
            raise ValueError("image reliability population includes missing-sentinel rows")
        if int(row["text_reliability_relationship"]["n"]) != text_n:
            raise ValueError("text reliability population includes missing-sentinel rows")
        if int(row["disagreement_asymmetry_relationship"]["n"]) != both_n:
            raise ValueError("disagreement population includes unavailable-modality rows")
        if int(row["gate_choice"]["both_available_count"]) != both_n:
            raise ValueError("gate-choice population includes unavailable-modality rows")
        if int(row["condition_means"]["sample_count"]) != len(frame):
            raise ValueError("condition-mean sample count differs")
        undefined_relationships += sum(
            relationship.get("status") != CorrelationStatus.DEFINED.value
            for relationship in (
                row["image_reliability_relationship"],
                row["text_reliability_relationship"],
                row["disagreement_asymmetry_relationship"],
            )
        )
        sample_rows += len(frame)

    if any(len(values) != 1 for values in context_contracts.values()):
        raise ValueError("Packet 058 context identity changes across conditions")
    if any(len(values) != 1 for values in dataset_populations.values()):
        raise ValueError("Packet 058 sample population changes across conditions or contexts")
    if any(availability.values()):
        raise ValueError(f"Packet 058 availability-integrity failure: {availability}")
    return {
        "contexts": len(context_contracts),
        "conditions": len(CONDITIONS),
        "cells": len(records),
        "sample_rows": sample_rows,
        "trace_artifacts": len(trace_paths),
        "undefined_relationships": undefined_relationships,
        "population_filtering_valid": True,
        "availability": availability,
        "dataset_populations": {
            dataset: {
                "sample_count": next(iter(values))[0],
                "ordered_sample_ids_sha256": next(iter(values))[1],
            }
            for dataset, values in dataset_populations.items()
        },
        "_gate_population_rows": gate_population_rows,
    }


def _atomic_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = text.encode("utf-8")
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return sha256(raw).hexdigest()


def _defined_summary(frame: pd.DataFrame, group_fields: Sequence[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for key, group in frame.groupby(list(group_fields), sort=True, dropna=False):
        keys = key if isinstance(key, tuple) else (key,)
        defined = group.loc[group["status"] == CorrelationStatus.DEFINED.value, "rho"].astype(float)
        rows.append(
            {
                **dict(zip(group_fields, keys, strict=True)),
                "records": int(len(group)),
                "defined_records": int(len(defined)),
                "undefined_records": int(len(group) - len(defined)),
                "mean_rho": float(defined.mean()) if len(defined) else None,
                "sample_sd_rho": float(defined.std(ddof=1)) if len(defined) > 1 else None,
                "min_rho": float(defined.min()) if len(defined) else None,
                "max_rho": float(defined.max()) if len(defined) else None,
            }
        )
    return pd.DataFrame(rows)


def _write_packet058_figures(
    project_root: Path,
    reliability_summary: pd.DataFrame,
    severity_summary: pd.DataFrame,
    gate_summary: pd.DataFrame,
) -> list[dict[str, Any]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = project_root / OUTPUT_ROOT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict[str, Any]] = []

    def publish(name: str, figure: Any) -> None:
        target = figure_dir / name
        temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp.png")
        figure.savefig(temporary, dpi=180, bbox_inches="tight")
        plt.close(figure)
        os.replace(temporary, target)
        artifacts.append(
            {
                "path": target.relative_to(project_root).as_posix(),
                "sha256": sha256_file(target),
                "bytes": target.stat().st_size,
            }
        )

    rel = reliability_summary.copy()
    rel["label"] = rel["dataset"].astype(str) + " / " + rel["regime"].astype(str) + " / " + rel["modality"].astype(str)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(rel["label"], rel["mean_rho"].fillna(0.0))
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Mean seed-level Spearman rho (clean validation)")
    ax.set_title("Packet 058 reliability–weight relationships")
    publish("reliability_weight_clean.png", fig)

    sev = severity_summary.copy()
    sev["label"] = sev["dataset"].astype(str) + " / " + sev["regime"].astype(str)
    pivot = sev.pivot(index="label", columns="family", values="mean_rho").fillna(0.0)
    fig, ax = plt.subplots(figsize=(11, 6))
    pivot.plot(kind="bar", ax=ax)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_ylabel("Mean seed-level severity rho")
    ax.set_title("Packet 058 affected-modality weight response by severity family")
    ax.legend(title="Family", fontsize=8)
    publish("severity_weight_response.png", fig)

    gate = gate_summary.copy()
    gate["label"] = gate["dataset"].astype(str) + " / " + gate["regime"].astype(str)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(gate["label"], gate["agreement_fraction"].fillna(0.0))
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Lower-loss modality agreement fraction")
    ax.set_title("Packet 058 gate-choice agreement")
    publish("gate_choice_agreement.png", fig)
    return artifacts


def aggregate(project_root: Path) -> dict[str, Any]:
    source_hashes = _source_snapshot(project_root)
    records = _cell_records(project_root)
    identities = {(row["dataset"], row["regime"], int(row["seed"]), row["condition"]) for row in records}
    expected = {(dataset, regime, seed, condition) for dataset in DATASETS for regime in REGIMES for seed in SEEDS for condition in CONDITIONS}
    evidence = _validate_completed_matrix(project_root, records)
    gate_population_rows = evidence.pop("_gate_population_rows")
    gate_population = {
        (row["dataset"], row["regime"], int(row["seed"]), row["condition"]): row
        for row in gate_population_rows
    }
    clean = [row for row in records if row["condition"] == "clean"]
    if len(clean) != 27 or any(row.get("clean_equivalence_pass") is not True for row in clean):
        raise ValueError("Packet 058 clean-equivalence coverage failed")

    condition_rows = [row["condition_means"] for row in records]
    reliability_rows = []
    disagreement_rows = []
    gate_rows = []
    for row in records:
        base = {key: row[key] for key in ("dataset", "regime", "seed", "condition", "run_id")}
        for modality in ("image", "text"):
            reliability_rows.append({**base, "modality": modality, **row[f"{modality}_reliability_relationship"]})
        disagreement_rows.append({**base, **row["disagreement_asymmetry_relationship"]})
        gate_rows.append(
            {
                **base,
                **row["gate_choice"],
                **{
                    key: value
                    for key, value in gate_population[
                        (row["dataset"], row["regime"], int(row["seed"]), row["condition"])
                    ].items()
                    if key not in base
                },
            }
        )

    condition_frame = pd.DataFrame(condition_rows)
    severity_rows = []
    for (dataset, regime, seed), group in condition_frame.groupby(["dataset", "regime", "seed"], sort=True):
        for family, conditions, modality in (
            ("gaussian_noise", ("gaussian_noise_mild", "gaussian_noise_medium", "gaussian_noise_severe"), "image"),
            ("gaussian_blur", ("gaussian_blur_mild", "gaussian_blur_medium", "gaussian_blur_severe"), "image"),
            ("jpeg", ("jpeg_mild", "jpeg_medium", "jpeg_severe"), "image"),
            ("token_deletion", ("token_deletion_mild", "token_deletion_medium", "token_deletion_severe"), "text"),
            ("truncation", ("truncation_mild", "truncation_medium", "truncation_severe"), "text"),
        ):
            means = tuple(float(group.loc[group["condition"] == condition, f"mean_alpha_{modality}"].iloc[0]) for condition in conditions)
            corr = spearman_result((1.0, 2.0, 3.0), means)
            severity_rows.append(
                {
                    "dataset": dataset,
                    "regime": regime,
                    "seed": int(seed),
                    "family": family,
                    "affected_modality": modality,
                    "mild_mean": means[0],
                    "medium_mean": means[1],
                    "severe_mean": means[2],
                    "n": corr.n,
                    "rho": corr.rho,
                    "status": corr.status.value,
                    "undefined_reason": corr.undefined_reason,
                }
            )

    reliability_frame = pd.DataFrame(reliability_rows)
    disagreement_frame = pd.DataFrame(disagreement_rows)
    gate_frame = pd.DataFrame(gate_rows)
    severity_frame = pd.DataFrame(severity_rows)
    clean_reliability = reliability_frame.loc[reliability_frame["condition"] == "clean"].copy()
    reliability_summary = _defined_summary(
        clean_reliability, ("dataset", "regime", "modality")
    )
    disagreement_summary = _defined_summary(
        disagreement_frame, ("dataset", "regime")
    )
    severity_summary = _defined_summary(
        severity_frame, ("dataset", "regime", "family")
    )

    gate_seed = (
        gate_frame.groupby(["dataset", "regime", "seed"], sort=True)
        .agg(
            both_available_count=("both_available_count", "sum"),
            loss_tie_count=("loss_tie_count", "sum"),
            denominator=("denominator", "sum"),
            image_lower_loss_count=("image_lower_loss_count", "sum"),
            text_lower_loss_count=("text_lower_loss_count", "sum"),
            alpha_tie_count=("alpha_tie_count", "sum"),
            agree_count=("agree_count", "sum"),
        )
        .reset_index()
    )
    gate_seed["agreement_fraction"] = np.where(
        gate_seed["denominator"] > 0,
        gate_seed["agree_count"] / gate_seed["denominator"],
        np.nan,
    )
    gate_dataset = (
        gate_seed.groupby(["dataset", "regime"], sort=True)
        .agg(
            both_available_count=("both_available_count", "sum"),
            loss_tie_count=("loss_tie_count", "sum"),
            denominator=("denominator", "sum"),
            image_lower_loss_count=("image_lower_loss_count", "sum"),
            text_lower_loss_count=("text_lower_loss_count", "sum"),
            alpha_tie_count=("alpha_tie_count", "sum"),
            agree_count=("agree_count", "sum"),
        )
        .reset_index()
    )
    gate_dataset["agreement_fraction"] = np.where(
        gate_dataset["denominator"] > 0,
        gate_dataset["agree_count"] / gate_dataset["denominator"],
        np.nan,
    )

    table_dir = project_root / OUTPUT_ROOT / "tables"
    table_records = {
        "condition_means.parquet": condition_frame,
        "reliability_weight.parquet": reliability_frame,
        "reliability_weight_clean_seed.parquet": clean_reliability,
        "reliability_weight_clean_summary.parquet": reliability_summary,
        "disagreement_asymmetry.parquet": disagreement_frame,
        "disagreement_summary.parquet": disagreement_summary,
        "gate_choice.parquet": gate_frame,
        "gate_choice_seed_summary.parquet": gate_seed,
        "gate_choice_dataset_summary.parquet": gate_dataset,
        "severity_weight.parquet": severity_frame,
        "severity_weight_summary.parquet": severity_summary,
    }
    artifacts: list[dict[str, Any]] = []
    for name, frame in table_records.items():
        path = table_dir / name
        digest = atomic_parquet(path, frame)
        artifacts.append({"path": path.relative_to(project_root).as_posix(), "sha256": digest, "bytes": path.stat().st_size})

    findings: dict[str, Any] = {}
    for dataset in DATASETS:
        findings[dataset] = {}
        for regime in REGIMES:
            rel = clean_reliability[
                (clean_reliability["dataset"] == dataset)
                & (clean_reliability["regime"] == regime)
                & (clean_reliability["status"] == CorrelationStatus.DEFINED.value)
            ]
            dis = disagreement_frame[
                (disagreement_frame["dataset"] == dataset)
                & (disagreement_frame["regime"] == regime)
                & (disagreement_frame["status"] == CorrelationStatus.DEFINED.value)
            ]
            sev = severity_frame[
                (severity_frame["dataset"] == dataset)
                & (severity_frame["regime"] == regime)
                & (severity_frame["status"] == CorrelationStatus.DEFINED.value)
            ]
            gate = gate_dataset[
                (gate_dataset["dataset"] == dataset) & (gate_dataset["regime"] == regime)
            ].iloc[0]
            seed_gate = gate_seed[
                (gate_seed["dataset"] == dataset) & (gate_seed["regime"] == regime)
            ]["agreement_fraction"].dropna()
            reliability_by_modality = {}
            for modality in ("image", "text"):
                values = rel.loc[rel["modality"] == modality, "rho"].astype(float)
                reliability_by_modality[modality] = {
                    "defined_seeds": int(len(values)),
                    "mean_rho": float(values.mean()) if len(values) else None,
                    "sample_sd_rho": float(values.std(ddof=1)) if len(values) > 1 else None,
                }
            findings[dataset][regime] = {
                "clean_reliability_weight": reliability_by_modality,
                "disagreement_asymmetry": {
                    "defined_records": int(len(dis)),
                    "mean_rho": float(dis["rho"].astype(float).mean()) if len(dis) else None,
                },
                "severity_response": {
                    "defined_records": int(len(sev)),
                    "mean_rho": float(sev["rho"].astype(float).mean()) if len(sev) else None,
                },
                "gate_choice": {
                    "denominator": int(gate["denominator"]),
                    "image_lower_loss_count": int(gate["image_lower_loss_count"]),
                    "text_lower_loss_count": int(gate["text_lower_loss_count"]),
                    "loss_ties_excluded": int(gate["loss_tie_count"]),
                    "gate_choice_ties": int(gate["alpha_tie_count"]),
                    "agreement_fraction": float(gate["agreement_fraction"]),
                },
                "seed_stability": {
                    "gate_agreement_range": (
                        float(seed_gate.max() - seed_gate.min()) if len(seed_gate) else None
                    )
                },
            }

    figure_artifacts = _write_packet058_figures(
        project_root, reliability_summary, severity_summary, gate_dataset
    )
    artifacts.extend(figure_artifacts)

    report_lines = [
        "# Packet 058 — Final Adaptive Gate Behavior Diagnostics",
        "",
        "All results are descriptive and validation-only; no held-out test data were accessed.",
        "",
    ]
    for dataset in DATASETS:
        report_lines.extend([f"## {dataset}", ""])
        for regime in REGIMES:
            item = findings[dataset][regime]
            report_lines.append(
                f"- **{regime}**: clean reliability rho image={item['clean_reliability_weight']['image']['mean_rho']}, "
                f"text={item['clean_reliability_weight']['text']['mean_rho']}; "
                f"mean disagreement/asymmetry rho={item['disagreement_asymmetry']['mean_rho']}; "
                f"mean severity rho={item['severity_response']['mean_rho']}; "
                f"gate-choice agreement={item['gate_choice']['agreement_fraction']}."
            )
        report_lines.append("")
    report_lines.extend(
        [
            "## Performance boundary",
            "",
            "Historical Packet 046/047B comparisons are contextual, not controlled against Packet 057 Adaptive Fusion because fitting-population and training protocols differ.",
            "The matched-baseline developmental stage remains mandatory before Packet 060.",
            "",
        ]
    )
    report_path = project_root / OUTPUT_ROOT / "packet058_analysis.md"
    report_sha = _atomic_text(report_path, "\n".join(report_lines))
    artifacts.append(
        {
            "path": report_path.relative_to(project_root).as_posix(),
            "sha256": report_sha,
            "bytes": report_path.stat().st_size,
        }
    )

    maximum_discrepancy = max(float(row["clean_equivalence_discrepancy"]) for row in clean)
    undefined = sum(
        relationship.get("status") != CorrelationStatus.DEFINED.value
        for row in records
        for relationship in (
            row["image_reliability_relationship"],
            row["text_reliability_relationship"],
            row["disagreement_asymmetry_relationship"],
        )
    )
    if undefined != 162:
        raise ValueError(f"Packet 058 undefined-correlation count differs: {undefined}")
    if any(
        relationship.get("status") == CorrelationStatus.UNDEFINED_NON_FINITE.value
        for row in records
        for relationship in (
            row["image_reliability_relationship"],
            row["text_reliability_relationship"],
            row["disagreement_asymmetry_relationship"],
        )
    ):
        raise ValueError("Packet 058 contains non-finite relationship evidence")
    producer_path = project_root / "results/runs/packet056_adaptive_feature_producers.json"
    if sha256_file(producer_path) != PRODUCER_MANIFEST_SHA256:
        raise ValueError("Packet 056 producer manifest changed during Packet 058 finalization")
    if _source_snapshot(project_root) != source_hashes:
        raise ValueError("Packet 057 source artifacts changed during Packet 058 finalization")

    summary: dict[str, Any] = {
        "schema": {"name": "packet058_gate_diagnostics_summary", "version": 1},
        "state": "COMPLETE",
        "authority": {"original_sha256": ORIGINAL_AUTHORITY_SHA256, "amended_sha256": AMENDED_AUTHORITY_SHA256},
        "packet057_source_hashes": source_hashes,
        "model_contexts": 27,
        "conditions": 21,
        "expected_cells": 567,
        "completed_cells": len(records),
        "duplicate_cells": len(records) - len(identities),
        "missing_cells": len(expected - identities),
        "invalid_cells": 0,
        "non_finite_cells": 0,
        "evidence": evidence,
        "undefined_relationships": undefined,
        "clean_equivalence": {"expected": 27, "passed": 27, "failed": 0, "maximum_discrepancy": maximum_discrepancy},
        "findings": findings,
        "artifacts": artifacts,
        "performance_boundary": {
            "historical_baseline_comparison_controlled": False,
            "matched_baseline_stage_required_before_packet060": True,
        },
        "safety": {
            "packet057_modified": False,
            "training": False,
            "encoder_execution": False,
            "calibration_refit": False,
            "threshold_refit": False,
            "held_out_inference": False,
            "packet059_started": False,
            "packet060_started": False,
        },
        "completed_at": utc_now(),
    }
    summary_path = project_root / OUTPUT_ROOT / "packet058_summary.json"
    summary_sha = atomic_json(summary_path, summary)
    audit = {
        "schema": {"name": "packet058_integrity_audit", "version": 1},
        "status": "PASS",
        "summary_sha256": summary_sha,
        "coverage": {"contexts": 27, "conditions": 21, "cells": 567, "duplicates": 0, "missing": 0, "invalid": 0, "non_finite": 0},
        "evidence": evidence,
        "population_filtering_valid": True,
        "undefined_relationships": undefined,
        "severity_families_complete": len(severity_frame) == 135,
        "gate_choice_evidence_complete": len(gate_frame) == 567,
        "clean_equivalence": summary["clean_equivalence"],
        "packet057_source_hashes_unchanged": True,
        "packet056_producer_manifest_unchanged": True,
        "held_out_inference": False,
        "model_training": False,
        "calibration_or_threshold_refit": False,
        "embeddings_regenerated": False,
    }
    audit_path = project_root / OUTPUT_ROOT / "packet058_integrity_audit.json"
    audit_sha = atomic_json(audit_path, audit)
    manifest_artifacts = [*artifacts]
    for path, digest in ((summary_path, summary_sha), (audit_path, audit_sha)):
        manifest_artifacts.append(
            {
                "path": path.relative_to(project_root).as_posix(),
                "sha256": digest,
                "bytes": path.stat().st_size,
            }
        )
    manifest = {
        "schema": {"name": "packet058_artifact_manifest", "version": 1},
        "status": "PASS",
        "artifacts": sorted(manifest_artifacts, key=lambda item: item["path"]),
        "source_hashes": {
            "packet057": source_hashes,
            "packet056_producer_manifest": PRODUCER_MANIFEST_SHA256,
        },
        "safety": summary["safety"],
        "created_at": utc_now(),
    }
    atomic_json(project_root / OUTPUT_ROOT / "packet058_artifact_manifest.json", manifest)
    return summary


def finalize(project_root: Path) -> dict[str, Any]:
    """Aggregate persisted evidence and publish completion only after audit PASS."""

    output_root = project_root / OUTPUT_ROOT
    completion_path = output_root / "packet058_completion.json"
    summary = aggregate(project_root)
    summary_path = output_root / "packet058_summary.json"
    audit_path = output_root / "packet058_integrity_audit.json"
    manifest_path = output_root / "packet058_artifact_manifest.json"
    if not summary_path.is_file() or not audit_path.is_file() or not manifest_path.is_file():
        raise ValueError("Packet 058 finalization did not publish summary, audit, and manifest")
    audit = json.loads(audit_path.read_text("utf-8"))
    manifest = json.loads(manifest_path.read_text("utf-8"))
    summary_sha = sha256_file(summary_path)
    if audit.get("status") != "PASS" or audit.get("summary_sha256") != summary_sha:
        raise ValueError("Packet 058 final integrity audit did not pass")
    if manifest.get("status") != "PASS":
        raise ValueError("Packet 058 artifact manifest did not pass")
    completion = {
        "schema": {"name": "packet058_completion", "version": 1},
        "state": "COMPLETE",
        "completed_cells": int(summary.get("completed_cells", 0)),
        "expected_cells": int(summary.get("expected_cells", 567)),
        "summary_sha256": summary_sha,
        "final_audit_sha256": sha256_file(audit_path),
        "artifact_manifest_sha256": sha256_file(manifest_path),
        "final_audit_status": "PASS",
        "diagnostic_cells_rerun": 0,
        "held_out_test_accessed": False,
        "completed_at": utc_now(),
    }
    atomic_json(completion_path, completion)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--mode", choices=("smoke", "full", "aggregate", "all"), required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.project_root.resolve()
    if args.mode in ("smoke", "all"):
        run_matrix(root, smoke=True)
    if args.mode in ("full", "all"):
        run_matrix(root, smoke=False)
    if args.mode in ("full", "aggregate", "all"):
        finalize(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
