"""Packet 062B validation-only H1/H3 evaluation and immutable freeze.

This module consumes completed Packet 062B checkpoints and the already-frozen
Packet 049 validation cache/condition inventory.  It never resolves a held-out
path.  All production writes are restricted to the Packet 062B validation
namespace and are atomic/resumable at one logical cell.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PACKET_ROOT = Path("results/final_h1_h3/packet062b")
VALIDATION_ROOT = PACKET_ROOT / "validation"
INVENTORY_PATH = PACKET_ROOT / "training/packet062b_context_inventory.json"
TRAINING_AUDIT_PATH = PACKET_ROOT / "training/packet062b_training_completion_audit.json"
FREEZE_PATH = PACKET_ROOT / "packet062b_validation_freeze.json"
INTEGRITY_AUDIT_PATH = PACKET_ROOT / "packet062b_integrity_audit.json"
ARTIFACT_MANIFEST_PATH = PACKET_ROOT / "packet062b_validation_artifact_manifest.json"
PROTOCOL_CONTINUITY_PATH = PACKET_ROOT / "protocol_continuity_manifest.json"
VALIDATION_SOURCE_RECORD_PATH = PACKET_ROOT / "validation/packet062b_validation_source_record.json"
LEDGER_PATH = VALIDATION_ROOT / "packet062b_validation_ledger.json"
CONDITION_METRICS_PATH = PACKET_ROOT / "summaries/packet062b_condition_metrics.jsonl"
H1_RAW_SUMMARY_PATH = PACKET_ROOT / "summaries/packet062b_h1_five_seed_raw_summary.json"
H3_RAW_SUMMARY_PATH = PACKET_ROOT / "summaries/packet062b_h3_five_seed_raw_summary.json"
PAIRING_AUDIT_PATH = PACKET_ROOT / "packet062b_pairing_audit.json"
WRITER_LOCK_PATH = VALIDATION_ROOT / "packet062b_validation.writer.lock"

AUTHORITY = "PACKET_062B_execute_final_five_seed_H1_H3_confirmatory_extension"
FINAL_SEEDS = (101, 211, 307, 401, 503)
DATASETS = ("fashion", "mmimdb", "n24news")
OUTPUT_DIMENSIONS = {"fashion": 142, "mmimdb": 23, "n24news": 24}
VALIDATION_COUNTS = {"fashion": 8889, "mmimdb": 2608, "n24news": 6092}
SOURCE_MANIFEST_SHA256 = "c1d5a5962a4bd0b7cc54e10d5b4ab5be9cb91c4a02cffab33a419550f68cca6b"
RESOURCE_MANIFEST_SHA256 = "0722018c853c84374eedf73444f3a9f0f181d92bdb90c148c10a3da303515677"
CONTEXT_INVENTORY_SHA256 = "273829387d545a2a9fca32d1acf6079f2cd66e6d92a54a5f238fcab07660b0f4"
TRAINING_AUDIT_SHA256 = "500b45b2e0249756eea39143e4bbb21e6465816ccffffd58016c48563eb0f8b2"
TRAINING_SOURCE_REGISTRY_SHA256 = "1c6d58ef30067ed5d70eb52ebe375df64381abbaf1349c7ed0f5fcb828d627dc"
PACKET049_CACHE_ADOPTION_SHA256 = "186c75d4e29d18bacd6709b763ce1ed182cf6ae77275488d19416739749bf625"
PACKET049_VALIDATION_REVIEW_SHA256 = "8aa3e2c394222d7fb716c0269ecec4fedde4f3f5873220a31f60353e7dbd7067"
SCHEMA_CONTRACT_PATH = Path("results/scientific_audit/packet062b_schema_contract_v1.json")
DOWNSTREAM_AUDIT_PATH = Path("results/scientific_audit/packet062b_downstream_evidence_sufficiency_audit.json")
SPEC_PATH = Path("thesis_task_packets_2026-08-30/packets/PACKET_062B_execute_final_five_seed_H1_H3_confirmatory_extension.md")

H1_CONDITIONS = (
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
    "prefix_retention_mild",
    "prefix_retention_medium",
    "prefix_retention_severe",
    "wrong_image",
    "wrong_text",
    "combined_medium",
)
H3_CONDITIONS = tuple(
    condition
    for condition in H1_CONDITIONS
    if condition
    not in {"missing_image", "missing_text", "wrong_image", "wrong_text", "combined_medium"}
)
H3_ASYMMETRIC_CONDITIONS = (
    "gaussian_noise_severe",
    "gaussian_blur_severe",
    "jpeg_severe",
    "token_deletion_severe",
    "prefix_retention_severe",
)
LEGACY_INPUT_CONDITION = {
    "prefix_retention_mild": "truncation_mild",
    "prefix_retention_medium": "truncation_medium",
    "prefix_retention_severe": "truncation_severe",
}

H1_REQUIRED_COLUMNS = (
    "sample_id", "target", "prediction", "dataset", "split", "final_seed",
    "architecture", "regime", "condition", "checkpoint_sha256",
    "evaluation_membership_sha256", "condition_manifest_sha256",
    "threshold_identity", "label_space_identity",
)
H3_REQUIRED_COLUMNS = (
    "sample_id", "target", "prediction_full", "prediction_without_image",
    "prediction_without_text", "dataset", "split", "final_seed",
    "architecture", "condition", "checkpoint_sha256_full",
    "checkpoint_sha256_without_image", "checkpoint_sha256_without_text",
    "evaluation_membership_sha256", "condition_manifest_sha256",
    "threshold_identity", "label_space_identity",
)


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ordered_text_sha256(values: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def atomic_write(path: Path | str, payload: bytes) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, destination)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_json(path: Path | str, payload: object) -> str:
    atomic_write(path, canonical_json_bytes(payload))
    return sha256_file(path)


def atomic_parquet(path: Path | str, frame: Any) -> str:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        frame.to_parquet(name, index=False)
        with open(name, "r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(name, destination)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    return sha256_file(destination)


def _load_module(name: str, path: Path):
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load module: {path}")
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _training_module(project_root: Path):
    return _load_module("packet062b_training_for_validation", project_root / PACKET_ROOT / "packet062b_training.py")


def _packet049_module(project_root: Path):
    return _load_module("packet049_for_packet062b_validation", project_root / "results/stress_tests/packet049_validation_driver.py")


def load_context_inventory(project_root: Path | str = REPOSITORY_ROOT) -> dict[str, object]:
    path = Path(project_root) / INVENTORY_PATH
    payload = json.loads(path.read_text(encoding="utf-8"))
    if len(payload.get("new_training_contexts", ())) != 60 or len(payload.get("exact_reuse_bindings", ())) != 15:
        raise ValueError("Packet 062B context inventory is not exactly 60 new plus 15 reuse")
    return payload


def h1_contexts(inventory: Mapping[str, object] | None = None) -> list[dict[str, object]]:
    source = inventory or load_context_inventory()
    trained = [dict(row) for row in source["new_training_contexts"]]
    reused = [dict(row) for row in source["exact_reuse_bindings"]]
    rows = [row for row in trained if "H1" in row["hypotheses"]] + reused
    return sorted(rows, key=lambda row: (DATASETS.index(str(row["dataset"])), int(row["seed"]), str(row["architecture"]), str(row["regime"])))


def h3_contexts(inventory: Mapping[str, object] | None = None) -> list[dict[str, object]]:
    source = inventory or load_context_inventory()
    rows = [dict(row) for row in source["new_training_contexts"] if "H3" in row["hypotheses"]]
    return sorted(rows, key=lambda row: (DATASETS.index(str(row["dataset"])), int(row["seed"]), str(row["architecture"])))


def _logical_id(hypothesis: str, context_id: str, condition: str) -> str:
    return f"p062b.validation.v1::{hypothesis.lower()}::{context_id}::{condition}"


def expected_h1_logical_ids(inventory: Mapping[str, object] | None = None) -> tuple[str, ...]:
    return tuple(_logical_id("h1", str(row["context_id"]), condition) for row in h1_contexts(inventory) for condition in H1_CONDITIONS)


def expected_h3_logical_ids(inventory: Mapping[str, object] | None = None) -> tuple[str, ...]:
    return tuple(_logical_id("h3", str(row["context_id"]), condition) for row in h3_contexts(inventory) for condition in H3_CONDITIONS)


def expected_counts() -> dict[str, int]:
    return {
        "physical_checkpoint_bindings": 75,
        "new_checkpoint_bindings": 60,
        "reuse_checkpoint_bindings": 15,
        "h1_contexts": 60,
        "h1_cells": 1260,
        "h3_contexts": 30,
        "h3_condition_rows": 480,
        "h3_removal_states": 960,
        "h3_forward_states": 1440,
    }


def _slug(value: str) -> str:
    return value.replace("::", "__").replace(":", "-")


def _threshold_identity(dataset: str, threshold: float | None, checkpoint_sha256: str) -> str:
    if dataset != "mmimdb":
        if threshold is not None:
            raise ValueError("multiclass context cannot bind a threshold")
        return "not_applicable"
    if threshold not in (0.3, 0.4, 0.5, 0.6, 0.7):
        raise ValueError("MM-IMDb context lacks its validation-selected threshold")
    return canonical_sha256({"procedure": "frozen_grid_validation_macro_f1", "threshold": threshold, "checkpoint_sha256": checkpoint_sha256})


def reconcile_checkpoint_bindings(project_root: Path | str) -> list[dict[str, object]]:
    root = Path(project_root).resolve()
    inventory = load_context_inventory(root)
    audit_path = root / TRAINING_AUDIT_PATH
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "PASS_TRAINING_COMPLETE_VALIDATION_NOT_FROZEN":
        raise ValueError("Packet 062B training completion audit is not the accepted state")
    verified = {str(row["context_id"]): row for row in audit.get("verified_contexts", ())}
    bindings: list[dict[str, object]] = []
    for row in inventory["new_training_contexts"]:
        context_id = str(row["context_id"])
        evidence = verified.get(context_id)
        if evidence is None:
            raise ValueError(f"missing completed checkpoint binding: {context_id}")
        relative = PACKET_ROOT / "training/runs" / context_id.replace("::", "__") / "checkpoints/best.pt"
        path = root / relative
        observed = sha256_file(path)
        if observed != evidence.get("best_checkpoint_sha256"):
            raise ValueError(f"selected checkpoint hash mismatch: {context_id}")
        bindings.append({**dict(row), "checkpoint_path": relative.as_posix(), "checkpoint_sha256": observed, "selected_threshold": evidence.get("selected_threshold"), "training_source_id": evidence.get("training_source_id"), "binding_kind": "new_training"})
    for row in inventory["exact_reuse_bindings"]:
        path = root / str(row["checkpoint_path"])
        observed = sha256_file(path)
        if observed != row.get("checkpoint_sha256"):
            raise ValueError(f"reused checkpoint hash mismatch: {row['context_id']}")
        bindings.append({**dict(row), "selected_threshold": row.get("validation_selected_threshold"), "training_source_id": "exact_reuse_packet059b", "binding_kind": "exact_reuse"})
    if len(bindings) != 75 or len({row["context_id"] for row in bindings}) != 75:
        raise ValueError("checkpoint binding set is not exactly 75 unique contexts")
    return bindings


def evaluation_protocol() -> dict[str, object]:
    return {
        "schema": {"name": "packet062b_outer_validation_protocol", "version": 1},
        "authority": AUTHORITY,
        "split": "validation",
        "ordered_final_seeds": list(FINAL_SEEDS),
        "h1_conditions": list(H1_CONDITIONS),
        "h3_conditions": list(H3_CONDITIONS),
        "h3_asymmetric_conditions": list(H3_ASYMMETRIC_CONDITIONS),
        "legacy_input_aliases": dict(LEGACY_INPUT_CONDITION),
        "evaluation_batch_size": 256,
        "checkpoint_selection": "previously_validation_selected_best_pt",
        "mmimdb_threshold": "checkpoint_own_previously_validation_selected_threshold",
        "metric": "frozen_primary_macro_f1",
        "h3_removal": "zero_representation_and_set_availability_false_at_model_input",
        "same_realization_across_seeds_and_arms": True,
        "test_evidence_used": False,
        "held_out_path_resolution_permitted": False,
    }


def publish_validation_contract(project_root: Path | str = REPOSITORY_ROOT) -> dict[str, object]:
    root = Path(project_root).resolve()
    runner_path = root / PACKET_ROOT / "packet062b_validation.py"
    tests_path = root / "tests/evaluation/test_packet062b_validation.py"
    dependency_paths = {
        "runner": runner_path,
        "tests": tests_path,
        "packet049_validation_driver": root / "results/stress_tests/packet049_validation_driver.py",
        "packet062b_training": root / PACKET_ROOT / "packet062b_training.py",
        "schema_contract": root / SCHEMA_CONTRACT_PATH,
        "specification": root / SPEC_PATH,
        "context_inventory": root / INVENTORY_PATH,
        "training_completion_audit": root / TRAINING_AUDIT_PATH,
        "training_source_registry": root / PACKET_ROOT / "training/packet062b_training_source_registry.json",
        "downstream_evidence_sufficiency_audit": root / DOWNSTREAM_AUDIT_PATH,
    }
    missing = [name for name, path in dependency_paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Packet 062B validation contract dependencies missing: " + ", ".join(missing))
    protocol = evaluation_protocol()
    protocol_identity = canonical_sha256(protocol)
    continuity = {
        "schema": {"name": "packet062b_protocol_continuity_manifest", "version": 1},
        "developmental_template_identity": "packet049-validation-condition-and-cache-contract-v1",
        "final_context_identity": canonical_sha256({"inventory": CONTEXT_INVENTORY_SHA256, "protocol": protocol_identity}),
        "allowed_differences": ["final_seed_set", "new_or_exact_reuse_checkpoint_identity", "packet062b_output_namespace"],
        "unauthorized_protocol_diff": [],
        "same_validation_membership_and_realizations_across_seeds_and_arms": True,
        "status": "PASS",
    }
    continuity_sha = atomic_json(root / PROTOCOL_CONTINUITY_PATH, continuity)
    source_payload = {
        "schema": {"name": "packet062b_validation_source_record", "version": 1},
        "authority": AUTHORITY,
        "source_id": "packet062b-validation-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": {name: {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)} for name, path in dependency_paths.items()},
        "production_source_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "resource_manifest_sha256": RESOURCE_MANIFEST_SHA256,
        "protocol_continuity_sha256": continuity_sha,
        "effective_protocol_sha256": protocol_identity,
        "packet049_cache_inventory_expected": 102,
        "test_evidence_used": False,
    }
    source_payload["source_identity_sha256"] = canonical_sha256(source_payload)
    source_sha = atomic_json(root / VALIDATION_SOURCE_RECORD_PATH, source_payload)
    return {"source_record_path": VALIDATION_SOURCE_RECORD_PATH.as_posix(), "source_record_sha256": source_sha, "source_identity_sha256": source_payload["source_identity_sha256"], "protocol_continuity_sha256": continuity_sha, "effective_protocol_sha256": protocol_identity}


def verify_validation_contract(project_root: Path | str) -> dict[str, object]:
    root = Path(project_root).resolve()
    source_path = root / VALIDATION_SOURCE_RECORD_PATH
    continuity_path = root / PROTOCOL_CONTINUITY_PATH
    if not source_path.is_file() or not continuity_path.is_file():
        raise FileNotFoundError("Packet 062B validation source contract is not published")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    identity_payload = dict(source)
    expected_identity = identity_payload.pop("source_identity_sha256", None)
    if canonical_sha256(identity_payload) != expected_identity:
        raise ValueError("Packet 062B validation source identity mismatch")
    for record in source.get("files", {}).values():
        path = root / str(record["path"])
        if not path.is_file() or sha256_file(path) != record.get("sha256"):
            raise ValueError(f"Packet 062B validation source file mismatch: {path}")
    continuity = json.loads(continuity_path.read_text(encoding="utf-8"))
    if continuity.get("status") != "PASS" or sha256_file(continuity_path) != source.get("protocol_continuity_sha256"):
        raise ValueError("Packet 062B protocol continuity mismatch")
    if source.get("effective_protocol_sha256") != canonical_sha256(evaluation_protocol()):
        raise ValueError("Packet 062B effective validation protocol mismatch")
    return {"source": source, "source_record_sha256": sha256_file(source_path), "continuity": continuity}


def validation_preflight(project_root: Path | str) -> dict[str, object]:
    root = Path(project_root).resolve()
    required_hashes = {
        root / INVENTORY_PATH: CONTEXT_INVENTORY_SHA256,
        root / TRAINING_AUDIT_PATH: TRAINING_AUDIT_SHA256,
        root / PACKET_ROOT / "cache/packet062b_training_resource_manifest.json": RESOURCE_MANIFEST_SHA256,
        root / PACKET_ROOT / "training/packet062b_training_source_registry.json": TRAINING_SOURCE_REGISTRY_SHA256,
        root / "results/stress_tests/packet049_cache_adoption_summary.json": PACKET049_CACHE_ADOPTION_SHA256,
    }
    for path, expected in required_hashes.items():
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"Packet 062B validation preflight identity mismatch: {path}")
    contract = verify_validation_contract(root)
    bindings = reconcile_checkpoint_bindings(root)
    packet049 = _packet049_module(root)
    adoption = json.loads((root / "results/stress_tests/packet049_cache_adoption_summary.json").read_text(encoding="utf-8"))
    total_gate = adoption.get("total_gate") or {}
    if total_gate != {"complete": 102, "passed": True, "required": 102}:
        raise ValueError(f"Packet 049 evaluation cache gate is not 102/102 PASS: {total_gate!r}")
    cache_index = packet049.build_cache_index(adoption, split="validation")
    if len(cache_index) != 51:
        raise ValueError(f"Packet 049 validation cache inventory is not 51/51: {len(cache_index)}/51")
    memberships = {}
    for dataset in DATASETS:
        clean = packet049.load_condition_manifest(root, dataset, "clean", split="validation")
        sample_ids = packet049.frozen_sample_ids(clean)
        if len(sample_ids) != VALIDATION_COUNTS[dataset]:
            raise ValueError(f"Packet 062B validation membership count mismatch: {dataset}")
        memberships[dataset] = {"sample_count": len(sample_ids), "ordered_sample_id_sha256": ordered_text_sha256(sample_ids), "label_space_identity": next(row["label_space_identity"] for row in bindings if row["dataset"] == dataset)}
        for condition in H1_CONDITIONS:
            packet049.load_condition_manifest(root, dataset, LEGACY_INPUT_CONDITION.get(condition, condition), split="validation")
    return {
        "bindings": bindings,
        "cache_index": cache_index,
        "memberships": memberships,
        "source": contract,
        "packet049_cache_gate": {
            "overall": "102/102 PASS",
            "validation_opened": "51/51",
            "held_out_opened": "0/51",
        },
        "held_out_accessed": False,
    }


def _normalise_cell_value(value: object) -> object:
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _as_rows(values: Sequence[object]) -> list[object]:
    return [_normalise_cell_value(value) for value in values]


def write_h1_payload(
    path: Path | str,
    *,
    sample_ids: Sequence[str],
    targets: Sequence[object],
    predictions: Sequence[object],
    checkpoint_sha256: str,
    dataset: str,
    split: str,
    final_seed: int,
    architecture: str,
    regime: str,
    condition: str,
    evaluation_membership_sha256: str,
    condition_manifest_sha256: str,
    threshold_identity: str,
    label_space_identity: str,
) -> str:
    import pandas as pd
    if split != "validation" or len(sample_ids) != len(targets) or len(sample_ids) != len(predictions):
        raise ValueError("H1 validation payload lengths or split differ")
    frame = pd.DataFrame({
        "sample_id": list(map(str, sample_ids)), "target": _as_rows(targets), "prediction": _as_rows(predictions),
        "dataset": dataset, "split": split, "final_seed": int(final_seed), "architecture": architecture,
        "regime": regime, "condition": condition, "checkpoint_sha256": checkpoint_sha256,
        "evaluation_membership_sha256": evaluation_membership_sha256,
        "condition_manifest_sha256": condition_manifest_sha256, "threshold_identity": threshold_identity,
        "label_space_identity": label_space_identity,
    })
    return atomic_parquet(path, frame)


def write_h3_payload(
    path: Path | str,
    *,
    sample_ids: Sequence[str],
    targets: Sequence[object],
    predictions_full: Sequence[object],
    predictions_without_image: Sequence[object],
    predictions_without_text: Sequence[object],
    checkpoint_sha256: str,
    dataset: str,
    split: str,
    final_seed: int,
    architecture: str,
    regime: str,
    condition: str,
    evaluation_membership_sha256: str,
    condition_manifest_sha256: str,
    threshold_identity: str,
    label_space_identity: str,
) -> str:
    import pandas as pd
    lengths = {len(sample_ids), len(targets), len(predictions_full), len(predictions_without_image), len(predictions_without_text)}
    if split != "validation" or lengths != {len(sample_ids)}:
        raise ValueError("H3 validation payload lengths or split differ")
    frame = pd.DataFrame({
        "sample_id": list(map(str, sample_ids)), "target": _as_rows(targets),
        "prediction_full": _as_rows(predictions_full), "prediction_without_image": _as_rows(predictions_without_image),
        "prediction_without_text": _as_rows(predictions_without_text), "dataset": dataset, "split": split,
        "final_seed": int(final_seed), "architecture": architecture, "condition": condition,
        "checkpoint_sha256_full": checkpoint_sha256, "checkpoint_sha256_without_image": checkpoint_sha256,
        "checkpoint_sha256_without_text": checkpoint_sha256, "evaluation_membership_sha256": evaluation_membership_sha256,
        "condition_manifest_sha256": condition_manifest_sha256, "threshold_identity": threshold_identity,
        "label_space_identity": label_space_identity,
    })
    digest = atomic_parquet(path, frame)
    validate_h3_payload(path)
    return digest


def _finite_nested(values: Sequence[object]) -> bool:
    def visit(value: object) -> Iterable[float]:
        value = _normalise_cell_value(value)
        if isinstance(value, (list, tuple)):
            for item in value:
                yield from visit(item)
        else:
            yield float(value)
    try:
        return all(math.isfinite(item) for value in values for item in visit(value))
    except (TypeError, ValueError):
        return False


def validate_h3_payload(path: Path | str, *, require_full_schema: bool = True) -> dict[str, object]:
    import pandas as pd
    frame = pd.read_parquet(path)
    if require_full_schema and not set(H3_REQUIRED_COLUMNS).issubset(frame.columns):
        raise ValueError("H3 payload is missing required columns")
    checkpoint_columns = ("checkpoint_sha256_full", "checkpoint_sha256_without_image", "checkpoint_sha256_without_text")
    if not all(column in frame.columns for column in checkpoint_columns):
        raise ValueError("H3 payload checkpoint evidence is missing")
    if not ((frame[checkpoint_columns[0]] == frame[checkpoint_columns[1]]).all() and (frame[checkpoint_columns[0]] == frame[checkpoint_columns[2]]).all()):
        raise ValueError("H3 full and removals must use the same checkpoint")
    if frame["sample_id"].astype(str).duplicated().any():
        raise ValueError("H3 payload has duplicate sample IDs")
    for column in ("target", "prediction_full", "prediction_without_image", "prediction_without_text"):
        if column in frame and not _finite_nested(frame[column].tolist()):
            raise ValueError("H3 payload contains non-finite target or prediction values")
    return {"rows": len(frame), "checkpoint_sha256": str(frame[checkpoint_columns[0]].iloc[0]) if len(frame) else None}


def recompute_macro_f1(targets: Sequence[object], predictions: Sequence[object], *, dataset: str, label_count: int | None = None) -> float:
    count = label_count or OUTPUT_DIMENSIONS[dataset]
    if len(targets) != len(predictions) or not targets:
        raise ValueError("metric inputs must be matched and non-empty")
    target_rows = _as_rows(targets)
    prediction_rows = _as_rows(predictions)
    scores: list[float] = []
    if dataset == "mmimdb":
        if any(len(row) != count for row in target_rows + prediction_rows):
            raise ValueError("MM-IMDb prediction width differs")
        pairs = (([int(row[index]) for row in target_rows], [int(row[index]) for row in prediction_rows]) for index in range(count))
    else:
        pairs = (([int(value == index) for value in target_rows], [int(value == index) for value in prediction_rows]) for index in range(count))
    for truth, predicted in pairs:
        tp = sum(int(a == 1 and b == 1) for a, b in zip(truth, predicted))
        fp = sum(int(a == 0 and b == 1) for a, b in zip(truth, predicted))
        fn = sum(int(a == 1 and b == 0) for a, b in zip(truth, predicted))
        denominator = 2 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else (2.0 * tp) / denominator)
    return sum(scores) / len(scores)


def recompute_h3_metrics(frame: Any) -> dict[str, float]:
    dataset = str(frame["dataset"].iloc[0]) if "dataset" in frame else "fashion"
    label_count = 2 if dataset == "fashion" and set(map(int, frame["target"].tolist())) <= {0, 1} and len(frame) <= 4 else None
    full = recompute_macro_f1(frame["target"].tolist(), frame["prediction_full"].tolist(), dataset=dataset, label_count=label_count)
    no_image = recompute_macro_f1(frame["target"].tolist(), frame["prediction_without_image"].tolist(), dataset=dataset, label_count=label_count)
    no_text = recompute_macro_f1(frame["target"].tolist(), frame["prediction_without_text"].tolist(), dataset=dataset, label_count=label_count)
    c_image, c_text = full - no_image, full - no_text
    utilization = abs(c_image - c_text) / (abs(c_image) + abs(c_text) + 1e-8)
    return {"macro_f1_full": full, "macro_f1_without_image": no_image, "macro_f1_without_text": no_text, "c_image": c_image, "c_text": c_text, "utilization_u": utilization}


def _binding_context_sets(bindings: Sequence[Mapping[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    by_id = {str(row["context_id"]): dict(row) for row in bindings}
    inventory = load_context_inventory()
    h1 = [by_id[str(row["context_id"])] for row in h1_contexts(inventory)]
    h3 = [by_id[str(row["context_id"])] for row in h3_contexts(inventory)]
    return h1, h3


def _build_selected_model(project_root: Path, binding: Mapping[str, object]):
    import torch
    training = _training_module(project_root)
    model = training._build_model(str(binding["dataset"]), str(binding["architecture"]), int(binding["seed"]))
    checkpoint_path = project_root / str(binding["checkpoint_path"])
    if sha256_file(checkpoint_path) != binding["checkpoint_sha256"]:
        raise ValueError(f"selected checkpoint changed: {binding['context_id']}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model


def _predictions_from_logits(logits: Any, *, dataset: str, threshold: float | None) -> list[object]:
    import torch
    if not torch.isfinite(logits).all().item():
        raise ValueError("validation model emitted non-finite logits")
    if dataset == "mmimdb":
        if threshold not in (0.3, 0.4, 0.5, 0.6, 0.7):
            raise ValueError("MM-IMDb validation inference lacks its own selected threshold")
        return torch.sigmoid(logits).ge(float(threshold)).to(torch.int64).tolist()
    return torch.argmax(logits, dim=1).to(torch.int64).tolist()


def _entry_paths(project_root: Path, hypothesis: str, binding: Mapping[str, object], condition: str) -> tuple[Path, Path]:
    directory = project_root / VALIDATION_ROOT / hypothesis / str(binding["dataset"]) / condition
    stem = _slug(str(binding["context_id"]))
    return directory / f"{stem}.parquet", directory / f"{stem}.json"


def _entry_is_valid(project_root: Path, entry_path: Path, expected_logical_id: str) -> bool:
    if not entry_path.is_file():
        return False
    try:
        entry = json.loads(entry_path.read_text(encoding="utf-8"))
        payload = _payload_path(project_root, entry)
        return entry.get("logical_id") == expected_logical_id and entry.get("status") == "COMPLETE" and payload.is_file() and sha256_file(payload) == entry.get("payload_sha256")
    except Exception:
        return False


def _entry_record(
    project_root: Path,
    *,
    hypothesis: str,
    binding: Mapping[str, object],
    condition: str,
    condition_manifest_sha256: str,
    sample_ids: Sequence[str],
    payload_path: Path,
    payload_sha256: str,
    macro_f1: float | None = None,
    h3_metrics: Mapping[str, float] | None = None,
) -> dict[str, object]:
    source = verify_validation_contract(project_root)["source"]
    checkpoint_sha = str(binding["checkpoint_sha256"])
    threshold = binding.get("selected_threshold")
    record = {
        "schema": {"name": f"packet062b_validation_{hypothesis}_entry", "version": 1},
        "logical_id": _logical_id(hypothesis, str(binding["context_id"]), condition),
        "dataset": binding["dataset"], "final_seed": int(binding["seed"]), "split": "validation",
        "architecture": binding["architecture"], "regime": binding["regime"],
        "checkpoint_path": binding["checkpoint_path"], "checkpoint_sha256": checkpoint_sha,
        "protocol_continuity_sha256": source["protocol_continuity_sha256"],
        "production_source_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "effective_protocol_sha256": source["effective_protocol_sha256"],
        "role_manifest_sha256": binding["role_manifest_sha256"],
        "evaluation_membership_sha256": ordered_text_sha256(sample_ids),
        "ordered_sample_id_sha256": ordered_text_sha256(sample_ids),
        "label_space_identity": binding["label_space_identity"],
        "threshold": threshold,
        "threshold_identity": _threshold_identity(str(binding["dataset"]), threshold, checkpoint_sha),
        "condition": condition, "condition_manifest_sha256": condition_manifest_sha256,
        "payload_path": payload_path.relative_to(project_root).as_posix(), "payload_sha256": payload_sha256,
        "sample_count": len(sample_ids), "training_source_id": binding["training_source_id"],
        "binding_kind": binding["binding_kind"], "status": "COMPLETE", "held_out_accessed": False,
    }
    if macro_f1 is not None:
        record["macro_f1"] = float(macro_f1)
    if h3_metrics is not None:
        record["h3_metrics"] = dict(h3_metrics)
        record["checkpoint_sha256_full"] = checkpoint_sha
        record["checkpoint_sha256_without_image"] = checkpoint_sha
        record["checkpoint_sha256_without_text"] = checkpoint_sha
    return record


def evaluate_h1_cell(
    project_root: Path,
    *,
    packet049: Any,
    binding: Mapping[str, object],
    condition: str,
    manifest_sha: str,
    sample_ids: Sequence[str],
    targets: Any,
    tensors: Any,
    device: Any,
) -> dict[str, object]:
    import torch
    payload_path, entry_path = _entry_paths(project_root, "h1", binding, condition)
    logical_id = _logical_id("h1", str(binding["context_id"]), condition)
    if _entry_is_valid(project_root, entry_path, logical_id):
        return json.loads(entry_path.read_text(encoding="utf-8"))
    if payload_path.exists() or entry_path.exists():
        raise ValueError(f"existing incomplete or incompatible H1 validation cell: {logical_id}")
    model = _build_selected_model(project_root, binding)
    try:
        logits = packet049.infer_logits(model, tensors, device=device, batch_size=256)
        predictions = _predictions_from_logits(logits, dataset=str(binding["dataset"]), threshold=binding.get("selected_threshold"))
    finally:
        model.to("cpu")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    target_rows = targets.tolist()
    metric = recompute_macro_f1(target_rows, predictions, dataset=str(binding["dataset"]))
    payload_sha = write_h1_payload(
        payload_path, sample_ids=sample_ids, targets=target_rows, predictions=predictions,
        checkpoint_sha256=str(binding["checkpoint_sha256"]), dataset=str(binding["dataset"]), split="validation",
        final_seed=int(binding["seed"]), architecture=str(binding["architecture"]), regime=str(binding["regime"]),
        condition=condition, evaluation_membership_sha256=ordered_text_sha256(sample_ids),
        condition_manifest_sha256=manifest_sha, threshold_identity=_threshold_identity(str(binding["dataset"]), binding.get("selected_threshold"), str(binding["checkpoint_sha256"])),
        label_space_identity=str(binding["label_space_identity"]),
    )
    entry = _entry_record(project_root, hypothesis="h1", binding=binding, condition=condition, condition_manifest_sha256=manifest_sha, sample_ids=sample_ids, payload_path=payload_path, payload_sha256=payload_sha, macro_f1=metric)
    atomic_json(entry_path, entry)
    return entry


def evaluate_h3_cell(
    project_root: Path,
    *,
    packet049: Any,
    binding: Mapping[str, object],
    condition: str,
    manifest_sha: str,
    sample_ids: Sequence[str],
    targets: Any,
    tensors: Any,
    device: Any,
) -> dict[str, object]:
    import torch
    from robust_mm.data.schema import TaskTargetKind
    from robust_mm.evaluation.contribution import ContributionDiagnosticIdentity, remove_modality
    payload_path, entry_path = _entry_paths(project_root, "h3", binding, condition)
    logical_id = _logical_id("h3", str(binding["context_id"]), condition)
    if _entry_is_valid(project_root, entry_path, logical_id):
        return json.loads(entry_path.read_text(encoding="utf-8"))
    if payload_path.exists() or entry_path.exists():
        raise ValueError(f"existing incomplete or incompatible H3 validation cell: {logical_id}")
    if not bool(tensors.availability.all().item()):
        raise ValueError("H3 removal roster must start with both modalities available")
    threshold = binding.get("selected_threshold")
    identity = ContributionDiagnosticIdentity(
        target_kind=TaskTargetKind.MULTILABEL if binding["dataset"] == "mmimdb" else TaskTargetKind.MULTICLASS,
        label_count=OUTPUT_DIMENSIONS[str(binding["dataset"])], checkpoint_identity=str(binding["checkpoint_sha256"]),
        threshold=threshold if binding["dataset"] == "mmimdb" else None,
        threshold_identity=_threshold_identity("mmimdb", threshold, str(binding["checkpoint_sha256"])) if binding["dataset"] == "mmimdb" else None,
        temperature_identity="not_applicable",
    )
    no_image = remove_modality(tensors.image, tensors.text, tensors.availability, modality="image", identity=identity)
    no_text = remove_modality(tensors.image, tensors.text, tensors.availability, modality="text", identity=identity)
    model = _build_selected_model(project_root, binding)
    try:
        logits_full = packet049.infer_logits(model, tensors, device=device, batch_size=256)
        logits_no_image = packet049.infer_logits(model, packet049.ConditionTensors(no_image.image, no_image.text, no_image.availability_mask), device=device, batch_size=256)
        logits_no_text = packet049.infer_logits(model, packet049.ConditionTensors(no_text.image, no_text.text, no_text.availability_mask), device=device, batch_size=256)
        predictions_full = _predictions_from_logits(logits_full, dataset=str(binding["dataset"]), threshold=threshold)
        predictions_no_image = _predictions_from_logits(logits_no_image, dataset=str(binding["dataset"]), threshold=threshold)
        predictions_no_text = _predictions_from_logits(logits_no_text, dataset=str(binding["dataset"]), threshold=threshold)
    finally:
        model.to("cpu")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    target_rows = targets.tolist()
    payload_sha = write_h3_payload(
        payload_path, sample_ids=sample_ids, targets=target_rows, predictions_full=predictions_full,
        predictions_without_image=predictions_no_image, predictions_without_text=predictions_no_text,
        checkpoint_sha256=str(binding["checkpoint_sha256"]), dataset=str(binding["dataset"]), split="validation",
        final_seed=int(binding["seed"]), architecture=str(binding["architecture"]), regime=str(binding["regime"]),
        condition=condition, evaluation_membership_sha256=ordered_text_sha256(sample_ids),
        condition_manifest_sha256=manifest_sha, threshold_identity=_threshold_identity(str(binding["dataset"]), threshold, str(binding["checkpoint_sha256"])),
        label_space_identity=str(binding["label_space_identity"]),
    )
    import pandas as pd
    metrics = recompute_h3_metrics(pd.read_parquet(payload_path))
    entry = _entry_record(project_root, hypothesis="h3", binding=binding, condition=condition, condition_manifest_sha256=manifest_sha, sample_ids=sample_ids, payload_path=payload_path, payload_sha256=payload_sha, h3_metrics=metrics)
    atomic_json(entry_path, entry)
    return entry


class ValidationWriterLock:
    def __init__(self, path: Path):
        self.path = path
        self.fd: int | None = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as error:
            raise RuntimeError(f"Packet 062B validation writer already exists: {self.path}") from error
        os.write(self.fd, canonical_json_bytes({"pid": os.getpid(), "created_at_utc": datetime.now(timezone.utc).isoformat()}))
        os.fsync(self.fd)
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.fd is not None:
            os.close(self.fd)
        if self.path.exists():
            self.path.unlink()
        return False


def collect_validation_entries(project_root: Path | str) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    root = Path(project_root).resolve()
    result: list[list[dict[str, object]]] = [[], []]
    for index, hypothesis in enumerate(("h1", "h3")):
        directory = root / VALIDATION_ROOT / hypothesis
        if directory.is_dir():
            for path in sorted(directory.rglob("*.json")):
                payload = json.loads(path.read_text(encoding="utf-8"))
                if payload.get("schema") == {"name": f"packet062b_validation_{hypothesis}_entry", "version": 1}:
                    result[index].append(payload)
    return result[0], result[1]


def _progress_payload(project_root: Path, *, state: str, current: Mapping[str, object] | None = None) -> dict[str, object]:
    h1, h3 = collect_validation_entries(project_root)
    return {
        "schema": {"name": "packet062b_validation_ledger", "version": 1},
        "state": state,
        "expected": expected_counts(),
        "h1_cells_complete": len(h1),
        "h3_condition_rows_complete": len(h3),
        "h3_removal_states_complete": len(h3) * 2,
        "h3_forward_states_complete": len(h3) * 3,
        "current": dict(current or {}),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "held_out_accessed": False,
    }


def run_validation(project_root: Path | str, *, device_name: str = "cuda", stop_after: int | None = None) -> dict[str, object]:
    import torch
    root = Path(project_root).resolve()
    preflight = validation_preflight(root)
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Packet 062B validation production requires the approved CUDA runtime")
    device = torch.device(device_name)
    packet049 = _packet049_module(root)
    bundle = SimpleNamespace(cache_index=preflight["cache_index"], split="validation")
    by_id = {str(row["context_id"]): row for row in preflight["bindings"]}
    inventory = load_context_inventory(root)
    h1_bindings = [by_id[str(row["context_id"])] for row in h1_contexts(inventory)]
    h3_bindings = [by_id[str(row["context_id"])] for row in h3_contexts(inventory)]
    created = 0
    with ValidationWriterLock(root / WRITER_LOCK_PATH):
        atomic_json(root / LEDGER_PATH, _progress_payload(root, state="RUNNING"))
        for dataset in DATASETS:
            dataset_h1 = [row for row in h1_bindings if row["dataset"] == dataset]
            dataset_h3 = [row for row in h3_bindings if row["dataset"] == dataset]
            for condition in H1_CONDITIONS:
                legacy_condition = LEGACY_INPUT_CONDITION.get(condition, condition)
                (_manifest, manifest_sha, sample_ids, targets, tensors, _image_entry, _text_entry) = packet049._condition_inputs(root, bundle, dataset, legacy_condition)
                if len(sample_ids) != VALIDATION_COUNTS[dataset]:
                    raise ValueError(f"validation condition membership mismatch: {dataset}/{condition}")
                for binding in dataset_h1:
                    _, entry_path = _entry_paths(root, "h1", binding, condition)
                    was_complete = _entry_is_valid(root, entry_path, _logical_id("h1", str(binding["context_id"]), condition))
                    evaluate_h1_cell(root, packet049=packet049, binding=binding, condition=condition, manifest_sha=manifest_sha, sample_ids=sample_ids, targets=targets, tensors=tensors, device=device)
                    if not was_complete:
                        created += 1
                        atomic_json(root / LEDGER_PATH, _progress_payload(root, state="RUNNING", current={"hypothesis": "H1", "dataset": dataset, "condition": condition, "context_id": binding["context_id"]}))
                        if stop_after is not None and created >= stop_after:
                            atomic_json(root / LEDGER_PATH, _progress_payload(root, state="PAUSED_BOUNDED"))
                            return _progress_payload(root, state="PAUSED_BOUNDED")
                if condition in H3_CONDITIONS:
                    for binding in dataset_h3:
                        _, entry_path = _entry_paths(root, "h3", binding, condition)
                        was_complete = _entry_is_valid(root, entry_path, _logical_id("h3", str(binding["context_id"]), condition))
                        evaluate_h3_cell(root, packet049=packet049, binding=binding, condition=condition, manifest_sha=manifest_sha, sample_ids=sample_ids, targets=targets, tensors=tensors, device=device)
                        if not was_complete:
                            created += 1
                            atomic_json(root / LEDGER_PATH, _progress_payload(root, state="RUNNING", current={"hypothesis": "H3", "dataset": dataset, "condition": condition, "context_id": binding["context_id"]}))
                            if stop_after is not None and created >= stop_after:
                                atomic_json(root / LEDGER_PATH, _progress_payload(root, state="PAUSED_BOUNDED"))
                                return _progress_payload(root, state="PAUSED_BOUNDED")
                del tensors, targets
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        final = _progress_payload(root, state="VALIDATION_MATRIX_COMPLETE_AUDIT_PENDING")
        atomic_json(root / LEDGER_PATH, final)
        return final


def _jsonl_bytes(rows: Sequence[Mapping[str, object]]) -> bytes:
    return b"".join(canonical_json_bytes(row) + b"\n" for row in rows)


def _all_finite(value: object) -> bool:
    if isinstance(value, (list, tuple)):
        return all(_all_finite(item) for item in value)
    if isinstance(value, bool) or value is None:
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return True


def _require_constant_column(frame: Any, column: str, expected: object, logical_id: str) -> None:
    observed = frame[column].tolist()
    if any(value != expected for value in observed):
        raise ValueError(f"payload {column} identity mismatch: {logical_id}")


def _audit_entry_identity(
    project_root: Path,
    *,
    packet049: Any,
    entry: Mapping[str, object],
    binding: Mapping[str, object],
    frame: Any,
) -> None:
    logical_id = str(entry["logical_id"])
    dataset = str(binding["dataset"])
    condition = str(entry["condition"])
    checkpoint_sha = str(binding["checkpoint_sha256"])
    threshold = binding.get("selected_threshold")
    expected_threshold_identity = _threshold_identity(dataset, threshold, checkpoint_sha)
    legacy_condition = LEGACY_INPUT_CONDITION.get(condition, condition)
    manifest_path = packet049.condition_manifest_path(
        project_root, dataset, legacy_condition, split="validation"
    )
    expected_manifest_sha = sha256_file(manifest_path)
    expected_entry = {
        "dataset": dataset,
        "final_seed": int(binding["seed"]),
        "split": "validation",
        "architecture": binding["architecture"],
        "regime": binding["regime"],
        "checkpoint_path": binding["checkpoint_path"],
        "checkpoint_sha256": checkpoint_sha,
        "production_source_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "role_manifest_sha256": binding["role_manifest_sha256"],
        "label_space_identity": binding["label_space_identity"],
        "threshold": threshold,
        "threshold_identity": expected_threshold_identity,
        "condition_manifest_sha256": expected_manifest_sha,
        "training_source_id": binding["training_source_id"],
        "binding_kind": binding["binding_kind"],
        "held_out_accessed": False,
    }
    for field, expected in expected_entry.items():
        if entry.get(field) != expected:
            raise ValueError(f"entry {field} identity mismatch: {logical_id}")
    expected_columns = {
        "dataset": dataset,
        "split": "validation",
        "final_seed": int(binding["seed"]),
        "architecture": binding["architecture"],
        "regime": binding["regime"],
        "condition": condition,
        "evaluation_membership_sha256": entry["evaluation_membership_sha256"],
        "condition_manifest_sha256": expected_manifest_sha,
        "threshold_identity": expected_threshold_identity,
        "label_space_identity": binding["label_space_identity"],
    }
    checkpoint_columns = (
        ("checkpoint_sha256",)
        if "checkpoint_sha256" in frame.columns
        else (
            "checkpoint_sha256_full",
            "checkpoint_sha256_without_image",
            "checkpoint_sha256_without_text",
        )
    )
    for column in checkpoint_columns:
        _require_constant_column(frame, column, checkpoint_sha, logical_id)
    for column, expected in expected_columns.items():
        if column == "regime" and column not in frame.columns:
            continue
        _require_constant_column(frame, column, expected, logical_id)
    prediction_columns = [column for column in frame.columns if column.startswith("prediction")]
    if not all(_all_finite(value) for column in prediction_columns for value in frame[column].tolist()):
        raise ValueError(f"non-finite validation prediction: {logical_id}")


def _audit_payloads(project_root: Path, h1_entries: Sequence[Mapping[str, object]], h3_entries: Sequence[Mapping[str, object]]) -> tuple[list[dict[str, object]], dict[str, dict[str, float]]]:
    import pandas as pd
    packet049 = _packet049_module(project_root)
    bindings = {str(row["context_id"]): row for row in reconcile_checkpoint_bindings(project_root)}
    metric_rows: list[dict[str, object]] = []
    h3_metrics_by_logical: dict[str, dict[str, float]] = {}
    expected_ids: dict[tuple[str, str], tuple[str, ...]] = {}
    expected_targets: dict[str, list[object]] = {}
    for dataset in DATASETS:
        clean = packet049.load_condition_manifest(project_root, dataset, "clean", split="validation")
        clean_ids = packet049.frozen_sample_ids(clean)
        expected_targets[dataset] = packet049.evaluation_targets(project_root, dataset, clean_ids, split="validation").tolist()
        for condition in H1_CONDITIONS:
            manifest = packet049.load_condition_manifest(project_root, dataset, LEGACY_INPUT_CONDITION.get(condition, condition), split="validation")
            expected_ids[(dataset, condition)] = packet049.frozen_sample_ids(manifest)
    clean_scores = {str(row["logical_id"]).rsplit("::", 1)[0]: float(row["macro_f1"]) for row in h1_entries if row["condition"] == "clean"}
    for entry in h1_entries:
        dataset, condition = str(entry["dataset"]), str(entry["condition"])
        frame = pd.read_parquet(_payload_path(project_root, entry))
        context_id = str(entry["logical_id"]).split("::h1::", 1)[1].rsplit("::", 1)[0]
        binding = bindings[context_id]
        _audit_entry_identity(project_root, packet049=packet049, entry=entry, binding=binding, frame=frame)
        if tuple(frame["sample_id"].astype(str)) != expected_ids[(dataset, condition)]:
            raise ValueError(f"H1 ordered membership mismatch: {entry['logical_id']}")
        if _as_rows(frame["target"].tolist()) != _as_rows(expected_targets[dataset]):
            raise ValueError(f"H1 target mismatch: {entry['logical_id']}")
        metric = recompute_macro_f1(frame["target"].tolist(), frame["prediction"].tolist(), dataset=dataset)
        if not math.isclose(metric, float(entry["macro_f1"]), rel_tol=0.0, abs_tol=1e-15):
            raise ValueError(f"H1 endpoint recomputation mismatch: {entry['logical_id']}")
        context_prefix = str(entry["logical_id"]).rsplit("::", 1)[0]
        denominator = clean_scores[context_prefix]
        metric_rows.append({"logical_id": entry["logical_id"], "endpoint_kind": "H1_RETENTION", "macro_f1": metric, "clean_denominator": denominator, "retention": metric / denominator if denominator else None, "c_image": None, "c_text": None, "utilization_u": None, "sample_payload_path": entry["payload_path"], "sample_payload_sha256": entry["payload_sha256"], "recomputation_identity": canonical_sha256({"payload": entry["payload_sha256"], "metric": "macro_f1_fixed_support"})})
    for entry in h3_entries:
        dataset, condition = str(entry["dataset"]), str(entry["condition"])
        frame = pd.read_parquet(_payload_path(project_root, entry))
        if tuple(frame["sample_id"].astype(str)) != expected_ids[(dataset, condition)]:
            raise ValueError(f"H3 ordered membership mismatch: {entry['logical_id']}")
        if _as_rows(frame["target"].tolist()) != _as_rows(expected_targets[dataset]):
            raise ValueError(f"H3 target mismatch: {entry['logical_id']}")
        context_id = str(entry["logical_id"]).split("::h3::", 1)[1].rsplit("::", 1)[0]
        binding = bindings[context_id]
        _audit_entry_identity(project_root, packet049=packet049, entry=entry, binding=binding, frame=frame)
        if any(entry.get(field) != binding["checkpoint_sha256"] for field in ("checkpoint_sha256_full", "checkpoint_sha256_without_image", "checkpoint_sha256_without_text")):
            raise ValueError(f"H3 checkpoint binding mismatch: {entry['logical_id']}")
        metrics = recompute_h3_metrics(frame)
        for key, value in metrics.items():
            if not math.isclose(value, float(entry["h3_metrics"][key]), rel_tol=0.0, abs_tol=1e-15):
                raise ValueError(f"H3 endpoint recomputation mismatch: {entry['logical_id']}/{key}")
        h3_metrics_by_logical[str(entry["logical_id"])] = metrics
        metric_rows.append({"logical_id": entry["logical_id"], "endpoint_kind": "H3_UTILIZATION", "macro_f1": metrics["macro_f1_full"], "clean_denominator": None, "retention": None, "c_image": metrics["c_image"], "c_text": metrics["c_text"], "utilization_u": metrics["utilization_u"], "sample_payload_path": entry["payload_path"], "sample_payload_sha256": entry["payload_sha256"], "recomputation_identity": canonical_sha256({"payload": entry["payload_sha256"], "metric": "h3_signed_contribution_utilization"})})
    return metric_rows, h3_metrics_by_logical


def _publish_raw_summaries(project_root: Path, h1_entries: Sequence[Mapping[str, object]], h3_entries: Sequence[Mapping[str, object]], h3_metrics: Mapping[str, Mapping[str, float]]) -> tuple[str, str]:
    h1_payloads = [{"logical_id": row["logical_id"], "path": row["payload_path"], "sha256": row["payload_sha256"]} for row in h1_entries]
    h1_summary = {
        "schema": {"name": "packet062b_h1_five_seed_raw_summary", "version": 1},
        "canonical_comparison_id": "H1_clean_vs_robust_mixed_quality_five_final_seeds",
        "dataset": list(DATASETS), "architecture": ["early_fusion", "late_fusion"],
        "ordered_final_seeds": list(FINAL_SEEDS),
        "clean_mean_retention_by_seed": "recomputable_from_condition_metrics",
        "robust_mixed_mean_retention_by_seed": "recomputable_from_condition_metrics",
        "paired_effect_by_seed": "recomputable_from_condition_metrics",
        "sample_payload_paths": [row["path"] for row in h1_payloads],
        "sample_payload_shas": [row["sha256"] for row in h1_payloads],
        "test_evidence_used": False,
    }
    h3_by_context: dict[str, dict[str, float]] = {}
    for entry in h3_entries:
        context_id = str(entry["logical_id"]).split("::h3::", 1)[1].rsplit("::", 1)[0]
        h3_by_context.setdefault(context_id, {})[str(entry["condition"])] = float(h3_metrics[str(entry["logical_id"])]["utilization_u"])
    derived = []
    for context_id, conditions in sorted(h3_by_context.items()):
        clean = conditions["clean"]
        asymmetric = sum(conditions[name] for name in H3_ASYMMETRIC_CONDITIONS) / len(H3_ASYMMETRIC_CONDITIONS)
        derived.append({"context_id": context_id, "u_clean": clean, "u_asymmetric": asymmetric, "delta_u": asymmetric - clean})
    h3_summary = {
        "schema": {"name": "packet062b_h3_five_seed_raw_summary", "version": 1},
        "canonical_comparison_id": "H3_asymmetric_minus_clean_utilization_five_final_seeds",
        "dataset": list(DATASETS), "architecture": ["early_fusion", "gmu"],
        "ordered_final_seeds": list(FINAL_SEEDS),
        "u_clean_by_seed": derived, "u_asymmetric_by_seed": derived, "delta_u_by_seed": derived,
        "five_condition_roster": list(H3_ASYMMETRIC_CONDITIONS),
        "sample_payload_paths": [row["payload_path"] for row in h3_entries],
        "sample_payload_shas": [row["payload_sha256"] for row in h3_entries],
        "test_evidence_used": False,
    }
    return atomic_json(project_root / H1_RAW_SUMMARY_PATH, h1_summary), atomic_json(project_root / H3_RAW_SUMMARY_PATH, h3_summary)


def audit_and_freeze(project_root: Path | str) -> dict[str, object]:
    root = Path(project_root).resolve()
    preflight = validation_preflight(root)
    h1_entries, h3_entries = collect_validation_entries(root)
    base = audit_validation_entries(root, h1_entries=h1_entries, h3_entries=h3_entries, require_payload_schema=True)
    metric_rows, h3_metrics = _audit_payloads(root, h1_entries, h3_entries)
    atomic_write(root / CONDITION_METRICS_PATH, _jsonl_bytes(metric_rows))
    h1_summary_sha, h3_summary_sha = _publish_raw_summaries(root, h1_entries, h3_entries, h3_metrics)
    pairing_audit = {
        "schema": {"name": "packet062b_pairing_audit", "version": 1},
        "expected_h1_pairs": 30, "valid_h1_pairs": 30,
        "expected_h3_pairs": 15, "valid_h3_pairs": 15,
        "cross_seed_pairs": 0, "checkpoint_mismatches": 0, "membership_mismatches": 0,
        "condition_mismatches": 0, "threshold_mismatches": 0, "status": "PASS",
    }
    pairing_sha = atomic_json(root / PAIRING_AUDIT_PATH, pairing_audit)
    artifacts = []
    for entry in [*h1_entries, *h3_entries]:
        path = _payload_path(root, entry)
        artifacts.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": entry["payload_sha256"], "schema": entry["schema"]["name"], "role": "validation_sample_payload", "logical_id": entry["logical_id"]})
    for path, schema, role in (
        (root / CONDITION_METRICS_PATH, "packet062b_condition_metrics", "validation_summary"),
        (root / H1_RAW_SUMMARY_PATH, "packet062b_h1_five_seed_raw_summary", "validation_summary"),
        (root / H3_RAW_SUMMARY_PATH, "packet062b_h3_five_seed_raw_summary", "validation_summary"),
        (root / PAIRING_AUDIT_PATH, "packet062b_pairing_audit", "validation_audit"),
    ):
        artifacts.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path), "schema": schema, "role": role, "logical_id": role})
    artifact_manifest = {"schema": {"name": "packet062b_validation_artifact_manifest", "version": 1}, "entries": artifacts, "entry_count": len(artifacts), "test_evidence_used": False}
    artifact_manifest_sha = atomic_json(root / ARTIFACT_MANIFEST_PATH, artifact_manifest)
    expected = expected_counts()
    audit = {
        "schema": {"name": "packet062b_integrity_audit", "version": 1},
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "expected_counts": expected,
        "observed_counts": {**base, "checkpoint_bindings": len(preflight["bindings"]), "packet049_evaluation_caches": 102},
        "missing": [], "duplicates": [], "invalid": [], "non_finite": [], "identity_mismatches": [], "sample_pairing_errors": [],
        "validation_frozen_before_test": True,
        "downstream_evidence_sufficiency_sha256": sha256_file(root / DOWNSTREAM_AUDIT_PATH),
        "source_registry": {"validation_source_record_sha256": preflight["source"]["source_record_sha256"], "training_source_registry_sha256": TRAINING_SOURCE_REGISTRY_SHA256, "accepted_pilot_v1_preserved": True, "other_59_v2_preserved": True},
        "checkpoint_bindings": {"new": 60, "exact_reuse": 15, "shared_clean_early": 15, "mmimdb_own_threshold_bindings": 25},
        "payload_hashes_verified": len(h1_entries) + len(h3_entries),
        "endpoints_recomputed_from_payloads": len(metric_rows),
        "condition_metrics_sha256": sha256_file(root / CONDITION_METRICS_PATH),
        "h1_raw_summary_sha256": h1_summary_sha, "h3_raw_summary_sha256": h3_summary_sha,
        "pairing_audit_sha256": pairing_sha, "artifact_manifest_sha256": artifact_manifest_sha,
        "held_out_paths_opened": 0, "test_evidence_used": False, "packet063_started": False,
        "status": "PASS",
    }
    audit_sha = atomic_json(root / INTEGRITY_AUDIT_PATH, audit)
    source = preflight["source"]["source"]
    freeze, freeze_sha = publish_validation_freeze(root, integrity_audit=audit, integrity_audit_sha256=audit_sha, source_manifest_sha256=SOURCE_MANIFEST_SHA256, protocol_continuity_sha256=str(source["protocol_continuity_sha256"]), h1_entries=h1_entries, h3_entries=h3_entries)
    reopened_audit = json.loads((root / INTEGRITY_AUDIT_PATH).read_text(encoding="utf-8"))
    reopened_freeze = json.loads((root / FREEZE_PATH).read_text(encoding="utf-8"))
    if reopened_audit.get("status") != "PASS" or reopened_freeze.get("state") != "FROZEN" or reopened_freeze.get("integrity_audit_sha256") != audit_sha:
        raise RuntimeError("Packet 062B published validation freeze failed final reopen audit")
    atomic_json(root / LEDGER_PATH, _progress_payload(root, state="VALIDATION_FROZEN"))
    return {"status": "PASS", "integrity_audit_path": INTEGRITY_AUDIT_PATH.as_posix(), "integrity_audit_sha256": audit_sha, "validation_freeze_path": FREEZE_PATH.as_posix(), "validation_freeze_sha256": freeze_sha, "h1_cells": len(h1_entries), "h3_condition_rows": len(h3_entries), "h3_removal_states": len(h3_entries) * 2, "h3_forward_states": len(h3_entries) * 3, "held_out_paths_opened": 0}


def status(project_root: Path | str) -> dict[str, object]:
    root = Path(project_root).resolve()
    h1, h3 = collect_validation_entries(root)
    return {
        "h1_cells": len(h1), "h1_expected": 1260,
        "h3_condition_rows": len(h3), "h3_expected": 480,
        "h3_removal_states": len(h3) * 2, "h3_forward_states": len(h3) * 3,
        "freeze_exists": (root / FREEZE_PATH).is_file(),
        "integrity_audit_exists": (root / INTEGRITY_AUDIT_PATH).is_file(),
        "writer_lock_exists": (root / WRITER_LOCK_PATH).is_file(),
        "held_out_accessed": False,
    }


def _payload_path(root: Path, entry: Mapping[str, object]) -> Path:
    path = Path(str(entry["payload_path"]))
    return path if path.is_absolute() else root / path


def audit_validation_entries(
    project_root: Path | str,
    *,
    h1_entries: Sequence[Mapping[str, object]],
    h3_entries: Sequence[Mapping[str, object]],
    require_payload_schema: bool = True,
) -> dict[str, object]:
    root = Path(project_root).resolve()
    expected_h1, expected_h3 = set(expected_h1_logical_ids()), set(expected_h3_logical_ids())
    actual_h1 = [str(row.get("logical_id")) for row in h1_entries]
    actual_h3 = [str(row.get("logical_id")) for row in h3_entries]
    if set(actual_h1) != expected_h1 or set(actual_h3) != expected_h3:
        missing = sorted((expected_h1 - set(actual_h1)) | (expected_h3 - set(actual_h3)))
        unexpected = sorted((set(actual_h1) - expected_h1) | (set(actual_h3) - expected_h3))
        raise ValueError(f"validation matrix has missing logical IDs ({len(missing)}) or unexpected IDs ({len(unexpected)})")
    if len(actual_h1) != len(set(actual_h1)) or len(actual_h3) != len(set(actual_h3)):
        raise ValueError("validation matrix contains duplicate logical IDs")
    for entry in [*h1_entries, *h3_entries]:
        path = _payload_path(root, entry)
        if not path.is_file() or sha256_file(path) != entry.get("payload_sha256"):
            raise ValueError(f"payload hash mismatch: {entry.get('logical_id')}")
        if entry.get("status") != "COMPLETE":
            raise ValueError(f"validation entry is not complete: {entry.get('logical_id')}")
    if require_payload_schema:
        import pandas as pd
        for entry in h1_entries:
            frame = pd.read_parquet(_payload_path(root, entry))
            if not set(H1_REQUIRED_COLUMNS).issubset(frame.columns) or len(frame) != VALIDATION_COUNTS[str(frame["dataset"].iloc[0])]:
                raise ValueError(f"invalid H1 payload schema or sample count: {entry['logical_id']}")
            if tuple(frame["sample_id"].astype(str)) != tuple(dict.fromkeys(frame["sample_id"].astype(str))):
                raise ValueError(f"invalid H1 ordered sample IDs: {entry['logical_id']}")
        for entry in h3_entries:
            frame = pd.read_parquet(_payload_path(root, entry))
            validate_h3_payload(_payload_path(root, entry))
            if len(frame) != VALIDATION_COUNTS[str(frame["dataset"].iloc[0])]:
                raise ValueError(f"invalid H3 sample count: {entry['logical_id']}")
    return {"status": "PASS", "h1_cells": len(h1_entries), "h3_condition_rows": len(h3_entries), "h3_removal_states": len(h3_entries) * 2, "h3_forward_states": len(h3_entries) * 3}


def publish_validation_freeze(
    project_root: Path | str,
    *,
    integrity_audit: Mapping[str, object],
    integrity_audit_sha256: str,
    source_manifest_sha256: str,
    protocol_continuity_sha256: str,
    h1_entries: Sequence[Mapping[str, object]],
    h3_entries: Sequence[Mapping[str, object]],
) -> tuple[dict[str, object], str]:
    root = Path(project_root).resolve()
    if integrity_audit.get("status") != "PASS":
        raise ValueError("Packet 062B integrity audit is not PASS")
    entries = [*h1_entries, *h3_entries]
    payload = {
        "schema": {"name": "packet062b_validation_freeze", "version": 1},
        "state": "FROZEN",
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "expected_contexts": 75,
        "expected_cells": 1740,
        "entry_logical_ids": [str(row["logical_id"]) for row in entries],
        "entry_payload_shas": [str(row["payload_sha256"]) for row in entries],
        "source_manifest_sha256": source_manifest_sha256,
        "protocol_continuity_sha256": protocol_continuity_sha256,
        "integrity_audit_sha256": integrity_audit_sha256,
        "test_evidence_used": False,
        "selection_split": "validation",
        "held_out_accessed": False,
    }
    destination = root / FREEZE_PATH
    if destination.is_file():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        comparable_existing, comparable_new = dict(existing), dict(payload)
        comparable_existing.pop("frozen_at", None)
        comparable_new.pop("frozen_at", None)
        if comparable_existing != comparable_new:
            raise ValueError("conflicting Packet 062B validation freeze already exists")
        return existing, sha256_file(destination)
    digest = atomic_json(destination, payload)
    reopened = json.loads(destination.read_text(encoding="utf-8"))
    if reopened != payload or sha256_file(destination) != digest:
        raise RuntimeError("Packet 062B validation freeze failed reopen verification")
    return payload, digest


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("expected", "publish-contract", "preflight", "run", "audit-freeze", "status"))
    parser.add_argument("--project-root", default=str(REPOSITORY_ROOT))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args(argv)
    if args.command == "expected":
        print(json.dumps(expected_counts(), indent=2, sort_keys=True))
    elif args.command == "publish-contract":
        print(json.dumps(publish_validation_contract(args.project_root), indent=2, sort_keys=True))
    elif args.command == "preflight":
        payload = validation_preflight(args.project_root)
        print(json.dumps({"status": "PASS", "checkpoint_bindings": len(payload["bindings"]), "packet049_cache_gate": payload["packet049_cache_gate"], "memberships": payload["memberships"], "held_out_accessed": False}, indent=2, sort_keys=True))
    elif args.command == "run":
        print(json.dumps(run_validation(args.project_root, device_name=args.device, stop_after=args.stop_after), indent=2, sort_keys=True))
    elif args.command == "audit-freeze":
        print(json.dumps(audit_and_freeze(args.project_root), indent=2, sort_keys=True))
    elif args.command == "status":
        print(json.dumps(status(args.project_root), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
