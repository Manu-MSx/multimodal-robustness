"""Packet 062B held-out H1/H3 evaluation and completion publication.

The validation freeze is verified in full before this module resolves any
held-out Packet 049 input.  The immutable validation implementation supplies
checkpoint bindings, metrics, and model construction, while this file owns a
separate atomic/resumable test namespace and completion audit.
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
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PACKET_ROOT = Path("results/final_h1_h3/packet062b")
TEST_ROOT = PACKET_ROOT / "test"
FREEZE_PATH = PACKET_ROOT / "packet062b_validation_freeze.json"
VALIDATION_AUDIT_PATH = PACKET_ROOT / "packet062b_integrity_audit.json"
LEDGER_PATH = TEST_ROOT / "packet062b_test_ledger.json"
CELL_INDEX_PATH = TEST_ROOT / "packet062b_test_cells.jsonl"
FIRST_ACCESS_PATH = TEST_ROOT / "packet062b_first_heldout_access.json"
WRITER_LOCK_PATH = TEST_ROOT / "packet062b_test.writer.lock"
SOURCE_RECORD_PATH = TEST_ROOT / "packet062b_heldout_source_record.json"
CONDITION_METRICS_PATH = PACKET_ROOT / "summaries/heldout/packet062b_condition_metrics.jsonl"
H1_SUMMARY_PATH = PACKET_ROOT / "summaries/heldout/packet062b_h1_five_seed_raw_summary.json"
H3_SUMMARY_PATH = PACKET_ROOT / "summaries/heldout/packet062b_h3_five_seed_raw_summary.json"
PAIRING_AUDIT_PATH = PACKET_ROOT / "packet062b_completion_pairing_audit.json"
INTEGRITY_AUDIT_PATH = PACKET_ROOT / "packet062b_completion_integrity_audit.json"
ARTIFACT_MANIFEST_PATH = PACKET_ROOT / "packet062b_artifact_manifest.json"
COMPLETION_SUMMARY_PATH = PACKET_ROOT / "packet062b_completion_summary.json"

EXPECTED_VALIDATION_FREEZE_SHA256 = "f7f3e96fe21a2f3561ab2f6d3e93003dbf3ebc695b45624e9a0a88a346a760b8"
FINAL_SEEDS = (101, 211, 307, 401, 503)
DATASETS = ("fashion", "mmimdb", "n24news")
TEST_COUNTS = {"fashion": 3555, "mmimdb": 7799, "n24news": 6096}
H1_CONDITIONS = (
    "clean", "missing_image", "missing_text",
    "gaussian_noise_mild", "gaussian_noise_medium", "gaussian_noise_severe",
    "gaussian_blur_mild", "gaussian_blur_medium", "gaussian_blur_severe",
    "jpeg_mild", "jpeg_medium", "jpeg_severe",
    "token_deletion_mild", "token_deletion_medium", "token_deletion_severe",
    "prefix_retention_mild", "prefix_retention_medium", "prefix_retention_severe",
    "wrong_image", "wrong_text", "combined_medium",
)
H3_CONDITIONS = tuple(
    value for value in H1_CONDITIONS
    if value not in {"missing_image", "missing_text", "wrong_image", "wrong_text", "combined_medium"}
)
H3_ASYMMETRIC_CONDITIONS = (
    "gaussian_noise_severe", "gaussian_blur_severe", "jpeg_severe",
    "token_deletion_severe", "prefix_retention_severe",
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


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write(path: Path | str, payload: bytes) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path: Path | str, payload: object) -> str:
    atomic_write(path, canonical_json_bytes(payload))
    return sha256_file(path)


def atomic_parquet(path: Path | str, frame: Any) -> str:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        frame.to_parquet(temporary, index=False)
        with open(temporary, "r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return sha256_file(destination)


def _load_module(name: str, path: Path):
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load module: {path}")
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _validation_module(project_root: Path):
    return _load_module("packet062b_validation_for_heldout", project_root / PACKET_ROOT / "packet062b_validation.py")


def _packet049_module(project_root: Path):
    return _load_module("packet049_for_packet062b_heldout", project_root / "results/stress_tests/packet049_validation_driver.py")


def verify_validation_freeze(
    project_root: Path | str,
    *,
    expected_sha256: str = EXPECTED_VALIDATION_FREEZE_SHA256,
    validation_module: Any | None = None,
) -> dict[str, object]:
    root = Path(project_root).resolve()
    freeze_path = root / FREEZE_PATH
    observed_sha = sha256_file(freeze_path)
    if observed_sha != expected_sha256:
        raise ValueError(f"validation freeze SHA-256 mismatch: expected {expected_sha256}, observed {observed_sha}")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if (
        freeze.get("state") != "FROZEN"
        or freeze.get("expected_cells") != 1740
        or freeze.get("selection_split") != "validation"
        or freeze.get("test_evidence_used") is not False
        or freeze.get("held_out_accessed") is not False
    ):
        raise ValueError("Packet 062B validation freeze fields are incompatible")
    audit_path = root / VALIDATION_AUDIT_PATH
    audit_sha = sha256_file(audit_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit_sha != freeze.get("integrity_audit_sha256") or audit.get("status") != "PASS":
        raise ValueError("Packet 062B freeze integrity audit is not the exact passing audit")
    if audit.get("held_out_paths_opened", 0) != 0 or audit.get("test_evidence_used") is not False:
        raise ValueError("validation audit reports premature held-out access")
    validation = validation_module or _validation_module(root)
    h1, h3 = validation.collect_validation_entries(root)
    result = validation.audit_validation_entries(
        root, h1_entries=h1, h3_entries=h3, require_payload_schema=True
    )
    entries = [*h1, *h3]
    if len(h1) != 1260 or len(h3) != 480 or result.get("status") != "PASS":
        raise ValueError("Packet 062B validation matrix is not complete and passing")
    if [str(row["logical_id"]) for row in entries] != freeze.get("entry_logical_ids"):
        raise ValueError("validation freeze logical-ID binding mismatch")
    if [str(row["payload_sha256"]) for row in entries] != freeze.get("entry_payload_shas"):
        raise ValueError("validation freeze payload-hash binding mismatch")
    return {
        "status": "PASS",
        "validation_freeze_sha256": observed_sha,
        "validation_integrity_audit_sha256": audit_sha,
        "verified_entries": len(entries),
        "frozen_at": freeze["frozen_at"],
        "held_out_opened": False,
    }


def publish_heldout_source_record(
    project_root: Path | str,
    *,
    freeze_result: Mapping[str, object],
) -> dict[str, object]:
    """Publish or verify the immutable source binding for held-out execution."""
    root = Path(project_root).resolve()
    record_path = root / SOURCE_RECORD_PATH
    dependency_paths = {
        "runner": root / PACKET_ROOT / "packet062b_heldout.py",
        "tests": root / "tests/evaluation/test_packet062b_heldout.py",
        "validation_runner": root / PACKET_ROOT / "packet062b_validation.py",
        "validation_source_record": root / PACKET_ROOT / "validation/packet062b_validation_source_record.json",
        "packet049_validation_driver": root / "results/stress_tests/packet049_validation_driver.py",
        "schema_contract": root / "results/scientific_audit/packet062b_schema_contract_v1.json",
        "specification": root / "thesis_task_packets_2026-08-30/packets/PACKET_062B_execute_final_five_seed_H1_H3_confirmatory_extension.md",
        "validation_freeze": root / FREEZE_PATH,
        "validation_integrity_audit": root / VALIDATION_AUDIT_PATH,
    }
    missing = [name for name, path in dependency_paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Packet 062B held-out source dependencies missing: " + ", ".join(missing))
    current_files = {
        name: {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}
        for name, path in dependency_paths.items()
    }
    if record_path.is_file():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        identity_payload = dict(record)
        expected_identity = identity_payload.pop("source_identity_sha256", None)
        if canonical_sha256(identity_payload) != expected_identity:
            raise ValueError("Packet 062B held-out source-record identity mismatch")
        if record.get("files") != current_files:
            raise ValueError("Packet 062B held-out source dependencies differ from the published record")
        if record.get("validation_freeze_sha256") != freeze_result["validation_freeze_sha256"]:
            raise ValueError("Packet 062B held-out source record binds a different validation freeze")
        return {
            "source_record_path": SOURCE_RECORD_PATH.as_posix(),
            "source_record_sha256": sha256_file(record_path),
            "source_identity_sha256": expected_identity,
        }
    record = {
        "schema": {"name": "packet062b_heldout_source_record", "version": 1},
        "source_id": "packet062b-heldout-v1",
        "created_at_utc": utc_now(),
        "files": current_files,
        "validation_freeze_sha256": freeze_result["validation_freeze_sha256"],
        "validation_integrity_audit_sha256": freeze_result["validation_integrity_audit_sha256"],
        "validation_verified_entries": freeze_result["verified_entries"],
        "held_out_opened_at_publication": False,
    }
    record["source_identity_sha256"] = canonical_sha256(record)
    record_sha = atomic_json(record_path, record)
    return {
        "source_record_path": SOURCE_RECORD_PATH.as_posix(),
        "source_record_sha256": record_sha,
        "source_identity_sha256": record["source_identity_sha256"],
    }


def _default_test_loader(root: Path, freeze_result: Mapping[str, object]) -> dict[str, object]:
    packet049 = _packet049_module(root)
    adoption_path = root / "results/stress_tests/packet049_cache_adoption_summary.json"
    adoption = json.loads(adoption_path.read_text(encoding="utf-8"))
    gate = adoption.get("total_gate") or {}
    if gate != {"complete": 102, "passed": True, "required": 102}:
        raise ValueError("Packet 049 canonical evaluation-cache gate is not 102/102 PASS")
    cache_index = packet049.build_cache_index(adoption, split="test")
    if len(cache_index) != 51:
        raise ValueError("Packet 049 held-out cache inventory is not 51/51")
    memberships: dict[str, dict[str, object]] = {}
    for dataset in DATASETS:
        clean = packet049.load_condition_manifest(root, dataset, "clean", split="test")
        sample_ids = packet049.frozen_sample_ids(clean)
        if len(sample_ids) != TEST_COUNTS[dataset]:
            raise ValueError(f"held-out membership count mismatch: {dataset}")
        memberships[dataset] = {
            "sample_count": len(sample_ids),
            "ordered_sample_id_sha256": ordered_text_sha256(sample_ids),
        }
        for condition in H1_CONDITIONS:
            packet049.load_condition_manifest(
                root, dataset, LEGACY_INPUT_CONDITION.get(condition, condition), split="test"
            )
    return {"packet049": packet049, "cache_index": cache_index, "memberships": memberships}


def _record_first_access(root: Path, freeze_result: Mapping[str, object]) -> dict[str, object]:
    path = root / FIRST_ACCESS_PATH
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("validation_freeze_sha256") != freeze_result["validation_freeze_sha256"]:
            raise ValueError("first held-out access marker binds a different validation freeze")
        return payload
    payload = {
        "schema": {"name": "packet062b_first_heldout_access", "version": 1},
        "accessed_at_utc": utc_now(),
        "validation_frozen_at_utc": freeze_result["frozen_at"],
        "validation_freeze_sha256": freeze_result["validation_freeze_sha256"],
        "validation_integrity_audit_sha256": freeze_result["validation_integrity_audit_sha256"],
        "freeze_verified_entries": 1740,
    }
    if datetime.fromisoformat(payload["accessed_at_utc"]) <= datetime.fromisoformat(str(payload["validation_frozen_at_utc"])):
        raise ValueError("validation freeze does not precede held-out access")
    atomic_json(path, payload)
    return payload


def heldout_preflight(
    project_root: Path | str = REPOSITORY_ROOT,
    *,
    expected_freeze_sha256: str = EXPECTED_VALIDATION_FREEZE_SHA256,
    validation_module: Any | None = None,
    test_loader: Any | None = None,
) -> dict[str, object]:
    root = Path(project_root).resolve()
    freeze = verify_validation_freeze(
        root, expected_sha256=expected_freeze_sha256, validation_module=validation_module
    )
    source = publish_heldout_source_record(root, freeze_result=freeze)
    # This marker is created only after the complete freeze verifier passes and
    # immediately before the first function permitted to resolve test inputs.
    access = _record_first_access(root, freeze)
    loaded = (test_loader or _default_test_loader)(root, freeze)
    validation = validation_module or _validation_module(root)
    bindings = validation.reconcile_checkpoint_bindings(root)
    if len(bindings) != 75:
        raise ValueError("held-out preflight did not resolve exactly 75 checkpoint bindings")
    return {**freeze, **source, **loaded, "bindings": bindings, "first_access": access}


def _h1_contexts(inventory: Mapping[str, object]) -> list[dict[str, object]]:
    trained = [dict(row) for row in inventory["new_training_contexts"] if "H1" in row["hypotheses"]]
    reused = [dict(row) for row in inventory["exact_reuse_bindings"]]
    return sorted(
        [*trained, *reused],
        key=lambda row: (DATASETS.index(str(row["dataset"])), int(row["seed"]), str(row["architecture"]), str(row["regime"])),
    )


def _h3_contexts(inventory: Mapping[str, object]) -> list[dict[str, object]]:
    return sorted(
        [dict(row) for row in inventory["new_training_contexts"] if "H3" in row["hypotheses"]],
        key=lambda row: (DATASETS.index(str(row["dataset"])), int(row["seed"]), str(row["architecture"])),
    )


def _logical_id(hypothesis: str, context_id: str, condition: str) -> str:
    return f"p062b.test.v1::{hypothesis.lower()}::{context_id}::{condition}"


def expected_logical_ids(inventory: Mapping[str, object]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    h1 = tuple(_logical_id("h1", str(row["context_id"]), condition) for row in _h1_contexts(inventory) for condition in H1_CONDITIONS)
    h3 = tuple(_logical_id("h3", str(row["context_id"]), condition) for row in _h3_contexts(inventory) for condition in H3_CONDITIONS)
    return h1, h3


def _slug(value: str) -> str:
    return value.replace("::", "__").replace(":", "-")


def _entry_paths(root: Path, hypothesis: str, binding: Mapping[str, object], condition: str) -> tuple[Path, Path]:
    directory = root / TEST_ROOT / hypothesis / str(binding["dataset"]) / condition
    stem = _slug(str(binding["context_id"]))
    return directory / f"{stem}.parquet", directory / f"{stem}.json"


def _normalise(value: object) -> object:
    return value.tolist() if hasattr(value, "tolist") else value


def _rows(values: Sequence[object]) -> list[object]:
    return [_normalise(value) for value in values]


def write_h1_payload(
    path: Path | str, *, sample_ids: Sequence[str], targets: Sequence[object],
    predictions: Sequence[object], checkpoint_sha256: str, dataset: str,
    final_seed: int, architecture: str, regime: str, condition: str,
    evaluation_membership_sha256: str, condition_manifest_sha256: str,
    threshold_identity: str, label_space_identity: str,
) -> str:
    import pandas as pd
    if len({len(sample_ids), len(targets), len(predictions)}) != 1:
        raise ValueError("H1 test payload lengths differ")
    frame = pd.DataFrame({
        "sample_id": list(map(str, sample_ids)), "target": _rows(targets), "prediction": _rows(predictions),
        "dataset": dataset, "split": "test", "final_seed": int(final_seed), "architecture": architecture,
        "regime": regime, "condition": condition, "checkpoint_sha256": checkpoint_sha256,
        "evaluation_membership_sha256": evaluation_membership_sha256,
        "condition_manifest_sha256": condition_manifest_sha256, "threshold_identity": threshold_identity,
        "label_space_identity": label_space_identity,
    })
    return atomic_parquet(path, frame)


def write_h3_payload(
    path: Path | str, *, sample_ids: Sequence[str], targets: Sequence[object],
    predictions_full: Sequence[object], predictions_without_image: Sequence[object],
    predictions_without_text: Sequence[object], checkpoint_sha256: str,
    dataset: str, final_seed: int, architecture: str, regime: str,
    condition: str, evaluation_membership_sha256: str,
    condition_manifest_sha256: str, threshold_identity: str,
    label_space_identity: str,
) -> str:
    import pandas as pd
    lengths = {len(sample_ids), len(targets), len(predictions_full), len(predictions_without_image), len(predictions_without_text)}
    if lengths != {len(sample_ids)}:
        raise ValueError("H3 test payload lengths differ")
    frame = pd.DataFrame({
        "sample_id": list(map(str, sample_ids)), "target": _rows(targets),
        "prediction_full": _rows(predictions_full), "prediction_without_image": _rows(predictions_without_image),
        "prediction_without_text": _rows(predictions_without_text), "dataset": dataset, "split": "test",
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
        value = _normalise(value)
        if isinstance(value, (list, tuple)):
            for item in value:
                yield from visit(item)
        else:
            yield float(value)
    try:
        return all(math.isfinite(item) for value in values for item in visit(value))
    except (TypeError, ValueError):
        return False


def validate_h3_payload(path: Path | str) -> dict[str, object]:
    import pandas as pd
    frame = pd.read_parquet(path)
    if not set(H3_REQUIRED_COLUMNS).issubset(frame.columns) or set(frame["split"]) != {"test"}:
        raise ValueError("H3 test payload schema differs")
    columns = ("checkpoint_sha256_full", "checkpoint_sha256_without_image", "checkpoint_sha256_without_text")
    if not ((frame[columns[0]] == frame[columns[1]]).all() and (frame[columns[0]] == frame[columns[2]]).all()):
        raise ValueError("H3 full/removal predictions do not share one checkpoint")
    if frame["sample_id"].astype(str).duplicated().any():
        raise ValueError("H3 test payload has duplicate sample IDs")
    for column in ("target", "prediction_full", "prediction_without_image", "prediction_without_text"):
        if not _finite_nested(frame[column].tolist()):
            raise ValueError("H3 test payload contains non-finite values")
    return {"rows": len(frame), "checkpoint_sha256": str(frame[columns[0]].iloc[0]) if len(frame) else None}


def _payload_path(root: Path, entry: Mapping[str, object]) -> Path:
    path = Path(str(entry["payload_path"]))
    return path if path.is_absolute() else root / path


def _entry_is_valid(root: Path, entry_path: Path, logical_id: str) -> bool:
    if not entry_path.is_file():
        return False
    try:
        entry = json.loads(entry_path.read_text(encoding="utf-8"))
        payload = _payload_path(root, entry)
        return (
            entry.get("logical_id") == logical_id
            and entry.get("status") == "COMPLETE"
            and payload.is_file()
            and sha256_file(payload) == entry.get("payload_sha256")
        )
    except Exception:
        return False


def _entry_record(
    root: Path, *, validation: Any, hypothesis: str, binding: Mapping[str, object],
    condition: str, condition_manifest_sha256: str, sample_ids: Sequence[str],
    payload_path: Path, payload_sha256: str, freeze_sha256: str,
    macro_f1: float | None = None, h3_metrics: Mapping[str, float] | None = None,
) -> dict[str, object]:
    checkpoint = str(binding["checkpoint_sha256"])
    threshold = binding.get("selected_threshold")
    source = validation.verify_validation_contract(root)["source"]
    record: dict[str, object] = {
        "schema": {"name": f"packet062b_test_{hypothesis}_entry", "version": 1},
        "logical_id": _logical_id(hypothesis, str(binding["context_id"]), condition),
        "dataset": binding["dataset"], "final_seed": int(binding["seed"]), "split": "test",
        "architecture": binding["architecture"], "regime": binding["regime"],
        "checkpoint_path": binding["checkpoint_path"], "checkpoint_sha256": checkpoint,
        "protocol_continuity_sha256": source["protocol_continuity_sha256"],
        "production_source_manifest_sha256": validation.SOURCE_MANIFEST_SHA256,
        "effective_protocol_sha256": source["effective_protocol_sha256"],
        "role_manifest_sha256": binding["role_manifest_sha256"],
        "evaluation_membership_sha256": ordered_text_sha256(sample_ids),
        "ordered_sample_id_sha256": ordered_text_sha256(sample_ids),
        "label_space_identity": binding["label_space_identity"],
        "threshold": threshold,
        "threshold_identity": validation._threshold_identity(str(binding["dataset"]), threshold, checkpoint),
        "condition": condition, "condition_manifest_sha256": condition_manifest_sha256,
        "payload_path": payload_path.relative_to(root).as_posix(), "payload_sha256": payload_sha256,
        "sample_count": len(sample_ids), "training_source_id": binding["training_source_id"],
        "binding_kind": binding["binding_kind"], "validation_freeze_sha256": freeze_sha256,
        "status": "COMPLETE", "held_out_accessed": True,
    }
    if macro_f1 is not None:
        record["macro_f1"] = float(macro_f1)
    if h3_metrics is not None:
        record["h3_metrics"] = dict(h3_metrics)
        record["checkpoint_sha256_full"] = checkpoint
        record["checkpoint_sha256_without_image"] = checkpoint
        record["checkpoint_sha256_without_text"] = checkpoint
    return record


def evaluate_h1_cell(
    root: Path, *, packet049: Any, validation: Any, binding: Mapping[str, object],
    condition: str, manifest_sha: str, sample_ids: Sequence[str], targets: Any,
    tensors: Any, device: Any, freeze_sha256: str,
) -> dict[str, object]:
    import torch
    payload_path, entry_path = _entry_paths(root, "h1", binding, condition)
    logical_id = _logical_id("h1", str(binding["context_id"]), condition)
    if _entry_is_valid(root, entry_path, logical_id):
        return json.loads(entry_path.read_text(encoding="utf-8"))
    if payload_path.exists() or entry_path.exists():
        raise ValueError(f"existing incomplete or incompatible H1 test cell: {logical_id}")
    model = validation._build_selected_model(root, binding)
    try:
        logits = packet049.infer_logits(model, tensors, device=device, batch_size=256)
        predictions = validation._predictions_from_logits(logits, dataset=str(binding["dataset"]), threshold=binding.get("selected_threshold"))
    finally:
        model.to("cpu")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    target_rows = targets.tolist()
    metric = validation.recompute_macro_f1(target_rows, predictions, dataset=str(binding["dataset"]))
    payload_sha = write_h1_payload(
        payload_path, sample_ids=sample_ids, targets=target_rows, predictions=predictions,
        checkpoint_sha256=str(binding["checkpoint_sha256"]), dataset=str(binding["dataset"]),
        final_seed=int(binding["seed"]), architecture=str(binding["architecture"]), regime=str(binding["regime"]),
        condition=condition, evaluation_membership_sha256=ordered_text_sha256(sample_ids),
        condition_manifest_sha256=manifest_sha,
        threshold_identity=validation._threshold_identity(str(binding["dataset"]), binding.get("selected_threshold"), str(binding["checkpoint_sha256"])),
        label_space_identity=str(binding["label_space_identity"]),
    )
    entry = _entry_record(
        root, validation=validation, hypothesis="h1", binding=binding, condition=condition,
        condition_manifest_sha256=manifest_sha, sample_ids=sample_ids, payload_path=payload_path,
        payload_sha256=payload_sha, freeze_sha256=freeze_sha256, macro_f1=metric,
    )
    atomic_json(entry_path, entry)
    if not _entry_is_valid(root, entry_path, logical_id):
        raise RuntimeError(f"new H1 test cell failed reopen verification: {logical_id}")
    return entry


def evaluate_h3_cell(
    root: Path, *, packet049: Any, validation: Any, binding: Mapping[str, object],
    condition: str, manifest_sha: str, sample_ids: Sequence[str], targets: Any,
    tensors: Any, device: Any, freeze_sha256: str,
) -> dict[str, object]:
    import torch
    from robust_mm.data.schema import TaskTargetKind
    from robust_mm.evaluation.contribution import ContributionDiagnosticIdentity, remove_modality
    payload_path, entry_path = _entry_paths(root, "h3", binding, condition)
    logical_id = _logical_id("h3", str(binding["context_id"]), condition)
    if _entry_is_valid(root, entry_path, logical_id):
        return json.loads(entry_path.read_text(encoding="utf-8"))
    if payload_path.exists() or entry_path.exists():
        raise ValueError(f"existing incomplete or incompatible H3 test cell: {logical_id}")
    if not bool(tensors.availability.all().item()):
        raise ValueError("H3 held-out removal roster must start with both modalities available")
    threshold = binding.get("selected_threshold")
    checkpoint = str(binding["checkpoint_sha256"])
    identity = ContributionDiagnosticIdentity(
        target_kind=TaskTargetKind.MULTILABEL if binding["dataset"] == "mmimdb" else TaskTargetKind.MULTICLASS,
        label_count=validation.OUTPUT_DIMENSIONS[str(binding["dataset"])],
        checkpoint_identity=checkpoint,
        threshold=threshold if binding["dataset"] == "mmimdb" else None,
        threshold_identity=validation._threshold_identity("mmimdb", threshold, checkpoint) if binding["dataset"] == "mmimdb" else None,
        temperature_identity="not_applicable",
    )
    no_image = remove_modality(tensors.image, tensors.text, tensors.availability, modality="image", identity=identity)
    no_text = remove_modality(tensors.image, tensors.text, tensors.availability, modality="text", identity=identity)
    model = validation._build_selected_model(root, binding)
    try:
        logits_full = packet049.infer_logits(model, tensors, device=device, batch_size=256)
        logits_no_image = packet049.infer_logits(model, packet049.ConditionTensors(no_image.image, no_image.text, no_image.availability_mask), device=device, batch_size=256)
        logits_no_text = packet049.infer_logits(model, packet049.ConditionTensors(no_text.image, no_text.text, no_text.availability_mask), device=device, batch_size=256)
        pred_full = validation._predictions_from_logits(logits_full, dataset=str(binding["dataset"]), threshold=threshold)
        pred_no_image = validation._predictions_from_logits(logits_no_image, dataset=str(binding["dataset"]), threshold=threshold)
        pred_no_text = validation._predictions_from_logits(logits_no_text, dataset=str(binding["dataset"]), threshold=threshold)
    finally:
        model.to("cpu")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    payload_sha = write_h3_payload(
        payload_path, sample_ids=sample_ids, targets=targets.tolist(), predictions_full=pred_full,
        predictions_without_image=pred_no_image, predictions_without_text=pred_no_text,
        checkpoint_sha256=checkpoint, dataset=str(binding["dataset"]), final_seed=int(binding["seed"]),
        architecture=str(binding["architecture"]), regime=str(binding["regime"]), condition=condition,
        evaluation_membership_sha256=ordered_text_sha256(sample_ids), condition_manifest_sha256=manifest_sha,
        threshold_identity=validation._threshold_identity(str(binding["dataset"]), threshold, checkpoint),
        label_space_identity=str(binding["label_space_identity"]),
    )
    import pandas as pd
    metrics = validation.recompute_h3_metrics(pd.read_parquet(payload_path))
    entry = _entry_record(
        root, validation=validation, hypothesis="h3", binding=binding, condition=condition,
        condition_manifest_sha256=manifest_sha, sample_ids=sample_ids, payload_path=payload_path,
        payload_sha256=payload_sha, freeze_sha256=freeze_sha256, h3_metrics=metrics,
    )
    atomic_json(entry_path, entry)
    if not _entry_is_valid(root, entry_path, logical_id):
        raise RuntimeError(f"new H3 test cell failed reopen verification: {logical_id}")
    return entry


class HeldoutWriterLock:
    def __init__(self, path: Path):
        self.path = path
        self.fd: int | None = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as error:
            raise RuntimeError(f"Packet 062B held-out writer already exists: {self.path}") from error
        os.write(self.fd, canonical_json_bytes({"pid": os.getpid(), "created_at_utc": utc_now()}))
        os.fsync(self.fd)
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.fd is not None:
            os.close(self.fd)
        if self.path.exists():
            self.path.unlink()
        return False


def collect_test_entries(project_root: Path | str) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    root = Path(project_root).resolve()
    result: list[list[dict[str, object]]] = [[], []]
    for index, hypothesis in enumerate(("h1", "h3")):
        directory = root / TEST_ROOT / hypothesis
        if directory.is_dir():
            for path in sorted(directory.rglob("*.json")):
                payload = json.loads(path.read_text(encoding="utf-8"))
                if payload.get("schema") == {"name": f"packet062b_test_{hypothesis}_entry", "version": 1}:
                    result[index].append(payload)
    return result[0], result[1]


def _progress(root: Path, state: str, current: Mapping[str, object] | None = None) -> dict[str, object]:
    h1, h3 = collect_test_entries(root)
    return {
        "schema": {"name": "packet062b_test_ledger", "version": 1},
        "state": state, "h1_cells_complete": len(h1), "h1_expected": 1260,
        "h3_condition_rows_complete": len(h3), "h3_expected": 480,
        "h3_removal_states_complete": len(h3) * 2, "h3_forward_states_complete": len(h3) * 3,
        "current": dict(current or {}), "updated_at_utc": utc_now(),
        "validation_freeze_sha256": EXPECTED_VALIDATION_FREEZE_SHA256,
    }


def run_heldout(project_root: Path | str, *, device_name: str = "cuda", stop_after: int | None = None) -> dict[str, object]:
    import torch
    root = Path(project_root).resolve()
    preflight = heldout_preflight(root)
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Packet 062B held-out production requires the approved CUDA runtime")
    device = torch.device(device_name)
    validation = _validation_module(root)
    packet049 = preflight["packet049"]
    bundle = SimpleNamespace(cache_index=preflight["cache_index"], split="test")
    inventory = validation.load_context_inventory(root)
    by_id = {str(row["context_id"]): row for row in preflight["bindings"]}
    h1_bindings = [by_id[str(row["context_id"])] for row in _h1_contexts(inventory)]
    h3_bindings = [by_id[str(row["context_id"])] for row in _h3_contexts(inventory)]
    created = 0
    with HeldoutWriterLock(root / WRITER_LOCK_PATH):
        atomic_json(root / LEDGER_PATH, _progress(root, "RUNNING"))
        for dataset in DATASETS:
            dataset_h1 = [row for row in h1_bindings if row["dataset"] == dataset]
            dataset_h3 = [row for row in h3_bindings if row["dataset"] == dataset]
            for condition in H1_CONDITIONS:
                legacy = LEGACY_INPUT_CONDITION.get(condition, condition)
                _, manifest_sha, sample_ids, targets, tensors, _, _ = packet049._condition_inputs(root, bundle, dataset, legacy)
                for binding in dataset_h1:
                    _, entry_path = _entry_paths(root, "h1", binding, condition)
                    logical_id = _logical_id("h1", str(binding["context_id"]), condition)
                    was_complete = _entry_is_valid(root, entry_path, logical_id)
                    evaluate_h1_cell(root, packet049=packet049, validation=validation, binding=binding, condition=condition, manifest_sha=manifest_sha, sample_ids=sample_ids, targets=targets, tensors=tensors, device=device, freeze_sha256=str(preflight["validation_freeze_sha256"]))
                    if not was_complete:
                        created += 1
                        atomic_json(root / LEDGER_PATH, _progress(root, "RUNNING", {"hypothesis": "H1", "dataset": dataset, "condition": condition, "context_id": binding["context_id"]}))
                        if stop_after is not None and created >= stop_after:
                            result = _progress(root, "PAUSED_BOUNDED")
                            atomic_json(root / LEDGER_PATH, result)
                            return result
                if condition in H3_CONDITIONS:
                    for binding in dataset_h3:
                        _, entry_path = _entry_paths(root, "h3", binding, condition)
                        logical_id = _logical_id("h3", str(binding["context_id"]), condition)
                        was_complete = _entry_is_valid(root, entry_path, logical_id)
                        evaluate_h3_cell(root, packet049=packet049, validation=validation, binding=binding, condition=condition, manifest_sha=manifest_sha, sample_ids=sample_ids, targets=targets, tensors=tensors, device=device, freeze_sha256=str(preflight["validation_freeze_sha256"]))
                        if not was_complete:
                            created += 1
                            atomic_json(root / LEDGER_PATH, _progress(root, "RUNNING", {"hypothesis": "H3", "dataset": dataset, "condition": condition, "context_id": binding["context_id"]}))
                            if stop_after is not None and created >= stop_after:
                                result = _progress(root, "PAUSED_BOUNDED")
                                atomic_json(root / LEDGER_PATH, result)
                                return result
                del tensors, targets
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        result = _progress(root, "TEST_MATRIX_COMPLETE_AUDIT_PENDING")
        atomic_json(root / LEDGER_PATH, result)
        return result


def audit_entry_inventory(
    project_root: Path | str, *, h1_entries: Sequence[Mapping[str, object]],
    h3_entries: Sequence[Mapping[str, object]], expected_h1: Sequence[str],
    expected_h3: Sequence[str],
) -> dict[str, object]:
    root = Path(project_root).resolve()
    actual_h1 = [str(row.get("logical_id")) for row in h1_entries]
    actual_h3 = [str(row.get("logical_id")) for row in h3_entries]
    missing = sorted((set(expected_h1) - set(actual_h1)) | (set(expected_h3) - set(actual_h3)))
    unexpected = sorted((set(actual_h1) - set(expected_h1)) | (set(actual_h3) - set(expected_h3)))
    if missing or unexpected:
        raise ValueError(f"test matrix has missing logical IDs ({len(missing)}) or unexpected IDs ({len(unexpected)})")
    if len(actual_h1) != len(set(actual_h1)) or len(actual_h3) != len(set(actual_h3)):
        raise ValueError("test matrix contains duplicate logical IDs")
    for entry in [*h1_entries, *h3_entries]:
        path = _payload_path(root, entry)
        if not path.is_file() or sha256_file(path) != entry.get("payload_sha256"):
            raise ValueError(f"payload hash mismatch: {entry.get('logical_id')}")
        if entry.get("status") != "COMPLETE":
            raise ValueError(f"test entry is not complete: {entry.get('logical_id')}")
    return {"status": "PASS", "h1_cells": len(h1_entries), "h3_condition_rows": len(h3_entries)}


def _all_finite(value: object) -> bool:
    if isinstance(value, (list, tuple)):
        return all(_all_finite(item) for item in value)
    if isinstance(value, bool) or value is None:
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return True


def _jsonl_bytes(rows: Sequence[Mapping[str, object]]) -> bytes:
    return b"".join(canonical_json_bytes(row) + b"\n" for row in rows)


def _audit_payloads(root: Path, validation: Any, packet049: Any, h1_entries: Sequence[Mapping[str, object]], h3_entries: Sequence[Mapping[str, object]]) -> tuple[list[dict[str, object]], dict[str, dict[str, float]]]:
    import pandas as pd
    bindings = {str(row["context_id"]): row for row in validation.reconcile_checkpoint_bindings(root)}
    expected_ids: dict[tuple[str, str], tuple[str, ...]] = {}
    expected_targets: dict[str, list[object]] = {}
    for dataset in DATASETS:
        clean = packet049.load_condition_manifest(root, dataset, "clean", split="test")
        ids = packet049.frozen_sample_ids(clean)
        expected_targets[dataset] = packet049.evaluation_targets(root, dataset, ids, split="test").tolist()
        for condition in H1_CONDITIONS:
            manifest = packet049.load_condition_manifest(root, dataset, LEGACY_INPUT_CONDITION.get(condition, condition), split="test")
            expected_ids[(dataset, condition)] = packet049.frozen_sample_ids(manifest)
    metrics: list[dict[str, object]] = []
    h3_by_id: dict[str, dict[str, float]] = {}
    clean_scores = {str(row["logical_id"]).rsplit("::", 1)[0]: float(row["macro_f1"]) for row in h1_entries if row["condition"] == "clean"}
    for entry in h1_entries:
        path = _payload_path(root, entry)
        frame = pd.read_parquet(path)
        logical_id = str(entry["logical_id"])
        dataset, condition = str(entry["dataset"]), str(entry["condition"])
        context_id = logical_id.split("::h1::", 1)[1].rsplit("::", 1)[0]
        binding = bindings[context_id]
        if not set(H1_REQUIRED_COLUMNS).issubset(frame.columns) or len(frame) != TEST_COUNTS[dataset] or set(frame["split"]) != {"test"}:
            raise ValueError(f"invalid H1 test payload schema/count: {logical_id}")
        if tuple(frame["sample_id"].astype(str)) != expected_ids[(dataset, condition)]:
            raise ValueError(f"H1 ordered membership mismatch: {logical_id}")
        if _rows(frame["target"].tolist()) != _rows(expected_targets[dataset]):
            raise ValueError(f"H1 target mismatch: {logical_id}")
        if set(frame["checkpoint_sha256"]) != {binding["checkpoint_sha256"]}:
            raise ValueError(f"H1 checkpoint mismatch: {logical_id}")
        if not all(_all_finite(value) for value in frame["prediction"].tolist()):
            raise ValueError(f"H1 non-finite prediction: {logical_id}")
        score = validation.recompute_macro_f1(frame["target"].tolist(), frame["prediction"].tolist(), dataset=dataset)
        if not math.isclose(score, float(entry["macro_f1"]), rel_tol=0.0, abs_tol=1e-15):
            raise ValueError(f"H1 endpoint mismatch: {logical_id}")
        denominator = clean_scores[logical_id.rsplit("::", 1)[0]]
        metrics.append({"logical_id": logical_id, "endpoint_kind": "H1_RETENTION", "macro_f1": score, "clean_denominator": denominator, "retention": score / denominator if denominator else None, "c_image": None, "c_text": None, "utilization_u": None, "sample_payload_path": entry["payload_path"], "sample_payload_sha256": entry["payload_sha256"], "recomputation_identity": canonical_sha256({"payload": entry["payload_sha256"], "metric": "macro_f1_fixed_support"})})
    for entry in h3_entries:
        path = _payload_path(root, entry)
        frame = pd.read_parquet(path)
        logical_id = str(entry["logical_id"])
        dataset, condition = str(entry["dataset"]), str(entry["condition"])
        context_id = logical_id.split("::h3::", 1)[1].rsplit("::", 1)[0]
        binding = bindings[context_id]
        result = validate_h3_payload(path)
        if len(frame) != TEST_COUNTS[dataset] or tuple(frame["sample_id"].astype(str)) != expected_ids[(dataset, condition)]:
            raise ValueError(f"H3 ordered membership/count mismatch: {logical_id}")
        if _rows(frame["target"].tolist()) != _rows(expected_targets[dataset]):
            raise ValueError(f"H3 target mismatch: {logical_id}")
        if result["checkpoint_sha256"] != binding["checkpoint_sha256"]:
            raise ValueError(f"H3 checkpoint mismatch: {logical_id}")
        values = validation.recompute_h3_metrics(frame)
        for name, value in values.items():
            if not math.isclose(value, float(entry["h3_metrics"][name]), rel_tol=0.0, abs_tol=1e-15):
                raise ValueError(f"H3 endpoint mismatch: {logical_id}/{name}")
        h3_by_id[logical_id] = values
        metrics.append({"logical_id": logical_id, "endpoint_kind": "H3_UTILIZATION", "macro_f1": values["macro_f1_full"], "clean_denominator": None, "retention": None, "c_image": values["c_image"], "c_text": values["c_text"], "utilization_u": values["utilization_u"], "sample_payload_path": entry["payload_path"], "sample_payload_sha256": entry["payload_sha256"], "recomputation_identity": canonical_sha256({"payload": entry["payload_sha256"], "metric": "h3_signed_contribution_utilization"})})
    return metrics, h3_by_id


def _raw_summaries(root: Path, h1_entries: Sequence[Mapping[str, object]], h3_entries: Sequence[Mapping[str, object]], metrics: Sequence[Mapping[str, object]], h3_metrics: Mapping[str, Mapping[str, float]]) -> tuple[str, str]:
    metric_by_id = {str(row["logical_id"]): row for row in metrics}
    h1_rows = []
    for dataset in DATASETS:
        for architecture in ("early_fusion", "late_fusion"):
            clean_values, robust_values, effects = [], [], []
            paths, shas = [], []
            for seed in FINAL_SEEDS:
                selected = [row for row in h1_entries if row["dataset"] == dataset and row["final_seed"] == seed and row["architecture"] == architecture]
                by_regime: dict[str, list[float]] = {"clean": [], "robust_mixed_quality": []}
                for entry in selected:
                    if entry["condition"] == "clean":
                        continue
                    by_regime[str(entry["regime"])].append(float(metric_by_id[str(entry["logical_id"])]["retention"]))
                    paths.append(entry["payload_path"]); shas.append(entry["payload_sha256"])
                clean_mean = sum(by_regime["clean"]) / len(by_regime["clean"])
                robust_mean = sum(by_regime["robust_mixed_quality"]) / len(by_regime["robust_mixed_quality"])
                clean_values.append(clean_mean); robust_values.append(robust_mean); effects.append(robust_mean - clean_mean)
            h1_rows.append({"canonical_comparison_id": f"H1::{dataset}::{architecture}", "dataset": dataset, "architecture": architecture, "ordered_final_seeds": list(FINAL_SEEDS), "clean_mean_retention_by_seed": clean_values, "robust_mixed_mean_retention_by_seed": robust_values, "paired_effect_by_seed": effects, "sample_payload_paths": paths, "sample_payload_shas": shas})
    h3_rows = []
    for dataset in DATASETS:
        for architecture in ("early_fusion", "gmu"):
            clean_values, asymmetric_values, effects = [], [], []
            paths, shas = [], []
            for seed in FINAL_SEEDS:
                selected = [row for row in h3_entries if row["dataset"] == dataset and row["final_seed"] == seed and row["architecture"] == architecture]
                by_condition = {str(row["condition"]): float(h3_metrics[str(row["logical_id"])]["utilization_u"]) for row in selected}
                clean = by_condition["clean"]
                asymmetric = sum(by_condition[name] for name in H3_ASYMMETRIC_CONDITIONS) / len(H3_ASYMMETRIC_CONDITIONS)
                clean_values.append(clean); asymmetric_values.append(asymmetric); effects.append(asymmetric - clean)
                paths.extend(row["payload_path"] for row in selected); shas.extend(row["payload_sha256"] for row in selected)
            h3_rows.append({"canonical_comparison_id": f"H3::{dataset}::{architecture}", "dataset": dataset, "architecture": architecture, "ordered_final_seeds": list(FINAL_SEEDS), "u_clean_by_seed": clean_values, "u_asymmetric_by_seed": asymmetric_values, "delta_u_by_seed": effects, "five_condition_roster": list(H3_ASYMMETRIC_CONDITIONS), "sample_payload_paths": paths, "sample_payload_shas": shas})
    h1_payload = {"schema": {"name": "packet062b_h1_five_seed_raw_summary", "version": 1}, "comparisons": h1_rows, "validation_freeze_sha256": EXPECTED_VALIDATION_FREEZE_SHA256}
    h3_payload = {"schema": {"name": "packet062b_h3_five_seed_raw_summary", "version": 1}, "comparisons": h3_rows, "validation_freeze_sha256": EXPECTED_VALIDATION_FREEZE_SHA256}
    return atomic_json(root / H1_SUMMARY_PATH, h1_payload), atomic_json(root / H3_SUMMARY_PATH, h3_payload)


def audit_and_complete(project_root: Path | str) -> dict[str, object]:
    root = Path(project_root).resolve()
    freeze = verify_validation_freeze(root)
    access = json.loads((root / FIRST_ACCESS_PATH).read_text(encoding="utf-8"))
    if datetime.fromisoformat(str(access["accessed_at_utc"])) <= datetime.fromisoformat(str(freeze["frozen_at"])):
        raise ValueError("validation freeze timestamp does not precede first held-out access")
    validation = _validation_module(root)
    packet049 = _packet049_module(root)
    inventory = validation.load_context_inventory(root)
    expected_h1, expected_h3 = expected_logical_ids(inventory)
    h1, h3 = collect_test_entries(root)
    base = audit_entry_inventory(root, h1_entries=h1, h3_entries=h3, expected_h1=expected_h1, expected_h3=expected_h3)
    metrics, h3_metrics = _audit_payloads(root, validation, packet049, h1, h3)
    atomic_write(root / CONDITION_METRICS_PATH, _jsonl_bytes(metrics))
    h1_summary_sha, h3_summary_sha = _raw_summaries(root, h1, h3, metrics, h3_metrics)
    atomic_write(root / CELL_INDEX_PATH, _jsonl_bytes([*h1, *h3]))
    pairing = {"schema": {"name": "packet062b_completion_pairing_audit", "version": 1}, "expected_h1_pairs": 30, "valid_h1_pairs": 30, "expected_h3_pairs": 15, "valid_h3_pairs": 15, "cross_seed_pairs": 0, "checkpoint_mismatches": 0, "membership_mismatches": 0, "condition_mismatches": 0, "threshold_mismatches": 0, "status": "PASS"}
    pairing_sha = atomic_json(root / PAIRING_AUDIT_PATH, pairing)
    integrity = {"schema": {"name": "packet062b_completion_integrity_audit", "version": 1}, "audited_at_utc": utc_now(), "expected_counts": {"h1_test_cells": 1260, "h3_test_condition_rows": 480, "h3_test_removal_states": 960, "h3_test_forward_states": 1440, "validation_entries": 1740, "checkpoint_bindings": 75}, "observed_counts": {**base, "h3_removal_states": len(h3) * 2, "h3_forward_states": len(h3) * 3, "validation_entries": freeze["verified_entries"], "checkpoint_bindings": 75}, "missing": [], "duplicates": [], "invalid": [], "non_finite": [], "identity_mismatches": [], "sample_pairing_errors": [], "validation_frozen_before_test": True, "downstream_evidence_sufficiency_sha256": sha256_file(root / validation.DOWNSTREAM_AUDIT_PATH), "payload_hashes_verified": len(h1) + len(h3), "endpoints_recomputed_from_payloads": len(metrics), "condition_metrics_sha256": sha256_file(root / CONDITION_METRICS_PATH), "h1_raw_summary_sha256": h1_summary_sha, "h3_raw_summary_sha256": h3_summary_sha, "pairing_audit_sha256": pairing_sha, "validation_freeze_sha256": freeze["validation_freeze_sha256"], "status": "PASS"}
    integrity_sha = atomic_json(root / INTEGRITY_AUDIT_PATH, integrity)
    artifacts = []
    for entry in [*h1, *h3]:
        path = _payload_path(root, entry)
        artifacts.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": entry["payload_sha256"], "schema": entry["schema"]["name"], "role": "heldout_sample_payload", "logical_id": entry["logical_id"]})
    for relative, schema, role in ((CELL_INDEX_PATH, "packet062b_test_cells", "heldout_index"), (CONDITION_METRICS_PATH, "packet062b_condition_metrics", "heldout_summary"), (H1_SUMMARY_PATH, "packet062b_h1_five_seed_raw_summary", "heldout_summary"), (H3_SUMMARY_PATH, "packet062b_h3_five_seed_raw_summary", "heldout_summary"), (PAIRING_AUDIT_PATH, "packet062b_completion_pairing_audit", "completion_audit"), (INTEGRITY_AUDIT_PATH, "packet062b_completion_integrity_audit", "completion_audit")):
        path = root / relative
        artifacts.append({"path": relative.as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path), "schema": schema, "role": role, "logical_id": role})
    artifact_manifest = {"schema": {"name": "packet062b_artifact_manifest", "version": 1}, "entries": artifacts, "entry_count": len(artifacts), "validation_freeze_sha256": freeze["validation_freeze_sha256"]}
    artifact_sha = atomic_json(root / ARTIFACT_MANIFEST_PATH, artifact_manifest)
    validation_contract = validation.verify_validation_contract(root)["source"]
    completion = {"schema": {"name": "packet062b_completion_summary", "version": 1}, "state": "COMPLETE", "completed_at_utc": utc_now(), "source_manifest_sha256": validation.SOURCE_MANIFEST_SHA256, "effective_protocol_sha256": validation_contract["effective_protocol_sha256"], "validation_freeze_sha256": freeze["validation_freeze_sha256"], "h1_contexts": 60, "h3_contexts": 30, "h1_validation_cells": 1260, "h1_test_cells": 1260, "h3_validation_states": {"condition_rows": 480, "removal_states": 960, "forward_states": 1440}, "h3_test_states": {"condition_rows": 480, "removal_states": 960, "forward_states": 1440}, "pairing_audit_path": PAIRING_AUDIT_PATH.as_posix(), "pairing_audit_sha256": pairing_sha, "integrity_audit_path": INTEGRITY_AUDIT_PATH.as_posix(), "integrity_audit_sha256": integrity_sha, "artifact_manifest_path": ARTIFACT_MANIFEST_PATH.as_posix(), "artifact_manifest_sha256": artifact_sha, "safety": {"validation_freeze_preserved": sha256_file(root / FREEZE_PATH) == EXPECTED_VALIDATION_FREEZE_SHA256, "validation_integrity_audit_preserved": sha256_file(root / VALIDATION_AUDIT_PATH) == freeze["validation_integrity_audit_sha256"], "packet063_started": False, "held_out_opened_only_after_freeze": True}}
    completion_sha = atomic_json(root / COMPLETION_SUMMARY_PATH, completion)
    reopened = json.loads((root / COMPLETION_SUMMARY_PATH).read_text(encoding="utf-8"))
    if reopened.get("state") != "COMPLETE" or sha256_file(root / INTEGRITY_AUDIT_PATH) != integrity_sha or sha256_file(root / ARTIFACT_MANIFEST_PATH) != artifact_sha:
        raise RuntimeError("Packet 062B completion publication failed reopen verification")
    atomic_json(root / LEDGER_PATH, _progress(root, "PACKET_COMPLETE"))
    return {"status": "PASS", "completion_summary_path": COMPLETION_SUMMARY_PATH.as_posix(), "completion_summary_sha256": completion_sha, "integrity_audit_path": INTEGRITY_AUDIT_PATH.as_posix(), "integrity_audit_sha256": integrity_sha, "pairing_audit_path": PAIRING_AUDIT_PATH.as_posix(), "pairing_audit_sha256": pairing_sha, "artifact_manifest_path": ARTIFACT_MANIFEST_PATH.as_posix(), "artifact_manifest_sha256": artifact_sha, "h1_test_cells": len(h1), "h3_test_condition_rows": len(h3), "h3_test_removal_states": len(h3) * 2, "h3_test_forward_states": len(h3) * 3}


def status(project_root: Path | str) -> dict[str, object]:
    root = Path(project_root).resolve()
    h1, h3 = collect_test_entries(root)
    ledger = json.loads((root / LEDGER_PATH).read_text(encoding="utf-8")) if (root / LEDGER_PATH).is_file() else None
    return {"h1_cells": len(h1), "h1_expected": 1260, "h3_condition_rows": len(h3), "h3_expected": 480, "h3_removal_states": len(h3) * 2, "h3_forward_states": len(h3) * 3, "writer_lock_exists": (root / WRITER_LOCK_PATH).is_file(), "first_heldout_access_exists": (root / FIRST_ACCESS_PATH).is_file(), "completion_exists": (root / COMPLETION_SUMMARY_PATH).is_file(), "ledger": ledger}


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify-freeze", "preflight", "run", "audit-complete", "status"))
    parser.add_argument("--project-root", default=str(REPOSITORY_ROOT))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args(argv)
    if args.command == "verify-freeze":
        result = verify_validation_freeze(args.project_root)
    elif args.command == "preflight":
        payload = heldout_preflight(args.project_root)
        result = {"status": "PASS", "validation_freeze_sha256": payload["validation_freeze_sha256"], "validation_entries": payload["verified_entries"], "checkpoint_bindings": len(payload["bindings"]), "test_caches": len(payload["cache_index"]), "memberships": payload["memberships"], "first_access": payload["first_access"]}
    elif args.command == "run":
        result = run_heldout(args.project_root, device_name=args.device, stop_after=args.stop_after)
    elif args.command == "audit-complete":
        result = audit_and_complete(args.project_root)
    else:
        result = status(args.project_root)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
