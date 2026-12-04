"""Packet 049 split-safe robustness stress evaluation.

This orchestration module deliberately owns no model, metric, corruption, or
cache implementation. It binds the already frozen Packet 031/035/037/046/047B
artifacts into atomic, resumable validation and held-out-test matrices. Test
inference is fail-closed behind an immutable pre-test scientific contract.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import numpy as np
import torch
from torch import nn


DATASETS = ("fashion", "mmimdb", "n24news")
MODELS = (
    "early_fusion",
    "late_fusion",
    "gmu",
    "entropy_weighted_late_fusion",
)
REGIMES = ("clean", "modality_dropout", "robust_mixed_quality")
SEEDS = (17, 23, 42)
VALIDATION_COUNTS = {"fashion": 8889, "mmimdb": 2608, "n24news": 6092}
TEST_COUNTS = {"fashion": 3555, "mmimdb": 7799, "n24news": 6096}
SPLIT_COUNTS = {"validation": VALIDATION_COUNTS, "test": TEST_COUNTS}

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

EXPECTED_HASHES = {
    "spec": "221b53a4878d6d1775acda4009ecc0476440025837e34a51db9d51174c079101",
    "adoption": "186c75d4e29d18bacd6709b763ce1ed182cf6ae77275488d19416739749bf625",
    "packet046": "257a8e544df016e62e48d9cb399dc8b3846ffff084b31804600d9e80a030f693",
    "packet047b": "22aa8b9cd4087309adda9eb14e8132ff45da06520f4926466bdeaedda5fe30cd",
    "packet047b_audit": "8323a3640e24d863bc9ab507c6f4c71c7507c93c2aa00e66ee84d6f875094d57",
}

SPEC_RELATIVE_PATH = (
    "thesis_task_packets_2026-08-30/packets/"
    "PACKET_049_build_the_robustness_stress_test_runner_notebook.md"
)
SUMMARY_PATHS = {
    "adoption": "results/stress_tests/packet049_cache_adoption_summary.json",
    "packet046": "results/runs/packet046_production_summary.json",
    "packet047b": "results/runs/packet047b_production_summary.json",
}
MODEL_CONFIGS = {
    "early_fusion": "configs/models/early_fusion.yaml",
    "late_fusion": "configs/models/late_fusion.yaml",
    "gmu": "configs/models/gmu.yaml",
    "entropy_weighted_late_fusion": "configs/models/entropy_weighted.yaml",
}
OUTPUT_DIMENSIONS = {"fashion": 142, "mmimdb": 23, "n24news": 24}
EVALUATION_BATCH_SIZE = 256
EVALUATION_CORRUPTION_SEED = 42
TEST_ID_DIGESTS = {
    "fashion": "bb3c69a902dd609bc6f7e3d9b2801b3fd4ef75ca7208434a8fe210401780c157",
    "mmimdb": "e0b578d226e9f3aaba39ee9cd1fded7abf93010091f719bd20ea1871b0fe744b",
    "n24news": "3ce5b6dbb0832b7e7c911d088bff1564b4bf0f52a7d05c2879c24a8442915513",
}
VALIDATION_OUTPUT_HASHES = {
    "summary": "88b3e861073335414904fb149fb2dfab326bdad15241c8f4f6373063094d690b",
    "metrics": "741d0d67f1a269118a5ecbf150528b93674a901990c5423c2ace120b000e22b0",
    "retention": "760e109b90238244a70bedebfbb65b6082cb0946505189921159c09fd685c72e",
    "fashion_figures": "71cac36e7162e914ea440dea32b91ae2ddc76a7df77a7e0a074a7df25a734249",
    "mmimdb_figures": "caf65a3074ebaf37b566ac7e3fbfa218ef2002feb02c417f7bb3d84cc8b9c3be",
    "n24news_figures": "a2223aa4d3ebdd1e8ef004db98525e4a12abd7128ab3d4a386a3dcc7bcda8061",
}
VALIDATION_ONLY_CHOICES = "NEW PACKET 049 VALIDATION-ONLY CHOICES: NONE"
TEST_CONTRACT_RELATIVE_PATH = "results/stress_tests/packet049_test_phase_contract.json"
VALIDATION_REVIEW_RELATIVE_PATH = "results/stress_tests/packet049_validation_review.json"


@dataclass(frozen=True)
class ModelContext:
    dataset: str
    regime: str
    model: str
    seed: int
    run_id: str
    run_dir: str
    selected_checkpoint: str
    selected_checkpoint_sha256: str
    threshold: float | None
    source_late_run_id: str | None
    temperature_artifacts: tuple[Mapping[str, Any], ...]
    derived: bool
    source_packet: str
    raw: Mapping[str, Any]

    @property
    def identity(self) -> tuple[str, str, str, int]:
        return (self.dataset, self.regime, self.model, self.seed)


@dataclass(frozen=True)
class ConditionPlan:
    condition: str
    image_condition: str
    text_condition: str
    availability: tuple[bool, bool]
    image_donor_swap: bool = False
    text_donor_swap: bool = False


@dataclass(frozen=True)
class ConditionTensors:
    image: torch.Tensor
    text: torch.Tensor
    availability: torch.Tensor


@dataclass(frozen=True)
class CacheEntry:
    dataset: str
    split: str
    modality: str
    condition: str
    cache_key: str
    corruption_fingerprint: str | None
    sample_count: int
    dimension: int
    dtype: str


@dataclass(frozen=True)
class PreflightBundle:
    contexts: tuple[ModelContext, ...]
    cache_index: Mapping[tuple[str, str, str], CacheEntry]
    artifact_hashes: Mapping[str, str]
    runtime: Mapping[str, Any]
    split: str = "validation"
    test_contract_sha256: str | None = None


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_ids_digest(sample_ids: Sequence[str]) -> str:
    payload = json.dumps(
        list(sample_ids), ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def require_file_hash(path: Path, expected: str, *, name: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"required {name} is missing: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"{name} SHA-256 differs: expected {expected}, found {actual}")


def require_evaluation_split(split: str) -> str:
    if split not in SPLIT_COUNTS:
        raise ValueError(f"unsupported Packet 049 split: {split}")
    return split


def require_validation_split(split: str) -> str:
    """Backward-compatible validation-only guard for persisted validation calls."""

    if require_evaluation_split(split) != "validation":
        raise ValueError("Packet 049 production execution is validation-only")
    return split


def require_frozen_threshold(dataset: str, threshold: object) -> float | None:
    if dataset != "mmimdb":
        if threshold is not None:
            raise ValueError(f"{dataset} must not carry a multilabel threshold")
        return None
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("MM-IMDb requires the frozen threshold from its saved run")
    value = float(threshold)
    if not 0.0 <= value <= 1.0:
        raise ValueError("MM-IMDb frozen threshold must be in [0, 1]")
    return value


def _model_context(
    record: Mapping[str, Any],
    *,
    regime: str,
    packet: str,
    source_late: Mapping[str, Any] | None = None,
) -> ModelContext:
    dataset = str(record.get("dataset"))
    model = str(record.get("model"))
    seed = record.get("seed")
    if dataset not in DATASETS or model not in MODELS or seed not in SEEDS:
        raise ValueError(f"invalid frozen context identity in Packet {packet}: {record}")
    derived = model == "entropy_weighted_late_fusion"
    temperatures = tuple(record.get("temperature_artifacts") or ())
    if derived:
        if not record.get("source_late_run_id") or len(temperatures) != 2:
            raise ValueError("entropy context lacks exact Late-head/temperature linkage")
    elif temperatures:
        raise ValueError("non-entropy context unexpectedly carries temperatures")
    threshold = require_frozen_threshold(dataset, record.get("mmimdb_threshold"))
    checkpoint_record = source_late if derived else record
    if derived and checkpoint_record is None:
        raise ValueError("entropy context source Late run was not found")
    checkpoint = str(checkpoint_record.get("selected_checkpoint") or "")
    checkpoint_sha = str(checkpoint_record.get("selected_checkpoint_sha256") or "")
    declared_source_sha = record.get("source_late_checkpoint_sha256")
    if declared_source_sha is not None and declared_source_sha != checkpoint_sha:
        raise ValueError("entropy context source Late checkpoint identity differs")
    if not checkpoint or len(checkpoint_sha) != 64:
        raise ValueError("context lacks a selected checkpoint identity")
    return ModelContext(
        dataset=dataset,
        regime=regime,
        model=model,
        seed=int(seed),
        run_id=str(record.get("run_id") or ""),
        run_dir=str(record.get("run_dir") or ""),
        selected_checkpoint=checkpoint,
        selected_checkpoint_sha256=checkpoint_sha,
        threshold=threshold,
        source_late_run_id=(str(record["source_late_run_id"]) if record.get("source_late_run_id") else None),
        temperature_artifacts=temperatures,
        derived=derived,
        source_packet=packet,
        raw=record,
    )


def bind_packet046_checkpoint_identities(
    project_root: Path,
    records: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], ...]:
    """Bind authoritative Packet 046 run directories to their immutable best checkpoints.

    The accepted production summary predates the explicit selected-checkpoint fields used
    by Packet 047B.  Its signed run record still owns the exact ``run_dir``, ``run_id`` and
    ``config_fingerprint``.  Resolve only that canonical ``checkpoints/best.pt`` path,
    verify the embedded identities, then bind the file's actual SHA-256 for downstream
    fail-closed evaluation.
    """

    project_root = project_root.resolve()
    bound: list[Mapping[str, Any]] = []
    for record in records:
        if record.get("model") == "entropy_weighted_late_fusion":
            bound.append(record)
            continue
        selected = record.get("selected_checkpoint")
        selected_sha = record.get("selected_checkpoint_sha256")
        if selected or selected_sha:
            if not selected or not isinstance(selected_sha, str) or len(selected_sha) != 64:
                raise ValueError("Packet 046 selected checkpoint identity is incomplete")
            bound.append(record)
            continue
        run_dir = str(record.get("run_dir") or "")
        run_id = str(record.get("run_id") or "")
        config_fingerprint = str(record.get("config_fingerprint") or "")
        relative_run_dir = Path(run_dir)
        if (
            not run_dir
            or not run_id
            or not config_fingerprint
            or relative_run_dir.is_absolute()
            or ".." in relative_run_dir.parts
        ):
            raise ValueError("Packet 046 run lacks a safe frozen checkpoint identity")
        relative_checkpoint = relative_run_dir / "checkpoints" / "best.pt"
        checkpoint_path = (project_root / relative_checkpoint).resolve()
        if project_root not in checkpoint_path.parents or not checkpoint_path.is_file():
            raise ValueError(f"Packet 046 best checkpoint is missing: {relative_checkpoint}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        identity = checkpoint.get("identity") if isinstance(checkpoint, Mapping) else None
        if not isinstance(identity, Mapping):
            raise ValueError(f"Packet 046 checkpoint lacks embedded identity: {relative_checkpoint}")
        if identity.get("run_id") != run_id:
            raise ValueError(f"Packet 046 checkpoint run identity differs: {relative_checkpoint}")
        if identity.get("config_fingerprint") != config_fingerprint:
            raise ValueError(f"Packet 046 checkpoint config identity differs: {relative_checkpoint}")
        updated = dict(record)
        updated["selected_checkpoint"] = relative_checkpoint.as_posix()
        updated["selected_checkpoint_sha256"] = sha256_file(checkpoint_path)
        bound.append(updated)
    return tuple(bound)


def enumerate_contexts(
    packet046: Mapping[str, Any],
    packet047b: Mapping[str, Any],
    *,
    project_root: Path | None = None,
) -> tuple[ModelContext, ...]:
    packet046_complete = packet046.get("status") == "complete" or (
        packet046.get("production_status") == "completed_from_verified_inputs"
        and packet046.get("scientific_result") is True
    )
    if not packet046_complete:
        raise ValueError("Packet 046 production summary is not complete")
    clean_records = packet046.get("runs")
    if not isinstance(clean_records, list) or len(clean_records) != 36:
        raise ValueError("Packet 046 must provide exactly 36 clean contexts")
    if project_root is not None:
        clean_records = list(bind_packet046_checkpoint_identities(project_root, clean_records))
    if (
        packet047b.get("status") != "complete"
        or packet047b.get("completed_contexts") != 72
        or packet047b.get("completed_trained_contexts") != 54
        or packet047b.get("completed_derived_contexts") != 18
    ):
        raise ValueError("Packet 047B must be complete at 72/72 (54 trained, 18 derived)")
    nonclean_records = packet047b.get("contexts")
    if not isinstance(nonclean_records, list) or len(nonclean_records) != 72:
        raise ValueError("Packet 047B summary must contain exactly 72 contexts")

    all_records: list[tuple[Mapping[str, Any], str, str]] = [
        (record, "clean", "046") for record in clean_records
    ]
    for record in nonclean_records:
        regime = str(record.get("regime"))
        if regime not in REGIMES[1:] or record.get("state") != "complete":
            raise ValueError("Packet 047B contains an incomplete or invalid regime context")
        all_records.append((record, regime, "047B"))
    late_by_run_id = {
        str(record.get("run_id")): record
        for record, _regime, _packet in all_records
        if record.get("model") == "late_fusion" and record.get("run_id")
    }
    contexts = []
    for record, regime, packet in all_records:
        source_late = None
        if record.get("model") == "entropy_weighted_late_fusion":
            source_late = late_by_run_id.get(str(record.get("source_late_run_id") or ""))
        contexts.append(
            _model_context(
                record,
                regime=regime,
                packet=packet,
                source_late=source_late,
            )
        )
    identities = {context.identity for context in contexts}
    expected = {
        (dataset, regime, model, seed)
        for dataset in DATASETS
        for regime in REGIMES
        for model in MODELS
        for seed in SEEDS
    }
    if identities != expected or len(contexts) != len(expected):
        raise ValueError("frozen Packet 046/047B context matrix is not exactly 108 unique cells")
    if sum(not context.derived for context in contexts) != 81:
        raise ValueError("learned context accounting is not 81")
    if sum(context.derived for context in contexts) != 27:
        raise ValueError("entropy-derived context accounting is not 27")
    return tuple(
        sorted(
            contexts,
            key=lambda item: (
                DATASETS.index(item.dataset),
                REGIMES.index(item.regime),
                MODELS.index(item.model),
                SEEDS.index(item.seed),
            ),
        )
    )


def expected_cell_count(contexts: Sequence[ModelContext]) -> int:
    return len(contexts) * len(CONDITIONS)


def resolve_condition(condition: str) -> ConditionPlan:
    if condition not in CONDITIONS:
        raise ValueError(f"condition is not in the frozen 21-cell matrix: {condition}")
    if condition == "missing_image":
        return ConditionPlan(condition, "clean", "clean", (False, True))
    if condition == "missing_text":
        return ConditionPlan(condition, "clean", "clean", (True, False))
    if condition == "wrong_image":
        return ConditionPlan(condition, "clean", "clean", (True, True), image_donor_swap=True)
    if condition == "wrong_text":
        return ConditionPlan(condition, "clean", "clean", (True, True), text_donor_swap=True)
    if condition == "combined_medium":
        return ConditionPlan(
            condition, "gaussian_noise_medium", "token_deletion_medium", (True, True)
        )
    if condition.startswith(("gaussian_noise_", "gaussian_blur_", "jpeg_")):
        return ConditionPlan(condition, condition, "clean", (True, True))
    if condition.startswith(("token_deletion_", "truncation_")):
        return ConditionPlan(condition, "clean", condition, (True, True))
    return ConditionPlan(condition, "clean", "clean", (True, True))


def compose_condition_tensors(
    image: torch.Tensor,
    text: torch.Tensor,
    *,
    plan: ConditionPlan,
    donor_indices: torch.Tensor | None = None,
) -> ConditionTensors:
    if image.ndim != 2 or text.ndim != 2 or image.shape[0] != text.shape[0]:
        raise ValueError("image/text tensors must be aligned two-dimensional batches")
    if plan.image_donor_swap or plan.text_donor_swap:
        if donor_indices is None or donor_indices.dtype is not torch.int64:
            raise ValueError("semantic conflict requires frozen int64 donor indices")
        if donor_indices.shape != (image.shape[0],):
            raise ValueError("semantic donor index count must equal the sample count")
    output_image = image.index_select(0, donor_indices) if plan.image_donor_swap else image
    output_text = text.index_select(0, donor_indices) if plan.text_donor_swap else text
    if not plan.availability[0]:
        output_image = torch.zeros_like(output_image)
    if not plan.availability[1]:
        output_text = torch.zeros_like(output_text)
    availability = torch.tensor(
        [plan.availability] * image.shape[0], dtype=torch.bool, device=image.device
    )
    return ConditionTensors(output_image, output_text, availability)


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as handle:
        handle.write(value)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def test_contract_path(project_root: Path) -> Path:
    return project_root / TEST_CONTRACT_RELATIVE_PATH


def _test_outputs_exist(project_root: Path) -> bool:
    test_root = project_root / "results/stress_tests/test"
    return any(test_root.rglob("cell.json")) if test_root.is_dir() else False


def freeze_test_phase_contract(
    project_root: Path, payload: Mapping[str, Any]
) -> str:
    """Atomically freeze the pre-test contract before any test prediction exists."""

    if payload.get("schema") != {
        "name": "packet049_test_phase_contract",
        "version": 1,
    }:
        raise ValueError("invalid Packet 049 test-phase contract schema")
    if payload.get("test_results_inspected_before_freeze") is not False:
        raise ValueError("test contract must state that no test result was inspected")
    path = test_contract_path(project_root)
    sidecar = path.with_suffix(".json.sha256")
    if path.exists():
        existing = load_json(path)
        if canonical_json_bytes(existing) != canonical_json_bytes(dict(payload)):
            raise ValueError("frozen Packet 049 test-phase contract is immutable")
        digest = sha256_file(path)
        if not sidecar.is_file() or sidecar.read_text(encoding="utf-8").strip() != digest:
            raise ValueError("test-phase contract SHA-256 sidecar differs")
        return digest
    if _test_outputs_exist(project_root):
        raise RuntimeError("test prediction artifacts exist before the frozen contract")
    atomic_json(path, payload)
    digest = sha256_file(path)
    atomic_text(sidecar, f"{digest}\n")
    return digest


def load_test_phase_contract(project_root: Path) -> tuple[dict[str, Any], str]:
    path = test_contract_path(project_root)
    if not path.is_file():
        raise FileNotFoundError("Packet 049 frozen test-phase contract is missing")
    payload = load_json(path)
    if payload.get("schema") != {
        "name": "packet049_test_phase_contract",
        "version": 1,
    }:
        raise ValueError("invalid Packet 049 frozen test-phase contract schema")
    digest = sha256_file(path)
    sidecar = path.with_suffix(".json.sha256")
    if not sidecar.is_file() or sidecar.read_text(encoding="utf-8").strip() != digest:
        raise ValueError("test-phase contract SHA-256 sidecar differs")
    if payload.get("test_results_inspected_before_freeze") is not False:
        raise ValueError("test-phase contract does not prove a pre-test freeze")
    return payload, digest


def cell_is_complete(
    path: Path, expected_identity: str, *, split: str = "validation"
) -> bool:
    split = require_evaluation_split(split)
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    return (
        payload.get("schema")
        == {"name": f"packet049_{split}_cell", "version": 1}
        and payload.get("state") == "complete"
        and payload.get("cell_identity") == expected_identity
    )


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def resolve_project_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def atomic_parquet(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        pd.DataFrame(list(rows)).to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def find_file_by_sha256(root: Path, expected: str) -> Path:
    matches = [path for path in root.rglob("*.json") if sha256_file(path) == expected]
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one JSON artifact with SHA-256 {expected}; found {matches}"
        )
    return matches[0]


def build_cache_index(
    adoption: Mapping[str, Any], *, split: str = "validation"
) -> dict[tuple[str, str, str], CacheEntry]:
    split = require_evaluation_split(split)
    if adoption.get("status") is not None and adoption.get("status") != "complete":
        raise ValueError("Packet 049 cache adoption summary is not complete")
    for gate_name, required in (("stress_gate", 90), ("clean_gate", 12), ("total_gate", 102)):
        gate = adoption.get(gate_name) or {}
        if gate.get("complete") != required or gate.get("required") != required or not gate.get("passed"):
            raise ValueError(f"Packet 049 {gate_name} is not satisfied")
    if adoption.get("conflicts") or adoption.get("invalid"):
        raise ValueError("Packet 049 cache adoption reports conflicts or invalid resources")
    preflight = adoption.get("production_preflight") or {}
    rows = preflight.get("rows") or []
    clean_rows = preflight.get("clean_rows") or []
    result: dict[tuple[str, str, str], CacheEntry] = {}
    for row in rows:
        if row.get("split") != split:
            continue
        entry = CacheEntry(
            dataset=str(row["dataset"]),
            split=split,
            modality=str(row["modality"]),
            condition=str(row["condition"]),
            cache_key=str(row["cache_key"]),
            corruption_fingerprint=str(row["corruption_fingerprint"]),
            sample_count=int(row["sample_count"]),
            dimension=int(row["dimension"]),
            dtype=str(row["dtype"]),
        )
        result[(entry.dataset, entry.modality, entry.condition)] = entry
    for row in clean_rows:
        if row.get("split") != split:
            continue
        dataset, modality = str(row["dataset"]), str(row["modality"])
        entry = CacheEntry(
            dataset=dataset,
            split=split,
            modality=modality,
            condition="clean",
            cache_key=str(row["cache_key"]),
            corruption_fingerprint=None,
            sample_count=SPLIT_COUNTS[split][dataset],
            dimension=2048 if modality == "image" else 768,
            dtype="float32",
        )
        result[(dataset, modality, "clean")] = entry
    expected = {
        (dataset, modality, condition)
        for dataset in DATASETS
        for modality, conditions in (
            ("image", ("clean", "gaussian_noise_mild", "gaussian_noise_medium", "gaussian_noise_severe", "gaussian_blur_mild", "gaussian_blur_medium", "gaussian_blur_severe", "jpeg_mild", "jpeg_medium", "jpeg_severe")),
            ("text", ("clean", "token_deletion_mild", "token_deletion_medium", "token_deletion_severe", "truncation_mild", "truncation_medium", "truncation_severe")),
        )
        for condition in conditions
    }
    if set(result) != expected:
        raise ValueError(f"{split} cache index is not the exact 51-resource contract")
    for entry in result.values():
        if (
            entry.sample_count != SPLIT_COUNTS[split][entry.dataset]
            or entry.dtype != "float32"
            or entry.dimension != (2048 if entry.modality == "image" else 768)
        ):
            raise ValueError(f"{split} cache contract differs: {entry}")
    return result


def runtime_record(project_root: Path) -> dict[str, Any]:
    disk = shutil.disk_usage("/content" if Path("/content").is_dir() else project_root)
    result: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "runtime_disk_free_bytes": int(disk.free),
        "drive_mounted": Path("/content/drive/MyDrive").is_dir(),
    }
    try:
        import psutil

        memory = psutil.virtual_memory()
        result.update(
            system_ram_total_bytes=int(memory.total),
            system_ram_available_bytes=int(memory.available),
        )
    except Exception:
        pass
    return result


def condition_manifest_path(
    project_root: Path,
    dataset: str,
    condition: str,
    *,
    split: str = "validation",
) -> Path:
    split = require_evaluation_split(split)
    return (
        project_root
        / "manifests/corruption_manifests"
        / dataset
        / f"{dataset}__{split}__{condition}__seed-42.json"
    )


def load_condition_manifest(
    project_root: Path,
    dataset: str,
    condition: str,
    *,
    split: str = "validation",
) -> dict[str, Any]:
    from robust_mm.data.corruption_manifest import validate_condition_manifest

    split = require_evaluation_split(split)
    path = condition_manifest_path(project_root, dataset, condition, split=split)
    payload = load_json(path)
    validate_condition_manifest(payload)
    if (
        payload.get("dataset") != dataset
        or payload.get("base_split") != split
        or payload.get("condition", {}).get("condition_id") != condition
        or payload.get("row_count") != SPLIT_COUNTS[split][dataset]
        or len(payload.get("rows") or ()) != SPLIT_COUNTS[split][dataset]
    ):
        raise ValueError(f"condition manifest differs from frozen {split} contract: {path}")
    return payload


def preflight(
    project_root: Path,
    *,
    split: str = "validation",
    test_contract_sha256: str | None = None,
) -> PreflightBundle:
    split = require_evaluation_split(split)
    if split == "test" and (
        not test_contract_sha256 or len(test_contract_sha256) != 64
    ):
        raise ValueError("test preflight requires the frozen test-phase contract")
    project_root = project_root.resolve()
    require_file_hash(project_root / SPEC_RELATIVE_PATH, EXPECTED_HASHES["spec"], name="Packet 049 specification")
    loaded: dict[str, dict[str, Any]] = {}
    artifact_hashes: dict[str, str] = {"spec": EXPECTED_HASHES["spec"]}
    for name, relative in SUMMARY_PATHS.items():
        path = project_root / relative
        require_file_hash(path, EXPECTED_HASHES[name], name=name)
        loaded[name] = load_json(path)
        artifact_hashes[name] = EXPECTED_HASHES[name]
    audit_path = find_file_by_sha256(project_root / "results/runs", EXPECTED_HASHES["packet047b_audit"])
    artifact_hashes["packet047b_audit"] = sha256_file(audit_path)
    contexts = enumerate_contexts(
        loaded["packet046"], loaded["packet047b"], project_root=project_root
    )
    if expected_cell_count(contexts) != 2268:
        raise ValueError(f"Packet 049 {split} matrix is not exactly 2268 cells")
    cache_index = build_cache_index(loaded["adoption"], split=split)
    for dataset in DATASETS:
        for condition in CONDITIONS:
            load_condition_manifest(project_root, dataset, condition, split=split)
    unique_paths: dict[str, str] = {}
    for context in contexts:
        unique_paths[context.selected_checkpoint] = context.selected_checkpoint_sha256
        for temperature in context.temperature_artifacts:
            path = str(temperature.get("path") or "")
            digest = str(temperature.get("sha256") or "")
            if not path or len(digest) != 64:
                raise ValueError("temperature artifact lacks an exact path/SHA-256 identity")
            unique_paths[path] = digest
    for relative, expected in unique_paths.items():
        require_file_hash(resolve_project_path(project_root, relative), expected, name="frozen model/calibration artifact")
    runtime = runtime_record(project_root)
    if not runtime["cuda_available"]:
        raise RuntimeError(f"Packet 049 production {split} requires the approved GPU runtime")
    return PreflightBundle(
        contexts,
        cache_index,
        artifact_hashes,
        runtime,
        split=split,
        test_contract_sha256=test_contract_sha256,
    )


def _context_contract_record(context: ModelContext) -> dict[str, Any]:
    return {
        "dataset": context.dataset,
        "training_regime": context.regime,
        "model": context.model,
        "seed": context.seed,
        "run_id": context.run_id,
        "source_packet": context.source_packet,
        "derived": context.derived,
        "selected_checkpoint": context.selected_checkpoint,
        "selected_checkpoint_sha256": context.selected_checkpoint_sha256,
        "frozen_mmimdb_threshold": context.threshold,
        "source_late_run_id": context.source_late_run_id,
        "temperature_artifacts": [dict(item) for item in context.temperature_artifacts],
    }


def build_test_phase_contract(
    project_root: Path,
    contexts: Sequence[ModelContext],
    *,
    validation_review_sha256: str,
) -> dict[str, Any]:
    if len(contexts) != 108 or len({item.identity for item in contexts}) != 108:
        raise ValueError("test contract requires exactly 108 frozen model contexts")
    memberships = []
    for dataset in DATASETS:
        path = condition_manifest_path(
            project_root, dataset, "clean", split="test"
        )
        manifest = load_condition_manifest(
            project_root, dataset, "clean", split="test"
        )
        ids = frozen_sample_ids(manifest)
        digest = ordered_ids_digest(ids)
        if digest != TEST_ID_DIGESTS[dataset]:
            raise ValueError(f"{dataset} held-out test ordered-ID digest differs")
        memberships.append(
            {
                "dataset": dataset,
                "sample_count": len(ids),
                "ordered_id_digest": digest,
                "manifest_path": str(path.relative_to(project_root)).replace("\\", "/"),
                "manifest_sha256": sha256_file(path),
            }
        )
    return {
        "schema": {"name": "packet049_test_phase_contract", "version": 1},
        "packet": "049",
        "split": "test",
        "source_artifacts": {
            "packet049_spec_sha256": EXPECTED_HASHES["spec"],
            "packet049_validation_summary_sha256": VALIDATION_OUTPUT_HASHES["summary"],
            "packet049_validation_review_sha256": validation_review_sha256,
            "packet046_production_summary_sha256": EXPECTED_HASHES["packet046"],
            "packet047b_production_summary_sha256": EXPECTED_HASHES["packet047b"],
            "packet047b_integrity_audit_sha256": EXPECTED_HASHES["packet047b_audit"],
        },
        "model_context_count": 108,
        "model_contexts": [_context_contract_record(item) for item in contexts],
        "conditions": list(CONDITIONS),
        "condition_count": len(CONDITIONS),
        "evaluation_corruption_seed": EVALUATION_CORRUPTION_SEED,
        "shared_corruption_realization_across_model_seeds": True,
        "test_memberships": memberships,
        "validation_only_choices": VALIDATION_ONLY_CHOICES,
        "test_results_inspected_before_freeze": False,
        "training_allowed": False,
        "embedding_generation_allowed": False,
        "threshold_refit_allowed": False,
        "temperature_refit_allowed": False,
    }


def _finite_nested(values: Sequence[Any]) -> bool:
    try:
        array = np.asarray(list(values), dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(array).all())


def _tabular_values(values: Sequence[Any]) -> list[Any]:
    return [value.tolist() if hasattr(value, "tolist") else value for value in values]


def review_validation_phase(
    project_root: Path, bundle: PreflightBundle
) -> dict[str, Any]:
    """Audit persisted validation evidence without running model inference."""

    paths = {
        "summary": project_root / "results/stress_tests/packet049_validation_summary.json",
        "metrics": project_root / "tables/robustness/validation_cell_metrics.parquet",
        "retention": project_root / "tables/robustness/validation_retention_summaries.json",
        **{
            f"{dataset}_figures": project_root
            / f"figures/robustness/validation_{dataset}_figure_manifest.json"
            for dataset in DATASETS
        },
    }
    for name, path in paths.items():
        require_file_hash(path, VALIDATION_OUTPUT_HASHES[name], name=f"validation {name}")
    summary = load_json(paths["summary"])
    if (
        summary.get("status") != "complete"
        or summary.get("split") != "validation"
        or summary.get("completed_cells") != 2268
        or summary.get("remaining_cells") != 0
        or summary.get("dataset_counts")
        != {dataset: 756 for dataset in DATASETS}
    ):
        raise ValueError("Packet 049 validation summary is not the exact completed matrix")
    if _test_outputs_exist(project_root) or summary_path(project_root, "test").exists():
        raise RuntimeError("held-out test prediction artifacts exist before validation review")

    cells = _all_complete_cells(project_root, split="validation")
    expected = {
        (dataset, regime, model, seed, condition)
        for dataset in DATASETS
        for regime in REGIMES
        for model in MODELS
        for seed in SEEDS
        for condition in CONDITIONS
    }
    actual = {
        (
            row.get("dataset"),
            row.get("training_regime"),
            row.get("model_id"),
            row.get("seed"),
            row.get("condition_id"),
        )
        for row in cells
    }
    if len(cells) != 2268 or actual != expected:
        raise ValueError("persisted validation cells are missing, duplicate, or unexpected")

    contexts = {item.identity: item for item in bundle.contexts}
    expected_ids: dict[tuple[str, str], tuple[str, ...]] = {}
    expected_targets: dict[str, list[Any]] = {}
    for dataset in DATASETS:
        clean_manifest = load_condition_manifest(
            project_root, dataset, "clean", split="validation"
        )
        ids = frozen_sample_ids(clean_manifest)
        expected_targets[dataset] = evaluation_targets(
            project_root, dataset, ids, split="validation"
        ).tolist()
        for condition in CONDITIONS:
            manifest = load_condition_manifest(
                project_root, dataset, condition, split="validation"
            )
            expected_ids[(dataset, condition)] = frozen_sample_ids(manifest)

    prediction_rows_checked = 0
    for cell in cells:
        dataset = str(cell["dataset"])
        condition = str(cell["condition_id"])
        context = contexts[
            (
                dataset,
                str(cell["training_regime"]),
                str(cell["model_id"]),
                int(cell["seed"]),
            )
        ]
        ids = expected_ids[(dataset, condition)]
        plan = resolve_condition(condition)
        image_entry = bundle.cache_index[(dataset, "image", plan.image_condition)]
        text_entry = bundle.cache_index[(dataset, "text", plan.text_condition)]
        manifest_path = condition_manifest_path(
            project_root, dataset, condition, split="validation"
        )
        identity = cell_identity(
            context,
            split="validation",
            condition=condition,
            condition_manifest_sha256=sha256_file(manifest_path),
            image_cache_key=image_entry.cache_key,
            text_cache_key=text_entry.cache_key,
        )
        directory = cell_directory(
            project_root, context, condition, split="validation"
        )
        result_path = directory / "cell.json"
        if (
            cell.get("cell_identity") != identity
            or cell.get("sample_count") != VALIDATION_COUNTS[dataset]
            or cell.get("output_dimension") != OUTPUT_DIMENSIONS[dataset]
            or cell.get("selected_checkpoint_sha256")
            != context.selected_checkpoint_sha256
            or cell.get("frozen_threshold") != context.threshold
            or not _cell_output_is_valid(
                project_root, result_path, identity, split="validation"
            )
        ):
            raise ValueError(f"validation cell identity differs: {result_path}")
        prediction_artifact = next(
            item
            for item in cell["artifacts"]
            if str(item["path"]).endswith("predictions.parquet")
        )
        frame = pd.read_parquet(
            resolve_project_path(project_root, prediction_artifact["path"]),
            columns=("sample_id", "split", "logits", "probabilities", "target"),
        )
        if (
            tuple(frame["sample_id"].astype(str)) != ids
            or set(frame["split"].astype(str)) != {"validation"}
            or _tabular_values(frame["target"].tolist()) != expected_targets[dataset]
            or not _finite_nested(frame["logits"])
            or not _finite_nested(frame["probabilities"])
            or any(len(row) != OUTPUT_DIMENSIONS[dataset] for row in frame["logits"])
        ):
            raise ValueError(f"validation prediction payload differs: {result_path}")
        prediction_rows_checked += len(frame)

    review = {
        "schema": {"name": "packet049_validation_review", "version": 1},
        "status": "pass",
        "validation_summary_sha256": VALIDATION_OUTPUT_HASHES["summary"],
        "cells": len(cells),
        "dataset_counts": {dataset: 756 for dataset in DATASETS},
        "model_contexts": len(contexts),
        "conditions": len(CONDITIONS),
        "prediction_rows_checked": prediction_rows_checked,
        "ordered_ids": "exact",
        "targets": "exact",
        "output_widths": OUTPUT_DIMENSIONS,
        "finite_outputs": True,
        "checkpoint_identities": "exact",
        "cache_and_condition_identities": "exact",
        "threshold_identities": "exact",
        "temperature_identities": "exact",
        "entropy_late_parent_identities": "exact",
        "scientific_anomalies": [],
        "validation_only_choices": VALIDATION_ONLY_CHOICES,
        "held_out_test_artifacts_before_review": 0,
        "model_inference_performed_by_review": False,
    }
    atomic_json(project_root / VALIDATION_REVIEW_RELATIVE_PATH, review)
    return review


def load_cache_tensor(
    project_root: Path,
    entry: CacheEntry,
    expected_ids: Sequence[str],
):
    from robust_mm.encoders.cache import (
        EmbeddingCacheKey,
        concatenate_embedding_shards,
        orphan_shard_files,
        pending_shards,
        validate_cache_metadata,
    )

    cache_dir = project_root / "cache/embeddings" / entry.dataset / entry.cache_key
    manifest = load_json(cache_dir / "manifest.json")
    key = EmbeddingCacheKey(**manifest["identity"])
    if key.digest != entry.cache_key or manifest.get("cache_key") != entry.cache_key:
        raise ValueError(f"cache identity differs: {cache_dir}")
    expected_representation_prefix = f"{entry.modality}_"
    if key.split != entry.split or not key.representation_kind.startswith(
        expected_representation_prefix
    ):
        raise ValueError(f"cache split/modality differs: {cache_dir}")
    if entry.corruption_fingerprint is not None and (
        key.corruption_fingerprint != entry.corruption_fingerprint
    ):
        raise ValueError(f"cache corruption fingerprint differs: {cache_dir}")
    cache = validate_cache_metadata(cache_dir, key, expected_ids)
    if pending_shards(cache) or orphan_shard_files(cache):
        raise ValueError(f"cache is incomplete or contains orphan shards: {cache_dir}")
    values = concatenate_embedding_shards(cache)
    if values.sample_ids != tuple(expected_ids):
        raise ValueError(f"cache ordered membership differs: {cache_dir}")
    if values.embeddings.shape != (len(expected_ids), entry.dimension):
        raise ValueError(f"cache tensor shape differs: {cache_dir}")
    if values.embeddings.dtype is not torch.float32 or not torch.isfinite(values.embeddings).all().item():
        raise ValueError(f"cache tensor values differ: {cache_dir}")
    return values


def evaluation_targets(
    project_root: Path,
    dataset: str,
    sample_ids: Sequence[str],
    *,
    split: str,
) -> torch.Tensor:
    split = require_evaluation_split(split)
    frame = pd.read_parquet(project_root / "data/processed" / dataset / "metadata.parquet")
    frame = frame.loc[frame["split"] == split]
    by_id = {str(row.sample_id): row for row in frame.itertuples(index=False)}
    if set(by_id) != set(sample_ids) or len(by_id) != SPLIT_COUNTS[split][dataset]:
        raise ValueError(f"processed {split} target membership differs: {dataset}")
    if dataset == "fashion":
        values = [int(by_id[item].label_index) for item in sample_ids]
        return torch.tensor(values, dtype=torch.int64)
    if dataset == "n24news":
        values = [int(by_id[item].label_id) for item in sample_ids]
        return torch.tensor(values, dtype=torch.int64)
    label_map = load_json(project_root / "data/processed/mmimdb/label_map.json")
    indices = tuple(label_map["historical_gmu_modeling_projection"]["raw_indices"])
    if len(indices) != 23:
        raise ValueError("MM-IMDb frozen modelling projection is not 23 labels")
    values = [
        [int(by_id[item].target_vector[index]) for index in indices]
        for item in sample_ids
    ]
    return torch.tensor(values, dtype=torch.float32)


def validation_targets(
    project_root: Path, dataset: str, sample_ids: Sequence[str]
) -> torch.Tensor:
    return evaluation_targets(
        project_root, dataset, sample_ids, split="validation"
    )


def build_model_contract(project_root: Path, dataset: str, model_name: str):
    from robust_mm.models.early_fusion import load_early_fusion_config
    from robust_mm.models.entropy_weighted import load_entropy_weighted_config
    from robust_mm.models.gmu import load_gmu_config
    from robust_mm.models.late_fusion import load_late_fusion_config

    path = project_root / MODEL_CONFIGS[model_name]
    if model_name == "early_fusion":
        return load_early_fusion_config(path, dataset_id=dataset)
    if model_name == "late_fusion":
        return load_late_fusion_config(path, dataset_id=dataset)
    if model_name == "gmu":
        return load_gmu_config(path, dataset_id=dataset)
    return load_entropy_weighted_config(path, dataset_id=dataset)


def build_learned_model(project_root: Path, context: ModelContext) -> nn.Module:
    from robust_mm.models.early_fusion import EarlyFusionClassifier
    from robust_mm.models.gmu import GatedMultimodalUnit
    from robust_mm.models.late_fusion import AvailabilityAwareLateFusion

    model_name = "late_fusion" if context.derived else context.model
    contract = build_model_contract(project_root, context.dataset, model_name)
    if model_name == "early_fusion":
        model = EarlyFusionClassifier(contract, seed=context.seed)
    elif model_name == "late_fusion":
        model = AvailabilityAwareLateFusion(contract, seed=context.seed)
    elif model_name == "gmu":
        model = GatedMultimodalUnit(contract, seed=context.seed)
    else:
        raise ValueError(f"unsupported learned model {model_name}")
    checkpoint_path = resolve_project_path(project_root, context.selected_checkpoint)
    require_file_hash(
        checkpoint_path,
        context.selected_checkpoint_sha256,
        name="selected model checkpoint",
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model


class FrozenEntropyEvaluationModel(nn.Module):
    def __init__(self, late_model: nn.Module, fusion: nn.Module, calibration: Mapping[str, Any]):
        super().__init__()
        self.image_head = late_model.image_head
        self.text_head = late_model.text_head
        self.fusion = fusion
        self.image_artifact = calibration["image"]
        self.text_artifact = calibration["text"]

    def forward(self, image_features, text_features, *, availability_mask):
        with torch.no_grad():
            image_logits = self.image_head(
                image_features, availability_mask=availability_mask
            ).logits
            text_logits = self.text_head(
                text_features, availability_mask=availability_mask
            ).logits
        return self.fusion(
            image_logits,
            text_logits,
            availability_mask=availability_mask,
            image_temperature=self.image_artifact,
            text_temperature=self.text_artifact,
            image_context=self.image_artifact.context,
            text_context=self.text_artifact.context,
        )


def build_evaluation_model(project_root: Path, context: ModelContext) -> nn.Module:
    learned = build_learned_model(project_root, context)
    if not context.derived:
        return learned
    from robust_mm.evaluation.calibration import (
        frozen_head_fingerprint,
        load_temperature_artifact,
    )
    from robust_mm.models.entropy_weighted import EntropyWeightedLateFusion

    learned.image_head.freeze()
    learned.text_head.freeze()
    records = {str(item.get("modality")): item for item in context.temperature_artifacts}
    if set(records) != {"image", "text"}:
        raise ValueError("entropy context must have one image and one text temperature")
    calibration: dict[str, Any] = {}
    for modality, head in (("image", learned.image_head), ("text", learned.text_head)):
        record = records[modality]
        artifact = load_temperature_artifact(
            resolve_project_path(project_root, str(record["path"])),
            expected_sha256=str(record["sha256"]),
        )
        expected_role = context.raw.get("role_manifest_sha256")
        expected = {
            "dataset_id": context.dataset,
            "modality": modality,
            "training_regime": context.regime,
            "run_seed": context.seed,
            "output_dimension": OUTPUT_DIMENSIONS[context.dataset],
            "head_checkpoint_fingerprint": frozen_head_fingerprint(head),
            "role_manifest_sha256": expected_role,
        }
        differences = [
            name
            for name, value in expected.items()
            if value is not None and getattr(artifact.context, name) != value
        ]
        if differences or record.get("head_checkpoint_fingerprint") not in (
            None,
            artifact.context.head_checkpoint_fingerprint,
        ):
            raise ValueError(
                "entropy calibration identity differs: " + ", ".join(differences or ["record fingerprint"])
            )
        calibration[modality] = artifact
    fusion = EntropyWeightedLateFusion(
        build_model_contract(project_root, context.dataset, context.model)
    )
    return FrozenEntropyEvaluationModel(learned, fusion, calibration)


def frozen_sample_ids(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    rows = manifest.get("rows") or []
    ids = tuple(str(row["sample_id"]) for row in rows)
    if manifest.get("row_order") != "frozen source-manifest order; no internal sorting":
        raise ValueError("condition manifest does not preserve frozen source-manifest order")
    if len(ids) != len(set(ids)):
        raise ValueError("condition manifest contains duplicate sample IDs")
    return ids


def donor_indices(manifest: Mapping[str, Any], sample_ids: Sequence[str]) -> torch.Tensor:
    position = {sample_id: index for index, sample_id in enumerate(sample_ids)}
    donors = []
    for row in manifest.get("rows") or ():
        donor = str(row.get("source_sample_id_if_swapped") or "")
        if donor not in position:
            raise ValueError("semantic-conflict donor is outside frozen split membership")
        donors.append(position[donor])
    return torch.tensor(donors, dtype=torch.int64)


def evaluate_logits(
    dataset: str,
    logits: torch.Tensor,
    targets: torch.Tensor,
    sample_ids: Sequence[str],
    threshold: float | None,
    *,
    split: str = "validation",
):
    split = require_evaluation_split(split)
    from robust_mm.evaluation.task_metrics import (
        MMIMDB_MODELING_LABEL_SPACE_IDENTITY,
        evaluate_fashion,
        evaluate_mmimdb,
        evaluate_n24news,
    )

    if dataset == "fashion":
        return evaluate_fashion(logits, targets, sample_ids=sample_ids, split=split)
    if dataset == "n24news":
        return evaluate_n24news(logits, targets, sample_ids=sample_ids, split=split)
    return evaluate_mmimdb(
        logits,
        targets,
        sample_ids=sample_ids,
        split=split,
        label_space_identity=MMIMDB_MODELING_LABEL_SPACE_IDENTITY,
        threshold=require_frozen_threshold(dataset, threshold),
    )


def infer_logits(
    model: nn.Module,
    tensors: ConditionTensors,
    *,
    device: torch.device,
    batch_size: int = EVALUATION_BATCH_SIZE,
) -> torch.Tensor:
    model = model.to(device).eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, tensors.image.shape[0], batch_size):
            stop = min(start + batch_size, tensors.image.shape[0])
            output = model(
                tensors.image[start:stop].to(device=device, non_blocking=True),
                tensors.text[start:stop].to(device=device, non_blocking=True),
                availability_mask=tensors.availability[start:stop].to(
                    device=device, non_blocking=True
                ),
            )
            outputs.append(output.logits.detach().cpu())
    logits = torch.cat(outputs, dim=0)
    if not torch.isfinite(logits).all().item():
        raise ValueError("model emitted non-finite evaluation logits")
    return logits


def release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def cell_identity(
    context: ModelContext,
    *,
    split: str,
    condition: str,
    condition_manifest_sha256: str,
    image_cache_key: str,
    text_cache_key: str,
    test_contract_sha256: str | None = None,
) -> str:
    split = require_evaluation_split(split)
    if split == "test" and (
        not test_contract_sha256 or len(test_contract_sha256) != 64
    ):
        raise ValueError("test evaluation requires the frozen test-phase contract")
    if condition not in CONDITIONS:
        raise ValueError("cell condition is outside the frozen Packet 049 matrix")
    return canonical_sha256(
        {
            "schema": {"name": f"packet049_{split}_cell_identity", "version": 1},
            "dataset": context.dataset,
            "training_regime": context.regime,
            "model": context.model,
            "seed": context.seed,
            "run_id": context.run_id,
            "source_packet": context.source_packet,
            "selected_checkpoint_sha256": context.selected_checkpoint_sha256,
            "source_late_run_id": context.source_late_run_id,
            "temperature_artifacts": [
                {
                    "modality": item.get("modality"),
                    "sha256": item.get("sha256"),
                    "head_checkpoint_fingerprint": item.get(
                        "head_checkpoint_fingerprint"
                    ),
                }
                for item in context.temperature_artifacts
            ],
            "frozen_threshold": context.threshold,
            "split": split,
            **(
                {"test_contract_sha256": test_contract_sha256}
                if split == "test"
                else {}
            ),
            "condition": condition,
            "condition_manifest_sha256": condition_manifest_sha256,
            "image_cache_key": image_cache_key,
            "text_cache_key": text_cache_key,
        }
    )


def context_slug(context: ModelContext) -> str:
    return f"{context.regime}__{context.model}__seed-{context.seed}"


def cell_directory(
    project_root: Path,
    context: ModelContext,
    condition: str,
    *,
    split: str = "validation",
) -> Path:
    split = require_evaluation_split(split)
    return (
        project_root
        / f"results/stress_tests/{split}/cells"
        / context.dataset
        / condition
        / context_slug(context)
    )


def summary_path(project_root: Path, split: str) -> Path:
    split = require_evaluation_split(split)
    return project_root / f"results/stress_tests/packet049_{split}_summary.json"


def select_smoke_cells(
    contexts: Sequence[ModelContext],
) -> tuple[tuple[ModelContext, str], ...]:
    by_identity = {context.identity: context for context in contexts}
    requested = (
        (("fashion", "clean", "early_fusion", 17), "clean"),
        (
            ("fashion", "clean", "entropy_weighted_late_fusion", 17),
            "gaussian_noise_mild",
        ),
        (("mmimdb", "clean", "late_fusion", 17), "missing_image"),
        (
            ("n24news", "robust_mixed_quality", "gmu", 23),
            "token_deletion_medium",
        ),
        (
            (
                "mmimdb",
                "robust_mixed_quality",
                "entropy_weighted_late_fusion",
                42,
            ),
            "combined_medium",
        ),
    )
    try:
        return tuple((by_identity[identity], condition) for identity, condition in requested)
    except KeyError as error:
        raise ValueError("production smoke matrix is missing a frozen context") from error


def _resource_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {"captured_at": utc_now()}
    try:
        import psutil

        memory = psutil.virtual_memory()
        process = psutil.Process()
        snapshot.update(
            system_ram_used_bytes=int(memory.used),
            system_ram_available_bytes=int(memory.available),
            process_rss_bytes=int(process.memory_info().rss),
        )
    except Exception:
        pass
    if torch.cuda.is_available():
        snapshot.update(
            cuda_allocated_bytes=int(torch.cuda.memory_allocated()),
            cuda_reserved_bytes=int(torch.cuda.memory_reserved()),
        )
    return snapshot


def _cell_output_is_valid(
    project_root: Path,
    path: Path,
    identity: str,
    *,
    split: str = "validation",
) -> bool:
    if not cell_is_complete(path, identity, split=split):
        return False
    payload = load_json(path)
    for artifact in payload.get("artifacts") or ():
        artifact_path = resolve_project_path(project_root, str(artifact.get("path") or ""))
        if not artifact_path.is_file() or sha256_file(artifact_path) != artifact.get("sha256"):
            return False
    return True


def _condition_inputs(
    project_root: Path,
    bundle: PreflightBundle,
    dataset: str,
    condition: str,
) -> tuple[
    dict[str, Any], str, tuple[str, ...], torch.Tensor, ConditionTensors, CacheEntry, CacheEntry
]:
    split = require_evaluation_split(getattr(bundle, "split", "validation"))
    manifest_path = condition_manifest_path(
        project_root, dataset, condition, split=split
    )
    manifest = load_condition_manifest(
        project_root, dataset, condition, split=split
    )
    manifest_sha = sha256_file(manifest_path)
    sample_ids = frozen_sample_ids(manifest)
    plan = resolve_condition(condition)
    image_entry = bundle.cache_index[(dataset, "image", plan.image_condition)]
    text_entry = bundle.cache_index[(dataset, "text", plan.text_condition)]
    image_values = load_cache_tensor(project_root, image_entry, sample_ids)
    text_values = load_cache_tensor(project_root, text_entry, sample_ids)
    if text_values.sample_ids != image_values.sample_ids:
        raise ValueError("image/text cache membership differs")
    donors = (
        donor_indices(manifest, sample_ids)
        if plan.image_donor_swap or plan.text_donor_swap
        else None
    )
    tensors = compose_condition_tensors(
        image_values.embeddings,
        text_values.embeddings,
        plan=plan,
        donor_indices=donors,
    )
    targets = evaluation_targets(
        project_root, dataset, sample_ids, split=split
    )
    return (
        manifest,
        manifest_sha,
        sample_ids,
        targets,
        tensors,
        image_entry,
        text_entry,
    )


def evaluate_cell(
    project_root: Path,
    context: ModelContext,
    condition: str,
    *,
    manifest_sha: str,
    sample_ids: Sequence[str],
    targets: torch.Tensor,
    tensors: ConditionTensors,
    image_entry: CacheEntry,
    text_entry: CacheEntry,
    device: torch.device,
    split: str = "validation",
    test_contract_sha256: str | None = None,
) -> tuple[dict[str, Any], bool]:
    split = require_evaluation_split(split)
    identity = cell_identity(
        context,
        split=split,
        condition=condition,
        condition_manifest_sha256=manifest_sha,
        image_cache_key=image_entry.cache_key,
        text_cache_key=text_entry.cache_key,
        test_contract_sha256=test_contract_sha256,
    )
    directory = cell_directory(project_root, context, condition, split=split)
    result_path = directory / "cell.json"
    if _cell_output_is_valid(
        project_root, result_path, identity, split=split
    ):
        return load_json(result_path), False
    if result_path.exists():
        raise ValueError(
            f"existing Packet 049 cell is incomplete or identity-incompatible: {result_path}"
        )

    started_at = utc_now()
    started = time.monotonic()
    before = _resource_snapshot()
    model: nn.Module | None = None
    try:
        model = build_evaluation_model(project_root, context)
        logits = infer_logits(model, tensors, device=device)
        metric = evaluate_logits(
            context.dataset,
            logits,
            targets,
            sample_ids,
            context.threshold,
            split=split,
        )
        primary_score = float(metric.metrics[metric.primary_metric_name])
        prediction_rows = [
            {
                **row,
                "condition_id": condition,
                "model_id": context.model,
                "training_regime": context.regime,
                "seed": context.seed,
                "run_id": context.run_id,
                "cell_identity": identity,
            }
            for row in metric.sample_rows()
        ]
        class_rows = [
            {
                **row,
                "condition_id": condition,
                "model_id": context.model,
                "training_regime": context.regime,
                "seed": context.seed,
                "cell_identity": identity,
            }
            for row in metric.class_rows()
        ]
        prediction_path = directory / "predictions.parquet"
        class_path = directory / "per_class.parquet"
        atomic_parquet(prediction_path, prediction_rows)
        atomic_parquet(class_path, class_rows)
        artifacts = tuple(
            {
                "path": str(path.relative_to(project_root)).replace("\\", "/"),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in (prediction_path, class_path)
        )
        payload = {
            "schema": {"name": f"packet049_{split}_cell", "version": 1},
            "state": "complete",
            "cell_identity": identity,
            "dataset": context.dataset,
            "split": split,
            **(
                {"test_contract_sha256": test_contract_sha256}
                if split == "test"
                else {}
            ),
            "condition_id": condition,
            "model_id": context.model,
            "training_regime": context.regime,
            "seed": context.seed,
            "run_id": context.run_id,
            "source_packet": context.source_packet,
            "derived": context.derived,
            "selected_checkpoint": context.selected_checkpoint,
            "selected_checkpoint_sha256": context.selected_checkpoint_sha256,
            "source_late_run_id": context.source_late_run_id,
            "frozen_threshold": context.threshold,
            "condition_manifest_sha256": manifest_sha,
            "image_cache_key": image_entry.cache_key,
            "text_cache_key": text_entry.cache_key,
            "sample_count": len(sample_ids),
            "output_dimension": int(logits.shape[1]),
            "primary_metric_name": metric.primary_metric_name,
            "primary_value": primary_score,
            "metrics": dict(metric.metrics),
            "label_space_identity": metric.label_space_identity,
            "artifacts": artifacts,
            "started_at": started_at,
            "completed_at": utc_now(),
            "elapsed_seconds": time.monotonic() - started,
            "resource_before": before,
            "resource_after": _resource_snapshot(),
        }
        atomic_json(result_path, payload)
        return payload, True
    finally:
        if model is not None:
            model.to("cpu")
        del model
        release_memory()


def _all_complete_cells(
    project_root: Path, *, split: str = "validation"
) -> list[dict[str, Any]]:
    split = require_evaluation_split(split)
    root = project_root / f"results/stress_tests/{split}/cells"
    rows = []
    for path in sorted(root.rglob("cell.json")) if root.is_dir() else ():
        payload = load_json(path)
        if payload.get("state") == "complete" and payload.get("split") == split:
            rows.append(payload)
    return rows


def write_progress_summary(
    project_root: Path,
    bundle: PreflightBundle,
    *,
    phase: str,
    split: str = "validation",
    test_contract_sha256: str | None = None,
) -> dict[str, Any]:
    split = require_evaluation_split(split)
    if split == "test" and (
        not test_contract_sha256 or len(test_contract_sha256) != 64
    ):
        raise ValueError("test summary requires the frozen test-phase contract")
    cells = _all_complete_cells(project_root, split=split)
    invalid = [
        row
        for row in cells
        if row.get("dataset") not in DATASETS
        or row.get("condition_id") not in CONDITIONS
        or row.get("model_id") not in MODELS
        or row.get("training_regime") not in REGIMES
        or row.get("seed") not in SEEDS
    ]
    if invalid:
        raise ValueError("Packet 049 output tree contains invalid completed cells")
    unique = {
        (
            row["dataset"],
            row["training_regime"],
            row["model_id"],
            row["seed"],
            row["condition_id"],
        )
        for row in cells
    }
    if len(unique) != len(cells):
        raise ValueError("Packet 049 output tree contains duplicate completed cells")
    summary = {
        "schema": {"name": f"packet049_{split}_summary", "version": 1},
        "status": "complete" if len(cells) == 2268 else "running",
        "phase": phase,
        "split": split,
        **(
            {"test_contract_sha256": test_contract_sha256}
            if split == "test"
            else {}
        ),
        "expected_cells": 2268,
        "completed_cells": len(cells),
        "remaining_cells": 2268 - len(cells),
        "dataset_counts": {
            dataset: sum(row["dataset"] == dataset for row in cells)
            for dataset in DATASETS
        },
        "model_contexts": len(bundle.contexts),
        "learned_contexts": sum(not item.derived for item in bundle.contexts),
        "entropy_derived_contexts": sum(item.derived for item in bundle.contexts),
        "conditions": list(CONDITIONS),
        "artifact_hashes": dict(bundle.artifact_hashes),
        "runtime": dict(bundle.runtime),
        "updated_at": utc_now(),
        "held_out_test_inference_performed": split == "test" and bool(cells),
        "training_performed": False,
        "temperature_fitting_performed": False,
        "threshold_selection_performed": False,
    }
    atomic_json(summary_path(project_root, split), summary)
    return summary


def write_robustness_tables(
    project_root: Path, *, split: str = "validation"
) -> None:
    from robust_mm.evaluation.robustness import ConditionMetric, summarize_robustness

    split = require_evaluation_split(split)
    cells = _all_complete_cells(project_root, split=split)
    metric_rows = [
        {
            "dataset_id": row["dataset"],
            "model_id": row["model_id"],
            "training_regime": row["training_regime"],
            "seed": row["seed"],
            "condition_id": row["condition_id"],
            "metric_name": row["primary_metric_name"],
            "task_score": row["primary_value"],
            "cell_identity": row["cell_identity"],
        }
        for row in cells
    ]
    atomic_parquet(
        project_root / f"tables/robustness/{split}_cell_metrics.parquet",
        metric_rows,
    )
    by_context: dict[tuple[str, str, str, int, str], list[dict[str, Any]]] = {}
    for row in metric_rows:
        key = (
            row["dataset_id"],
            row["model_id"],
            row["training_regime"],
            int(row["seed"]),
            row["metric_name"],
        )
        by_context.setdefault(key, []).append(row)
    summaries = []
    for key, rows in sorted(by_context.items()):
        if len(rows) != len(CONDITIONS):
            continue
        summary = summarize_robustness(
            ConditionMetric(
                dataset_id=row["dataset_id"],
                model_id=row["model_id"],
                training_regime=row["training_regime"],
                seed=int(row["seed"]),
                condition_id=row["condition_id"],
                task_score=float(row["task_score"]),
                metric_name=row["metric_name"],
            )
            for row in sorted(rows, key=lambda item: CONDITIONS.index(item["condition_id"]))
        )
        summaries.append(asdict(summary))
    atomic_json(
        project_root / f"tables/robustness/{split}_retention_summaries.json",
        {
            "schema": {"name": f"packet049_{split}_retention_summaries", "version": 1},
            "split": split,
            "context_count": len(summaries),
            "summaries": summaries,
        },
    )


def write_robustness_figures(
    project_root: Path, dataset: str, *, split: str = "validation"
) -> None:
    """Plot frozen-family raw Macro-F1/retention and mean/worst summaries."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    split = require_evaluation_split(split)
    cells = [
        row
        for row in _all_complete_cells(project_root, split=split)
        if row["dataset"] == dataset
    ]
    if len(cells) != 36 * len(CONDITIONS):
        return
    frame = pd.DataFrame(
        {
            "model": row["model_id"],
            "regime": row["training_regime"],
            "seed": int(row["seed"]),
            "condition": row["condition_id"],
            "score": float(row["primary_value"]),
        }
        for row in cells
    )
    clean = frame.loc[frame["condition"] == "clean", ["model", "regime", "seed", "score"]]
    clean = clean.rename(columns={"score": "clean_score"})
    frame = frame.merge(clean, on=["model", "regime", "seed"], validate="many_to_one")
    if (frame["clean_score"] <= 0.0).any():
        raise ValueError("retention plotting requires positive clean Macro-F1")
    frame["retention"] = frame["score"] / frame["clean_score"]
    families = {
        "gaussian_noise": ("gaussian_noise_mild", "gaussian_noise_medium", "gaussian_noise_severe"),
        "gaussian_blur": ("gaussian_blur_mild", "gaussian_blur_medium", "gaussian_blur_severe"),
        "jpeg": ("jpeg_mild", "jpeg_medium", "jpeg_severe"),
        "token_deletion": ("token_deletion_mild", "token_deletion_medium", "token_deletion_severe"),
        "truncation": ("truncation_mild", "truncation_medium", "truncation_severe"),
    }
    figure_root = project_root / "figures/robustness"
    figure_root.mkdir(parents=True, exist_ok=True)
    artifacts = []
    for family, conditions in families.items():
        ordered = ("clean",) + conditions
        subset = frame.loc[frame["condition"].isin(ordered)].copy()
        averaged = (
            subset.groupby(["model", "regime", "condition"], as_index=False)[
                ["score", "retention"]
            ]
            .mean()
        )
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
        for (model, regime), rows in averaged.groupby(["model", "regime"]):
            values = rows.set_index("condition").loc[list(ordered)]
            label = f"{model} | {regime}"
            axes[0].plot(range(4), values["score"], marker="o", label=label)
            axes[1].plot(range(4), values["retention"], marker="o", label=label)
        axes[0].set_title(f"{dataset}: {family} raw {split} Macro-F1")
        axes[1].set_title(f"{dataset}: {family} {split} retention")
        for axis in axes:
            axis.set_xticks(range(4), ("clean", "mild", "medium", "severe"))
            axis.set_xlabel("Frozen severity rank")
            axis.grid(alpha=0.25)
        axes[0].set_ylabel("Macro-F1")
        axes[1].set_ylabel("Condition / clean")
        axes[1].legend(fontsize=7, ncol=2, loc="best")
        path = figure_root / f"{split}_{dataset}_{family}_curves.png"
        with tempfile.NamedTemporaryFile(
            dir=figure_root, suffix=".png", delete=False
        ) as handle:
            temporary = Path(handle.name)
        try:
            fig.savefig(temporary, dpi=180)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
            plt.close(fig)
        artifacts.append(
            {
                "path": str(path.relative_to(project_root)).replace("\\", "/"),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )

    nonclean = frame.loc[frame["condition"] != "clean"]
    per_seed = (
        nonclean.groupby(["model", "regime", "seed"], as_index=False)["retention"]
        .agg(mean_retention="mean", worst_retention="min")
    )
    bars = per_seed.groupby(["model", "regime"], as_index=False)[
        ["mean_retention", "worst_retention"]
    ].mean()
    fig, axis = plt.subplots(figsize=(14, 6), constrained_layout=True)
    positions = list(range(len(bars)))
    axis.bar([value - 0.2 for value in positions], bars["mean_retention"], 0.4, label="mean retention")
    axis.bar([value + 0.2 for value in positions], bars["worst_retention"], 0.4, label="worst retention")
    axis.set_xticks(
        positions,
        [f"{row.model}\n{row.regime}" for row in bars.itertuples(index=False)],
        rotation=35,
        ha="right",
        fontsize=8,
    )
    axis.set_ylabel(f"{split.title()} retention")
    axis.set_title(f"{dataset}: mean and worst retention across 20 frozen stress cells")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    path = figure_root / f"{split}_{dataset}_mean_worst_retention.png"
    with tempfile.NamedTemporaryFile(dir=figure_root, suffix=".png", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        fig.savefig(temporary, dpi=180)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
        plt.close(fig)
    artifacts.append(
        {
            "path": str(path.relative_to(project_root)).replace("\\", "/"),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    )
    atomic_json(
        figure_root / f"{split}_{dataset}_figure_manifest.json",
        {
            "schema": {"name": f"packet049_{split}_figure_manifest", "version": 1},
            "dataset": dataset,
            "split": split,
            "seed_aggregation": "arithmetic_mean_over_frozen_seeds_17_23_42",
            "artifacts": artifacts,
        },
    )


def execute_smoke(
    project_root: Path, bundle: PreflightBundle, device: torch.device
) -> dict[str, Any]:
    split = require_evaluation_split(getattr(bundle, "split", "validation"))
    contract_sha = getattr(bundle, "test_contract_sha256", None)
    completed = 0
    executed = 0
    for context, condition in select_smoke_cells(bundle.contexts):
        (
            _manifest,
            manifest_sha,
            sample_ids,
            targets,
            tensors,
            image_entry,
            text_entry,
        ) = _condition_inputs(project_root, bundle, context.dataset, condition)
        _payload, created = evaluate_cell(
            project_root,
            context,
            condition,
            manifest_sha=manifest_sha,
            sample_ids=sample_ids,
            targets=targets,
            tensors=tensors,
            image_entry=image_entry,
            text_entry=text_entry,
            device=device,
            split=split,
            test_contract_sha256=contract_sha,
        )
        completed += 1
        executed += int(created)
        del targets, tensors
        release_memory()
    summary = write_progress_summary(
        project_root,
        bundle,
        phase="smoke_complete",
        split=split,
        test_contract_sha256=contract_sha,
    )
    summary.update(smoke_cells_verified=completed, smoke_cells_executed=executed)
    atomic_json(
        project_root / f"results/stress_tests/packet049_{split}_smoke_summary.json",
        summary,
    )
    return summary


def execute_full_matrix(
    project_root: Path, bundle: PreflightBundle, device: torch.device
) -> dict[str, Any]:
    split = require_evaluation_split(getattr(bundle, "split", "validation"))
    contract_sha = getattr(bundle, "test_contract_sha256", None)
    for dataset in DATASETS:
        dataset_contexts = tuple(item for item in bundle.contexts if item.dataset == dataset)
        if len(dataset_contexts) != 36:
            raise ValueError(f"{dataset} does not have exactly 36 frozen model contexts")
        for condition in CONDITIONS:
            (
                _manifest,
                manifest_sha,
                sample_ids,
                targets,
                tensors,
                image_entry,
                text_entry,
            ) = _condition_inputs(project_root, bundle, dataset, condition)
            for context in dataset_contexts:
                _payload, created = evaluate_cell(
                    project_root,
                    context,
                    condition,
                    manifest_sha=manifest_sha,
                    sample_ids=sample_ids,
                    targets=targets,
                    tensors=tensors,
                    image_entry=image_entry,
                    text_entry=text_entry,
                    device=device,
                    split=split,
                    test_contract_sha256=contract_sha,
                )
                if created:
                    write_progress_summary(
                        project_root,
                        bundle,
                        phase="full_matrix",
                        split=split,
                        test_contract_sha256=contract_sha,
                    )
            del targets, tensors
            release_memory()
        write_robustness_tables(project_root, split=split)
        write_robustness_figures(project_root, dataset, split=split)
    summary = write_progress_summary(
        project_root,
        bundle,
        phase="complete",
        split=split,
        test_contract_sha256=contract_sha,
    )
    if summary["completed_cells"] != 2268:
        raise RuntimeError("Packet 049 hard exit gate is incomplete")
    write_robustness_tables(project_root, split=split)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--freeze-test-contract", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    split = require_evaluation_split(args.split)
    project_root = args.project_root.resolve()
    if args.freeze_test_contract:
        if split != "test" or args.preflight_only or args.smoke_only:
            raise ValueError(
                "--freeze-test-contract is an exclusive --split test operation"
            )
        validation_bundle = preflight(project_root, split="validation")
        review_validation_phase(project_root, validation_bundle)
        review_sha = sha256_file(project_root / VALIDATION_REVIEW_RELATIVE_PATH)
        contract_payload = build_test_phase_contract(
            project_root,
            validation_bundle.contexts,
            validation_review_sha256=review_sha,
        )
        contract_sha = freeze_test_phase_contract(project_root, contract_payload)
        test_bundle = preflight(
            project_root,
            split="test",
            test_contract_sha256=contract_sha,
        )
        regenerated = build_test_phase_contract(
            project_root,
            test_bundle.contexts,
            validation_review_sha256=review_sha,
        )
        if canonical_json_bytes(regenerated) != canonical_json_bytes(contract_payload):
            raise ValueError("frozen test-phase contract differs from test preflight")
        return 0

    contract_sha: str | None = None
    contract_payload: dict[str, Any] | None = None
    if split == "test":
        contract_payload, contract_sha = load_test_phase_contract(project_root)
    bundle = preflight(
        project_root,
        split=split,
        test_contract_sha256=contract_sha,
    )
    if split == "test":
        assert contract_payload is not None and contract_sha is not None
        review_sha = str(
            contract_payload.get("source_artifacts", {}).get(
                "packet049_validation_review_sha256", ""
            )
        )
        if len(review_sha) != 64:
            raise ValueError("test-phase contract lacks the validation-review identity")
        regenerated = build_test_phase_contract(
            project_root,
            bundle.contexts,
            validation_review_sha256=review_sha,
        )
        if canonical_json_bytes(regenerated) != canonical_json_bytes(contract_payload):
            raise ValueError("frozen test-phase contract differs from current identities")
    atomic_json(
        project_root / f"results/stress_tests/packet049_{split}_preflight.json",
        {
            "schema": {"name": f"packet049_{split}_preflight", "version": 1},
            "status": "passed",
            "split": split,
            **(
                {"test_contract_sha256": contract_sha}
                if split == "test"
                else {}
            ),
            "context_count": len(bundle.contexts),
            "expected_cells": expected_cell_count(bundle.contexts),
            "cache_resources": len(bundle.cache_index),
            "artifact_hashes": dict(bundle.artifact_hashes),
            "runtime": dict(bundle.runtime),
            "completed_at": utc_now(),
        },
    )
    write_progress_summary(
        project_root,
        bundle,
        phase="preflight",
        split=split,
        test_contract_sha256=contract_sha,
    )
    if args.preflight_only:
        return 0
    device = torch.device("cuda:0")
    execute_smoke(project_root, bundle, device)
    if args.smoke_only:
        return 0
    execute_full_matrix(project_root, bundle, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

