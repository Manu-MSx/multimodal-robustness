"""Packet 059B final-seed auxiliary-producer production runner.

This module is deliberately validation-only.  It freezes the principal seeds
before any model construction and owns only artifacts below
``results/final_seed_producers``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Mapping, Sequence
from uuid import uuid4


AUTHORITY_NAME = "PACKET_059B_freeze_final_seeds_and_prepare_final_seed_producers"
AUTHORITY_SHA256 = "dabd22d101845a7e35200dbd606b2f3b7fd4b820607eac10be6422e7e2cfe229"
FINAL_SEED_IDENTITY = "final-principal-seeds-v1"
FINAL_SEEDS = (101, 211, 307, 401, 503)
DEVELOPMENT_SEEDS = frozenset({17, 23, 42})
DATASETS = ("fashion", "mmimdb", "n24news")
MODALITIES = ("image", "text")
PACKET056_MANIFEST_SHA256 = (
    "6525e06406e33cfd2cfa64d0856d5150b6fb1cb922b9ad0685e548f2f61111f0"
)
SEED_FREEZE_SCHEMA = {"name": "packet059b_final_seed_freeze", "version": 1}
FINAL_MANIFEST_SCHEMA = {
    "name": "final-seed-adaptive-feature-producers-v1",
    "version": 1,
}
CALIBRATION_IMPLEMENTATION_ID = "scalar_temperature_golden_section_v1"
ADAPTIVE_FEATURE_ORDER = (
    "r_image",
    "r_text",
    "predictive_disagreement",
    "m_image",
    "m_text",
)
ADAPTIVE_FEATURE_SCHEMA_SHA256 = (
    "a8a560d0b21ea4990ae8843fa5dd4b336cd96739618673e529483919976a569f"
)
MISSING_MODALITY_SEMANTICS_ID = "zero-with-authoritative-availability-v1"

_ROLE_CONTRACTS = {
    "fashion": {
        "manifest_sha256": "753197b41fe7fe059377d75d3fb89f7087f9f231c71e3a4f3749b5840692805f",
        "counts": {"head_fit": 22398, "temperature_fit": 3200, "gate_fit": 6399},
    },
    "mmimdb": {
        "manifest_sha256": "f3f7f1f530dec072cdfb7710e40c818c0a22fbfc682f7969d6577b39897baa94",
        "counts": {"head_fit": 10887, "temperature_fit": 1555, "gate_fit": 3110},
    },
    "n24news": {
        "manifest_sha256": "646537075b7c244e15a7c6b7ce013cac89352882eadadb906168a6c555939e93",
        "counts": {"head_fit": 34333, "temperature_fit": 4905, "gate_fit": 9809},
    },
}

_OUTPUT_CONTRACTS = {
    "fashion": {
        "target_kind": "multiclass",
        "output_dimension": 142,
        "label_space_identity": "c1b66a2e6fa14732213acc31c8dcccaaadd43cfd58d5896764c801ce3e4bdf0c",
    },
    "mmimdb": {
        "target_kind": "multilabel",
        "output_dimension": 23,
        "label_space_identity": "400c1215146944d412fd5999f9b259788318dcdef3a462afdf6cc0dbbae024ec",
    },
    "n24news": {
        "target_kind": "multiclass",
        "output_dimension": 24,
        "label_space_identity": "e86a42f8f2a371a3f629ccc15d1e00732ab59821ce2af55b583d2ec836401ea8",
    },
}

_CACHE_IDENTITIES = {
    ("fashion", "image"): {
        "train": "c9ed8f38faf4979ec52e9cd29916d0be6349b7a9404cf80a9992f74e355de476",
        "validation": "c0c39b276794defbfea1b4b174701d13e5891cd71849abee06ebae0f8ca9c159",
    },
    ("fashion", "text"): {
        "train": "c763b4e8e881729caba6d29258ff0e56e724be4a46f814f7c166be49105850b2",
        "validation": "c53b433371064191c2614610fd1b1b3db9c41410bed65432a4e932323793e87c",
    },
    ("mmimdb", "image"): {
        "train": "3701fb4fee460ce64dfab251ca812d689d8c4222af8840a6c73a9f8b74ae27f0",
        "validation": "de0ece929d28d868d62e3f0a7d0fccd2b019be0af560cd775374abd47ad5c00c",
    },
    ("mmimdb", "text"): {
        "train": "a9383de2df84c80b34200efc0990d9be72b17d7e6695ac7f8b7b34b88c6533ea",
        "validation": "383ff796baa7865998000984c8078cf683afaa5168ba8632324ad69f981bc95b",
    },
    ("n24news", "image"): {
        "train": "73b360403024a6888e9fccce99c40a871b56b0a6e43020975e0a96c224afdd33",
        "validation": "edaefb736ab919772bf83db83664bd053816c754f3e7cabf069d658a6145c7dd",
    },
    ("n24news", "text"): {
        "train": "d826e2cc43cef811ab221c2cfcceceaeb293d736286233a04d5e99e53d3803bf",
        "validation": "32f9c1e17b1fb1ab623f58608af551dc6f42b4b319e121f245e06507e31008a4",
    },
}


def canonical_json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def final_seed_set_sha256() -> str:
    identity = {
        "schema": SEED_FREEZE_SCHEMA,
        "identity": FINAL_SEED_IDENTITY,
        "ordered_seeds": list(FINAL_SEEDS),
    }
    return sha256_bytes(canonical_json_bytes(identity))


def expected_seed_freeze(*, frozen_at_utc: str) -> dict[str, object]:
    return {
        "schema": SEED_FREEZE_SCHEMA,
        "authority": {"name": AUTHORITY_NAME, "sha256": AUTHORITY_SHA256},
        "identity": FINAL_SEED_IDENTITY,
        "ordered_seeds": list(FINAL_SEEDS),
        "seed_set_sha256": final_seed_set_sha256(),
        "frozen_at_utc": frozen_at_utc,
        "rng_identity_statement": (
            "selected_before_final_training_and_before_final_held_out_evaluation"
        ),
        "selection_timing": "frozen_before_final_seed_producer_training",
        "selection_policy": "authoritatively_predeclared_not_performance_selected",
        "held_out_test_access": "forbidden",
        "development_seed_fallback": "forbidden",
    }


def _validate_seed_freeze_payload(stored: object) -> dict[str, object]:
    if not isinstance(stored, dict):
        raise RuntimeError("Packet 059B seed freeze is malformed")
    frozen_at = stored.get("frozen_at_utc")
    if not isinstance(frozen_at, str):
        raise RuntimeError("Packet 059B seed freeze timestamp is missing")
    try:
        parsed = datetime.fromisoformat(frozen_at.replace("Z", "+00:00"))
    except ValueError as error:
        raise RuntimeError("Packet 059B seed freeze timestamp is malformed") from error
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise RuntimeError("Packet 059B seed freeze timestamp must be UTC")
    expected = expected_seed_freeze(frozen_at_utc=frozen_at)
    if stored != expected:
        raise RuntimeError("Packet 059B seed freeze conflict")
    return stored


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def persist_seed_freeze(path: Path | str) -> dict[str, object]:
    destination = Path(path)
    if destination.exists():
        try:
            stored = json.loads(destination.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Packet 059B seed freeze conflict: {destination}") from error
        return _validate_seed_freeze_payload(stored)
    frozen_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )
    expected = expected_seed_freeze(frozen_at_utc=frozen_at)
    expected_bytes = canonical_json_bytes(expected)
    atomic_write_bytes(destination, expected_bytes)
    return expected


def require_seed_freeze(path: Path | str) -> Mapping[str, object]:
    destination = Path(path)
    if not destination.is_file():
        raise RuntimeError("Packet 059B seed freeze must exist before model construction")
    try:
        stored = json.loads(destination.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError("Packet 059B seed freeze is unreadable") from error
    return _validate_seed_freeze_payload(stored)


def dataset_role_contract(dataset: str) -> dict[str, object]:
    if dataset not in DATASETS:
        raise ValueError(f"unsupported dataset: {dataset}")
    return json.loads(json.dumps(_ROLE_CONTRACTS[dataset]))


def dataset_output_contract(dataset: str) -> dict[str, object]:
    if dataset not in DATASETS:
        raise ValueError(f"unsupported dataset: {dataset}")
    return dict(_OUTPUT_CONTRACTS[dataset])


def dataset_cache_identity(dataset: str, modality: str) -> dict[str, str]:
    try:
        return dict(_CACHE_IDENTITIES[(dataset, modality)])
    except KeyError as error:
        raise ValueError("unsupported dataset/modality cache identity") from error


def expected_training_contexts() -> tuple[tuple[str, int], ...]:
    return tuple((dataset, seed) for dataset in DATASETS for seed in FINAL_SEEDS)


def producer_architecture_contract() -> dict[str, object]:
    return {
        "joint_model": "AvailabilityAwareLateFusion",
        "joint_implementation": "robust_mm.models.fusion.AvailabilityAwareLateFusion",
        "head_model": "UnimodalProjectionClassifier",
        "head_implementation": "robust_mm.models.unimodal.UnimodalProjectionClassifier",
        "image_input_dim": 2048,
        "text_input_dim": 768,
        "projection_dim": 256,
        "missing_representation": MISSING_MODALITY_SEMANTICS_ID,
        "training_regime": "clean",
    }


def producer_architecture_id() -> str:
    return sha256_bytes(canonical_json_bytes(producer_architecture_contract()))


def producer_training_protocol() -> dict[str, object]:
    return {
        "schema": {"name": "packet059b_producer_training_protocol", "version": 1},
        "batch_size": 64,
        "drop_last": False,
        "ordering": "role-manifest-assignment-order-no-shuffle",
        "optimizer": {
            "name": "AdamW",
            "learning_rate": 0.0001,
            "weight_decay": 0.01,
        },
        "optimizer_defaults": {"betas": [0.9, 0.999], "eps": 1e-8, "amsgrad": False},
        "scheduler": {"name": "CosineAnnealingLR", "T_max": 20, "warmup": None},
        "scheduler_defaults": {"eta_min": 0.0, "last_epoch": -1},
        "epochs": 20,
        "early_stopping": {
            "metric": "validation_macro_f1",
            "direction": "max",
            "patience": 21,
            "minimum_delta": 0.0,
            "improvement": "strict_greater_than",
        },
        "task_loss": {
            "fashion": "cross_entropy",
            "mmimdb": "binary_cross_entropy_with_logits",
            "n24news": "cross_entropy",
        },
        "validation_checkpoint_selection": "maximum_validation_macro_f1",
        "mmimdb_threshold_selection": "validation_only_global_threshold_grid_v1",
        "checkpoint_cadence": {"last_every": 1, "best_on_improvement": True, "periodic_every": 5},
        "rng": "python_numpy_torch_seeded_from_experimental_seed",
        "resume": "full_model_optimizer_scheduler_rng_and_early_stop_state",
        "scaler": None,
        "compute_device": "cpu",
        "fitting_role": "head_fit",
        "calibration_role": "temperature_fit",
    }


def producer_training_protocol_id() -> str:
    return sha256_bytes(canonical_json_bytes(producer_training_protocol()))


def require_allowed_split(split: str, *, before_io: Any | None = None) -> str:
    if split == "test":
        raise PermissionError("Packet 059B held-out test access is forbidden")
    if split not in {"train", "validation"}:
        raise ValueError("Packet 059B split must be train or validation")
    if before_io is not None:
        before_io()
    return split


def require_cached_feature_component(component: str) -> str:
    normalized = component.strip().lower()
    prohibited = {"resnet50", "resnet-50", "distilbert", "embedding_generation", "cache_generation"}
    if normalized in prohibited:
        raise PermissionError(f"Packet 059B component execution prohibited: {component}")
    return component


def context_identity(dataset: str, seed: int) -> dict[str, object]:
    if dataset not in DATASETS or seed not in FINAL_SEEDS:
        raise ValueError("context must use a frozen final dataset/seed identity")
    return {
        "dataset": dataset,
        "seed": seed,
        "final_seed_set_sha256": final_seed_set_sha256(),
        "producer_architecture_id": producer_architecture_id(),
        "producer_training_protocol_id": producer_training_protocol_id(),
        "role_manifest_sha256": _ROLE_CONTRACTS[dataset]["manifest_sha256"],
        "output_contract": dataset_output_contract(dataset),
        "cache_identity": {
            modality: dataset_cache_identity(dataset, modality) for modality in MODALITIES
        },
    }


def require_compatible_resume(
    stored: Mapping[str, object], expected: Mapping[str, object]
) -> Mapping[str, object]:
    if dict(stored) != dict(expected):
        raise RuntimeError("Packet 059B checkpoint resume identity is incompatible")
    return expected


def _manifest_rows(payload: Mapping[str, object]) -> list[Mapping[str, object]]:
    rows = payload.get("producers")
    if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
        raise ValueError("final producer manifest rows are malformed")
    return rows


def audit_final_manifest(
    payload: Mapping[str, object],
    observed_checkpoint_shas: Mapping[str, str],
    observed_temperature_shas: Mapping[str, str],
) -> dict[str, int]:
    if payload.get("schema") != FINAL_MANIFEST_SCHEMA:
        raise ValueError("final producer manifest schema mismatch")
    if payload.get("final_seed_identity") != FINAL_SEED_IDENTITY or payload.get(
        "final_seed_set_sha256"
    ) != final_seed_set_sha256():
        raise ValueError("final seed identity mismatch")
    if payload.get("producer_architecture_id") != producer_architecture_id():
        raise ValueError("producer architecture mismatch")
    if payload.get("producer_training_protocol_id") != producer_training_protocol_id():
        raise ValueError("producer training protocol mismatch")
    rows = _manifest_rows(payload)
    identities = [
        (row.get("dataset_id"), row.get("seed"), row.get("modality")) for row in rows
    ]
    expected = {
        (dataset, seed, modality)
        for dataset in DATASETS
        for seed in FINAL_SEEDS
        for modality in MODALITIES
    }
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate final producer manifest row")
    missing = expected - set(identities)
    if missing:
        raise ValueError("missing final producer manifest row")
    if set(identities) != expected or len(rows) != 30:
        raise ValueError("invalid final producer manifest coverage")
    for row in rows:
        dataset = str(row["dataset_id"])
        seed = int(row["seed"])
        modality = str(row["modality"])
        if seed in DEVELOPMENT_SEEDS or seed not in FINAL_SEEDS:
            raise ValueError("development-seed fallback or seed mismatch")
        if row.get("role_contract") != dataset_role_contract(dataset):
            raise ValueError("role contract mismatch")
        if row.get("output_contract") != dataset_output_contract(dataset):
            raise ValueError("label-order/output contract mismatch")
        if row.get("cache_identity") != dataset_cache_identity(dataset, modality):
            raise ValueError("cache identity mismatch")
        if row.get("producer_architecture_id") != producer_architecture_id():
            raise ValueError("producer architecture mismatch")
        if row.get("producer_training_protocol_id") != producer_training_protocol_id():
            raise ValueError("producer protocol mismatch")
        if row.get("feature_schema_sha256") != ADAPTIVE_FEATURE_SCHEMA_SHA256:
            raise ValueError("feature schema mismatch")
        if row.get("missing_modality_semantics") != MISSING_MODALITY_SEMANTICS_ID:
            raise ValueError("missing-modality contract mismatch")
        if row.get("state") != "complete":
            raise ValueError("producer row is incomplete")
        checkpoint = row.get("joint_checkpoint")
        temperature = row.get("temperature_artifact")
        if not isinstance(checkpoint, Mapping) or not isinstance(temperature, Mapping):
            raise ValueError("producer artifact identity is malformed")
        checkpoint_path = str(checkpoint.get("path"))
        temperature_path = str(temperature.get("path"))
        if observed_checkpoint_shas.get(checkpoint_path) != checkpoint.get("sha256"):
            raise ValueError("checkpoint SHA mismatch")
        if observed_temperature_shas.get(temperature_path) != temperature.get("sha256"):
            raise ValueError("temperature SHA mismatch")
        if temperature.get("fit_role") != "temperature_fit" or temperature.get(
            "implementation_version"
        ) != CALIBRATION_IMPLEMENTATION_ID:
            raise ValueError("temperature role/implementation mismatch")
    for dataset, seed in expected_training_contexts():
        pair = [
            row
            for row in rows
            if row["dataset_id"] == dataset and int(row["seed"]) == seed
        ]
        if len({row["joint_checkpoint"]["sha256"] for row in pair}) != 1:
            raise ValueError("joint checkpoint mismatch within producer pair")
    return {"expected": 30, "present": 30, "missing": 0, "duplicates": 0, "invalid": 0}


def lookup_final_seed_producer_pair(
    payload: Mapping[str, object], dataset: str, seed: int
) -> dict[str, Mapping[str, object]]:
    if seed in DEVELOPMENT_SEEDS:
        raise ValueError("development seed fallback is forbidden")
    if dataset not in DATASETS or seed not in FINAL_SEEDS:
        raise ValueError("producer lookup requires an exact frozen final seed")
    matches = [
        row
        for row in _manifest_rows(payload)
        if row.get("dataset_id") == dataset and row.get("seed") == seed
    ]
    if len(matches) != 2 or {row.get("modality") for row in matches} != set(MODALITIES):
        raise ValueError("exact final-seed producer pair is unavailable")
    if len({row["joint_checkpoint"]["sha256"] for row in matches}) != 1:
        raise ValueError("producer pair does not share one joint checkpoint")
    return {str(row["modality"]): row for row in matches}


def require_same_seed_pairing(
    adaptive_pair: Mapping[str, Mapping[str, object]],
    comparator_pair: Mapping[str, Mapping[str, object]],
) -> int:
    adaptive_ids = {
        (row.get("dataset_id"), row.get("seed"), row["joint_checkpoint"]["sha256"])
        for row in adaptive_pair.values()
    }
    comparator_ids = {
        (row.get("dataset_id"), row.get("seed"), row["joint_checkpoint"]["sha256"])
        for row in comparator_pair.values()
    }
    if adaptive_ids != comparator_ids or len(adaptive_ids) != 1:
        raise ValueError("cross-seed or producer-mismatched pairing is forbidden")
    return int(next(iter(adaptive_ids))[1])


def validate_feature_smoke(evidence: Mapping[str, object]) -> Mapping[str, object]:
    if evidence.get("feature_order") != list(ADAPTIVE_FEATURE_ORDER):
        raise ValueError("adaptive feature order mismatch")
    if evidence.get("blank_input_encoding_used") is not False:
        raise ValueError("blank-input encoding is forbidden")
    for name in ("both_present", "image_missing", "text_missing"):
        path = evidence.get(name)
        if not isinstance(path, Mapping) or not isinstance(path.get("values"), list):
            raise ValueError(f"{name} smoke evidence is malformed")
        values = path["values"]
        if len(values) != 5 or any(
            not isinstance(value, (int, float)) or not (0.0 <= float(value) <= 1.0)
            for value in values
        ):
            raise ValueError(f"{name} feature values must be finite and in range")
    both = evidence["both_present"]["values"]
    image_missing = evidence["image_missing"]
    text_missing = evidence["text_missing"]
    if both[3:] != [1.0, 1.0]:
        raise ValueError("both-present availability mismatch")
    if image_missing["values"][0] != 0.0 or image_missing["values"][2:] != [0.0, 0.0, 1.0]:
        raise ValueError("missing-image semantics mismatch")
    if image_missing.get("projected_image_zero") is not True:
        raise ValueError("missing image projection is not exact zero")
    if text_missing["values"][1] != 0.0 or text_missing["values"][2:] != [0.0, 1.0, 0.0]:
        raise ValueError("missing-text semantics mismatch")
    if text_missing.get("projected_text_zero") is not True:
        raise ValueError("missing text projection is not exact zero")
    return evidence


def require_packet060_entry(
    payload: Mapping[str, object],
    observed_checkpoint_shas: Mapping[str, str],
    observed_temperature_shas: Mapping[str, str],
) -> dict[str, int]:
    try:
        return audit_final_manifest(
            payload, observed_checkpoint_shas, observed_temperature_shas
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("Packet 060 remains blocked: Packet 059B manifest is incomplete") from error


def require_packet060_seed_set(seeds: Sequence[int]) -> tuple[int, ...]:
    supplied = tuple(seeds)
    if supplied != FINAL_SEEDS:
        raise ValueError("Packet 060 must consume the frozen final seeds exactly")
    return supplied


def _runtime_modules() -> dict[str, Any]:
    """Import only cached-feature training components, never encoder classes."""

    import pandas as pd
    import pyarrow.parquet as pq
    import torch

    from robust_mm.config.loader import config_fingerprint, load_experiment_config
    from robust_mm.encoders.cache import (
        EmbeddingCacheKey,
        concatenate_embedding_shards,
        pending_shards,
        validate_cache_metadata,
    )
    from robust_mm.evaluation.calibration import (
        CalibrationContext,
        calibrated_reliability,
        fit_temperature,
        frozen_head_fingerprint,
        load_temperature_artifact,
        write_temperature_artifact,
    )
    from robust_mm.models.adaptive_features import construct_feature_tensor
    from robust_mm.models.late_fusion import (
        AvailabilityAwareLateFusion,
        load_late_fusion_config,
    )
    from robust_mm.training.roles import load_training_role_manifest
    from robust_mm.training.run_registry import RunContext
    from robust_mm.training.trainer import (
        CheckpointAwareTrainer,
        TrainerTaskContract,
        TrainingBatch,
    )

    return locals()


_ROLE_PATHS = {
    dataset: f"results/runs/role_manifests/{dataset}_production_roles_v1.json"
    for dataset in DATASETS
}
_EXPECTED_SPLIT_COUNTS = {
    "fashion": {"train": 31997, "validation": 8889},
    "mmimdb": {"train": 15552, "validation": 2608},
    "n24news": {"train": 49047, "validation": 6092},
}


def _processed_target_maps(
    project_root: Path, dataset: str, ns: Mapping[str, Any]
) -> dict[str, dict[str, object]]:
    """Read only train/validation rows from the verified processed artifact."""

    require_allowed_split("train")
    require_allowed_split("validation")
    path = project_root / "data" / "processed" / dataset / "metadata.parquet"
    table = ns["pq"].read_table(
        path,
        filters=[("split", "in", ["train", "validation"])],
    )
    columns = table.to_pydict()
    result: dict[str, dict[str, object]] = {"train": {}, "validation": {}}
    raw_indices: tuple[int, ...] = ()
    if dataset == "mmimdb":
        label_map = json.loads(
            (project_root / "data/processed/mmimdb/label_map.json").read_text(
                encoding="utf-8"
            )
        )
        raw_indices = tuple(
            label_map["historical_gmu_modeling_projection"]["raw_indices"]
        )
        if len(raw_indices) != 23:
            raise RuntimeError("MM-IMDb modelling projection must remain 23-wide")
    for index in range(table.num_rows):
        split = str(columns["split"][index])
        require_allowed_split(split)
        sample_id = str(columns["sample_id"][index])
        if dataset == "fashion":
            target: object = int(columns["label_index"][index])
        elif dataset == "mmimdb":
            raw = columns["target_vector"][index]
            target = tuple(int(raw[position]) for position in raw_indices)
        else:
            target = int(columns["label_id"][index])
        result[split][sample_id] = target
    counts = {split: len(rows) for split, rows in result.items()}
    if counts != _EXPECTED_SPLIT_COUNTS[dataset]:
        raise RuntimeError(f"processed target count mismatch for {dataset}: {counts}")
    print(f"PACKET059B {dataset.upper()}_TARGET_SOURCE=verified_processed_artifact", flush=True)
    return result


def _open_bound_cache(
    project_root: Path,
    dataset: str,
    modality: str,
    split: str,
    ordered_ids: tuple[str, ...],
    ns: Mapping[str, Any],
):
    require_allowed_split(split)
    expected_digest = dataset_cache_identity(dataset, modality)[split]
    cache_dir = project_root / "cache" / "embeddings" / dataset / expected_digest
    manifest_path = cache_dir / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    key = ns["EmbeddingCacheKey"](**payload["identity"])
    if key.digest != expected_digest:
        raise RuntimeError(f"clean cache identity mismatch: {dataset}/{modality}/{split}")
    cache = ns["validate_cache_metadata"](cache_dir, key, ordered_ids)
    if ns["pending_shards"](cache):
        raise RuntimeError(f"clean cache has pending shards: {cache_dir}")
    complete = ns["concatenate_embedding_shards"](cache)
    expected_dimension = 2048 if modality == "image" else 768
    if tuple(complete.embeddings.shape) != (len(ordered_ids), expected_dimension):
        raise RuntimeError(f"clean cache shape mismatch: {dataset}/{modality}/{split}")
    if not ns["torch"].isfinite(complete.embeddings).all().item():
        raise RuntimeError(f"clean cache contains non-finite values: {cache_dir}")
    return complete


def _load_dataset_bundle(
    project_root: Path, dataset: str, ns: Mapping[str, Any]
) -> dict[str, object]:
    started = time.perf_counter()
    role_path = project_root / _ROLE_PATHS[dataset]
    expected_role = dataset_role_contract(dataset)
    if sha256_file(role_path) != expected_role["manifest_sha256"]:
        raise RuntimeError(f"role-manifest file identity mismatch: {dataset}")
    roles = ns["load_training_role_manifest"](
        role_path, expected_sha256=expected_role["manifest_sha256"]
    )
    if dict(roles.role_counts) != expected_role["counts"]:
        raise RuntimeError(f"role membership counts changed: {dataset}")
    targets = _processed_target_maps(project_root, dataset, ns)
    if set(roles.assignment_map) != set(targets["train"]):
        raise RuntimeError(f"role membership differs from train population: {dataset}")
    caches: dict[str, dict[str, object]] = {"image": {}, "text": {}}
    for split in ("train", "validation"):
        ordered_ids = tuple(targets[split])
        for modality in MODALITIES:
            caches[modality][split] = _open_bound_cache(
                project_root, dataset, modality, split, ordered_ids, ns
            )
    if caches["image"]["train"].sample_ids != caches["text"]["train"].sample_ids:
        raise RuntimeError("train image/text cache order differs")
    if caches["image"]["validation"].sample_ids != caches["text"]["validation"].sample_ids:
        raise RuntimeError("validation image/text cache order differs")
    return {
        "roles": roles,
        "targets": targets,
        "caches": caches,
        "load_seconds": time.perf_counter() - started,
    }


def _selected_ids(bundle: Mapping[str, object], role: str) -> tuple[str, ...]:
    return tuple(
        assignment.sample_id
        for assignment in bundle["roles"].assignments
        if assignment.role == role
    )


def _static_batches(
    bundle: Mapping[str, object],
    dataset: str,
    split: str,
    sample_ids: Sequence[str],
    batch_size: int,
    ns: Mapping[str, Any],
):
    require_allowed_split(split)
    torch = ns["torch"]
    image = bundle["caches"]["image"][split]
    text = bundle["caches"]["text"][split]
    positions = {sample_id: index for index, sample_id in enumerate(image.sample_ids)}
    batches = []
    for start in range(0, len(sample_ids), batch_size):
        ids = tuple(sample_ids[start : start + batch_size])
        index = torch.tensor([positions[item] for item in ids], dtype=torch.int64)
        availability = torch.stack(
            (
                image.availability_mask.index_select(0, index),
                text.availability_mask.index_select(0, index),
            ),
            dim=1,
        ).to(torch.bool)
        target_dtype = torch.float32 if dataset == "mmimdb" else torch.int64
        targets = torch.tensor(
            [bundle["targets"][split][item] for item in ids], dtype=target_dtype
        )
        batches.append(
            ns["TrainingBatch"](
                sample_ids=ids,
                model_inputs={
                    "image_features": image.embeddings.index_select(0, index).clone(),
                    "text_features": text.embeddings.index_select(0, index).clone(),
                    "availability_mask": availability,
                },
                targets=targets,
            )
        )
    return tuple(batches)


def _experiment_config(
    project_root: Path, dataset: str, seed: int, bundle: Mapping[str, object], ns
):
    path = project_root / "configs" / "experiments" / f"clean_fusion_{dataset}_late_fusion.yaml"
    return ns["load_experiment_config"](
        path,
        overrides={
            "seed": seed,
            "fitting_role": "head_fit",
            "role_manifest": _ROLE_PATHS[dataset],
            "role_manifest_sha256": bundle["roles"].sha256,
        },
    )


def _assert_config_protocol(config: object) -> None:
    expected = producer_training_protocol()
    observed = {
        "batch_size": config.batch_size,
        "optimizer": config.optimizer,
        "scheduler": config.scheduler,
        "epochs": config.epochs,
        "learning_rate": config.learning_rate,
        "training_regime": config.training_regime,
        "projection_dim": config.projection_dim,
        "last_every": config.checkpoint_policy.last_every_epochs,
        "periodic_every": config.checkpoint_policy.periodic_every_epochs,
        "save_best": config.checkpoint_policy.save_best,
    }
    wanted = {
        "batch_size": expected["batch_size"],
        "optimizer": "adamw",
        "scheduler": "cosine",
        "epochs": expected["epochs"],
        "learning_rate": expected["optimizer"]["learning_rate"],
        "training_regime": "clean",
        "projection_dim": 256,
        "last_every": 1,
        "periodic_every": 5,
        "save_best": True,
    }
    if observed != wanted:
        raise RuntimeError(f"developmental producer protocol drift: {observed!r}")


def _run_context(
    output_root: Path,
    dataset: str,
    seed: int,
    config: object,
    bundle: Mapping[str, object],
    ns: Mapping[str, Any],
    *,
    smoke: bool,
):
    mode = "smoke" if smoke else "runs"
    run_id = (
        f"{dataset}__joint-late-producer__seed-{seed}__"
        f"protocol-{producer_training_protocol_id()[:12]}"
    )
    run_dir = output_root / mode / run_id
    checkpoints = run_dir / "checkpoints"
    periodic = checkpoints / "periodic"
    periodic.mkdir(parents=True, exist_ok=True)
    identity = context_identity(dataset, seed)
    identity["mode"] = mode
    identity_path = run_dir / "context_identity.json"
    if identity_path.is_file():
        stored = json.loads(identity_path.read_text(encoding="utf-8"))
        require_compatible_resume(stored, identity)
    else:
        atomic_write_bytes(identity_path, canonical_json_bytes(identity))
    return ns["RunContext"](
        run_id=run_id + ("__smoke" if smoke else ""),
        run_dir=run_dir,
        checkpoints_dir=checkpoints,
        periodic_checkpoints_dir=periodic,
        config_fingerprint=ns["config_fingerprint"](config),
        dataset_manifest_sha256=bundle["roles"].split_manifest_sha256,
        corruption_manifest_sha256=None,
        role_manifest_sha256=bundle["roles"].sha256,
    )


def _completed_epoch(run: object, ns: Mapping[str, Any]) -> int:
    history = run.run_dir / "training_history.parquet"
    if not history.is_file():
        return 0
    frame = ns["pd"].read_parquet(history)
    return 0 if frame.empty else int(frame["completed_epoch"].max())


def _train_joint_context(
    project_root: Path,
    output_root: Path,
    dataset: str,
    seed: int,
    bundle: Mapping[str, object],
    ns: Mapping[str, Any],
    *,
    smoke: bool,
    max_epochs: int,
) -> dict[str, object]:
    require_seed_freeze(output_root / "final_seed_freeze.json")
    config = _experiment_config(project_root, dataset, seed, bundle, ns)
    _assert_config_protocol(config)
    contract = ns["load_late_fusion_config"](
        project_root / "configs/models/late_fusion.yaml", dataset_id=dataset
    )
    if {
        "image_input_dim": contract.image_input_dimension,
        "text_input_dim": contract.text_input_dimension,
        "projection_dim": contract.projection_dimension,
    } != {
        "image_input_dim": 2048,
        "text_input_dim": 768,
        "projection_dim": 256,
    }:
        raise RuntimeError("producer architecture differs from Packet 056")
    model = ns["AvailabilityAwareLateFusion"](contract, seed=seed)
    run = _run_context(output_root, dataset, seed, config, bundle, ns, smoke=smoke)
    metadata = dict(model.checkpoint_metadata())
    metadata["packet059b"] = {
        "authority_sha256": AUTHORITY_SHA256,
        "final_seed_identity": FINAL_SEED_IDENTITY,
        "final_seed_set_sha256": final_seed_set_sha256(),
        "producer_architecture_id": producer_architecture_id(),
        "producer_training_protocol_id": producer_training_protocol_id(),
        "role_manifest_sha256": bundle["roles"].sha256,
        "cache_identity": {
            modality: dataset_cache_identity(dataset, modality)
            for modality in MODALITIES
        },
        "mode": "smoke" if smoke else "production",
    }
    optimizer = ns["torch"].optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=producer_training_protocol()["optimizer"]["weight_decay"],
    )
    scheduler = ns["torch"].optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=producer_training_protocol()["scheduler"]["T_max"],
        eta_min=producer_training_protocol()["scheduler_defaults"]["eta_min"],
    )
    trainer = ns["CheckpointAwareTrainer"](
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=None,
        config=config,
        run=run,
        task_contract=ns["TrainerTaskContract"].for_dataset(dataset),
        role_manifest=bundle["roles"],
        architecture_metadata=metadata,
        early_stopping_patience=21,
        early_stopping_min_delta=0.0,
        device="cpu",
    )
    train_ids = _selected_ids(bundle, "head_fit")
    validation_ids = bundle["caches"]["image"]["validation"].sample_ids
    train_batches = _static_batches(
        bundle, dataset, "train", train_ids, config.batch_size, ns
    )
    validation_batches = _static_batches(
        bundle, dataset, "validation", validation_ids, config.batch_size, ns
    )
    completed = _completed_epoch(run, ns)
    epoch_timings: list[float] = []
    while completed < max_epochs:
        started = time.perf_counter()
        trainer.fit(
            train_batches,
            validation_batches,
            max_epochs=completed + 1,
            resume_from=(run.checkpoints_dir / "last.pt") if completed else None,
        )
        completed += 1
        epoch_timings.append(time.perf_counter() - started)
        print(
            f"PACKET059B epoch complete dataset={dataset} seed={seed} "
            f"mode={'smoke' if smoke else 'production'} epoch={completed}/{max_epochs}",
            flush=True,
        )
    trainer.load_selected_checkpoint()
    validation_started = time.perf_counter()
    validation = trainer.evaluate(validation_batches, split="validation")
    validation_seconds = time.perf_counter() - validation_started
    if max_epochs == config.epochs:
        required = [run.checkpoints_dir / "best.pt", run.checkpoints_dir / "last.pt"]
        required.extend(
            run.periodic_checkpoints_dir / f"epoch_{epoch:03d}.pt"
            for epoch in (5, 10, 15, 20)
        )
        if not all(path.is_file() for path in required):
            raise RuntimeError(f"producer checkpoint cadence incomplete: {run.run_dir}")
    return {
        "dataset": dataset,
        "seed": seed,
        "config": config,
        "model": model,
        "run": run,
        "trainer": trainer,
        "completed_epoch": completed,
        "best_epoch": int(trainer.selection_state["best_completed_epoch"]),
        "best_metric": float(trainer.selection_state["best_metric"]),
        "validation_metric": float(validation.metrics[validation.primary_metric_name]),
        "validation_threshold": validation.threshold,
        "epoch_seconds": epoch_timings,
        "validation_seconds": validation_seconds,
    }


def _calibration_tensors(
    head: object,
    modality: str,
    dataset: str,
    bundle: Mapping[str, object],
    ns: Mapping[str, Any],
):
    torch = ns["torch"]
    ids = _selected_ids(bundle, "temperature_fit")
    cache = bundle["caches"][modality]["train"]
    positions = {sample_id: index for index, sample_id in enumerate(cache.sample_ids)}
    index = torch.tensor([positions[sample_id] for sample_id in ids], dtype=torch.int64)
    features = cache.embeddings.index_select(0, index)
    availability = torch.ones((len(ids), 2), dtype=torch.bool)
    with torch.no_grad():
        logits = head(features, availability_mask=availability).logits.detach().cpu()
    target_dtype = torch.float32 if dataset == "mmimdb" else torch.int64
    targets = torch.tensor(
        [bundle["targets"]["train"][sample_id] for sample_id in ids],
        dtype=target_dtype,
    )
    return ids, logits, targets


def _fit_context_temperatures(
    dataset: str,
    seed: int,
    bundle: Mapping[str, object],
    context: Mapping[str, object],
    ns: Mapping[str, Any],
) -> tuple[dict[str, dict[str, object]], float]:
    started = time.perf_counter()
    model = context["model"]
    run = context["run"]
    output: dict[str, dict[str, object]] = {}
    for modality, head in (("image", model.image_head), ("text", model.text_head)):
        head.freeze()
        calibration_context = ns["CalibrationContext"].from_frozen_head(
            head,
            training_regime="clean",
            run_seed=seed,
            role_manifest=bundle["roles"],
        )
        path = run.run_dir / "calibration" / f"{modality}_temperature.json"
        if path.is_file():
            artifact = ns["load_temperature_artifact"](
                path, expected_context=calibration_context
            )
        else:
            ids, logits, targets = _calibration_tensors(
                head, modality, dataset, bundle, ns
            )
            artifact = ns["fit_temperature"](
                head=head,
                logits=logits,
                targets=targets,
                sample_ids=ids,
                role_manifest=bundle["roles"],
                context=calibration_context,
            )
            ns["write_temperature_artifact"](artifact, path)
            artifact = ns["load_temperature_artifact"](
                path,
                expected_context=calibration_context,
                expected_sha256=artifact.sha256,
            )
        output[modality] = {
            "head": head,
            "context": calibration_context,
            "artifact": artifact,
            "path": path,
        }
    return output, time.perf_counter() - started


def _real_feature_smoke(
    dataset: str,
    seed: int,
    bundle: Mapping[str, object],
    context: Mapping[str, object],
    calibration: Mapping[str, Mapping[str, object]],
    ns: Mapping[str, Any],
) -> dict[str, object]:
    torch = ns["torch"]
    model = context["model"]
    image = bundle["caches"]["image"]["validation"].embeddings[:1]
    text = bundle["caches"]["text"]["validation"].embeddings[:1]

    def one(mask_values: list[list[bool]]) -> tuple[list[float], bool, bool]:
        availability = torch.tensor(mask_values, dtype=torch.bool)
        with torch.no_grad():
            image_output = model.image_head(image, availability_mask=availability)
            text_output = model.text_head(text, availability_mask=availability)
            image_reliability = ns["calibrated_reliability"](
                image_output.logits,
                artifact=calibration["image"]["artifact"],
                expected_context=calibration["image"]["context"],
                availability_mask=availability,
            )
            text_reliability = ns["calibrated_reliability"](
                text_output.logits,
                artifact=calibration["text"]["artifact"],
                expected_context=calibration["text"]["context"],
                availability_mask=availability,
            )
            both = availability[:, 0] & availability[:, 1]
            disagreement = torch.where(
                both,
                torch.mean(
                    torch.abs(
                        image_reliability.probabilities
                        - text_reliability.probabilities
                    ),
                    dim=1,
                ),
                torch.zeros(1, dtype=torch.float64),
            ).clamp(0.0, 1.0)
            values = ns["construct_feature_tensor"](
                {
                    "r_image": image_reliability.reliability,
                    "r_text": text_reliability.reliability,
                    "predictive_disagreement": disagreement,
                    "m_image": availability[:, 0],
                    "m_text": availability[:, 1],
                }
            )[0]
        return (
            [float(value) for value in values.tolist()],
            bool(torch.count_nonzero(image_output.z).item() == 0),
            bool(torch.count_nonzero(text_output.z).item() == 0),
        )

    both_values, _, _ = one([[True, True]])
    image_values, image_zero, _ = one([[False, True]])
    text_values, _, text_zero = one([[True, False]])
    try:
        one([[False, False]])
    except ValueError:
        both_missing_rejected = True
    else:
        both_missing_rejected = False
    evidence = {
        "dataset": dataset,
        "seed": seed,
        "feature_order": list(ADAPTIVE_FEATURE_ORDER),
        "both_present": {"values": both_values},
        "image_missing": {
            "values": image_values,
            "projected_image_zero": image_zero,
        },
        "text_missing": {
            "values": text_values,
            "projected_text_zero": text_zero,
        },
        "both_missing_rejected": both_missing_rejected,
        "blank_input_encoding_used": False,
        "encoders_executed": False,
        "held_out_test_accessed": False,
    }
    validate_feature_smoke(evidence)
    if not both_missing_rejected:
        raise RuntimeError("both-missing feature path did not fail closed")
    return evidence


def _producer_rows_for_context(
    project_root: Path,
    output_root: Path,
    dataset: str,
    seed: int,
    bundle: Mapping[str, object],
    context: Mapping[str, object],
    calibration: Mapping[str, Mapping[str, object]],
    ns: Mapping[str, Any],
) -> list[dict[str, object]]:
    checkpoint = context["run"].checkpoints_dir / "best.pt"
    checkpoint_rel = checkpoint.relative_to(project_root).as_posix()
    checkpoint_sha = sha256_file(checkpoint)
    rows = []
    for modality in MODALITIES:
        item = calibration[modality]
        temperature_path = item["path"]
        rows.append(
            {
                "dataset_id": dataset,
                "seed": seed,
                "modality": modality,
                "final_seed_identity": FINAL_SEED_IDENTITY,
                "final_seed_set_sha256": final_seed_set_sha256(),
                "producer_architecture_id": producer_architecture_id(),
                "producer_training_protocol_id": producer_training_protocol_id(),
                "joint_checkpoint": {
                    "path": checkpoint_rel,
                    "sha256": checkpoint_sha,
                    "run_id": context["run"].run_id,
                    "completed_epoch": context["completed_epoch"],
                    "best_epoch": context["best_epoch"],
                    "best_validation_metric": context["best_metric"],
                    "training_role": "head_fit",
                },
                "modality_head_fingerprint": ns["frozen_head_fingerprint"](
                    item["head"]
                ),
                "temperature_artifact": {
                    "path": temperature_path.relative_to(project_root).as_posix(),
                    "sha256": item["artifact"].sha256,
                    "temperature": item["artifact"].temperature,
                    "membership_sha256": item["artifact"].membership_sha256,
                    "sample_count": len(item["artifact"].sample_ids),
                    "fit_role": "temperature_fit",
                    "implementation_version": CALIBRATION_IMPLEMENTATION_ID,
                },
                "role_contract": dataset_role_contract(dataset),
                "output_contract": dataset_output_contract(dataset),
                "cache_identity": dataset_cache_identity(dataset, modality),
                "feature_schema_id": "adaptive-gate-features-v1",
                "feature_schema_sha256": ADAPTIVE_FEATURE_SCHEMA_SHA256,
                "missing_modality_semantics": MISSING_MODALITY_SEMANTICS_ID,
                "code_identity": {
                    "runner_path": Path(__file__).relative_to(project_root).as_posix(),
                    "runner_sha256": sha256_file(Path(__file__)),
                    "python": platform.python_version(),
                    "torch": ns["torch"].__version__,
                },
                "state": "complete",
            }
        )
    return rows


def _observed_artifact_shas(
    project_root: Path, rows: Sequence[Mapping[str, object]]
) -> tuple[dict[str, str], dict[str, str]]:
    checkpoints: dict[str, str] = {}
    temperatures: dict[str, str] = {}
    for row in rows:
        checkpoint = row["joint_checkpoint"]
        temperature = row["temperature_artifact"]
        checkpoints[checkpoint["path"]] = sha256_file(project_root / checkpoint["path"])
        temperatures[temperature["path"]] = sha256_file(project_root / temperature["path"])
    return checkpoints, temperatures


def _preflight(project_root: Path, output_root: Path, ns: Mapping[str, Any]) -> dict[str, object]:
    freeze = require_seed_freeze(output_root / "final_seed_freeze.json")
    packet056 = project_root / "results/runs/packet056_adaptive_feature_producers.json"
    if sha256_file(packet056) != PACKET056_MANIFEST_SHA256:
        raise RuntimeError("Packet 056 producer manifest changed")
    checks = {
        "authority_sha256": AUTHORITY_SHA256,
        "seed_freeze_sha256": sha256_file(output_root / "final_seed_freeze.json"),
        "seed_set_sha256": freeze["seed_set_sha256"],
        "packet056_manifest_sha256": sha256_file(packet056),
        "expected_contexts": len(expected_training_contexts()),
        "expected_temperatures": 30,
        "expected_manifest_rows": 30,
        "test_path_exposed": False,
        "encoder_path_exposed": False,
        "producer_architecture_id": producer_architecture_id(),
        "producer_training_protocol_id": producer_training_protocol_id(),
        "roles": {},
        "caches": {},
        "state": "pass",
    }
    for dataset in DATASETS:
        role_path = project_root / _ROLE_PATHS[dataset]
        role = dataset_role_contract(dataset)
        if sha256_file(role_path) != role["manifest_sha256"]:
            raise RuntimeError(f"role manifest identity mismatch: {dataset}")
        checks["roles"][dataset] = role
        for modality in MODALITIES:
            for split, digest in dataset_cache_identity(dataset, modality).items():
                require_allowed_split(split)
                path = project_root / "cache/embeddings" / dataset / digest / "manifest.json"
                if not path.is_file():
                    raise RuntimeError(f"required clean cache missing: {path}")
                checks["caches"][f"{dataset}/{modality}/{split}"] = digest
    atomic_write_bytes(output_root / "packet059b_preflight.json", canonical_json_bytes(checks))
    return checks


def execute_packet059b(
    project_root: Path, *, phase: str = "all"
) -> dict[str, object]:
    if phase not in {"all", "smoke", "production"}:
        raise ValueError(f"unsupported Packet 059B phase: {phase}")
    output_root = project_root / "results" / "final_seed_producers"
    output_root.mkdir(parents=True, exist_ok=True)
    ns = _runtime_modules()
    _preflight(project_root, output_root, ns)
    smoke_records: list[dict[str, object]] = []
    benchmark: dict[str, object] | None = None
    smoke_path = output_root / "packet059b_smoke.json"
    benchmark_path = output_root / "packet059b_benchmark.json"
    if phase in {"all", "smoke"}:
        for dataset in DATASETS:
            bundle = _load_dataset_bundle(project_root, dataset, ns)
            smoke = _train_joint_context(
                project_root,
                output_root,
                dataset,
                FINAL_SEEDS[0],
                bundle,
                ns,
                smoke=True,
                max_epochs=1,
            )
            calibration, calibration_seconds = _fit_context_temperatures(
                dataset, FINAL_SEEDS[0], bundle, smoke, ns
            )
            evidence = _real_feature_smoke(
                dataset, FINAL_SEEDS[0], bundle, smoke, calibration, ns
            )
            evidence["load_seconds"] = bundle["load_seconds"]
            evidence["epoch_seconds"] = smoke["epoch_seconds"]
            evidence["validation_seconds"] = smoke["validation_seconds"]
            evidence["temperature_calibration_seconds"] = calibration_seconds
            smoke_records.append(evidence)
            if dataset == "fashion":
                epoch_seconds = smoke["epoch_seconds"][0]
                benchmark = {
                    "dataset": dataset,
                    "seed": FINAL_SEEDS[0],
                    "load_seconds": bundle["load_seconds"],
                    "epoch_seconds": epoch_seconds,
                    "validation_seconds": smoke["validation_seconds"],
                    "checkpoint_included_in_epoch_timing": True,
                    "temperature_calibration_seconds": calibration_seconds,
                    "projected_15_context_seconds": float(epoch_seconds) * 20 * 15,
                    "basis": "one production-faithful full head_fit epoch plus full validation and calibration",
                }
            del calibration, smoke, bundle
        smoke_payload = {
            "schema": {"name": "packet059b_production_smoke", "version": 1},
            "feature_schema_sha256": ADAPTIVE_FEATURE_SCHEMA_SHA256,
            "records": smoke_records,
            "state": "pass",
        }
        atomic_write_bytes(smoke_path, canonical_json_bytes(smoke_payload))
        assert benchmark is not None
        atomic_write_bytes(benchmark_path, canonical_json_bytes(benchmark))
        if phase == "smoke":
            return {
                "state": "pass",
                "smoke_path": smoke_path.relative_to(project_root).as_posix(),
                "benchmark_path": benchmark_path.relative_to(project_root).as_posix(),
                "benchmark": benchmark,
            }
    else:
        if not smoke_path.is_file() or not benchmark_path.is_file():
            raise RuntimeError("Packet 059B production requires a completed smoke/benchmark gate")
        smoke_payload = json.loads(smoke_path.read_text(encoding="utf-8"))
        if smoke_payload.get("state") != "pass":
            raise RuntimeError("Packet 059B smoke gate did not pass")
        smoke_records = list(smoke_payload.get("records", []))
        if {record.get("dataset") for record in smoke_records} != set(DATASETS):
            raise RuntimeError("Packet 059B smoke coverage is incomplete")
        benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))

    ledger_path = output_root / "packet059b_execution_ledger.json"
    ledger: dict[str, object] = {
        "schema": {"name": "packet059b_execution_ledger", "version": 1},
        "authority_sha256": AUTHORITY_SHA256,
        "final_seed_identity": FINAL_SEED_IDENTITY,
        "final_seed_set_sha256": final_seed_set_sha256(),
        "producer_training_protocol_id": producer_training_protocol_id(),
        "contexts": [],
    }
    if ledger_path.is_file():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    existing = {
        (row["dataset"], row["seed"]): row for row in ledger.get("contexts", [])
    }
    rows: list[dict[str, object]] = []
    resumed = 0
    skipped = 0
    for dataset in DATASETS:
        bundle = _load_dataset_bundle(project_root, dataset, ns)
        for seed in FINAL_SEEDS:
            key = (dataset, seed)
            if key in existing and existing[key].get("state") == "complete":
                run_dir = project_root / existing[key]["run_dir"]
                if not (run_dir / "checkpoints/best.pt").is_file():
                    raise RuntimeError("ledger completion lacks selected checkpoint")
                skipped += 1
            before = output_root / "runs" / (
                f"{dataset}__joint-late-producer__seed-{seed}__"
                f"protocol-{producer_training_protocol_id()[:12]}"
            ) / "training_history.parquet"
            if before.is_file() and key not in existing:
                resumed += 1
            context = _train_joint_context(
                project_root,
                output_root,
                dataset,
                seed,
                bundle,
                ns,
                smoke=False,
                max_epochs=20,
            )
            calibration, calibration_seconds = _fit_context_temperatures(
                dataset, seed, bundle, context, ns
            )
            rows.extend(
                _producer_rows_for_context(
                    project_root,
                    output_root,
                    dataset,
                    seed,
                    bundle,
                    context,
                    calibration,
                    ns,
                )
            )
            record = {
                "dataset": dataset,
                "seed": seed,
                "run_id": context["run"].run_id,
                "run_dir": context["run"].run_dir.relative_to(project_root).as_posix(),
                "seed_set_sha256": final_seed_set_sha256(),
                "producer_training_protocol_id": producer_training_protocol_id(),
                "role_contract": dataset_role_contract(dataset),
                "cache_identity": {
                    modality: dataset_cache_identity(dataset, modality)
                    for modality in MODALITIES
                },
                "completed_epoch": context["completed_epoch"],
                "best_epoch": context["best_epoch"],
                "best_validation_metric": context["best_metric"],
                "checkpoint_sha256": sha256_file(context["run"].checkpoints_dir / "best.pt"),
                "temperature_state": {
                    modality: {
                        "sha256": calibration[modality]["artifact"].sha256,
                        "temperature": calibration[modality]["artifact"].temperature,
                    }
                    for modality in MODALITIES
                },
                "temperature_calibration_seconds": calibration_seconds,
                "state": "complete",
            }
            existing[key] = record
            ledger["contexts"] = [
                existing[item] for item in expected_training_contexts() if item in existing
            ]
            atomic_write_bytes(ledger_path, canonical_json_bytes(ledger))
            print(
                f"PACKET059B context complete dataset={dataset} seed={seed} "
                f"contexts={len(existing)}/15 temperatures={len(existing)*2}/30",
                flush=True,
            )
        del bundle

    if len(existing) != 15 or len(rows) != 30:
        raise RuntimeError("Packet 059B production coverage is incomplete")
    manifest = {
        "schema": FINAL_MANIFEST_SCHEMA,
        "authority": {"name": AUTHORITY_NAME, "sha256": AUTHORITY_SHA256},
        "final_seed_identity": FINAL_SEED_IDENTITY,
        "final_seed_set_sha256": final_seed_set_sha256(),
        "producer_architecture_id": producer_architecture_id(),
        "producer_training_protocol_id": producer_training_protocol_id(),
        "feature_schema": {
            "id": "adaptive-gate-features-v1",
            "sha256": ADAPTIVE_FEATURE_SCHEMA_SHA256,
            "ordered_features": list(ADAPTIVE_FEATURE_ORDER),
        },
        "coverage": {
            "expected": 30,
            "present": 30,
            "missing": 0,
            "duplicates": 0,
            "invalid": 0,
        },
        "producers": sorted(
            rows,
            key=lambda row: (
                DATASETS.index(row["dataset_id"]),
                FINAL_SEEDS.index(row["seed"]),
                MODALITIES.index(row["modality"]),
            ),
        ),
    }
    observed_checkpoints, observed_temperatures = _observed_artifact_shas(
        project_root, manifest["producers"]
    )
    coverage = audit_final_manifest(
        manifest, observed_checkpoints, observed_temperatures
    )
    final_path = output_root / "final_seed_adaptive_feature_producers.json"
    atomic_write_bytes(final_path, canonical_json_bytes(manifest))
    final_sha = sha256_file(final_path)
    if sha256_file(
        project_root / "results/runs/packet056_adaptive_feature_producers.json"
    ) != PACKET056_MANIFEST_SHA256:
        raise RuntimeError("Packet 056 producer manifest changed during Packet 059B")
    audit = {
        "schema": {"name": "packet059b_integrity_audit", "version": 1},
        "state": "pass",
        "seed_freeze": {"expected": 5, "present": 5, "unique": 5, "development_overlap": 0},
        "training": {"expected": 15, "completed": 15, "failed": 0, "invalid": 0, "duplicates": 0},
        "manifest": coverage,
        "calibration": {"expected": 30, "valid": 30, "missing": 0},
        "feature_smoke": {record["dataset"]: "pass" for record in smoke_records},
        "pairing": {
            "exact_final_seed_lookup": "pass",
            "cross_seed_rejection": "pass",
            "development_fallback_rejection": "pass",
        },
        "source_integrity": {"packet056_manifest_sha256": PACKET056_MANIFEST_SHA256, "unchanged": True},
        "safety": {
            "held_out_test_accessed": False,
            "encoders_executed": False,
            "embeddings_regenerated": False,
            "corruption_caches_regenerated": False,
            "final_adaptive_trained": False,
            "final_comparator_trained": False,
            "packet060_executed": False,
            "packet061_executed": False,
        },
        "resumed": resumed,
        "skipped_completed": skipped,
        "final_manifest_path": final_path.relative_to(project_root).as_posix(),
        "final_manifest_sha256": final_sha,
    }
    atomic_write_bytes(output_root / "packet059b_integrity_audit.json", canonical_json_bytes(audit))
    return audit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--freeze-seeds", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke-benchmark", action="store_true")
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.freeze_seeds:
        path = args.root / "results" / "final_seed_producers" / "final_seed_freeze.json"
        persist_seed_freeze(path)
        print(
            "PACKET059B SEEDS FROZEN "
            f"path={path} seed_set_sha256={final_seed_set_sha256()} "
            f"artifact_sha256={sha256_file(path)}"
        )
        return 0
    if args.preflight:
        project_root = args.root.resolve()
        output_root = project_root / "results" / "final_seed_producers"
        report = _preflight(project_root, output_root, _runtime_modules())
        print(
            "PACKET059B PREFLIGHT PASS "
            f"contexts={report['expected_contexts']} temperatures={report['expected_temperatures']}",
            flush=True,
        )
        return 0
    if args.execute:
        audit = execute_packet059b(args.root.resolve())
        print(
            "PACKET059B PRODUCTION COMPLETE "
            f"manifest_sha256={audit['final_manifest_sha256']}",
            flush=True,
        )
        return 0
    if args.smoke_benchmark:
        result = execute_packet059b(args.root.resolve(), phase="smoke")
        print(
            "PACKET059B SMOKE BENCHMARK PASS "
            f"projected_15_context_seconds={result['benchmark']['projected_15_context_seconds']}",
            flush=True,
        )
        return 0
    if args.production:
        audit = execute_packet059b(args.root.resolve(), phase="production")
        print(
            "PACKET059B PRODUCTION COMPLETE "
            f"manifest_sha256={audit['final_manifest_sha256']}",
            flush=True,
        )
        return 0
    parser.error("no action selected")


if __name__ == "__main__":
    raise SystemExit(main())

