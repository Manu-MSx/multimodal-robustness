"""Packet 061 final five-seed principal experiment runner.

All writable state is isolated below ``results/final``.  Upstream Packet
056/057/059A/059B/060/060A artifacts are immutable inputs.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any, Mapping, NamedTuple, Sequence


FINAL_SEEDS = (101, 211, 307, 401, 503)
DEVELOPMENT_SEEDS = frozenset({17, 23, 42})
DATASETS = ("fashion", "mmimdb", "n24news")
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

FINAL_MATRIX_PATH = Path("configs/experiments/final_matrix.yaml")
FINAL_MATRIX_SHA256 = "c69bc3bdd4e429fce21a8ee9230a2ed90fbd8b342257d42f271816b1a91ba03d"
FINAL_FREEZE_PATH = Path("research_data/source_manifest/final_experiment_freeze.json")
FINAL_FREEZE_SHA256 = "011247b55f012e6cd1da30a4c4d9850a0b4ce5690a76678ed186e9d41fbc83b9"
FINAL_SEED_FREEZE_PATH = Path("results/final_seed_producers/final_seed_freeze.json")
FINAL_SEED_SET_SHA256 = "c7fd75e87e24459ce91b55a50c8a2e7a4c0ce3c0986dc8e80126d69e52a29750"
FINAL_PRODUCER_MANIFEST_PATH = Path(
    "results/final_seed_producers/final_seed_adaptive_feature_producers.json"
)
FINAL_PRODUCER_MANIFEST_SHA256 = "5c8313111497013fc67b238e0451ae3da93e5e701c4cb67c5a27eab410e5ee59"
PACKET060A_MANIFEST_PATH = Path(
    "results/final_training_resources/n24news_final_robust_mixed_training_resources.json"
)
PACKET060A_MANIFEST_SHA256 = "3af24699b5d9dba39659d6a5ae7520af57938d10e13d2820f0c7fb9b4d73dc76"
PACKET060A_AUDIT_PATH = Path(
    "results/final_training_resources/packet060a_integrity_audit.json"
)
PACKET060A_AUDIT_SHA256 = "5e3b08328bdc9a4e39a1d4126ea82f9b0e269af345cdaff85f336e74b0c4a890"

OUTPUT_ROOT = Path("results/final")
RUN_ROOT = OUTPUT_ROOT / "runs"
VALIDATION_FREEZE_PATH = OUTPUT_ROOT / "packet061_validation_freeze.json"
VALIDATION_AUDIT_PATH = OUTPUT_ROOT / "packet061_validation_integrity_audit.json"
TEST_CELL_ROOT = OUTPUT_ROOT / "test" / "cells"
PREFLIGHT_PATH = OUTPUT_ROOT / "packet061_preflight.json"
SMOKE_PATH = OUTPUT_ROOT / "packet061_smoke.json"
BENCHMARK_PATH = OUTPUT_ROOT / "packet061_benchmark.json"
TRAINING_SUMMARY_PATH = OUTPUT_ROOT / "packet061_training_summary.json"
TEST_SUMMARY_PATH = OUTPUT_ROOT / "packet061_test_summary.json"
FINAL_AUDIT_PATH = OUTPUT_ROOT / "packet061_final_integrity_audit.json"
ARTIFACT_MANIFEST_PATH = OUTPUT_ROOT / "packet061_artifact_manifest.json"

ROLE_PATHS = {
    "fashion": Path("results/runs/role_manifests/fashion_production_roles_v1.json"),
    "mmimdb": Path("results/runs/role_manifests/mmimdb_production_roles_v1.json"),
    "n24news": Path("results/runs/role_manifests/n24news_production_roles_v1.json"),
}


class Context(NamedTuple):
    dataset: str
    arm: str
    regime: str
    seed: int
    learned: bool

    @property
    def key(self) -> str:
        return f"{self.dataset}__{self.arm}__{self.regime}__seed-{self.seed}"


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


def sha256_file(path: Path | str) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path | str, value: object) -> str:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(
        value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=destination.parent, delete=False
    ) as stream:
        stream.write(raw)
        temporary = Path(stream.name)
    os.replace(temporary, destination)
    return sha256_file(destination)


def expected_contexts() -> tuple[Context, ...]:
    specifications = (
        ("fashion", "adaptive_full", "modality_dropout", True),
        ("fashion", "matched_late", "modality_dropout", False),
        ("mmimdb", "adaptive_full", "modality_dropout", True),
        ("mmimdb", "matched_early", "modality_dropout", True),
        ("n24news", "adaptive_full", "robust_mixed_quality", True),
        ("n24news", "matched_gmu", "robust_mixed_quality", True),
    )
    return tuple(
        Context(dataset, arm, regime, seed, learned)
        for dataset, arm, regime, learned in specifications
        for seed in FINAL_SEEDS
    )


def require_final_seed(seed: int) -> int:
    if type(seed) is not int or seed not in FINAL_SEEDS:
        raise ValueError("Packet 061 requires an exact frozen final seed")
    return seed


def require_same_seed_pair(left: int, right: int) -> int:
    require_final_seed(left)
    require_final_seed(right)
    if left != right:
        raise ValueError("Packet 061 requires same-seed producer pairing")
    return left


def lookup_final_producer_pair(
    payload: Mapping[str, object],
    dataset: str,
    seed: int,
    *,
    require_full_manifest: bool = True,
) -> tuple[dict[str, object], dict[str, object]]:
    require_final_seed(seed)
    if dataset not in DATASETS:
        raise ValueError("unsupported Packet 061 dataset")
    if payload.get("final_seed_identity") != "final-principal-seeds-v1" or payload.get(
        "final_seed_set_sha256"
    ) != FINAL_SEED_SET_SHA256:
        raise ValueError("final producer seed identity mismatch")
    producers = payload.get("producers")
    if not isinstance(producers, list):
        raise ValueError("final producer manifest rows are missing")
    if require_full_manifest:
        coverage = payload.get("coverage")
        if coverage != {
            "expected": 30,
            "present": 30,
            "duplicates": 0,
            "missing": 0,
            "invalid": 0,
        } or len(producers) != 30:
            raise ValueError("final producer manifest coverage mismatch")
    matches = [
        dict(row)
        for row in producers
        if isinstance(row, Mapping)
        and row.get("dataset_id") == dataset
        and row.get("seed") == seed
    ]
    by_modality = {str(row.get("modality")): row for row in matches}
    if len(matches) != 2 or set(by_modality) != {"image", "text"}:
        raise ValueError("final producer pair is not exact and unique")
    require_same_seed_pair(int(by_modality["image"]["seed"]), int(by_modality["text"]["seed"]))
    return by_modality["image"], by_modality["text"]


def adapt_final_producer_rows(
    pair: Sequence[Mapping[str, object]],
) -> tuple[dict[str, object], ...]:
    adapted: list[dict[str, object]] = []
    for raw in pair:
        checkpoint = raw.get("joint_checkpoint")
        role = raw.get("role_contract")
        if not isinstance(checkpoint, Mapping) or not isinstance(role, Mapping):
            raise ValueError("final producer checkpoint/role contract is missing")
        output = raw.get("output_contract")
        temperature = raw.get("temperature_artifact")
        caches = raw.get("cache_identity")
        if not all(isinstance(value, Mapping) for value in (output, temperature, caches)):
            raise ValueError("final producer output/calibration/cache contract is missing")
        adapted.append(
            {
                "dataset_id": raw["dataset_id"],
                "seed": raw["seed"],
                "modality": raw["modality"],
                "training_regime": "clean",
                "auxiliary_checkpoint": {
                    "path": checkpoint["path"],
                    "sha256": checkpoint["sha256"],
                    "training_role": "head_fit",
                    "head_implementation": (
                        "robust_mm.models.unimodal.UnimodalProjectionClassifier"
                    ),
                    "head_checkpoint_fingerprint": raw["modality_head_fingerprint"],
                },
                "temperature_artifact": dict(temperature),
                "output_contract": dict(output),
                "role_manifest_sha256": role["manifest_sha256"],
                "cache_identity": dict(caches),
            }
        )
    if [str(row["modality"]) for row in adapted] != ["image", "text"]:
        raise ValueError("producer adapter requires canonical image/text order")
    return tuple(adapted)


def runtime_producer_manifest(payload: Mapping[str, object]):
    """Adapt the audited Packet 059B schema to the frozen Packet 056 API.

    The runtime object retains the exact final checkpoint, temperature, role,
    cache, output, dataset, modality and seed identities.  No scientific
    value is inferred or replaced.
    """

    from robust_mm.models.adaptive_features import ProducerManifest

    producers = payload.get("producers")
    if not isinstance(producers, list) or len(producers) != 30:
        raise ValueError("final producer manifest must contain 30 rows")
    identities = {
        (dataset, seed, modality)
        for dataset in DATASETS
        for seed in FINAL_SEEDS
        for modality in ("image", "text")
    }
    observed = {
        (str(row.get("dataset_id")), int(row.get("seed", -1)), str(row.get("modality")))
        for row in producers
        if isinstance(row, Mapping)
    }
    if observed != identities or len(observed) != len(producers):
        raise ValueError("final producer identities are incomplete or duplicate")
    adapted: list[dict[str, object]] = []
    for dataset in DATASETS:
        for seed in FINAL_SEEDS:
            adapted.extend(
                adapt_final_producer_rows(
                    lookup_final_producer_pair(payload, dataset, seed)
                )
            )
    return ProducerManifest(
        producers=tuple(adapted),
        coverage={
            "expected": 30,
            "present": 30,
            "duplicates": 0,
            "missing": 0,
            "invalid": 0,
        },
        source_sha256=FINAL_PRODUCER_MANIFEST_SHA256,
    )


def construct_final_adaptive_exact(
    *,
    image_pathway,
    text_pathway,
    image_temperature,
    text_temperature,
    image_context,
    text_context,
    producer_manifest,
    image_checkpoint_sha256: str,
    text_checkpoint_sha256: str,
    feature_mask,
    run_seed: int,
):
    """Instantiate the existing Packet 057 class with final-seed RNG state.

    Only the developmental seed guard is bypassed.  The returned object is an
    actual ``AdaptiveFusionClassifier`` and therefore uses the unchanged
    Packet 057 forward equations, feature builder and masked-softmax logic.
    """

    import torch
    from torch import nn
    from robust_mm.models.adaptive_fusion import AdaptiveFusionClassifier

    if type(run_seed) is not int or run_seed < 0:
        raise ValueError("run_seed must be a non-negative integer")
    model = AdaptiveFusionClassifier.__new__(AdaptiveFusionClassifier)
    nn.Module.__init__(model)
    model.image_pathway = image_pathway.freeze()
    model.text_pathway = text_pathway.freeze()
    model.image_temperature = image_temperature
    model.text_temperature = text_temperature
    model.image_context = image_context
    model.text_context = text_context
    model.producer_manifest = producer_manifest
    model.image_checkpoint_sha256 = image_checkpoint_sha256
    model.text_checkpoint_sha256 = text_checkpoint_sha256
    model.feature_mask = feature_mask
    model.run_seed = run_seed
    output_dimension = int(image_pathway.config.output_dimension)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(run_seed)
        gate_input = nn.Linear(5, 32, bias=True)
        gate_output = nn.Linear(32, 2, bias=True)
        classifier_hidden = nn.Linear(512, 256, bias=True)
        classifier_output = nn.Linear(256, output_dimension, bias=True)
    model.gate = nn.Sequential(gate_input, nn.ReLU(), gate_output)
    model.classifier = nn.Sequential(
        classifier_hidden, nn.ReLU(), classifier_output
    )
    return model


def require_validation_gate(
    freeze_path: Path | str, audit_path: Path | str
) -> dict[str, object]:
    freeze_file = Path(freeze_path)
    audit_file = Path(audit_path)
    if not freeze_file.is_file() or not audit_file.is_file():
        raise RuntimeError("Packet 061 validation freeze gate is not satisfied")
    freeze = json.loads(freeze_file.read_text(encoding="utf-8"))
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    if freeze.get("state") != "frozen" or freeze.get("contexts") != 30:
        raise RuntimeError("Packet 061 validation freeze is invalid")
    if audit.get("state") != "pass" or audit.get("contexts") != 30:
        raise RuntimeError("Packet 061 validation freeze audit is invalid")
    return freeze


def require_n24_plan_pair(
    adaptive_seed: int,
    comparator_seed: int,
    adaptive_plan_sha256: str,
    comparator_plan_sha256: str,
) -> bool:
    require_same_seed_pair(adaptive_seed, comparator_seed)
    if adaptive_plan_sha256 != comparator_plan_sha256:
        raise ValueError("N24News Adaptive/GMU resource plan identity mismatch")
    if len(adaptive_plan_sha256) != 64:
        raise ValueError("N24News resource plan identity must be SHA-256")
    return True


def audit_counts(**observed: int) -> dict[str, object]:
    expected = {
        "contexts": 30,
        "learned": 25,
        "deterministic": 5,
        "adaptive": 15,
        "early": 5,
        "late": 5,
        "gmu": 5,
        "test_cells": 630,
        "duplicates": 0,
        "invalid": 0,
        "missing": 0,
    }
    if observed != expected:
        raise RuntimeError(f"Packet 061 counts differ: expected {expected}, found {observed}")
    return {"state": "pass", **observed}


def _load_json(path: Path | str) -> dict[str, object]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _require_hash(project_root: Path, relative: Path, expected: str) -> str:
    path = project_root / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(
            f"frozen artifact SHA-256 differs: {relative.as_posix()} "
            f"expected={expected} observed={observed}"
        )
    return observed


def preflight(project_root: Path) -> dict[str, object]:
    root = Path(project_root).resolve()
    if str(root / "src") not in sys.path:
        sys.path.insert(0, str(root / "src"))
    hashes = {
        "final_matrix": _require_hash(root, FINAL_MATRIX_PATH, FINAL_MATRIX_SHA256),
        "final_freeze": _require_hash(root, FINAL_FREEZE_PATH, FINAL_FREEZE_SHA256),
        "final_seed_freeze": sha256_file(root / FINAL_SEED_FREEZE_PATH),
        "final_producer_manifest": _require_hash(
            root, FINAL_PRODUCER_MANIFEST_PATH, FINAL_PRODUCER_MANIFEST_SHA256
        ),
        "packet060a_manifest": _require_hash(
            root, PACKET060A_MANIFEST_PATH, PACKET060A_MANIFEST_SHA256
        ),
        "packet060a_audit": _require_hash(
            root, PACKET060A_AUDIT_PATH, PACKET060A_AUDIT_SHA256
        ),
    }
    seed_freeze = _load_json(root / FINAL_SEED_FREEZE_PATH)
    if seed_freeze.get("identity") != "final-principal-seeds-v1" or seed_freeze.get(
        "ordered_seeds"
    ) != list(FINAL_SEEDS) or seed_freeze.get("seed_set_sha256") != FINAL_SEED_SET_SHA256:
        raise ValueError("Packet 059B final seed freeze differs")
    producer_payload = _load_json(root / FINAL_PRODUCER_MANIFEST_PATH)
    for dataset in DATASETS:
        for seed in FINAL_SEEDS:
            lookup_final_producer_pair(producer_payload, dataset, seed)
    packet060a = _load_json(root / PACKET060A_MANIFEST_PATH)
    if packet060a.get("final_seeds") != list(FINAL_SEEDS):
        raise ValueError("Packet 060A final seed order differs")
    cache_counts = packet060a.get("cache_counts")
    if not isinstance(cache_counts, Mapping) or {
        key: cache_counts.get(key)
        for key in ("total_expected", "total_valid", "missing", "duplicate", "invalid")
    } != {
        "total_expected": 30,
        "total_valid": 30,
        "missing": 0,
        "duplicate": 0,
        "invalid": 0,
    }:
        raise ValueError("Packet 060A cache gate differs")
    plans = packet060a.get("resource_plans")
    if not isinstance(plans, list) or len(plans) != 5:
        raise ValueError("Packet 060A resource-plan coverage differs")
    plan_by_seed = {int(row["seed"]): row for row in plans if isinstance(row, Mapping)}
    for seed in FINAL_SEEDS:
        record = plan_by_seed.get(seed)
        if record is None:
            raise ValueError(f"Packet 060A resource plan missing for seed {seed}")
        path = root / str(record["path"])
        if sha256_file(path) != record["file_sha256"]:
            raise ValueError(f"Packet 060A resource-plan file SHA differs for seed {seed}")
        plan = _load_json(path)
        if plan.get("final_seed") != seed or plan.get(
            "resource_plan_identity_sha256"
        ) != record.get("resource_plan_identity_sha256"):
            raise ValueError(f"Packet 060A resource-plan identity differs for seed {seed}")
    audit = _load_json(root / PACKET060A_AUDIT_PATH)
    if audit.get("status") != "PASS" or audit.get("aggregate_manifest_sha256") != (
        PACKET060A_MANIFEST_SHA256
    ):
        raise ValueError("Packet 060A integrity audit does not pass")
    contexts = expected_contexts()
    report = {
        "schema": {"name": "packet061_preflight", "version": 1},
        "state": "pass",
        "hashes": hashes,
        "contexts": len(contexts),
        "learned_contexts": sum(row.learned for row in contexts),
        "deterministic_contexts": sum(not row.learned for row in contexts),
        "test_cells": len(contexts) * len(CONDITIONS),
        "final_seeds": list(FINAL_SEEDS),
        "development_seed_fallbacks": 0,
        "producer_pairs": 15,
        "n24news_resource_plans": 5,
        "held_out_test_accessed": False,
        "completed_at": utc_now(),
    }
    atomic_json(root / PREFLIGHT_PATH, report)
    return report


@dataclass(frozen=True)
class FinalScientificIdentity:
    schema: str
    final_matrix_sha256: str
    final_freeze_sha256: str
    final_seed_set_sha256: str
    producer_manifest_sha256: str
    dataset_id: str
    run_seed: int
    training_regime: str
    arm: str
    feature_schema_sha256: str
    feature_mask_name: str
    feature_mask_sha256: str
    regime_protocol_sha256: str
    role_manifest_sha256: str
    gate_fit_membership_sha256: str
    label_space_identity: str
    split_manifest_sha256: str
    cache_identities: tuple[str, ...]
    n24news_resource_plan_sha256: str | None


def _final_payload(project_root: Path) -> dict[str, object]:
    _require_hash(
        project_root, FINAL_PRODUCER_MANIFEST_PATH, FINAL_PRODUCER_MANIFEST_SHA256
    )
    return _load_json(project_root / FINAL_PRODUCER_MANIFEST_PATH)


def _producer_entry(
    payload: Mapping[str, object], dataset: str, seed: int, modality: str
) -> dict[str, object]:
    pair = lookup_final_producer_pair(payload, dataset, seed)
    return dict(pair[0] if modality == "image" else pair[1])


def _resource_plan(project_root: Path, seed: int) -> tuple[dict[str, object], str]:
    aggregate = _load_json(project_root / PACKET060A_MANIFEST_PATH)
    matches = [
        row
        for row in aggregate.get("resource_plans", [])
        if isinstance(row, Mapping) and row.get("seed") == seed
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one Packet 060A resource plan for seed {seed}")
    record = matches[0]
    path = project_root / str(record["path"])
    if sha256_file(path) != record["file_sha256"]:
        raise ValueError("Packet 060A resource-plan SHA differs")
    payload = _load_json(path)
    if payload.get("resource_plan_identity_sha256") != record.get(
        "resource_plan_identity_sha256"
    ):
        raise ValueError("Packet 060A resource-plan identity differs")
    return payload, str(record["resource_plan_identity_sha256"])


def _load_final_bundle(project_root: Path, context, packet057):
    runtime = packet057._runtime_import_gate()
    load_roles = runtime["load_training_role_manifest"]
    producer_payload = _final_payload(project_root)
    role_path = project_root / ROLE_PATHS[context.dataset]
    expected_role = packet057.ROLE_HASHES[context.dataset]
    if sha256_file(role_path) != expected_role:
        raise ValueError("role-manifest SHA-256 mismatch")
    roles = load_roles(role_path, expected_sha256=expected_role)
    if dict(roles.role_counts) != packet057.ROLE_COUNTS[context.dataset]:
        raise ValueError("role membership counts differ")
    targets = packet057._processed_target_maps(project_root, context.dataset)
    gate_ids = tuple(
        item.sample_id for item in roles.assignments if item.role == "gate_fit"
    )
    if set(roles.assignment_map) != set(targets["train"]):
        raise ValueError("role membership does not match train population")
    clean: dict[str, dict[str, object]] = {"image": {}, "text": {}}
    for modality in ("image", "text"):
        entry = _producer_entry(
            producer_payload, context.dataset, context.seed, modality
        )
        for split in ("train", "validation"):
            cache = packet057._load_cache_by_key(
                project_root,
                context.dataset,
                str(entry["cache_identity"][split]),
            )
            if cache.sample_ids != tuple(targets[split]):
                raise ValueError("clean cache order differs from processed targets")
            clean[modality][split] = cache
    corrupted: dict[str, dict[str, object]] = {"image": {}, "text": {}}
    cache_keys = [
        clean[modality][split].cache_key
        for modality in ("image", "text")
        for split in ("train", "validation")
    ]
    resource_plan_sha: str | None = None
    if context.regime == "robust_mixed_quality":
        if context.dataset != "n24news":
            raise ValueError("Packet 061 robust mixed training is N24News-only")
        plan, resource_plan_sha = _resource_plan(project_root, context.seed)
        rows = plan.get("corrupted_caches")
        if not isinstance(rows, list) or len(rows) != 6:
            raise ValueError("Packet 060A plan must expose six corrupted caches")
        for row in rows:
            modality = str(row["modality"])
            severity = str(row["condition_id"]).rsplit("_", 1)[1]
            cache = packet057._load_cache_by_key(
                project_root, "n24news", str(row["cache_key"])
            )
            if cache.sample_ids != clean[modality]["train"].sample_ids:
                raise ValueError("Packet 060A cache order differs from clean train")
            corrupted[modality][severity] = cache
            cache_keys.append(str(row["cache_key"]))
        if any(set(corrupted[modality]) != {"mild", "medium", "severe"} for modality in corrupted):
            raise ValueError("Packet 060A severity coverage differs")
    return {
        "producer_payload": producer_payload,
        "roles": roles,
        "targets": targets,
        "gate_ids": gate_ids,
        "clean": clean,
        "corrupted": corrupted,
        "cache_keys": tuple(sorted(set(cache_keys))),
        "n24news_resource_plan_sha256": resource_plan_sha,
    }


def _build_final_model(project_root: Path, context, bundle, packet057):
    runtime = packet057._runtime_import_gate()
    torch = runtime["torch"]
    TaskTargetKind = runtime["TaskTargetKind"]
    UnimodalHeadConfig = runtime["UnimodalHeadConfig"]
    UnimodalProjectionClassifier = runtime["UnimodalProjectionClassifier"]
    CalibrationContext = runtime["CalibrationContext"]
    load_temperature_artifact = runtime["load_temperature_artifact"]
    frozen_head_fingerprint = runtime["frozen_head_fingerprint"]
    payload = bundle["producer_payload"]
    manifest = runtime_producer_manifest(payload)
    heads: dict[str, object] = {}
    temperatures: dict[str, object] = {}
    contexts: dict[str, object] = {}
    checkpoint_shas: dict[str, str] = {}
    for modality, input_dimension in (("image", 2048), ("text", 768)):
        entry = _producer_entry(payload, context.dataset, context.seed, modality)
        checkpoint = entry["joint_checkpoint"]
        checkpoint_path = project_root / str(checkpoint["path"])
        if sha256_file(checkpoint_path) != checkpoint["sha256"]:
            raise ValueError("final producer checkpoint SHA differs")
        state = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )["model_state"]
        output = entry["output_contract"]
        config = UnimodalHeadConfig(
            dataset_id=context.dataset,
            modality=modality,
            target_kind=TaskTargetKind(output["target_kind"]),
            input_dimension=input_dimension,
            projection_dimension=256,
            output_dimension=int(output["output_dimension"]),
            label_space_identity=str(output["label_space_identity"]),
        )
        head = UnimodalProjectionClassifier(config, seed=context.seed)
        prefix = f"{modality}_head."
        selected = {
            name.removeprefix(prefix): value
            for name, value in state.items()
            if name.startswith(prefix)
        }
        if set(selected) != set(head.state_dict()):
            raise ValueError("final producer pathway state is incomplete")
        head.load_state_dict(selected, strict=True)
        head.freeze()
        if frozen_head_fingerprint(head) != entry["modality_head_fingerprint"]:
            raise ValueError("final producer pathway fingerprint differs")
        temperature = entry["temperature_artifact"]
        artifact = load_temperature_artifact(
            project_root / str(temperature["path"]),
            expected_sha256=str(temperature["sha256"]),
        )
        calibration_context = CalibrationContext.from_frozen_head(
            head,
            training_regime="clean",
            run_seed=context.seed,
            role_manifest=bundle["roles"],
        )
        artifact.assert_compatible(calibration_context)
        manifest.require(
            context=calibration_context,
            artifact=artifact,
            checkpoint_sha256=str(checkpoint["sha256"]),
        )
        heads[modality] = head
        temperatures[modality] = artifact
        contexts[modality] = calibration_context
        checkpoint_shas[modality] = str(checkpoint["sha256"])
    model = construct_final_adaptive_exact(
        image_pathway=heads["image"],
        text_pathway=heads["text"],
        image_temperature=temperatures["image"],
        text_temperature=temperatures["text"],
        image_context=contexts["image"],
        text_context=contexts["text"],
        producer_manifest=manifest,
        image_checkpoint_sha256=checkpoint_shas["image"],
        text_checkpoint_sha256=checkpoint_shas["text"],
        feature_mask=runtime["ABLATION_MASKS"]["full"],
        run_seed=context.seed,
    )
    return model, contexts


def _final_identity(project_root: Path, context, bundle, calibration_contexts, packet057, arm: str):
    runtime = packet057._runtime_import_gate()
    sampler = runtime["TrainingRegimeSampler"](
        dataset_id=context.dataset,
        regime=context.regime,
        run_seed=context.seed,
        authorized_sample_ids=bundle["gate_ids"],
        authorized_role="gate_fit",
    )
    mask = runtime["ABLATION_MASKS"]["full"]
    return FinalScientificIdentity(
        schema="packet061_scientific_identity_v1",
        final_matrix_sha256=FINAL_MATRIX_SHA256,
        final_freeze_sha256=FINAL_FREEZE_SHA256,
        final_seed_set_sha256=FINAL_SEED_SET_SHA256,
        producer_manifest_sha256=FINAL_PRODUCER_MANIFEST_SHA256,
        dataset_id=context.dataset,
        run_seed=context.seed,
        training_regime=context.regime,
        arm=arm,
        feature_schema_sha256=packet057.FEATURE_SCHEMA_SHA256,
        feature_mask_name="full",
        feature_mask_sha256=mask.sha256,
        regime_protocol_sha256=sampler.protocol_identity_sha256,
        role_manifest_sha256=bundle["roles"].sha256,
        gate_fit_membership_sha256=canonical_sha256(list(bundle["gate_ids"])),
        label_space_identity=calibration_contexts["image"].label_space_identity,
        split_manifest_sha256=bundle["roles"].split_manifest_sha256,
        cache_identities=tuple(bundle["cache_keys"]),
        n24news_resource_plan_sha256=bundle.get("n24news_resource_plan_sha256"),
    )


def _atomic_torch_save(path: Path, value: object) -> str:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return sha256_file(path)


def _state_dict_sha256(state: Mapping[str, object]) -> str:
    digest = sha256()
    for name in sorted(state):
        tensor = state[name]
        descriptor = canonical_bytes(
            {"name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape)}
        )
        digest.update(len(descriptor).to_bytes(8, "big"))
        digest.update(descriptor)
        raw = tensor.detach().cpu().contiguous().numpy().tobytes(order="C")
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def prepare_runtime_modules(project_root: Path):
    root = Path(project_root).resolve()
    if str(root / "src") not in sys.path:
        sys.path.insert(0, str(root / "src"))
    unique = f"packet061_{os.getpid()}_{time.time_ns()}"
    packet057 = _load_module(
        root / "results/adaptive_fusion/packet057_production.py",
        f"{unique}_packet057",
    )
    packet059a = _load_module(
        root / "results/matched_baseline_controls/packet059a_production.py",
        f"{unique}_packet059a",
    )
    packet057.PRODUCER_MANIFEST_SHA256 = FINAL_PRODUCER_MANIFEST_SHA256
    packet057._producer_payload = lambda project: _final_payload(Path(project))
    packet057._producer_entry = _producer_entry
    packet057._load_context_bundle = (
        lambda project, context: _load_final_bundle(
            Path(project), context, packet057
        )
    )
    packet057._build_model = (
        lambda project, context, bundle: _build_final_model(
            Path(project), context, bundle, packet057
        )
    )
    packet057._scientific_identity = (
        lambda project, context, bundle, calibrations: _final_identity(
            Path(project), context, bundle, calibrations, packet057, "adaptive_full"
        )
    )
    packet057._run_dir = lambda project, context, benchmark: (
        Path(project)
        / OUTPUT_ROOT
        / ("smoke/runs" if benchmark else "runs")
        / f"{context.dataset}__adaptive_full__{context.regime}__seed-{context.seed}"
    )

    packet059a.PRODUCER_MANIFEST_SHA256 = FINAL_PRODUCER_MANIFEST_SHA256
    packet059a.SEEDS = FINAL_SEEDS
    packet059a._packet057 = lambda _project: packet057
    packet059a._run_dir = lambda project, context, benchmark: (
        Path(project)
        / OUTPUT_ROOT
        / ("smoke/runs" if benchmark else "runs")
        / f"{context.dataset}__{context.architecture}__{context.regime}__seed-{context.seed}"
    )

    def matched_identity(_packet057, context, bundle, calibrations):
        arm = context.architecture
        pcontext = packet059a._packet057_context(packet057, context)
        identity = asdict(
            _final_identity(
                root, pcontext, bundle, calibrations, packet057, arm
            )
        )
        identity["protocol_variant"] = packet059a.PROTOCOL_VARIANT
        identity["architecture_family"] = {
            "matched_early": "Early",
            "matched_gmu": "GMU",
        }[context.architecture]
        identity["initialization_identity"] = packet059a._initialization_identity(
            context
        )
        identity["sha256"] = canonical_sha256(identity)
        return identity

    packet059a._scientific_identity = matched_identity
    return packet057, packet059a


def _adaptive_context(packet057, context: Context):
    return packet057.Context(context.dataset, context.regime, context.seed, "full")


def _matched_context(packet059a, context: Context):
    regime = "regime_invariant" if context.arm == "matched_late" else context.regime
    return packet059a.Context(context.dataset, regime, context.seed, context.arm)


def _release_memory(*values: object) -> None:
    import torch

    for value in values:
        if hasattr(value, "to"):
            try:
                value.to("cpu")
            except Exception:
                pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_smoke(project_root: Path) -> dict[str, object]:
    root = Path(project_root).resolve()
    preflight(root)
    packet057, packet059a = prepare_runtime_modules(root)
    records: list[dict[str, object]] = []
    started = time.time()
    for context in expected_contexts():
        if context.seed != FINAL_SEEDS[0]:
            continue
        if context.arm == "adaptive_full":
            result = packet057.run_context(
                root,
                _adaptive_context(packet057, context),
                benchmark=True,
                target_epochs=1,
            )
        elif context.arm in ("matched_early", "matched_gmu"):
            result = packet059a.run_learned_context(
                root,
                _matched_context(packet059a, context),
                benchmark=True,
                target_epochs=1,
            )
        else:
            pcontext = _matched_context(packet059a, context)
            model, _, bundle = packet059a._build_matched_model(
                root, packet057, pcontext
            )
            device = packet059a.torch.device(
                "cuda:0" if packet059a.torch.cuda.is_available() else "cpu"
            )
            model = model.to(device).eval()
            metric, logits, threshold, _ = packet059a._evaluate_clean_validation(
                packet057, model, pcontext, bundle, device
            )
            result = {
                "state": "benchmark_complete",
                "validation_primary_macro_f1": float(
                    metric.metrics[metric.primary_metric_name]
                ),
                "threshold": threshold,
                "finite": bool(packet059a.torch.isfinite(logits).all().item()),
            }
            _release_memory(model, bundle)
        records.append(
            {
                "context": context._asdict(),
                "state": result.get("state"),
                "result": result,
            }
        )
        print(f"PACKET061 smoke {len(records)}/6 {context.key}", flush=True)
    if len(records) != 6 or any(
        row["state"] not in ("benchmark_complete", "complete") for row in records
    ):
        raise RuntimeError("Packet 061 six-role smoke is incomplete")
    report = {
        "schema": {"name": "packet061_smoke", "version": 1},
        "state": "pass",
        "contexts": 6,
        "records": records,
        "elapsed_seconds": time.time() - started,
        "held_out_test_accessed": False,
    }
    atomic_json(root / SMOKE_PATH, report)
    representative = next(
        row for row in records if row["context"]["dataset"] == "fashion" and row["context"]["arm"] == "adaptive_full"
    )
    atomic_json(
        root / BENCHMARK_PATH,
        {
            "schema": {"name": "packet061_benchmark", "version": 1},
            "state": "pass",
            "basis": "one bounded validation-only Fashion Adaptive epoch",
            "record": representative,
            "six_role_smoke_elapsed_seconds": report["elapsed_seconds"],
            "held_out_test_accessed": False,
        },
    )
    return report


def _validate_complete_result(path: Path, expected_state: str = "complete") -> dict[str, object] | None:
    if not path.is_file():
        return None
    payload = _load_json(path)
    if payload.get("state") != expected_state:
        raise ValueError(f"incompatible Packet 061 completion exists: {path}")
    return payload


def _deterministic_late_validation(
    project_root: Path, context: Context, packet057, packet059a
) -> dict[str, object]:
    import torch

    output_dir = project_root / RUN_ROOT / context.key
    complete_path = output_dir / "complete.json"
    existing = _validate_complete_result(complete_path)
    if existing is not None:
        return existing
    pcontext = _matched_context(packet059a, context)
    model, calibrations, bundle = packet059a._build_matched_model(
        project_root, packet057, pcontext
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    metric, logits, threshold, _ = packet059a._evaluate_clean_validation(
        packet057, model, pcontext, bundle, device
    )
    if threshold is not None or not torch.isfinite(logits).all().item():
        raise ValueError("Fashion deterministic Late validation output is invalid")
    pair = lookup_final_producer_pair(
        bundle["producer_payload"], context.dataset, context.seed
    )
    identity = {
        "schema": "packet061_deterministic_identity_v1",
        "final_matrix_sha256": FINAL_MATRIX_SHA256,
        "final_seed_set_sha256": FINAL_SEED_SET_SHA256,
        "producer_manifest_sha256": FINAL_PRODUCER_MANIFEST_SHA256,
        "dataset": context.dataset,
        "seed": context.seed,
        "arm": context.arm,
        "regime": context.regime,
        "image_checkpoint_sha256": pair[0]["joint_checkpoint"]["sha256"],
        "text_checkpoint_sha256": pair[1]["joint_checkpoint"]["sha256"],
        "image_temperature_sha256": pair[0]["temperature_artifact"]["sha256"],
        "text_temperature_sha256": pair[1]["temperature_artifact"]["sha256"],
        "combination_rule": "availability_normalized_arithmetic_mean_of_predictive_probabilities",
    }
    identity["sha256"] = canonical_sha256(identity)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output_dir / "scientific_identity.json", identity)
    _atomic_torch_save(
        output_dir / "predictions_validation.pt",
        {
            "sample_ids": list(bundle["clean"]["image"]["validation"].sample_ids),
            "logits": logits,
            "threshold": None,
            "split": "validation",
        },
    )
    report = {
        "schema": {"name": "packet061_context_result", "version": 1},
        "state": "complete",
        "context": context._asdict(),
        "run_id": context.key,
        "completed_epoch": 0,
        "best_epoch": None,
        "validation_primary_metric": metric.primary_metric_name,
        "validation_primary_macro_f1": float(
            metric.metrics[metric.primary_metric_name]
        ),
        "selected_threshold": None,
        "scientific_identity_sha256": identity["sha256"],
        "deterministic_model_state_sha256": _state_dict_sha256(model.state_dict()),
        "producer_manifest_sha256": FINAL_PRODUCER_MANIFEST_SHA256,
        "fusion_training_performed": False,
        "held_out_test_accessed": False,
    }
    atomic_json(output_dir / "result.json", report)
    atomic_json(complete_path, report)
    _release_memory(model, bundle)
    return report


def train_validation_contexts(project_root: Path) -> dict[str, object]:
    root = Path(project_root).resolve()
    preflight(root)
    smoke = _load_json(root / SMOKE_PATH)
    if smoke.get("state") != "pass" or smoke.get("contexts") != 6:
        raise RuntimeError("Packet 061 requires the passing six-role smoke")
    packet057, packet059a = prepare_runtime_modules(root)
    records: list[dict[str, object]] = []
    for index, context in enumerate(expected_contexts(), start=1):
        if context.arm == "adaptive_full":
            pcontext = _adaptive_context(packet057, context)
            complete = packet057._run_dir(root, pcontext, benchmark=False) / "complete.json"
            result = _validate_complete_result(complete)
            if result is None:
                result = packet057.run_context(root, pcontext)
        elif context.arm in ("matched_early", "matched_gmu"):
            pcontext = _matched_context(packet059a, context)
            complete = packet059a._run_dir(root, pcontext, benchmark=False) / "complete.json"
            result = _validate_complete_result(complete)
            if result is None:
                result = packet059a.run_learned_context(root, pcontext)
        else:
            result = _deterministic_late_validation(
                root, context, packet057, packet059a
            )
        records.append({"context": context._asdict(), "result": result})
        print(
            f"PACKET061 validation context {index}/30 complete {context.key}",
            flush=True,
        )
    summary = {
        "schema": {"name": "packet061_training_summary", "version": 1},
        "state": "complete",
        "expected": 30,
        "completed": len(records),
        "learned": sum(row["context"]["learned"] for row in records),
        "deterministic": sum(not row["context"]["learned"] for row in records),
        "records": records,
        "held_out_test_accessed": False,
        "completed_at": utc_now(),
    }
    atomic_json(root / TRAINING_SUMMARY_PATH, summary)
    return summary


def _context_run_dir(project_root: Path, context: Context) -> Path:
    regime = "regime_invariant" if context.arm == "matched_late" else context.regime
    return project_root / RUN_ROOT / (
        f"{context.dataset}__{context.arm}__{regime}__seed-{context.seed}"
        if context.arm != "adaptive_full"
        else context.key
    )


def create_validation_freeze(project_root: Path) -> dict[str, object]:
    root = Path(project_root).resolve()
    summary = _load_json(root / TRAINING_SUMMARY_PATH)
    if summary.get("state") != "complete" or summary.get("completed") != 30:
        raise RuntimeError("Packet 061 validation freeze requires 30 completed contexts")
    producer_payload = _final_payload(root)
    entries: list[dict[str, object]] = []
    for context in expected_contexts():
        run_dir = _context_run_dir(root, context)
        complete_path = run_dir / "complete.json"
        result_path = run_dir / "result.json"
        identity_path = run_dir / "scientific_identity.json"
        if not all(path.is_file() for path in (complete_path, result_path, identity_path)):
            raise FileNotFoundError(f"Packet 061 context artifacts missing: {context.key}")
        complete = _load_json(complete_path)
        result = _load_json(result_path)
        identity = _load_json(identity_path)
        if complete != result or result.get("state") != "complete":
            raise ValueError(f"Packet 061 completion differs: {context.key}")
        if identity.get("producer_manifest_sha256") != FINAL_PRODUCER_MANIFEST_SHA256:
            raise ValueError(f"Packet 061 producer binding differs: {context.key}")
        pair = lookup_final_producer_pair(
            producer_payload, context.dataset, context.seed
        )
        threshold = result.get("selected_threshold")
        if threshold is None:
            threshold = result.get("mmimdb_validation_threshold")
        if context.dataset == "mmimdb":
            if threshold not in (0.3, 0.4, 0.5, 0.6, 0.7):
                raise ValueError(f"MM-IMDb threshold is not validation-bound: {context.key}")
        elif threshold is not None:
            raise ValueError(f"non-MM-IMDb context carries a threshold: {context.key}")
        metric = result.get("validation_primary_macro_f1")
        if metric is None:
            metrics = result.get("validation_metrics") or {}
            metric = metrics.get(result.get("validation_primary_metric"))
        if not isinstance(metric, (int, float)):
            raise ValueError(f"validation metric is missing: {context.key}")
        best_path: Path | None = None
        best_sha: str | None = None
        if context.learned:
            declared = result.get("best_checkpoint_path")
            best_path = root / str(declared) if declared else run_dir / "checkpoints/best.pt"
            if not best_path.is_file():
                raise FileNotFoundError(best_path)
            best_sha = sha256_file(best_path)
            declared_sha = result.get("best_checkpoint_sha256")
            if declared_sha is not None and declared_sha != best_sha:
                raise ValueError(f"best checkpoint SHA differs: {context.key}")
        resource_plan_sha = None
        if context.dataset == "n24news":
            _, resource_plan_sha = _resource_plan(root, context.seed)
            if identity.get("n24news_resource_plan_sha256") != resource_plan_sha:
                raise ValueError(f"N24News plan binding differs: {context.key}")
        entries.append(
            {
                "run_id": context.key,
                "dataset": context.dataset,
                "arm": context.arm,
                "regime": context.regime,
                "seed": context.seed,
                "learned": context.learned,
                "run_dir": run_dir.relative_to(root).as_posix(),
                "scientific_identity_path": identity_path.relative_to(root).as_posix(),
                "scientific_identity_sha256": identity["sha256"],
                "best_checkpoint_path": (
                    best_path.relative_to(root).as_posix() if best_path else None
                ),
                "best_checkpoint_sha256": best_sha,
                "validation_primary_macro_f1": float(metric),
                "mmimdb_validation_threshold": (
                    float(threshold) if threshold is not None else None
                ),
                "image_producer_checkpoint_sha256": pair[0]["joint_checkpoint"]["sha256"],
                "text_producer_checkpoint_sha256": pair[1]["joint_checkpoint"]["sha256"],
                "image_temperature_sha256": pair[0]["temperature_artifact"]["sha256"],
                "text_temperature_sha256": pair[1]["temperature_artifact"]["sha256"],
                "producer_manifest_sha256": FINAL_PRODUCER_MANIFEST_SHA256,
                "n24news_resource_plan_sha256": resource_plan_sha,
            }
        )
    keys = {row["run_id"] for row in entries}
    if len(entries) != 30 or keys != {row.key for row in expected_contexts()}:
        raise RuntimeError("Packet 061 validation freeze coverage differs")
    for seed in FINAL_SEEDS:
        n24 = [
            row
            for row in entries
            if row["dataset"] == "n24news" and row["seed"] == seed
        ]
        if len(n24) != 2:
            raise RuntimeError("N24News validation pair coverage differs")
        require_n24_plan_pair(
            seed,
            seed,
            str(n24[0]["n24news_resource_plan_sha256"]),
            str(n24[1]["n24news_resource_plan_sha256"]),
        )
    freeze = {
        "schema": {"name": "packet061_validation_freeze", "version": 1},
        "state": "frozen",
        "contexts": 30,
        "learned": 25,
        "deterministic": 5,
        "final_seeds": list(FINAL_SEEDS),
        "final_matrix_sha256": FINAL_MATRIX_SHA256,
        "final_freeze_sha256": FINAL_FREEZE_SHA256,
        "producer_manifest_sha256": FINAL_PRODUCER_MANIFEST_SHA256,
        "packet060a_manifest_sha256": PACKET060A_MANIFEST_SHA256,
        "test_evidence_used": False,
        "entries": entries,
        "frozen_at": utc_now(),
    }
    freeze_sha = atomic_json(root / VALIDATION_FREEZE_PATH, freeze)
    audit = audit_validation_freeze(root, expected_sha=freeze_sha)
    return {"freeze": freeze, "audit": audit, "freeze_sha256": freeze_sha}


def audit_validation_freeze(
    project_root: Path, *, expected_sha: str | None = None
) -> dict[str, object]:
    root = Path(project_root).resolve()
    path = root / VALIDATION_FREEZE_PATH
    freeze = _load_json(path)
    digest = sha256_file(path)
    if expected_sha is not None and digest != expected_sha:
        raise ValueError("Packet 061 validation freeze SHA differs")
    entries = freeze.get("entries")
    if (
        freeze.get("state") != "frozen"
        or freeze.get("contexts") != 30
        or not isinstance(entries, list)
        or len(entries) != 30
    ):
        raise ValueError("Packet 061 validation freeze structure differs")
    expected = {row.key for row in expected_contexts()}
    if {str(row.get("run_id")) for row in entries} != expected:
        raise ValueError("Packet 061 validation freeze identities differ")
    learned = 0
    deterministic = 0
    for row in entries:
        if row.get("producer_manifest_sha256") != FINAL_PRODUCER_MANIFEST_SHA256:
            raise ValueError("Packet 061 validation producer binding differs")
        if row.get("learned"):
            learned += 1
            checkpoint = root / str(row.get("best_checkpoint_path"))
            if not checkpoint.is_file() or sha256_file(checkpoint) != row.get(
                "best_checkpoint_sha256"
            ):
                raise ValueError("Packet 061 frozen checkpoint identity differs")
        else:
            deterministic += 1
        identity = root / str(row.get("scientific_identity_path"))
        if not identity.is_file() or _load_json(identity).get("sha256") != row.get(
            "scientific_identity_sha256"
        ):
            raise ValueError("Packet 061 frozen scientific identity differs")
        if row.get("dataset") == "mmimdb" and row.get(
            "mmimdb_validation_threshold"
        ) not in (0.3, 0.4, 0.5, 0.6, 0.7):
            raise ValueError("Packet 061 MM-IMDb frozen threshold differs")
    if learned != 25 or deterministic != 5:
        raise ValueError("Packet 061 learned/deterministic accounting differs")
    report = {
        "schema": {"name": "packet061_validation_integrity_audit", "version": 1},
        "state": "pass",
        "validation_freeze_sha256": digest,
        "contexts": 30,
        "learned": learned,
        "deterministic": deterministic,
        "duplicates": 0,
        "missing": 0,
        "invalid": 0,
        "test_evidence_used": False,
        "completed_at": utc_now(),
    }
    atomic_json(root / VALIDATION_AUDIT_PATH, report)
    return report


def _load_test_driver(project_root: Path):
    return _load_module(
        project_root / "results/stress_tests/packet049_validation_driver.py",
        f"packet061_packet049_{os.getpid()}_{time.time_ns()}",
    )


def _minimal_model_bundle(project_root: Path, context: Context, packet057):
    runtime = packet057._runtime_import_gate()
    role_path = project_root / ROLE_PATHS[context.dataset]
    expected = packet057.ROLE_HASHES[context.dataset]
    if sha256_file(role_path) != expected:
        raise ValueError("Packet 061 role manifest SHA differs before test")
    roles = runtime["load_training_role_manifest"](
        role_path, expected_sha256=expected
    )
    return {"producer_payload": _final_payload(project_root), "roles": roles}


def _load_frozen_model(
    project_root: Path,
    context: Context,
    freeze_entry: Mapping[str, object],
    packet057,
    packet059a,
):
    import torch

    bundle = _minimal_model_bundle(project_root, context, packet057)
    pcontext = _adaptive_context(packet057, context)
    adaptive, calibrations = _build_final_model(
        project_root, pcontext, bundle, packet057
    )
    if context.arm == "adaptive_full":
        model = adaptive
    else:
        output_dimension = int(adaptive.image_pathway.config.output_dimension)
        model = packet059a.FrozenProducerMatchedModel(
            adaptive, context.arm, output_dimension, context.seed
        )
        del adaptive
    if context.learned:
        checkpoint_path = project_root / str(freeze_entry["best_checkpoint_path"])
        if sha256_file(checkpoint_path) != freeze_entry["best_checkpoint_sha256"]:
            raise ValueError("Packet 061 frozen checkpoint SHA differs before test")
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        if checkpoint.get("scientific_identity", {}).get("sha256") != freeze_entry.get(
            "scientific_identity_sha256"
        ):
            raise ValueError("Packet 061 checkpoint identity differs before test")
        model.load_state_dict(checkpoint["model_state"], strict=True)
    return model, calibrations


def _trace_chunks(output, arm: str) -> dict[str, object]:
    import torch

    if arm == "adaptive_full":
        trace: dict[str, object] = {
            "availability": output.availability.detach().cpu(),
            "z_image_norm": torch.linalg.vector_norm(
                output.image_z.detach(), dim=1
            ).cpu(),
            "z_text_norm": torch.linalg.vector_norm(
                output.text_z.detach(), dim=1
            ).cpu(),
        }
        trace.update(
            {
                "alphas": output.alphas.detach().cpu(),
                "features": output.features.detach().cpu(),
                "predictive_disagreement": output.predictive_disagreement.detach().cpu(),
            }
        )
        return trace
    trace = {
        "availability": output.availability_mask.detach().cpu(),
        "z_image_norm": torch.linalg.vector_norm(output.z_image.detach(), dim=1).cpu(),
        "z_text_norm": torch.linalg.vector_norm(output.z_text.detach(), dim=1).cpu(),
    }
    if arm == "matched_early":
        trace["classifier_input_norm"] = torch.linalg.vector_norm(
            output.control_output.classifier_input.detach(), dim=1
        ).cpu()
    elif arm == "matched_gmu":
        trace["modality_weights_mean"] = output.control_output.modality_weights.detach().mean(
            dim=2
        ).cpu()
        trace["gate_mean"] = output.control_output.gate.detach().mean(dim=1).cpu()
    else:
        image_probability = torch.softmax(output.image_logits.detach(), dim=1)
        text_probability = torch.softmax(output.text_logits.detach(), dim=1)
        trace["image_max_probability"] = image_probability.max(dim=1).values.cpu()
        trace["text_max_probability"] = text_probability.max(dim=1).values.cpu()
    return trace


def _infer_with_traces(model, tensors, arm: str, device, *, batch_size: int = 256):
    import torch

    model = model.to(device).eval()
    logits: list[object] = []
    chunks: dict[str, list[object]] = {}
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
            logits.append(output.logits.detach().cpu())
            for name, value in _trace_chunks(output, arm).items():
                chunks.setdefault(name, []).append(value)
    combined_logits = torch.cat(logits, dim=0)
    traces = {name: torch.cat(values, dim=0) for name, values in chunks.items()}
    if not torch.isfinite(combined_logits).all().item() or any(
        value.is_floating_point() and not torch.isfinite(value).all().item()
        for value in traces.values()
    ):
        raise ValueError("Packet 061 emitted non-finite test evidence")
    return combined_logits, traces


def _cell_dir(project_root: Path, context: Context, condition: str) -> Path:
    return project_root / TEST_CELL_ROOT / context.dataset / condition / context.key


def _artifact_record(project_root: Path, path: Path) -> dict[str, object]:
    return {
        "path": path.relative_to(project_root).as_posix(),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def _cell_compatible(project_root: Path, path: Path, identity: str) -> bool:
    if not path.is_file():
        return False
    try:
        payload = _load_json(path)
        if payload.get("state") != "complete" or payload.get(
            "cell_identity_sha256"
        ) != identity:
            return False
        for artifact in payload.get("artifacts") or ():
            target = project_root / str(artifact["path"])
            if not target.is_file() or sha256_file(target) != artifact["sha256"]:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def _evaluate_final_cell(
    project_root: Path,
    context: Context,
    freeze_entry: Mapping[str, object],
    freeze_sha256: str,
    condition: str,
    packet049,
    bundle049,
    model,
    device,
) -> tuple[dict[str, object], bool]:
    import torch

    (
        _manifest,
        manifest_sha,
        sample_ids,
        targets,
        tensors,
        image_entry,
        text_entry,
    ) = packet049._condition_inputs(
        project_root, bundle049, context.dataset, condition
    )
    identity_payload = {
        "schema": {"name": "packet061_test_cell_identity", "version": 1},
        "validation_freeze_sha256": freeze_sha256,
        "run_id": context.key,
        "dataset": context.dataset,
        "arm": context.arm,
        "regime": context.regime,
        "seed": context.seed,
        "scientific_identity_sha256": freeze_entry["scientific_identity_sha256"],
        "best_checkpoint_sha256": freeze_entry["best_checkpoint_sha256"],
        "producer_manifest_sha256": FINAL_PRODUCER_MANIFEST_SHA256,
        "image_producer_checkpoint_sha256": freeze_entry[
            "image_producer_checkpoint_sha256"
        ],
        "text_producer_checkpoint_sha256": freeze_entry[
            "text_producer_checkpoint_sha256"
        ],
        "image_temperature_sha256": freeze_entry["image_temperature_sha256"],
        "text_temperature_sha256": freeze_entry["text_temperature_sha256"],
        "n24news_resource_plan_sha256": freeze_entry[
            "n24news_resource_plan_sha256"
        ],
        "mmimdb_validation_threshold": freeze_entry[
            "mmimdb_validation_threshold"
        ],
        "condition": condition,
        "condition_manifest_sha256": manifest_sha,
        "image_cache_key": image_entry.cache_key,
        "text_cache_key": text_entry.cache_key,
        "ordered_sample_ids_sha256": packet049.ordered_ids_digest(sample_ids),
    }
    identity = canonical_sha256(identity_payload)
    output_dir = _cell_dir(project_root, context, condition)
    result_path = output_dir / "cell.json"
    if _cell_compatible(project_root, result_path, identity):
        return _load_json(result_path), False
    if result_path.exists():
        raise ValueError(f"incompatible Packet 061 cell exists: {result_path}")
    started = time.monotonic()
    logits, traces = _infer_with_traces(model, tensors, context.arm, device)
    threshold = freeze_entry["mmimdb_validation_threshold"]
    metric = packet049.evaluate_logits(
        context.dataset,
        logits,
        targets,
        sample_ids,
        threshold,
        split="test",
    )
    predictions = (
        (torch.sigmoid(logits) >= float(threshold)).to(torch.uint8)
        if context.dataset == "mmimdb"
        else torch.argmax(logits, dim=1)
    )
    prediction_path = output_dir / "predictions.pt"
    trace_path = output_dir / "fusion_trace.pt"
    _atomic_torch_save(
        prediction_path,
        {
            "sample_ids": list(sample_ids),
            "targets": targets.detach().cpu(),
            "logits": logits,
            "predictions": predictions,
            "frozen_validation_threshold": threshold,
            "split": "test",
            "condition": condition,
            "cell_identity_sha256": identity,
        },
    )
    _atomic_torch_save(
        trace_path,
        {
            "sample_ids": list(sample_ids),
            "traces": traces,
            "arm": context.arm,
            "condition": condition,
            "cell_identity_sha256": identity,
        },
    )
    artifacts = [
        _artifact_record(project_root, prediction_path),
        _artifact_record(project_root, trace_path),
    ]
    payload = {
        **identity_payload,
        "schema": {"name": "packet061_test_cell", "version": 1},
        "state": "complete",
        "cell_identity_sha256": identity,
        "split": "test",
        "sample_count": len(sample_ids),
        "output_dimension": int(logits.shape[1]),
        "primary_metric_name": metric.primary_metric_name,
        "primary_value": float(metric.metrics[metric.primary_metric_name]),
        "metrics": {name: float(value) for name, value in metric.metrics.items()},
        "label_space_identity": metric.label_space_identity,
        "threshold_selection_performed_on_test": False,
        "artifacts": artifacts,
        "elapsed_seconds": time.monotonic() - started,
        "completed_at": utc_now(),
    }
    atomic_json(result_path, payload)
    return payload, True


def _write_test_progress(project_root: Path) -> dict[str, object]:
    cells = []
    if (project_root / TEST_CELL_ROOT).is_dir():
        for path in (project_root / TEST_CELL_ROOT).rglob("cell.json"):
            payload = _load_json(path)
            if payload.get("state") == "complete":
                cells.append(payload)
    counts = {
        dataset: sum(row.get("dataset") == dataset for row in cells)
        for dataset in DATASETS
    }
    progress = {
        "schema": {"name": "packet061_test_progress", "version": 1},
        "state": "complete" if len(cells) == 630 else "running",
        "completed": len(cells),
        "expected": 630,
        "by_dataset": counts,
        "latest_completed_at": max(
            (str(row.get("completed_at")) for row in cells), default=None
        ),
        "updated_at": utc_now(),
    }
    atomic_json(project_root / OUTPUT_ROOT / "packet061_test_progress.json", progress)
    return progress


def run_held_out_test(project_root: Path) -> dict[str, object]:
    import torch

    root = Path(project_root).resolve()
    freeze = require_validation_gate(
        root / VALIDATION_FREEZE_PATH, root / VALIDATION_AUDIT_PATH
    )
    freeze_sha = sha256_file(root / VALIDATION_FREEZE_PATH)
    audit = _load_json(root / VALIDATION_AUDIT_PATH)
    if audit.get("validation_freeze_sha256") != freeze_sha:
        raise RuntimeError("Packet 061 validation freeze/audit binding differs")
    entries = {str(row["run_id"]): row for row in freeze["entries"]}
    packet057, packet059a = prepare_runtime_modules(root)
    packet049 = _load_test_driver(root)
    _test_contract, test_contract_sha = packet049.load_test_phase_contract(root)
    bundle049 = packet049.preflight(
        root, split="test", test_contract_sha256=test_contract_sha
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for context_index, context in enumerate(expected_contexts(), start=1):
        entry = entries.get(context.key)
        if entry is None:
            raise RuntimeError(f"validation freeze lacks {context.key}")
        model, _calibrations = _load_frozen_model(
            root, context, entry, packet057, packet059a
        )
        model = model.to(device).eval()
        for condition_index, condition in enumerate(CONDITIONS, start=1):
            _, created = _evaluate_final_cell(
                root,
                context,
                entry,
                freeze_sha,
                condition,
                packet049,
                bundle049,
                model,
                device,
            )
            progress = _write_test_progress(root)
            print(
                f"PACKET061 test cell {progress['completed']}/630 "
                f"context={context_index}/30 condition={condition_index}/21 "
                f"created={created} id={context.key}/{condition}",
                flush=True,
            )
        _release_memory(model)
    progress = _write_test_progress(root)
    if progress.get("completed") != 630:
        raise RuntimeError("Packet 061 held-out matrix is incomplete")
    cells = [
        _load_json(path)
        for path in sorted((root / TEST_CELL_ROOT).rglob("cell.json"))
    ]
    summary = {
        "schema": {"name": "packet061_test_summary", "version": 1},
        "state": "complete",
        "validation_freeze_sha256": freeze_sha,
        "test_contract_sha256": test_contract_sha,
        "expected_cells": 630,
        "completed_cells": len(cells),
        "by_dataset": {
            dataset: sum(row["dataset"] == dataset for row in cells)
            for dataset in DATASETS
        },
        "contexts": 30,
        "conditions": 21,
        "cells": cells,
        "threshold_selection_performed_on_test": False,
        "models_retrained_during_test": False,
        "embeddings_regenerated": False,
        "completed_at": utc_now(),
    }
    atomic_json(root / TEST_SUMMARY_PATH, summary)
    return summary


def _mean_sd(values: Sequence[float]) -> tuple[float, float]:
    from statistics import mean, stdev

    return mean(values), stdev(values) if len(values) > 1 else 0.0


def build_metric_summary(project_root: Path) -> dict[str, object]:
    root = Path(project_root).resolve()
    test = _load_json(root / TEST_SUMMARY_PATH)
    cells = test.get("cells")
    if test.get("state") != "complete" or not isinstance(cells, list) or len(cells) != 630:
        raise RuntimeError("Packet 061 metric summary requires 630 complete cells")
    aggregates: list[dict[str, object]] = []
    for dataset in DATASETS:
        for arm in sorted(
            {str(row["arm"]) for row in cells if row["dataset"] == dataset}
        ):
            for condition in CONDITIONS:
                rows = [
                    row
                    for row in cells
                    if row["dataset"] == dataset
                    and row["arm"] == arm
                    and row["condition"] == condition
                ]
                if len(rows) != 5:
                    raise RuntimeError(
                        f"Packet 061 aggregate lacks five seeds: {dataset}/{arm}/{condition}"
                    )
                values = [float(row["primary_value"]) for row in rows]
                average, sample_sd = _mean_sd(values)
                aggregates.append(
                    {
                        "dataset": dataset,
                        "arm": arm,
                        "condition": condition,
                        "seeds": list(FINAL_SEEDS),
                        "seed_values": {
                            str(row["seed"]): float(row["primary_value"])
                            for row in sorted(rows, key=lambda item: FINAL_SEEDS.index(int(item["seed"])))
                        },
                        "mean_primary_value": average,
                        "sample_sd": sample_sd,
                    }
                )
    summary = {
        "schema": {"name": "packet061_metric_summary", "version": 1},
        "state": "complete",
        "aggregate_rows": len(aggregates),
        "expected_aggregate_rows": 126,
        "aggregates": aggregates,
        "inferential_statistics_performed": False,
        "packet063_started": False,
    }
    if len(aggregates) != 126:
        raise RuntimeError("Packet 061 metric aggregate count differs")
    atomic_json(root / OUTPUT_ROOT / "packet061_metric_summary.json", summary)
    return summary


def final_audit(project_root: Path) -> dict[str, object]:
    import torch

    root = Path(project_root).resolve()
    pre = _load_json(root / PREFLIGHT_PATH)
    freeze = require_validation_gate(
        root / VALIDATION_FREEZE_PATH, root / VALIDATION_AUDIT_PATH
    )
    test = _load_json(root / TEST_SUMMARY_PATH)
    if pre.get("state") != "pass" or test.get("state") != "complete":
        raise RuntimeError("Packet 061 upstream final-audit gates do not pass")
    entries = freeze["entries"]
    cells = test.get("cells")
    if not isinstance(cells, list):
        raise ValueError("Packet 061 test cells are missing")
    expected_keys = {
        (context.dataset, context.arm, context.regime, context.seed, condition)
        for context in expected_contexts()
        for condition in CONDITIONS
    }
    observed_keys = [
        (
            str(row.get("dataset")),
            str(row.get("arm")),
            str(row.get("regime")),
            int(row.get("seed", -1)),
            str(row.get("condition")),
        )
        for row in cells
    ]
    duplicates = len(observed_keys) - len(set(observed_keys))
    missing = len(expected_keys - set(observed_keys))
    invalid = 0
    sample_bindings: dict[tuple[str, int, str], dict[str, str]] = {}
    for row in cells:
        if row.get("producer_manifest_sha256") != FINAL_PRODUCER_MANIFEST_SHA256:
            invalid += 1
            continue
        artifacts = row.get("artifacts")
        if not isinstance(artifacts, list) or len(artifacts) != 2:
            invalid += 1
            continue
        loaded: dict[str, object] = {}
        for artifact in artifacts:
            path = root / str(artifact.get("path"))
            if not path.is_file() or sha256_file(path) != artifact.get("sha256"):
                invalid += 1
                break
            loaded[path.name] = torch.load(path, map_location="cpu", weights_only=False)
        else:
            predictions = loaded.get("predictions.pt")
            traces = loaded.get("fusion_trace.pt")
            if not isinstance(predictions, Mapping) or not isinstance(traces, Mapping):
                invalid += 1
                continue
            ids = tuple(str(value) for value in predictions.get("sample_ids", ()))
            logits = predictions.get("logits")
            if (
                len(ids) != int(row.get("sample_count", -1))
                or len(ids) != len(set(ids))
                or not isinstance(logits, torch.Tensor)
                or not torch.isfinite(logits).all().item()
                or tuple(traces.get("sample_ids", ())) != ids
            ):
                invalid += 1
                continue
            trace_values = traces.get("traces")
            if not isinstance(trace_values, Mapping) or any(
                not isinstance(value, torch.Tensor)
                or value.shape[0] != len(ids)
                or (value.is_floating_point() and not torch.isfinite(value).all().item())
                for value in trace_values.values()
            ):
                invalid += 1
                continue
            key = (str(row["dataset"]), int(row["seed"]), str(row["condition"]))
            sample_bindings.setdefault(key, {})[str(row["arm"])] = canonical_sha256(
                list(ids)
            )
    for key, arms in sample_bindings.items():
        if len(arms) != 2 or len(set(arms.values())) != 1:
            invalid += 1
    if len(sample_bindings) != 315:
        invalid += abs(315 - len(sample_bindings))
    counts = audit_counts(
        contexts=len(entries),
        learned=sum(bool(row["learned"]) for row in entries),
        deterministic=sum(not bool(row["learned"]) for row in entries),
        adaptive=sum(row["arm"] == "adaptive_full" for row in entries),
        early=sum(row["arm"] == "matched_early" for row in entries),
        late=sum(row["arm"] == "matched_late" for row in entries),
        gmu=sum(row["arm"] == "matched_gmu" for row in entries),
        test_cells=len(cells),
        duplicates=duplicates,
        invalid=invalid,
        missing=missing,
    )
    metrics = build_metric_summary(root)
    report = {
        "schema": {"name": "packet061_final_integrity_audit", "version": 1},
        "state": "pass",
        "counts": counts,
        "validation_freeze_sha256": sha256_file(root / VALIDATION_FREEZE_PATH),
        "validation_audit_sha256": sha256_file(root / VALIDATION_AUDIT_PATH),
        "test_summary_sha256": sha256_file(root / TEST_SUMMARY_PATH),
        "metric_summary_sha256": sha256_file(
            root / OUTPUT_ROOT / "packet061_metric_summary.json"
        ),
        "paired_sample_bindings": len(sample_bindings),
        "paired_sample_binding_mismatches": 0,
        "safety": {
            "held_out_test_used_for_selection": False,
            "thresholds_refit_on_test": False,
            "temperatures_refit": False,
            "producer_checkpoints_retrained": False,
            "embeddings_regenerated": False,
            "corruption_caches_regenerated": False,
            "final_seeds_replaced": False,
            "comparator_reselected": False,
            "methodology_changed": False,
            "packet062_started": False,
            "packet063_started": False,
        },
        "negative_or_mixed_results_retained": True,
        "inferential_statistics_performed": metrics[
            "inferential_statistics_performed"
        ],
        "completed_at": utc_now(),
    }
    atomic_json(root / FINAL_AUDIT_PATH, report)
    publish_artifact_manifest(root)
    return report


def publish_artifact_manifest(project_root: Path) -> dict[str, object]:
    root = Path(project_root).resolve()
    core = (
        PREFLIGHT_PATH,
        SMOKE_PATH,
        BENCHMARK_PATH,
        TRAINING_SUMMARY_PATH,
        VALIDATION_FREEZE_PATH,
        VALIDATION_AUDIT_PATH,
        TEST_SUMMARY_PATH,
        OUTPUT_ROOT / "packet061_metric_summary.json",
        FINAL_AUDIT_PATH,
    )
    artifacts = []
    for relative in core:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        artifacts.append(_artifact_record(root, path))
    cells = sorted((root / TEST_CELL_ROOT).rglob("cell.json"))
    if len(cells) != 630:
        raise RuntimeError("Packet 061 artifact manifest requires 630 cells")
    payload = {
        "schema": {"name": "packet061_artifact_manifest", "version": 1},
        "state": "pass",
        "core_artifacts": artifacts,
        "test_cell_count": 630,
        "test_cell_tree_identity_sha256": canonical_sha256(
            [
                {
                    "path": path.relative_to(root).as_posix(),
                    "sha256": sha256_file(path),
                }
                for path in cells
            ]
        ),
        "upstream_artifacts_modified": False,
        "packet062_started": False,
        "packet063_started": False,
    }
    atomic_json(root / ARTIFACT_MANIFEST_PATH, payload)
    return payload


def status(project_root: Path) -> dict[str, object]:
    root = Path(project_root).resolve()
    completed_contexts = sum(
        (_context_run_dir(root, context) / "complete.json").is_file()
        for context in expected_contexts()
    )
    progress_path = root / OUTPUT_ROOT / "packet061_test_progress.json"
    progress = _load_json(progress_path) if progress_path.is_file() else {}
    return {
        "contexts_completed": completed_contexts,
        "contexts_expected": 30,
        "test_cells_completed": int(progress.get("completed", 0)),
        "test_cells_expected": 630,
        "validation_freeze": (root / VALIDATION_FREEZE_PATH).is_file(),
        "validation_audit": (root / VALIDATION_AUDIT_PATH).is_file(),
        "final_audit": (root / FINAL_AUDIT_PATH).is_file(),
    }


def run_production(project_root: Path) -> dict[str, object]:
    root = Path(project_root).resolve()
    preflight(root)
    if not (root / SMOKE_PATH).is_file():
        run_smoke(root)
    train_validation_contexts(root)
    if not (root / VALIDATION_FREEZE_PATH).is_file():
        create_validation_freeze(root)
    else:
        audit_validation_freeze(root)
    run_held_out_test(root)
    return final_audit(root)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "preflight",
            "smoke",
            "train",
            "freeze",
            "test",
            "audit",
            "status",
            "production",
        ),
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    root = args.root.resolve()

    if args.command == "status":
        result = status(root)
    elif args.command == "preflight":
        result = preflight(root)
    elif args.command == "smoke":
        preflight(root)
        result = run_smoke(root)
    elif args.command == "train":
        preflight(root)
        result = train_validation_contexts(root)
    elif args.command == "freeze":
        preflight(root)
        if not (root / VALIDATION_FREEZE_PATH).is_file():
            result = create_validation_freeze(root)
        else:
            result = audit_validation_freeze(root)
    elif args.command == "test":
        preflight(root)
        result = run_held_out_test(root)
    elif args.command == "audit":
        preflight(root)
        result = final_audit(root)
    else:
        result = run_production(root)

    print(json.dumps(result, indent=2, sort_keys=True))
    if isinstance(result, Mapping) and result.get("state") in {"fail", "blocked"}:
        return 1
    if args.command == "status":
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
