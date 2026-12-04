"""Packet 062B five-seed training-cache production on an authenticated Colab T4.

This module implements the cache gate only.  It cannot train models or read the
held-out split.  Raw images are staged from Drive to ``/content``; embedding
extraction occurs against local files; only validated completed caches are
promoted back to the persistent project.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import platform
from pathlib import Path, PurePosixPath
import shutil
import sys
import time
from typing import Mapping, NamedTuple, Sequence
from uuid import uuid4


AUTHORITY = "PACKET_062B_final_five_seed_h1_h3_confirmatory_evidence"
SOURCE_MANIFEST_SHA256 = "4ecf92192b4867ece0358c1be4dfa1304941c92f2a2e9d41d7f21653b321f4b2"
SCHEMA_CONTRACT_SHA256 = "b37e9da862b2e01a6c7f850cbebf32e6b783b45c1486d1710bb162c9c6a4354c"
FINAL_SEED_PRODUCER_MANIFEST_SHA256 = "5c8313111497013fc67b238e0451ae3da93e5e701c4cb67c5a27eab410e5ee59"
FINAL_SEEDS = (101, 211, 307, 401, 503)
DEVELOPMENT_SEEDS = (17, 23, 42)
IMAGE_CONDITIONS = (
    ("gaussian_noise_mild", 0.05),
    ("gaussian_noise_medium", 0.10),
    ("gaussian_noise_severe", 0.20),
)
TEXT_CONDITIONS = (
    ("token_deletion_mild", 0.15),
    ("token_deletion_medium", 0.30),
    ("token_deletion_severe", 0.50),
)
SHARD_SIZE = 1024
IMAGE_BATCH = 384
TEXT_BATCH = 64
LOCAL_ROOT = Path("/content/packet062b-production")
SAFETY_CONTRACT = {
    "held_out_test_accessed": False,
    "models_trained": False,
    "evaluation_caches_regenerated": False,
    "packet063_executed": False,
}
EXPECTED_ENVIRONMENT = {
    "python": "3.12.13",
    "torch": "2.11.0+cu128",
    "torchvision": "0.26.0+cu128",
    "transformers": "4.57.6",
    "numpy": "2.0.2",
    "pillow": "11.3.0",
    "cuda": "12.8",
    "gpu": "Tesla T4",
}
DATASETS = {
    "fashion": {
        "expected_samples": 31_997,
        "expected_shards": 32,
        "raw_relative": "data/raw/fashion/archive",
        "role_manifest": "results/runs/role_manifests/fashion_production_roles_v1.json",
        "role_manifest_sha256": "753197b41fe7fe059377d75d3fb89f7087f9f231c71e3a4f3749b5840692805f",
        "role_counts": {"head_fit": 22_398, "temperature_fit": 3_200, "gate_fit": 6_399},
        "target_source": "canonical_processed_artifact",
    },
    "mmimdb": {
        "expected_samples": 15_552,
        "expected_shards": 16,
        "raw_relative": "data/raw/mmimdb",
        "role_manifest": "results/runs/role_manifests/mmimdb_production_roles_v1.json",
        "role_manifest_sha256": "f3f7f1f530dec072cdfb7710e40c818c0a22fbfc682f7969d6577b39897baa94",
        "role_counts": {"head_fit": 10_887, "temperature_fit": 1_555, "gate_fit": 3_110},
        "target_source": "verified_processed_artifact",
    },
}


class CacheSpec(NamedTuple):
    dataset: str
    split: str
    seed: int
    modality: str
    condition_id: str
    corruption_family: str
    severity: float
    dimension: int
    batch_size: int


def required_cache_specs() -> tuple[CacheSpec, ...]:
    rows: list[CacheSpec] = []
    for dataset in DATASETS:
        for seed in FINAL_SEEDS:
            rows.extend(
                CacheSpec(dataset, "train", seed, "image", condition, "gaussian_noise", severity, 2048, IMAGE_BATCH)
                for condition, severity in IMAGE_CONDITIONS
            )
            rows.extend(
                CacheSpec(dataset, "train", seed, "text", condition, "token_deletion", severity, 768, TEXT_BATCH)
                for condition, severity in TEXT_CONDITIONS
            )
    return tuple(rows)


def execution_order() -> tuple[CacheSpec, ...]:
    rows = required_cache_specs()
    ordered: list[CacheSpec] = []
    for dataset in DATASETS:
        for modality in ("image", "text"):
            ordered.extend(row for row in rows if row.dataset == dataset and row.modality == modality)
    return tuple(ordered)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def atomic_json(path: Path, value: object) -> str:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return hashlib.sha256(payload).hexdigest()


def verify_environment(record: Mapping[str, object]) -> dict[str, object]:
    observed = {key: record.get(key) for key in EXPECTED_ENVIRONMENT}
    if observed != EXPECTED_ENVIRONMENT:
        raise ValueError(f"Packet 062B environment identity differs: {observed}")
    return {"status": "PASS", "expected": EXPECTED_ENVIRONMENT, "observed": observed}


def runtime_record() -> dict[str, object]:
    import PIL
    import numpy
    import torch
    import torchvision
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "transformers": transformers.__version__,
        "numpy": numpy.__version__,
        "pillow": PIL.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
        "pid": os.getpid(),
    }


def verify_source_manifest(path: Path, project_root: Path | None = None) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    identity = {
        "schema": payload.get("schema"),
        "kind": payload.get("kind"),
        "entries": payload.get("entries"),
    }
    observed = canonical_sha256(identity)
    if observed != SOURCE_MANIFEST_SHA256:
        raise ValueError(f"Packet 062B source manifest SHA-256 differs: {observed}")
    embedded = payload.get("source_manifest_sha256")
    if embedded != SOURCE_MANIFEST_SHA256:
        raise ValueError(f"Packet 062B embedded source manifest SHA-256 differs: {embedded}")
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise ValueError("Packet 062B source manifest entries are invalid")
    if project_root is not None:
        mismatches: list[dict[str, object]] = []
        root = Path(project_root).resolve()
        for row in entries:
            if not isinstance(row, dict):
                mismatches.append({"entry": row, "reason": "not-a-mapping"})
                continue
            relative = str(row.get("path", ""))
            source_path = root / relative
            if not source_path.is_file():
                mismatches.append({"path": relative, "reason": "missing"})
                continue
            observed_bytes = source_path.stat().st_size
            observed_sha = sha256_file(source_path)
            if observed_bytes != row.get("bytes") or observed_sha != row.get("sha256"):
                mismatches.append(
                    {
                        "path": relative,
                        "reason": "identity",
                        "expected_bytes": row.get("bytes"),
                        "observed_bytes": observed_bytes,
                        "expected_sha256": row.get("sha256"),
                        "observed_sha256": observed_sha,
                    }
                )
        if mismatches:
            raise ValueError(f"Packet 062B source entry mismatch: {mismatches}")
    return {
        "path": str(path),
        "sha256": observed,
        "file_sha256": sha256_file(path),
        "entry_count": len(entries),
        "status": "PASS",
    }


def require_cache_exit_gate(gate: Mapping[str, object]) -> bool:
    expected = {"expected": 60, "valid": 60, "missing": 0, "invalid": 0, "duplicate": 0}
    if any(gate.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Packet 062B cache exit gate is not satisfied: {dict(gate)}")
    return True


def _output_root(project_root: Path) -> Path:
    return project_root / "results/final_h1_h3/packet062b/cache"


def _base_module(project_root: Path):
    path = project_root / "results/final_training_resources/packet060a_production.py"
    spec = importlib.util.spec_from_file_location("packet060a_cache_helpers", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load Packet 060A cache helpers")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clean_manifest(project_root: Path, dataset: str) -> dict[str, object]:
    from robust_mm.data.corruption_manifest import validate_condition_manifest

    path = project_root / f"manifests/corruption_manifests/{dataset}/{dataset}__train__clean__seed-42.json"
    payload = json.loads(path.read_text("utf-8"))
    validate_condition_manifest(payload)
    return payload


def _processed_rows(project_root: Path, dataset: str) -> dict[str, dict[str, object]]:
    import pyarrow.parquet as pq

    table = pq.read_table(project_root / f"data/processed/{dataset}/metadata.parquet")
    columns = table.to_pydict()
    rows: dict[str, dict[str, object]] = {}
    for index in range(table.num_rows):
        row = {name: columns[name][index] for name in columns}
        sample_id = str(row["sample_id"])
        if sample_id in rows:
            raise ValueError(f"duplicate {dataset} processed sample: {sample_id}")
        rows[sample_id] = row
    return rows


def _ordered_ids(clean_manifest: Mapping[str, object]) -> tuple[str, ...]:
    ids = tuple(str(row["sample_id"]) for row in clean_manifest["rows"])
    if len(ids) != len(set(ids)):
        raise ValueError("clean manifest contains duplicate ordered IDs")
    return ids


def _stage_raw_images(
    project_root: Path,
    dataset: str,
    rows: Mapping[str, Mapping[str, object]],
    ordered_ids: Sequence[str],
    status_path: Path,
) -> tuple[Path, dict[str, object]]:
    source_root = project_root / str(DATASETS[dataset]["raw_relative"])
    local_root = LOCAL_ROOT / "raw" / dataset
    if dataset == "fashion":
        local_root = local_root / "archive"
    started = time.time()
    copied = reused = 0
    total_bytes = 0
    for index, sample_id in enumerate(ordered_ids, start=1):
        row = rows[sample_id]
        relative = Path(*PurePosixPath(str(row["image_relpath"])).parts)
        source = source_root / relative
        destination = local_root / relative
        if not source.is_file():
            raise FileNotFoundError(f"authoritative raw image is missing: {source}")
        source_size = source.stat().st_size
        if destination.is_file() and destination.stat().st_size == source_size:
            reused += 1
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
            shutil.copyfile(source, temporary)
            if temporary.stat().st_size != source_size:
                raise ValueError(f"staged raw image size differs: {source}")
            os.replace(temporary, destination)
            copied += 1
        total_bytes += source_size
        if index == 1 or index % 1000 == 0 or index == len(ordered_ids):
            atomic_json(
                status_path,
                {
                    "status": "STAGING_RAW_INPUTS",
                    "dataset": dataset,
                    "samples_staged": index,
                    "samples_total": len(ordered_ids),
                    "copied": copied,
                    "reused": reused,
                    "started_at_unix": started,
                    "updated_at_unix": time.time(),
                    "safety": SAFETY_CONTRACT,
                },
            )
            print(f"PACKET062B STAGE dataset={dataset} samples={index}/{len(ordered_ids)} copied={copied} reused={reused}", flush=True)
    if str(local_root.resolve()).startswith("/content/drive/"):
        raise ValueError("Packet 062B encoding root must be local /content storage")
    return local_root, {
        "source_root": str(source_root),
        "local_root": str(local_root),
        "samples": len(ordered_ids),
        "bytes": total_bytes,
        "copied": copied,
        "reused": reused,
        "elapsed_seconds": time.time() - started,
    }


def _samples(
    project_root: Path,
    dataset: str,
    raw_root: Path,
    rows: Mapping[str, Mapping[str, object]],
    ordered_ids: Sequence[str],
):
    from robust_mm.data.schema import AvailabilityMask, MultimodalSample, TaskTargetKind

    projection: tuple[int, ...] | None = None
    if dataset == "mmimdb":
        label_map = json.loads((project_root / "data/processed/mmimdb/label_map.json").read_text("utf-8"))
        projection = tuple(int(value) for value in label_map["historical_gmu_modeling_projection"]["raw_indices"])
        if len(projection) != 23 or len(set(projection)) != 23:
            raise ValueError("MM-IMDb modelling projection differs")
    output = []
    for sample_id in ordered_ids:
        row = rows[sample_id]
        if str(row["split"]) != "train" or row.get("image_available") is not True or row.get("text_available") is not True:
            raise ValueError(f"{dataset} train/modality contract differs: {sample_id}")
        image_path = raw_root / Path(*PurePosixPath(str(row["image_relpath"])).parts)
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        if dataset == "fashion":
            target = int(row["label_index"])
            target_kind = TaskTargetKind.MULTICLASS
        else:
            raw_target = row["target_vector"]
            if not isinstance(raw_target, list) or len(raw_target) != 27 or projection is None:
                raise ValueError(f"MM-IMDb target contract differs: {sample_id}")
            target = tuple(int(raw_target[index]) for index in projection)
            if len(target) != 23 or any(value not in (0, 1) for value in target):
                raise ValueError(f"MM-IMDb projected target differs: {sample_id}")
            target_kind = TaskTargetKind.MULTILABEL
        output.append(
            MultimodalSample(
                sample_id=sample_id,
                image_path=image_path,
                text=str(row["text"]),
                target=target,
                dataset=dataset,
                target_kind=target_kind,
                availability=AvailabilityMask(True, True),
                provenance={"split": "train", "target_source": DATASETS[dataset]["target_source"]},
            )
        )
    if tuple(item.sample_id for item in output) != tuple(ordered_ids):
        raise ValueError(f"{dataset} sample order differs")
    return tuple(output)


def _manifest_identity(dataset: str):
    from robust_mm.data.corruption_manifest import DatasetManifestIdentity
    if dataset == "fashion":
        from robust_mm.data.fashion import CANONICAL_FASHION_SPLIT_IDENTITY
        digest = CANONICAL_FASHION_SPLIT_IDENTITY.manifest_sha256
        return DatasetManifestIdentity(dataset, digest, digest)
    from robust_mm.data.mmimdb import CANONICAL_MMIMDB_SPLIT_IDENTITY
    digest = CANONICAL_MMIMDB_SPLIT_IDENTITY.manifest_sha256
    return DatasetManifestIdentity(dataset, digest, digest)


def _build_manifests(samples: Sequence[object], dataset: str, output_root: Path):
    from robust_mm.data.conflict import ConflictSource
    from robust_mm.data.corruption_manifest import build_condition_manifest, get_condition_definitions, validate_condition_manifest, write_condition_manifest

    definitions = {item.condition_id: item for item in get_condition_definitions("training")}
    sources = tuple(ConflictSource(sample=sample, base_split="train") for sample in samples)
    manifests: dict[tuple[int, str], dict[str, object]] = {}
    records: dict[tuple[int, str], dict[str, object]] = {}
    for spec in (row for row in required_cache_specs() if row.dataset == dataset):
        key = (spec.seed, spec.condition_id)
        if key in manifests:
            continue
        manifest = build_condition_manifest(sources=sources, identity=_manifest_identity(dataset), condition=definitions[spec.condition_id], global_seed=spec.seed)
        fingerprint = validate_condition_manifest(manifest)
        path = output_root / "condition_manifests" / dataset / f"seed-{spec.seed}" / f"{dataset}__train__{spec.condition_id}__seed-{spec.seed}.json"
        written = write_condition_manifest(manifest, path)
        manifests[key] = manifest
        records[key] = {"path": str(path), "file_sha256": written.file_sha256, "corruption_fingerprint_sha256": fingerprint}
    return manifests, records


def _expected_key(base, dataset: str, manifest: Mapping[str, object], modality: str):
    from robust_mm.data.corruption_manifest import validate_condition_manifest
    from robust_mm.encoders.cache import EmbeddingCacheKey

    proxy = base._encoder_proxy(modality)
    return EmbeddingCacheKey(
        dataset=dataset,
        split="train",
        sample_manifest_sha256=str(manifest["split_identity_sha256"]),
        encoder_id=proxy.encoder_id,
        encoder_version=proxy.encoder_version,
        preprocessing_fingerprint=proxy.preprocessing_fingerprint,
        corruption_fingerprint=validate_condition_manifest(manifest),
        dtype="float32",
        representation_kind=f"{modality}_{proxy.representation_kind}",
    )


def _producer_clean_keys(project_root: Path, dataset: str) -> dict[str, str]:
    path = project_root / "results/final_seed_producers/final_seed_adaptive_feature_producers.json"
    if sha256_file(path) != FINAL_SEED_PRODUCER_MANIFEST_SHA256:
        raise ValueError("Packet 059B producer manifest SHA-256 differs")
    payload = json.loads(path.read_text("utf-8"))
    rows = [row for row in payload["producers"] if row["dataset_id"] == dataset]
    keys = {modality: {row["cache_identity"]["train"] for row in rows if row["modality"] == modality} for modality in ("image", "text")}
    if any(len(values) != 1 for values in keys.values()):
        raise ValueError(f"Packet 059B {dataset} clean-cache identities differ")
    return {modality: next(iter(values)) for modality, values in keys.items()}


def _stage_clean_caches(base, project_root: Path, local_project: Path, dataset: str, clean_manifest: Mapping[str, object], ordered_ids: tuple[str, ...]):
    authoritative = _producer_clean_keys(project_root, dataset)
    evidence: dict[str, object] = {}
    for modality, dimension in (("image", 2048), ("text", 768)):
        key = _expected_key(base, dataset, clean_manifest, modality)
        if key.digest != authoritative[modality]:
            raise ValueError(f"{dataset} {modality} clean cache differs from Packet 059B")
        source = project_root / f"cache/embeddings/{dataset}" / key.digest
        _, source_evidence = base._validate_cache(source, key, ordered_ids, dimension)
        if source_evidence["pending_shards"] != 0:
            raise ValueError(f"{dataset} {modality} clean cache is incomplete")
        destination = local_project / f"cache/embeddings/{dataset}" / key.digest
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, destination)
        _, local_evidence = base._validate_cache(destination, key, ordered_ids, dimension)
        if local_evidence["pending_shards"] != 0:
            raise ValueError(f"local {dataset} {modality} clean cache is incomplete")
        evidence[modality] = {"cache_key": key.digest, "persistent_manifest_sha256": source_evidence["manifest_sha256"], "local_manifest_sha256": local_evidence["manifest_sha256"]}
    return evidence


def _promote_incremental_shard(
    base,
    local_cache,
    persistent_dir: Path,
    expected_key,
    ordered_ids: tuple[str, ...],
    dimension: int,
    *,
    required_index: int,
) -> tuple[object, dict[str, object]]:
    """Durably promote exactly one newly appended local shard.

    Packet 060A's full-cache promotion helper intentionally assumes that every
    persistent pending shard is already present locally.  Packet 062B mirrors
    each shard immediately, so it must validate and copy only the shard that
    has just become available.  Already committed matching shards are treated
    idempotently; missing or contradictory local metadata fails before any
    persistent mutation.
    """

    import torch
    from robust_mm.encoders.cache import (
        append_embedding_shard,
        completed_shards,
        shard_plans,
        validate_cache_metadata,
    )

    if type(required_index) is not int:
        raise TypeError("required_index must be an integer")
    plans = shard_plans(local_cache)
    if required_index < 0 or required_index >= len(plans):
        raise ValueError(f"required_index is outside the cache plan: {required_index}")
    local_records = {
        record.index: record for record in completed_shards(local_cache)
    }
    if required_index not in local_records:
        raise ValueError(f"local shard record {required_index} is unavailable")
    local_record = local_records[required_index]
    validated_local, _ = base._validate_cache(
        local_cache.cache_dir, expected_key, ordered_ids, dimension
    )

    if not persistent_dir.exists():
        return base._promote_cache(
            validated_local,
            persistent_dir,
            expected_key,
            ordered_ids,
            dimension,
        )

    persistent = validate_cache_metadata(persistent_dir, expected_key, ordered_ids)
    persistent_records = {
        record.index: record for record in completed_shards(persistent)
    }
    if required_index in persistent_records:
        if persistent_records[required_index].to_dict() != local_record.to_dict():
            raise ValueError(
                f"persistent shard {required_index} contradicts the local record"
            )
        return base._validate_cache(
            persistent_dir, expected_key, ordered_ids, dimension
        )

    payload = torch.load(
        validated_local.shards_dir / local_record.file_name,
        map_location="cpu",
        weights_only=True,
    )
    append_embedding_shard(
        persistent,
        shard_index=required_index,
        sample_ids=plans[required_index].sample_ids,
        embeddings=payload["embeddings"],
        availability_mask=payload["availability_mask"],
    )
    return base._validate_cache(
        persistent_dir, expected_key, ordered_ids, dimension
    )


def _inventory_row(base, project_root: Path, spec: CacheSpec, manifest: Mapping[str, object], ordered_ids: tuple[str, ...]) -> dict[str, object]:
    key = _expected_key(base, spec.dataset, manifest, spec.modality)
    cache_dir = project_root / f"cache/embeddings/{spec.dataset}" / key.digest
    expected_shards = int(DATASETS[spec.dataset]["expected_shards"])
    if not cache_dir.exists():
        return {**spec._asdict(), "cache_key": key.digest, "state": "MISSING", "completed_shards": 0, "committed_samples": 0, "expected_shards": expected_shards, "persistent_path": str(cache_dir)}
    try:
        _, evidence = base._validate_cache(cache_dir, key, ordered_ids, spec.dimension)
        completed = int(evidence["completed_shards"])
        state = base.classify_inventory(True, True, completed, expected_shards)
        return {**spec._asdict(), **evidence, "state": state, "expected_shards": expected_shards, "persistent_path": str(cache_dir)}
    except Exception as error:
        return {**spec._asdict(), "cache_key": key.digest, "state": "CONFLICTING_INVALID", "expected_shards": expected_shards, "persistent_path": str(cache_dir), "error": repr(error)}


def _role_contract(project_root: Path, dataset: str, ordered_ids: tuple[str, ...]) -> dict[str, object]:
    from robust_mm.training.roles import load_training_role_manifest

    contract = DATASETS[dataset]
    path = project_root / str(contract["role_manifest"])
    expected_sha = str(contract["role_manifest_sha256"])
    if sha256_file(path) != expected_sha:
        raise ValueError(f"{dataset} role-manifest SHA-256 differs")
    manifest = load_training_role_manifest(path, expected_sha256=expected_sha)
    if dict(manifest.role_counts) != contract["role_counts"]:
        raise ValueError(f"{dataset} role counts differ")
    membership = {assignment.sample_id for assignment in manifest.assignments}
    if membership != set(ordered_ids) or len(manifest.assignments) != len(ordered_ids):
        raise ValueError(f"{dataset} role membership differs from train population")
    return {"path": str(path), "sha256": expected_sha, "counts": contract["role_counts"]}


def _source_contract(project_root: Path) -> dict[str, object]:
    source_path = project_root / "results/scientific_audit/packet062b_benchmark_preflight/packet062b_production_source_manifest.json"
    schema_path = project_root / "results/scientific_audit/packet062b_schema_contract_v1.json"
    source = verify_source_manifest(source_path, project_root)
    schema_sha = sha256_file(schema_path)
    if schema_sha != SCHEMA_CONTRACT_SHA256:
        raise ValueError(f"Packet 062B schema contract SHA-256 differs: {schema_sha}")
    return {"source_manifest": source, "schema_contract": {"path": str(schema_path), "sha256": schema_sha}}


def execute(project_root: Path, *, preflight_only: bool = False) -> dict[str, object]:
    project_root = project_root.expanduser().resolve()
    if not project_root.is_dir():
        raise FileNotFoundError(project_root)
    sys.path.insert(0, str(project_root / "src"))
    output_root = _output_root(project_root)
    output_root.mkdir(parents=True, exist_ok=True)
    environment = verify_environment(runtime_record())
    source_contract = _source_contract(project_root)
    base = _base_module(project_root)
    local_project = LOCAL_ROOT / "project"
    status_path = output_root / "packet062b_cache_status.json"
    ledger_path = output_root / "packet062b_cache_ledger.json"
    ledger: dict[str, object] = {
        "schema": {"name": "packet062b_cache_ledger", "version": 1},
        "authority": AUTHORITY,
        "status": "PREFLIGHT" if preflight_only else "RUNNING",
        "started_at_unix": time.time(),
        "environment": environment,
        "source_contract": source_contract,
        "safety": SAFETY_CONTRACT,
        "completed": [],
    }
    if ledger_path.is_file() and not preflight_only:
        previous = json.loads(ledger_path.read_text("utf-8"))
        ledger["started_at_unix"] = previous.get("started_at_unix", time.time())
        ledger["completed"] = previous.get("completed", [])
    atomic_json(ledger_path, ledger)

    dataset_state: dict[str, dict[str, object]] = {}
    all_inventory: list[dict[str, object]] = []
    for dataset in DATASETS:
        clean_manifest = _clean_manifest(project_root, dataset)
        ordered_ids = _ordered_ids(clean_manifest)
        if len(ordered_ids) != DATASETS[dataset]["expected_samples"]:
            raise ValueError(f"{dataset} train sample count differs: {len(ordered_ids)}")
        rows = _processed_rows(project_root, dataset)
        if not set(ordered_ids).issubset(rows):
            raise ValueError(f"{dataset} processed population is missing train IDs")
        if preflight_only:
            raw_root = project_root / str(DATASETS[dataset]["raw_relative"])
            staging = {"mode": "not_performed_in_preflight", "source_root": str(raw_root)}
        else:
            raw_root, staging = _stage_raw_images(project_root, dataset, rows, ordered_ids, status_path)
        samples = _samples(project_root, dataset, raw_root, rows, ordered_ids)
        manifests, manifest_records = _build_manifests(samples, dataset, output_root)
        role = _role_contract(project_root, dataset, ordered_ids)
        clean_evidence = None if preflight_only else _stage_clean_caches(base, project_root, local_project, dataset, clean_manifest, ordered_ids)
        inventory = [
            _inventory_row(base, project_root, spec, manifests[(spec.seed, spec.condition_id)], ordered_ids)
            for spec in required_cache_specs() if spec.dataset == dataset
        ]
        if any(row["state"] == "CONFLICTING_INVALID" for row in inventory):
            raise ValueError(f"Packet 062B conflicting/invalid {dataset} cache detected")
        all_inventory.extend(inventory)
        dataset_state[dataset] = {
            "clean_manifest": clean_manifest,
            "ordered_ids": ordered_ids,
            "samples": samples,
            "manifests": manifests,
            "manifest_records": manifest_records,
            "role_contract": role,
            "clean_caches": clean_evidence,
            "staging": staging,
        }

    inventory_counts = {state: sum(row["state"] == state for row in all_inventory) for state in ("COMPLETE_COMPATIBLE", "PARTIAL_COMPATIBLE", "MISSING", "CONFLICTING_INVALID")}
    preflight = {
        "schema": {"name": "packet062b_cache_preflight", "version": 1},
        "authority": AUTHORITY,
        "environment": environment,
        "source_contract": source_contract,
        "matrix_expected": 60,
        "inventory_counts": inventory_counts,
        "inventory": all_inventory,
        "safety": SAFETY_CONTRACT,
    }
    preflight_path = output_root / "packet062b_cache_preflight.json"
    preflight_sha = atomic_json(preflight_path, preflight)
    print("PACKET062B INVENTORY " + " ".join(f"{key}={value}" for key, value in inventory_counts.items()), flush=True)
    if preflight_only:
        return {"status": "PREFLIGHT_PASS", "path": str(preflight_path), "sha256": preflight_sha, "inventory_counts": inventory_counts}

    from robust_mm.config.paths import resolve_paths
    from robust_mm.encoders.extract import extract_multimodal_embeddings
    from robust_mm.encoders.image_encoder import FrozenResNet50Encoder
    from robust_mm.encoders.text_encoder import FrozenDistilBertEncoder
    import torch

    local_paths = resolve_paths(local_project)
    current_pair: tuple[str, str] | None = None
    actual_encoder = None
    for spec in execution_order():
        state = dataset_state[spec.dataset]
        manifests = state["manifests"]
        manifest = manifests[(spec.seed, spec.condition_id)]
        ordered_ids = state["ordered_ids"]
        key = _expected_key(base, spec.dataset, manifest, spec.modality)
        persistent_dir = project_root / f"cache/embeddings/{spec.dataset}" / key.digest
        inventory_now = _inventory_row(base, project_root, spec, manifest, ordered_ids)
        if inventory_now["state"] == "COMPLETE_COMPATIBLE":
            print(f"PACKET062B SKIP dataset={spec.dataset} seed={spec.seed} modality={spec.modality} condition={spec.condition_id} key={key.digest}", flush=True)
            continue
        if inventory_now["state"] == "CONFLICTING_INVALID":
            raise ValueError(f"cache became conflicting during production: {inventory_now}")
        pair = (spec.dataset, spec.modality)
        if pair != current_pair:
            del actual_encoder
            actual_encoder = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            actual_encoder = FrozenResNet50Encoder().to("cuda").eval() if spec.modality == "image" else FrozenDistilBertEncoder().to("cuda").eval()
            current_pair = pair
        image_encoder = actual_encoder if spec.modality == "image" else base._encoder_proxy("image")
        text_encoder = actual_encoder if spec.modality == "text" else base._encoder_proxy("text")
        local_cache_dir = local_project / f"cache/embeddings/{spec.dataset}" / key.digest
        if persistent_dir.is_dir() and not local_cache_dir.exists():
            base._copy_partial_to_local(persistent_dir, local_cache_dir)
        started = time.time()
        ledger["current"] = {**spec._asdict(), "cache_key": key.digest, "started_at_unix": started, "persistent_state_before_start": inventory_now["state"]}
        atomic_json(ledger_path, ledger)
        atomic_json(status_path, {"status": "ENCODING", "completed": len(ledger["completed"]), "expected": 60, "current": ledger["current"], "safety": SAFETY_CONTRACT, "updated_at_unix": time.time()})
        print(f"PACKET062B START dataset={spec.dataset} seed={spec.seed} modality={spec.modality} condition={spec.condition_id} severity={spec.severity:.2f} batch={spec.batch_size} key={key.digest}", flush=True)
        result = extract_multimodal_embeddings(
            paths=local_paths,
            samples=state["samples"],
            condition_manifest=manifest,
            supporting_manifests={"clean": state["clean_manifest"], spec.condition_id: manifest},
            image_encoder=image_encoder,
            text_encoder=text_encoder,
            shard_size=SHARD_SIZE,
            batch_size=spec.batch_size,
            dtype="float32",
        )
        raw_cache = result.image_cache if spec.modality == "image" else result.text_cache
        if raw_cache.key.digest != key.digest:
            raise ValueError("generated Packet 062B cache key differs")
        _, local_evidence = base._validate_cache(raw_cache.cache_dir, key, ordered_ids, spec.dimension)
        expected_samples = int(DATASETS[spec.dataset]["expected_samples"])
        if local_evidence["pending_shards"] != 0 or local_evidence["committed_samples"] != expected_samples:
            raise ValueError("local Packet 062B cache is incomplete")
        _, persistent_evidence = base._promote_cache(raw_cache, persistent_dir, key, ordered_ids, spec.dimension)
        if persistent_evidence["pending_shards"] != 0 or persistent_evidence["committed_samples"] != expected_samples:
            raise ValueError("persistent Packet 062B cache is incomplete")
        record = {
            **spec._asdict(),
            **persistent_evidence,
            "state": "COMPLETE_COMPATIBLE",
            "condition_manifest_file_sha256": state["manifest_records"][(spec.seed, spec.condition_id)]["file_sha256"],
            "corruption_fingerprint_sha256": state["manifest_records"][(spec.seed, spec.condition_id)]["corruption_fingerprint_sha256"],
            "elapsed_seconds": time.time() - started,
            "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
            "raw_drive_reads_in_encoding_loop": False,
        }
        ledger["completed"] = [row for row in ledger["completed"] if row.get("cache_key") != key.digest] + [record]
        ledger["current"] = None
        ledger["last_completed"] = record
        atomic_json(ledger_path, ledger)
        print(f"PACKET062B COMPLETE dataset={spec.dataset} seed={spec.seed} modality={spec.modality} condition={spec.condition_id} shards={persistent_evidence['completed_shards']}/{DATASETS[spec.dataset]['expected_shards']} samples={persistent_evidence['committed_samples']}/{expected_samples}", flush=True)
        if raw_cache.cache_dir != persistent_dir:
            shutil.rmtree(raw_cache.cache_dir)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del actual_encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    final_rows = []
    for spec in required_cache_specs():
        state = dataset_state[spec.dataset]
        row = _inventory_row(base, project_root, spec, state["manifests"][(spec.seed, spec.condition_id)], state["ordered_ids"])
        if row["state"] != "COMPLETE_COMPATIBLE" or row["pending_shards"] != 0 or row["committed_samples"] != DATASETS[spec.dataset]["expected_samples"]:
            raise ValueError(f"final Packet 062B cache audit failed: {row}")
        final_rows.append(row)
    duplicate = len(final_rows) - len({row["cache_key"] for row in final_rows})
    gate = {"expected": 60, "valid": len(final_rows), "missing": 0, "invalid": 0, "duplicate": duplicate}
    require_cache_exit_gate(gate)
    resource_manifest: dict[str, object] = {
        "schema": {"name": "packet062b_training_resources", "version": 1},
        "authority": AUTHORITY,
        "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "schema_contract_sha256": SCHEMA_CONTRACT_SHA256,
        "final_seeds": list(FINAL_SEEDS),
        "new_cache_gate": gate,
        "new_caches": final_rows,
        "n24news_reuse": {"new_caches_required": 0, "source": "Packet 060A frozen training-resource manifest"},
        "dataset_staging": {dataset: state["staging"] for dataset, state in dataset_state.items()},
        "role_contracts": {dataset: state["role_contract"] for dataset, state in dataset_state.items()},
        "safety": SAFETY_CONTRACT,
    }
    resource_manifest["resource_identity_sha256"] = canonical_sha256(resource_manifest)
    manifest_path = output_root / "packet062b_training_resource_manifest.json"
    manifest_sha = atomic_json(manifest_path, resource_manifest)
    ledger["status"] = "COMPLETE"
    ledger["completed_at_unix"] = time.time()
    ledger["resource_manifest"] = {"path": str(manifest_path), "sha256": manifest_sha}
    atomic_json(ledger_path, ledger)
    final = {"status": "COMPLETE", "gate": gate, "resource_manifest": str(manifest_path), "resource_manifest_sha256": manifest_sha, "safety": SAFETY_CONTRACT}
    atomic_json(status_path, final)
    print("PACKET062B_CACHE_PRODUCTION_COMPLETE " + json.dumps(final, sort_keys=True), flush=True)
    return final


def status(project_root: Path) -> dict[str, object]:
    root = _output_root(project_root.expanduser().resolve())
    output: dict[str, object] = {}
    for name in ("packet062b_cache_status.json", "packet062b_cache_ledger.json"):
        path = root / name
        output[name] = json.loads(path.read_text("utf-8")) if path.is_file() else None
    for name in ("packet062b_cache_production.pid", "packet062b_cache_production.exit"):
        path = root / name
        output[name] = path.read_text("utf-8").strip() if path.is_file() else None
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        print(json.dumps(status(args.project_root), indent=2, sort_keys=True))
        return 0
    print(json.dumps(execute(args.project_root, preflight_only=args.preflight_only), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
