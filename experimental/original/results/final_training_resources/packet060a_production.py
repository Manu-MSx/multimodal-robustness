"""Packet 060A final-seed N24News robust-mixed training resources.

The runner is deliberately separate from Packet 061.  It creates only the
canonical TRAIN corruption caches needed by the five frozen final seeds.  Raw
inputs are staged under ``/content`` and every completed cache is validated
locally before an atomic/preserving promotion to the Drive project.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import sys
import time
from typing import Mapping, NamedTuple, Sequence
from uuid import uuid4
import zipfile


AUTHORITY = "PACKET_060A_final_n24news_robust_mixed_training_resources"
AUTHORITY_VERSION = 1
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
EXPECTED_TRAIN_COUNT = 49_047
EXPECTED_SPLIT_COUNTS = {"train": 49_047, "validation": 6_092, "test": 6_096}
EXPECTED_SHARDS = 48
SHARD_SIZE = 1024
IMAGE_BATCH = 384
TEXT_BATCH = 64
PACKET060_MATRIX_SHA256 = "c69bc3bdd4e429fce21a8ee9230a2ed90fbd8b342257d42f271816b1a91ba03d"
PACKET060_FREEZE_SHA256 = "011247b55f012e6cd1da30a4c4d9850a0b4ce5690a76678ed186e9d41fbc83b9"
BENCHMARK_SHA256 = "70a5cc24f0c5fce5e5b89be2ad75eb1c682c84ddd9d52c3fa66026f933c57d05"
ARCHIVE_SHA256 = "c9552da788ae81d901fb3dd91fdba6f75a750573584279c470a4b73b55e222cb"
ARCHIVE_BYTES = 7_000_660_656
POPULATION_FILES = 61_243
POPULATION_BYTES = 7_694_364_128
ROLE_MANIFEST_SHA256 = "646537075b7c244e15a7c6b7ce013cac89352882eadadb906168a6c555939e93"
ROLE_COUNTS = {"head_fit": 34_333, "temperature_fit": 4_905, "gate_fit": 9_809}
FINAL_SEED_PRODUCER_MANIFEST_SHA256 = "5c8313111497013fc67b238e0451ae3da93e5e701c4cb67c5a27eab410e5ee59"
LOCAL_ROOT = Path("/content/packet060a-production")
BENCHMARK_LOCAL_RAW = Path("/content/packet060a-t4-local-staging-benchmark/archive")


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
    for seed in FINAL_SEEDS:
        for condition_id, severity in IMAGE_CONDITIONS:
            rows.append(
                CacheSpec(
                    "n24news",
                    "train",
                    seed,
                    "image",
                    condition_id,
                    "gaussian_noise",
                    severity,
                    2048,
                    IMAGE_BATCH,
                )
            )
        for condition_id, severity in TEXT_CONDITIONS:
            rows.append(
                CacheSpec(
                    "n24news",
                    "train",
                    seed,
                    "text",
                    condition_id,
                    "token_deletion",
                    severity,
                    768,
                    TEXT_BATCH,
                )
            )
    return tuple(rows)


def execution_order() -> tuple[CacheSpec, ...]:
    rows = required_cache_specs()
    return tuple(row for row in rows if row.modality == "image") + tuple(
        row for row in rows if row.modality == "text"
    )


def require_final_seed(seed: int) -> int:
    if seed not in FINAL_SEEDS or seed in DEVELOPMENT_SEEDS:
        raise ValueError(f"final seed must be one of {FINAL_SEEDS}; found {seed}")
    return seed


def require_same_seed_plan(
    adaptive_seed: int,
    comparator_seed: int,
    adaptive_plan_sha256: str,
    comparator_plan_sha256: str,
) -> bool:
    require_final_seed(adaptive_seed)
    require_final_seed(comparator_seed)
    if adaptive_seed != comparator_seed:
        raise ValueError("Adaptive and comparator must use the same final seed")
    if adaptive_plan_sha256 != comparator_plan_sha256:
        raise ValueError("Adaptive and comparator must use the same resource plan")
    return True


def classify_inventory(
    exists: bool, compatible: bool, completed_shards: int, expected_shards: int
) -> str:
    if not exists:
        return "MISSING"
    if not compatible or completed_shards < 0 or completed_shards > expected_shards:
        return "CONFLICTING_INVALID"
    if completed_shards == expected_shards:
        return "COMPLETE_COMPATIBLE"
    return "PARTIAL_COMPATIBLE"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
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


def verify_packet060_immutability(
    matrix_path: Path, freeze_path: Path, expected: Mapping[str, str] | None = None
) -> dict[str, object]:
    expected = dict(
        expected
        or {
            "matrix": PACKET060_MATRIX_SHA256,
            "freeze": PACKET060_FREEZE_SHA256,
        }
    )
    observed = {"matrix": sha256_file(matrix_path), "freeze": sha256_file(freeze_path)}
    if observed["matrix"] != expected["matrix"]:
        raise ValueError("Packet 060 matrix SHA-256 differs from the frozen identity")
    if observed["freeze"] != expected["freeze"]:
        raise ValueError("Packet 060 freeze SHA-256 differs from the frozen identity")
    return {"expected": expected, "observed": observed, "unchanged": True}


def require_exit_gate(summary: Mapping[str, object]) -> bool:
    exact = {
        "expected": 30,
        "valid": 30,
        "missing": 0,
        "duplicate": 0,
        "invalid": 0,
        "development_fallback": 0,
        "plans_expected": 5,
        "plans_valid": 5,
        "held_out_test_accessed": False,
        "packet061_executed": False,
    }
    if any(summary.get(key) != value for key, value in exact.items()):
        raise ValueError("Packet 060A exit gate is not satisfied")
    return True


def _project_root(value: str | Path) -> Path:
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"project root is missing: {root}")
    return root


def _output_root(project_root: Path) -> Path:
    return project_root / "results" / "final_training_resources"


def _runtime_record() -> dict[str, object]:
    record: dict[str, object] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pid": os.getpid(),
    }
    try:
        import torch

        record.update(
            {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "cuda_available": torch.cuda.is_available(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "gpu_vram_bytes": int(torch.cuda.get_device_properties(0).total_memory)
                if torch.cuda.is_available()
                else 0,
            }
        )
    except Exception as error:  # pragma: no cover - runtime diagnostic only
        record["torch_error"] = repr(error)
    usage = shutil.disk_usage("/content" if Path("/content").is_dir() else Path.cwd())
    record["runtime_disk_free_bytes"] = usage.free
    return record


def _validate_benchmark(project_root: Path) -> dict[str, object]:
    path = (
        project_root
        / "results"
        / "benchmarks"
        / "packet060a_t4_local_staging"
        / "benchmark_report.json"
    )
    observed = sha256_file(path)
    if observed != BENCHMARK_SHA256:
        raise ValueError(f"Packet 060A benchmark SHA-256 differs: {observed}")
    payload = json.loads(path.read_text("utf-8"))
    if payload.get("status") != "PASS" or payload.get("scientific_equivalence", {}).get(
        "status"
    ) != "PASS":
        raise ValueError("Packet 060A benchmark did not pass")
    if payload.get("scope") != {
        "held_out_test_accessed": False,
        "packet061_started": False,
        "production_started": False,
    }:
        raise ValueError("Packet 060A benchmark scope differs")
    return {"path": path.relative_to(project_root).as_posix(), "sha256": observed}


def _population_totals(root: Path) -> tuple[int, int]:
    count = 0
    total = 0
    for path in root.rglob("*"):
        if path.is_file():
            count += 1
            total += path.stat().st_size
    return count, total


def _validate_local_population(root: Path) -> dict[str, object]:
    if not (root / "news" / "nytimes.json").is_file():
        raise FileNotFoundError(f"N24News local extraction is incomplete: {root}")
    count, size = _population_totals(root)
    if count != POPULATION_FILES or size != POPULATION_BYTES:
        raise ValueError(
            f"N24News local population differs: files={count}, bytes={size}"
        )
    if str(root.resolve()).startswith("/content/drive/"):
        raise ValueError("raw N24News encoding root must not be on Drive")
    return {"root": str(root.resolve()), "files": count, "bytes": size, "valid": True}


def stage_n24news(project_root: Path, local_root: Path = LOCAL_ROOT) -> dict[str, object]:
    started = time.perf_counter()
    if BENCHMARK_LOCAL_RAW.is_dir():
        population = _validate_local_population(BENCHMARK_LOCAL_RAW)
        population.update(
            {
                "staging_mode": "verified_benchmark_staging_reuse",
                "archive_sha256": ARCHIVE_SHA256,
                "archive_bytes": ARCHIVE_BYTES,
                "elapsed_seconds": time.perf_counter() - started,
            }
        )
        return population

    source = project_root / "data" / "raw" / "n24news" / "N24News.zip"
    if source.stat().st_size != ARCHIVE_BYTES or sha256_file(source) != ARCHIVE_SHA256:
        raise ValueError("authoritative N24News archive identity differs")
    local_root.mkdir(parents=True, exist_ok=True)
    local_archive = local_root / "N24News.zip"
    raw_root = local_root / "archive"
    if not local_archive.is_file() or local_archive.stat().st_size != ARCHIVE_BYTES:
        temporary = local_archive.with_suffix(".zip.tmp")
        temporary.unlink(missing_ok=True)
        shutil.copyfile(source, temporary)
        os.replace(temporary, local_archive)
    if sha256_file(local_archive) != ARCHIVE_SHA256:
        raise ValueError("locally staged N24News archive SHA-256 differs")
    if not raw_root.is_dir():
        temporary_extract = local_root / f".archive.{uuid4().hex}.tmp"
        temporary_extract.mkdir()
        try:
            with zipfile.ZipFile(local_archive) as archive:
                archive.extractall(temporary_extract)
            os.replace(temporary_extract, raw_root)
        finally:
            if temporary_extract.exists():
                shutil.rmtree(temporary_extract)
    population = _validate_local_population(raw_root)
    population.update(
        {
            "staging_mode": "drive_archive_to_content",
            "archive_path": str(source),
            "archive_sha256": ARCHIVE_SHA256,
            "archive_bytes": ARCHIVE_BYTES,
            "elapsed_seconds": time.perf_counter() - started,
        }
    )
    return population


def _load_samples(project_root: Path, raw_root: Path):
    import pyarrow.parquet as pq
    from robust_mm.data.n24news import CANONICAL_N24NEWS_IDENTITY
    from robust_mm.data.schema import AvailabilityMask, MultimodalSample, TaskTargetKind

    table = pq.read_table(project_root / "data/processed/n24news/metadata.parquet")
    metadata = table.schema.metadata or {}
    expected_metadata = {
        b"robust_mm.schema": b"n24news_processed_metadata_v1",
        b"robust_mm.dataset": b"n24news",
        b"robust_mm.population_identity_sha256": CANONICAL_N24NEWS_IDENTITY.population_identity_sha256.encode(
            "ascii"
        ),
        b"robust_mm.project_split_identity_sha256": CANONICAL_N24NEWS_IDENTITY.project_split_identity_sha256.encode(
            "ascii"
        ),
        b"robust_mm.label_map_identity_sha256": CANONICAL_N24NEWS_IDENTITY.label_map_identity_sha256.encode(
            "ascii"
        ),
    }
    for key, expected in expected_metadata.items():
        if metadata.get(key) != expected:
            raise ValueError(f"N24News processed metadata identity differs: {key!r}")
    if json.loads(metadata[b"robust_mm.text_preprocessing"]).get("protocol_id") != (
        "n24news_abstract_whitespace_v1"
    ):
        raise ValueError("N24News text preprocessing identity differs")

    frozen: dict[str, tuple[str, str, int, str]] = {}
    with (project_root / "manifests/splits/n24news_project_split.csv").open(
        "r", encoding="utf-8", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            frozen[row["sample_id"]] = (
                row["split"],
                row["category"],
                int(row["label_id"]),
                row["hard_component_id"],
            )
    columns = table.to_pydict()
    split_ids: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    samples = []
    for index in range(table.num_rows):
        row = {name: columns[name][index] for name in columns}
        sample_id = str(row["sample_id"])
        actual = (
            str(row["split"]),
            str(row["category"]),
            int(row["label_id"]),
            str(row["hard_component_id"]),
        )
        if frozen.get(sample_id) != actual:
            raise ValueError(f"N24News frozen split identity differs for {sample_id}")
        split_ids[actual[0]].append(sample_id)
        if actual[0] != "train":
            continue
        image_path = raw_root / Path(*PurePosixPath(str(row["image_relpath"])).parts)
        if not image_path.is_file() or not str(image_path.resolve()).startswith("/content/"):
            raise FileNotFoundError(f"N24News local image is missing: {image_path}")
        samples.append(
            MultimodalSample(
                sample_id=sample_id,
                image_path=image_path,
                text=str(row["text"]),
                target=int(row["label_id"]),
                dataset="n24news",
                target_kind=TaskTargetKind.MULTICLASS,
                availability=AvailabilityMask(image=True, text=True),
                provenance={"split": "train", "target_source": "verified_processed_artifact"},
            )
        )
    counts = {split: len(values) for split, values in split_ids.items()}
    if counts != EXPECTED_SPLIT_COUNTS or len(samples) != EXPECTED_TRAIN_COUNT:
        raise ValueError(f"N24News split counts differ: {counts}")
    if tuple(item.sample_id for item in samples) != tuple(split_ids["train"]):
        raise ValueError("N24News train ordering differs")
    return tuple(samples), {key: tuple(value) for key, value in split_ids.items()}


def _build_manifests(samples: Sequence[object], output_root: Path):
    from robust_mm.data.conflict import ConflictSource
    from robust_mm.data.corruption_manifest import (
        DatasetManifestIdentity,
        build_condition_manifest,
        get_condition_definitions,
        validate_condition_manifest,
        write_condition_manifest,
    )
    from robust_mm.data.n24news import CANONICAL_N24NEWS_IDENTITY

    definitions = {item.condition_id: item for item in get_condition_definitions("training")}
    identity = DatasetManifestIdentity(
        "n24news",
        CANONICAL_N24NEWS_IDENTITY.population_identity_sha256,
        CANONICAL_N24NEWS_IDENTITY.project_split_identity_sha256,
    )
    sources = tuple(ConflictSource(sample=sample, base_split="train") for sample in samples)
    manifests: dict[tuple[int, str], dict[str, object]] = {}
    records: dict[tuple[int, str], dict[str, object]] = {}
    for spec in required_cache_specs():
        key = (spec.seed, spec.condition_id)
        if key in manifests:
            continue
        manifest = build_condition_manifest(
            sources=sources,
            identity=identity,
            condition=definitions[spec.condition_id],
            global_seed=spec.seed,
        )
        fingerprint = validate_condition_manifest(manifest)
        path = (
            output_root
            / "condition_manifests"
            / f"seed-{spec.seed}"
            / f"n24news__train__{spec.condition_id}__seed-{spec.seed}.json"
        )
        written = write_condition_manifest(manifest, path)
        manifests[key] = manifest
        records[key] = {
            "path": path,
            "relative_path": path.relative_to(output_root.parent.parent).as_posix(),
            "file_sha256": written.file_sha256,
            "corruption_fingerprint_sha256": fingerprint,
        }
    return manifests, records


def _clean_manifest(project_root: Path) -> dict[str, object]:
    from robust_mm.data.corruption_manifest import validate_condition_manifest

    path = (
        project_root
        / "manifests/corruption_manifests/n24news/n24news__train__clean__seed-42.json"
    )
    payload = json.loads(path.read_text("utf-8"))
    validate_condition_manifest(payload)
    return payload


class _EncoderProxy:
    def __init__(
        self,
        encoder_id: str,
        encoder_version: str,
        preprocessing_fingerprint: str,
        representation_kind: str,
        output_dimension: int,
    ) -> None:
        self.encoder_id = encoder_id
        self.encoder_version = encoder_version
        self.preprocessing_fingerprint = preprocessing_fingerprint
        self.representation_kind = representation_kind
        self.output_dimension = output_dimension


def _encoder_proxy(modality: str) -> _EncoderProxy:
    if modality == "image":
        import torchvision
        from robust_mm.encoders.image_encoder import (
            RESNET50_ENCODER_ID,
            RESNET50_REPRESENTATION_DIMENSION,
            RESNET50_REPRESENTATION_KIND,
            resnet50_encoder_metadata,
        )

        metadata = resnet50_encoder_metadata()
        return _EncoderProxy(
            RESNET50_ENCODER_ID,
            torchvision.__version__.split("+", 1)[0],
            str(metadata["preprocessing_fingerprint"]),
            RESNET50_REPRESENTATION_KIND,
            RESNET50_REPRESENTATION_DIMENSION,
        )
    import transformers
    from robust_mm.encoders.text_encoder import (
        DISTILBERT_ENCODER_ID,
        DISTILBERT_REPRESENTATION_DIMENSION,
        DISTILBERT_REPRESENTATION_KIND,
        distilbert_tokenization_fingerprint,
    )

    return _EncoderProxy(
        DISTILBERT_ENCODER_ID,
        transformers.__version__,
        distilbert_tokenization_fingerprint(),
        DISTILBERT_REPRESENTATION_KIND,
        DISTILBERT_REPRESENTATION_DIMENSION,
    )


def _expected_key(manifest: Mapping[str, object], modality: str):
    from robust_mm.data.corruption_manifest import validate_condition_manifest
    from robust_mm.encoders.cache import EmbeddingCacheKey

    proxy = _encoder_proxy(modality)
    return EmbeddingCacheKey(
        dataset="n24news",
        split="train",
        sample_manifest_sha256=str(manifest["split_identity_sha256"]),
        encoder_id=proxy.encoder_id,
        encoder_version=proxy.encoder_version,
        preprocessing_fingerprint=proxy.preprocessing_fingerprint,
        corruption_fingerprint=validate_condition_manifest(manifest),
        dtype="float32",
        representation_kind=f"{modality}_{proxy.representation_kind}",
    )


def _producer_clean_keys(project_root: Path) -> dict[str, str]:
    path = project_root / "results/final_seed_producers/final_seed_adaptive_feature_producers.json"
    if sha256_file(path) != FINAL_SEED_PRODUCER_MANIFEST_SHA256:
        raise ValueError("Packet 059B producer manifest SHA-256 differs")
    payload = json.loads(path.read_text("utf-8"))
    rows = [row for row in payload["producers"] if row["dataset_id"] == "n24news"]
    keys: dict[str, set[str]] = {"image": set(), "text": set()}
    for row in rows:
        keys[row["modality"]].add(row["cache_identity"]["train"])
    if any(len(value) != 1 for value in keys.values()):
        raise ValueError("Packet 059B N24News clean-cache identities are inconsistent")
    return {modality: next(iter(values)) for modality, values in keys.items()}


def _validate_cache(cache_dir: Path, key, ordered_ids: tuple[str, ...], dimension: int):
    import torch
    from robust_mm.encoders.cache import (
        completed_shards,
        iter_embedding_shards,
        orphan_shard_files,
        pending_shards,
        validate_cache_metadata,
    )

    cache = validate_cache_metadata(cache_dir, key, ordered_ids)
    records = completed_shards(cache)
    if orphan_shard_files(cache):
        raise ValueError(f"orphan cache shards detected: {cache_dir}")
    committed_samples = 0
    for record, shard in zip(records, iter_embedding_shards(cache), strict=True):
        rows = len(shard.sample_ids)
        if shard.sample_ids != ordered_ids[record.start : record.stop]:
            raise ValueError("cache ordered sample IDs differ")
        if shard.embeddings.shape != (rows, dimension):
            raise ValueError("cache representation shape differs")
        if shard.embeddings.dtype != torch.float32 or not torch.isfinite(
            shard.embeddings
        ).all():
            raise ValueError("cache embeddings are not finite float32")
        if not torch.all(shard.availability_mask):
            raise ValueError("cache availability must be true")
        committed_samples += rows
    if committed_samples != sum(record.sample_count for record in records):
        raise ValueError("cache shard sample count differs")
    return cache, {
        "completed_shards": len(records),
        "pending_shards": len(pending_shards(cache)),
        "committed_samples": committed_samples,
        "manifest_sha256": sha256_file(cache.manifest_path),
        "cache_key": key.digest,
        "path": str(cache_dir),
    }


def _inventory_row(
    project_root: Path,
    spec: CacheSpec,
    manifest: Mapping[str, object],
    ordered_ids: tuple[str, ...],
) -> dict[str, object]:
    key = _expected_key(manifest, spec.modality)
    cache_dir = project_root / "cache/embeddings/n24news" / key.digest
    if not cache_dir.exists():
        return {
            **spec._asdict(),
            "cache_key": key.digest,
            "cache_identity": key.to_dict(),
            "corruption_fingerprint_sha256": key.corruption_fingerprint,
            "state": "MISSING",
            "completed_shards": 0,
            "expected_shards": EXPECTED_SHARDS,
            "persistent_path": cache_dir.relative_to(project_root).as_posix(),
        }
    try:
        _, evidence = _validate_cache(cache_dir, key, ordered_ids, spec.dimension)
        state = classify_inventory(
            True, True, int(evidence["completed_shards"]), EXPECTED_SHARDS
        )
        if int(evidence["committed_samples"]) > EXPECTED_TRAIN_COUNT:
            state = "CONFLICTING_INVALID"
        return {
            **spec._asdict(),
            **evidence,
            "cache_identity": key.to_dict(),
            "corruption_fingerprint_sha256": key.corruption_fingerprint,
            "state": state,
            "expected_shards": EXPECTED_SHARDS,
            "persistent_path": cache_dir.relative_to(project_root).as_posix(),
        }
    except Exception as error:
        return {
            **spec._asdict(),
            "cache_key": key.digest,
            "cache_identity": key.to_dict(),
            "corruption_fingerprint_sha256": key.corruption_fingerprint,
            "state": "CONFLICTING_INVALID",
            "completed_shards": None,
            "expected_shards": EXPECTED_SHARDS,
            "persistent_path": cache_dir.relative_to(project_root).as_posix(),
            "error": repr(error),
        }


def _stage_clean_caches(
    project_root: Path,
    local_project: Path,
    clean_manifest: Mapping[str, object],
    ordered_ids: tuple[str, ...],
) -> dict[str, object]:
    authoritative = _producer_clean_keys(project_root)
    evidence: dict[str, object] = {}
    for modality, dimension in (("image", 2048), ("text", 768)):
        expected_key = _expected_key(clean_manifest, modality)
        if expected_key.digest != authoritative[modality]:
            raise ValueError(f"{modality} clean cache key differs from Packet 059B")
        source = project_root / "cache/embeddings/n24news" / expected_key.digest
        _, source_evidence = _validate_cache(source, expected_key, ordered_ids, dimension)
        if source_evidence["pending_shards"] != 0:
            raise ValueError(f"{modality} clean cache is incomplete")
        destination = local_project / "cache/embeddings/n24news" / expected_key.digest
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, destination)
        _, local_evidence = _validate_cache(
            destination, expected_key, ordered_ids, dimension
        )
        if local_evidence["pending_shards"] != 0:
            raise ValueError(f"local {modality} clean cache is incomplete")
        evidence[modality] = {
            "cache_key": expected_key.digest,
            "persistent_manifest_sha256": source_evidence["manifest_sha256"],
            "local_manifest_sha256": local_evidence["manifest_sha256"],
        }
    return evidence


def _copy_partial_to_local(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)


def _promote_cache(
    local_cache,
    persistent_dir: Path,
    expected_key,
    ordered_ids: tuple[str, ...],
    dimension: int,
) -> tuple[object, dict[str, object]]:
    import torch
    from robust_mm.encoders.cache import (
        append_embedding_shard,
        completed_shards,
        pending_shards,
        shard_plans,
        validate_cache_metadata,
    )

    if not persistent_dir.exists():
        persistent_dir.parent.mkdir(parents=True, exist_ok=True)
        temporary = persistent_dir.with_name(
            f".{persistent_dir.name}.packet060a.{uuid4().hex}.tmp"
        )
        shutil.copytree(local_cache.cache_dir, temporary)
        _validate_cache(temporary, expected_key, ordered_ids, dimension)
        try:
            temporary.rename(persistent_dir)
        except OSError:
            if persistent_dir.is_dir():
                shutil.rmtree(temporary)
            else:
                raise
    else:
        persistent = validate_cache_metadata(persistent_dir, expected_key, ordered_ids)
        missing = {plan.index for plan in pending_shards(persistent)}
        if missing:
            local_records = {record.index: record for record in completed_shards(local_cache)}
            plans = shard_plans(local_cache)
            for index in sorted(missing):
                record = local_records[index]
                payload = torch.load(
                    local_cache.shards_dir / record.file_name,
                    map_location="cpu",
                    weights_only=True,
                )
                append_embedding_shard(
                    persistent,
                    shard_index=index,
                    sample_ids=plans[index].sample_ids,
                    embeddings=payload["embeddings"],
                    availability_mask=payload["availability_mask"],
                )
    return _validate_cache(persistent_dir, expected_key, ordered_ids, dimension)


def _role_contract(project_root: Path) -> dict[str, object]:
    from robust_mm.training.roles import load_training_role_manifest

    path = project_root / "results/runs/role_manifests/n24news_production_roles_v1.json"
    if sha256_file(path) != ROLE_MANIFEST_SHA256:
        raise ValueError("N24News role-manifest SHA-256 differs")
    manifest = load_training_role_manifest(path, expected_sha256=ROLE_MANIFEST_SHA256)
    if dict(manifest.role_counts) != ROLE_COUNTS:
        raise ValueError("N24News role counts differ")
    memberships = {
        role: [item.sample_id for item in manifest.assignments if item.role == role]
        for role in ROLE_COUNTS
    }
    return {
        "path": path.relative_to(project_root).as_posix(),
        "sha256": ROLE_MANIFEST_SHA256,
        "counts": ROLE_COUNTS,
        "membership_sha256": {
            role: canonical_sha256(values) for role, values in memberships.items()
        },
        "memberships": memberships,
    }


def _sampler_contract(seed: int, role_contract: Mapping[str, object]) -> dict[str, object]:
    from robust_mm.training.regimes import TRAINING_REGIME_PROTOCOL, TrainingRegimeSampler

    head_ids = tuple(role_contract["memberships"]["head_fit"])
    sampler = TrainingRegimeSampler(
        dataset_id="n24news",
        regime="robust_mixed_quality",
        run_seed=seed,
        authorized_sample_ids=head_ids,
        authorized_role="head_fit",
    )
    probe = [
        sampler.sample(sample_id, epoch=epoch, base_split="train", role="head_fit").decision_identity_sha256
        for epoch in (1, 2)
        for sample_id in head_ids[:128]
    ]
    return {
        "protocol": TRAINING_REGIME_PROTOCOL,
        "protocol_identity_sha256": sampler.protocol_identity_sha256,
        "decision_replay_probe_sha256": canonical_sha256(probe),
        "run_seed": seed,
        "authorized_role": "head_fit",
    }


def _resource_plan(
    project_root: Path,
    output_root: Path,
    seed: int,
    clean_evidence: Mapping[str, object],
    cache_records: Sequence[Mapping[str, object]],
    role_contract: Mapping[str, object],
) -> tuple[dict[str, object], Path, str]:
    rows = [row for row in cache_records if int(row["seed"]) == seed]
    if len(rows) != 6 or any(row.get("state") != "COMPLETE_COMPATIBLE" for row in rows):
        raise ValueError(f"seed {seed} does not have six valid Packet 060A caches")
    plan: dict[str, object] = {
        "schema": {"name": "n24news-final-robust-mixed-training-plan-v1", "version": 1},
        "authority": AUTHORITY,
        "dataset": "n24news",
        "split": "train",
        "final_seed": seed,
        "corruption_seed": seed,
        "role_contract": {
            key: value for key, value in role_contract.items() if key != "memberships"
        },
        "sampler": _sampler_contract(seed, role_contract),
        "clean_caches": clean_evidence,
        "corrupted_caches": sorted(
            rows, key=lambda row: (str(row["modality"]), float(row["severity"]))
        ),
        "fairness": {
            "adaptive_and_matched_gmu_same_plan_required": True,
            "cross_seed_substitution_forbidden": True,
            "development_seed_fallback_forbidden": True,
        },
        "scope": {
            "training_resources_only": True,
            "held_out_test_accessed": False,
            "packet061_executed": False,
        },
    }
    plan["resource_plan_identity_sha256"] = canonical_sha256(plan)
    path = output_root / "resource_plans" / f"n24news_seed-{seed}.json"
    file_sha = atomic_json(path, plan)
    return plan, path, file_sha


def _finalize(
    project_root: Path,
    output_root: Path,
    runtime_context: Mapping[str, object],
    clean_evidence: Mapping[str, object],
    manifests: Mapping[tuple[int, str], Mapping[str, object]],
    ordered_ids: tuple[str, ...],
    role_contract: Mapping[str, object],
) -> dict[str, object]:
    cache_records = []
    for spec in required_cache_specs():
        row = _inventory_row(
            project_root, spec, manifests[(spec.seed, spec.condition_id)], ordered_ids
        )
        if row["state"] != "COMPLETE_COMPATIBLE":
            raise ValueError(f"final cache audit failed: {row}")
        cache_records.append(row)
    if len({row["cache_key"] for row in cache_records}) != 30:
        raise ValueError("duplicate Packet 060A cache identities detected")

    plans = []
    for seed in FINAL_SEEDS:
        plan, path, file_sha = _resource_plan(
            project_root,
            output_root,
            seed,
            clean_evidence,
            cache_records,
            role_contract,
        )
        plans.append(
            {
                "seed": seed,
                "path": path.relative_to(project_root).as_posix(),
                "file_sha256": file_sha,
                "resource_plan_identity_sha256": plan[
                    "resource_plan_identity_sha256"
                ],
            }
        )
    aggregate: dict[str, object] = {
        "schema": {
            "name": "n24news-final-robust-mixed-training-resources-v1",
            "version": 1,
        },
        "authority": AUTHORITY,
        "final_seeds": list(FINAL_SEEDS),
        "source": runtime_context["staging"],
        "benchmark": runtime_context["benchmark"],
        "packet060_integrity": runtime_context["packet060_integrity"],
        "role_contract": {
            key: value for key, value in role_contract.items() if key != "memberships"
        },
        "cache_counts": {
            "image_expected": 15,
            "image_valid": 15,
            "text_expected": 15,
            "text_valid": 15,
            "total_expected": 30,
            "total_valid": 30,
            "missing": 0,
            "duplicate": 0,
            "invalid": 0,
            "development_fallback": 0,
        },
        "caches": cache_records,
        "resource_plans": plans,
        "fairness": {
            "same_seed_adaptive_gmu_plan_enforceable": "5/5",
            "cross_seed_substitution_rejected": True,
            "development_fallback_rejected": True,
        },
        "safety": {
            "held_out_test_accessed": False,
            "final_adaptive_trained": False,
            "final_gmu_trained": False,
            "packet061_executed": False,
        },
    }
    aggregate["aggregate_identity_sha256"] = canonical_sha256(aggregate)
    aggregate_path = output_root / "n24news_final_robust_mixed_training_resources.json"
    aggregate_sha = atomic_json(aggregate_path, aggregate)
    gate = {
        "expected": 30,
        "valid": 30,
        "missing": 0,
        "duplicate": 0,
        "invalid": 0,
        "development_fallback": 0,
        "plans_expected": 5,
        "plans_valid": 5,
        "held_out_test_accessed": False,
        "packet061_executed": False,
    }
    require_exit_gate(gate)
    post_integrity = verify_packet060_immutability(
        project_root / "configs/experiments/final_matrix.yaml",
        project_root / "research_data/source_manifest/final_experiment_freeze.json",
    )
    audit = {
        "schema": {"name": "packet060a_integrity_audit", "version": 1},
        "status": "PASS",
        "aggregate_manifest_path": aggregate_path.relative_to(project_root).as_posix(),
        "aggregate_manifest_sha256": aggregate_sha,
        "exit_gate": gate,
        "packet060_post_integrity": post_integrity,
        "safety": aggregate["safety"],
    }
    audit_path = output_root / "packet060a_integrity_audit.json"
    audit_sha = atomic_json(audit_path, audit)
    artifact_manifest = {
        "schema": {"name": "packet060a_artifact_manifest", "version": 1},
        "authority": AUTHORITY,
        "benchmark": runtime_context["benchmark"],
        "production_ledger": "results/final_training_resources/packet060a_production_ledger.json",
        "aggregate_manifest": {
            "path": aggregate_path.relative_to(project_root).as_posix(),
            "sha256": aggregate_sha,
        },
        "resource_plans": plans,
        "integrity_audit": {
            "path": audit_path.relative_to(project_root).as_posix(),
            "sha256": audit_sha,
        },
        "cache_manifest_identities": [
            {"cache_key": row["cache_key"], "manifest_sha256": row["manifest_sha256"]}
            for row in cache_records
        ],
    }
    artifact_path = output_root / "packet060a_artifact_manifest.json"
    artifact_sha = atomic_json(artifact_path, artifact_manifest)
    return {
        "status": "COMPLETE",
        "aggregate_path": str(aggregate_path),
        "aggregate_sha256": aggregate_sha,
        "audit_path": str(audit_path),
        "audit_sha256": audit_sha,
        "artifact_manifest_path": str(artifact_path),
        "artifact_manifest_sha256": artifact_sha,
    }


def execute(project_root: Path, *, preflight_only: bool = False) -> dict[str, object]:
    project_root = _project_root(project_root)
    sys.path.insert(0, str(project_root / "src"))
    output_root = _output_root(project_root)
    output_root.mkdir(parents=True, exist_ok=True)
    packet060_integrity = verify_packet060_immutability(
        project_root / "configs/experiments/final_matrix.yaml",
        project_root / "research_data/source_manifest/final_experiment_freeze.json",
    )
    benchmark = _validate_benchmark(project_root)
    staging = stage_n24news(project_root)
    raw_root = Path(str(staging["root"]))
    samples, split_ids = _load_samples(project_root, raw_root)
    ordered_ids = split_ids["train"]
    role_contract = _role_contract(project_root)
    if set(role_contract["memberships"]["head_fit"]) | set(
        role_contract["memberships"]["temperature_fit"]
    ) | set(role_contract["memberships"]["gate_fit"]) != set(ordered_ids):
        raise ValueError("N24News role memberships differ from train population")
    manifests, manifest_records = _build_manifests(samples, output_root)
    clean_manifest = _clean_manifest(project_root)
    local_project = LOCAL_ROOT / "project"
    clean_evidence = _stage_clean_caches(
        project_root, local_project, clean_manifest, ordered_ids
    )
    inventory = [
        _inventory_row(
            project_root, spec, manifests[(spec.seed, spec.condition_id)], ordered_ids
        )
        for spec in required_cache_specs()
    ]
    conflicts = [row for row in inventory if row["state"] == "CONFLICTING_INVALID"]
    if conflicts:
        atomic_json(output_root / "packet060a_preproduction_inventory.json", inventory)
        raise ValueError(f"Packet 060A conflicting/invalid cache detected: {conflicts[0]}")
    runtime_context = {
        "authority": AUTHORITY,
        "runtime": _runtime_record(),
        "packet060_integrity": packet060_integrity,
        "benchmark": benchmark,
        "staging": staging,
        "clean_caches": clean_evidence,
        "manifest_records": {
            f"{seed}:{condition}": {
                key: (str(value) if isinstance(value, Path) else value)
                for key, value in record.items()
            }
            for (seed, condition), record in manifest_records.items()
        },
        "execution_order": [row._asdict() for row in execution_order()],
        "inventory": inventory,
        "safety": {
            "held_out_test_accessed": False,
            "packet061_executed": False,
            "final_adaptive_trained": False,
            "final_gmu_trained": False,
        },
    }
    inventory_path = output_root / "packet060a_preproduction_inventory.json"
    inventory_sha = atomic_json(inventory_path, runtime_context)
    print(
        "PACKET060A INVENTORY "
        + " ".join(
            f"{state}={sum(row['state'] == state for row in inventory)}"
            for state in (
                "COMPLETE_COMPATIBLE",
                "PARTIAL_COMPATIBLE",
                "MISSING",
                "CONFLICTING_INVALID",
            )
        ),
        flush=True,
    )
    if preflight_only:
        return {
            "status": "PREFLIGHT_PASS",
            "inventory_path": str(inventory_path),
            "inventory_sha256": inventory_sha,
            "counts": {
                state: sum(row["state"] == state for row in inventory)
                for state in (
                    "COMPLETE_COMPATIBLE",
                    "PARTIAL_COMPATIBLE",
                    "MISSING",
                    "CONFLICTING_INVALID",
                )
            },
        }

    from robust_mm.config.paths import resolve_paths
    from robust_mm.encoders.extract import extract_multimodal_embeddings
    from robust_mm.encoders.image_encoder import FrozenResNet50Encoder
    from robust_mm.encoders.text_encoder import FrozenDistilBertEncoder
    import torch

    local_paths = resolve_paths(local_project)
    ledger_path = output_root / "packet060a_production_ledger.json"
    ledger = {
        "schema": {"name": "packet060a_production_ledger", "version": 1},
        "authority": AUTHORITY,
        "status": "RUNNING",
        "started_at_unix": time.time(),
        "runtime_context": runtime_context,
        "completed": [],
    }
    if ledger_path.is_file():
        previous = json.loads(ledger_path.read_text("utf-8"))
        ledger["started_at_unix"] = previous.get("started_at_unix", time.time())
        ledger["completed"] = previous.get("completed", [])
    atomic_json(ledger_path, ledger)

    current_modality = None
    actual_encoder = None
    for spec in execution_order():
        manifest = manifests[(spec.seed, spec.condition_id)]
        key = _expected_key(manifest, spec.modality)
        persistent_dir = project_root / "cache/embeddings/n24news" / key.digest
        inventory_now = _inventory_row(project_root, spec, manifest, ordered_ids)
        if inventory_now["state"] == "COMPLETE_COMPATIBLE":
            print(
                f"PACKET060A SKIP seed={spec.seed} modality={spec.modality} "
                f"severity={spec.severity:.2f} key={key.digest}",
                flush=True,
            )
            continue
        if inventory_now["state"] == "CONFLICTING_INVALID":
            raise ValueError(f"cache became conflicting during production: {inventory_now}")
        if current_modality != spec.modality:
            del actual_encoder
            actual_encoder = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            actual_encoder = (
                FrozenResNet50Encoder().to("cuda").eval()
                if spec.modality == "image"
                else FrozenDistilBertEncoder().to("cuda").eval()
            )
            current_modality = spec.modality
        image_encoder = actual_encoder if spec.modality == "image" else _encoder_proxy("image")
        text_encoder = actual_encoder if spec.modality == "text" else _encoder_proxy("text")
        local_cache_dir = local_project / "cache/embeddings/n24news" / key.digest
        if persistent_dir.is_dir() and not local_cache_dir.exists():
            _copy_partial_to_local(persistent_dir, local_cache_dir)
        started = time.perf_counter()
        print(
            f"PACKET060A START seed={spec.seed} modality={spec.modality} "
            f"condition={spec.condition_id} severity={spec.severity:.2f} "
            f"batch={spec.batch_size} key={key.digest}",
            flush=True,
        )
        ledger["current"] = {
            **spec._asdict(),
            "cache_key": key.digest,
            "started_at_unix": time.time(),
            "persistent_state_before_start": inventory_now["state"],
        }
        atomic_json(ledger_path, ledger)
        result = extract_multimodal_embeddings(
            paths=local_paths,
            samples=samples,
            condition_manifest=manifest,
            supporting_manifests={"clean": clean_manifest, spec.condition_id: manifest},
            image_encoder=image_encoder,
            text_encoder=text_encoder,
            shard_size=SHARD_SIZE,
            batch_size=spec.batch_size,
            dtype="float32",
        )
        raw_cache = result.image_cache if spec.modality == "image" else result.text_cache
        if raw_cache.key.digest != key.digest:
            raise ValueError("generated cache key differs from preproduction identity")
        _, local_evidence = _validate_cache(
            raw_cache.cache_dir, key, ordered_ids, spec.dimension
        )
        if local_evidence["pending_shards"] != 0 or local_evidence[
            "committed_samples"
        ] != EXPECTED_TRAIN_COUNT:
            raise ValueError("local Packet 060A cache is incomplete")
        _, persistent_evidence = _promote_cache(
            raw_cache, persistent_dir, key, ordered_ids, spec.dimension
        )
        if persistent_evidence["pending_shards"] != 0 or persistent_evidence[
            "committed_samples"
        ] != EXPECTED_TRAIN_COUNT:
            raise ValueError("persistent Packet 060A cache is incomplete")
        record = {
            **spec._asdict(),
            **persistent_evidence,
            "state": "COMPLETE_COMPATIBLE",
            "condition_manifest_file_sha256": manifest_records[
                (spec.seed, spec.condition_id)
            ]["file_sha256"],
            "corruption_fingerprint_sha256": manifest_records[
                (spec.seed, spec.condition_id)
            ]["corruption_fingerprint_sha256"],
            "elapsed_seconds": time.perf_counter() - started,
            "local_raw_root": str(raw_root),
            "raw_drive_reads_in_encoding_loop": False,
        }
        ledger["completed"] = [
            row for row in ledger["completed"] if row.get("cache_key") != key.digest
        ] + [record]
        ledger["current"] = None
        ledger["last_completed"] = record
        atomic_json(ledger_path, ledger)
        print(
            f"PACKET060A COMPLETE seed={spec.seed} modality={spec.modality} "
            f"severity={spec.severity:.2f} shards={persistent_evidence['completed_shards']}/"
            f"{EXPECTED_SHARDS} samples={persistent_evidence['committed_samples']}/"
            f"{EXPECTED_TRAIN_COUNT} elapsed={record['elapsed_seconds']:.1f}s",
            flush=True,
        )
        if raw_cache.cache_dir != persistent_dir:
            shutil.rmtree(raw_cache.cache_dir)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del actual_encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    final = _finalize(
        project_root,
        output_root,
        runtime_context,
        clean_evidence,
        manifests,
        ordered_ids,
        role_contract,
    )
    ledger["status"] = "COMPLETE"
    ledger["completed_at_unix"] = time.time()
    ledger["final"] = final
    atomic_json(ledger_path, ledger)
    print("PACKET060A_PRODUCTION_COMPLETE", json.dumps(final, sort_keys=True), flush=True)
    return final


def status(project_root: Path) -> dict[str, object]:
    root = _output_root(_project_root(project_root))
    ledger_path = root / "packet060a_production_ledger.json"
    exit_path = root / "packet060a_production.exit"
    pid_path = root / "packet060a_production.pid"
    return {
        "ledger": json.loads(ledger_path.read_text("utf-8")) if ledger_path.is_file() else None,
        "exit": exit_path.read_text("utf-8").strip() if exit_path.is_file() else None,
        "pid": int(pid_path.read_text("utf-8").strip()) if pid_path.is_file() else None,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--status", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.status:
        print(json.dumps(status(args.project_root), indent=2, sort_keys=True))
        return 0
    result = execute(args.project_root, preflight_only=args.preflight_only)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
