"""Resumable, modality-specific extraction for frozen multimodal encoders.

The Packet 016 cache manifest remains the sole completion ledger.  This module
only orchestrates compatible image/text streams and writes a non-authoritative
provenance index after both underlying caches are complete.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Literal, Protocol, cast
from uuid import uuid4

import torch
from PIL import Image

from robust_mm.config.paths import ProjectPaths
from robust_mm.data.corruption_manifest import validate_condition_manifest
from robust_mm.data.image_corruptions import corrupt_image
from robust_mm.data.schema import MultimodalSample
from robust_mm.data.text_corruptions import corrupt_text
from robust_mm.data.transforms import load_rgb_image
from robust_mm.encoders.cache import (
    EmbeddingCache,
    EmbeddingCacheKey,
    append_embedding_shard,
    concatenate_embedding_shards,
    iter_embedding_shards,
    open_or_create_embedding_cache,
    pending_shards,
)


DEFAULT_EXTRACTION_SHARD_SIZE = 1024
_DONOR_COPY_WINDOW_SHARDS = 16
_SUPPORTED_DTYPES = {
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
    "bfloat16": torch.bfloat16,
}
_MODALITIES = ("image", "text")


class ExtractionCompatibilityError(ValueError):
    """Raised before reuse when scientific identities are incompatible."""


class _ImageEncoder(Protocol):
    encoder_id: str
    encoder_version: str
    preprocessing_fingerprint: str
    representation_kind: str
    output_dimension: int

    def build_preprocessing_transform(self): ...

    def __call__(self, batch: torch.Tensor) -> torch.Tensor: ...


class _TextEncoder(Protocol):
    encoder_id: str
    encoder_version: str
    preprocessing_fingerprint: str
    representation_kind: str
    output_dimension: int

    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor: ...


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Two aligned modality caches plus their descriptive provenance index."""

    dataset: str
    split: str
    condition_id: str
    condition_fingerprint: str
    image_cache: EmbeddingCache
    text_cache: EmbeddingCache
    provenance_path: Path


@dataclass(frozen=True, slots=True)
class AlignedMultimodalEmbeddings:
    """Fully materialized aligned result for consumers that need it."""

    sample_ids: tuple[str, ...]
    image_embeddings: torch.Tensor
    text_embeddings: torch.Tensor
    availability_mask: torch.Tensor


@dataclass(frozen=True, slots=True)
class _ModalityPlan:
    modality: Literal["image", "text"]
    mode: Literal["raw", "clean_reuse", "missing", "donor_copy", "component"]
    manifest: Mapping[str, object]


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _atomic_write_json(path: Path, value: object) -> None:
    payload = _canonical_json_bytes(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _condition_id(manifest: Mapping[str, object]) -> str:
    condition = manifest.get("condition")
    if not isinstance(condition, Mapping):
        raise ExtractionCompatibilityError("manifest condition is missing")
    condition_id = condition.get("condition_id")
    if not isinstance(condition_id, str) or not condition_id:
        raise ExtractionCompatibilityError("manifest condition_id is missing")
    return condition_id


def _manifest_rows(manifest: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    rows = manifest.get("rows")
    if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
        raise ExtractionCompatibilityError("manifest rows are invalid")
    return tuple(cast(Mapping[str, object], row) for row in rows)


def _validate_compatible_manifest(
    target: Mapping[str, object], support: Mapping[str, object]
) -> str:
    fingerprint = validate_condition_manifest(support)
    fields = (
        "dataset",
        "population_identity_sha256",
        "split_identity_sha256",
        "base_split",
    )
    labels = {
        "dataset": "dataset",
        "population_identity_sha256": "population",
        "split_identity_sha256": "split",
        "base_split": "base split",
    }
    for field in fields:
        if support.get(field) != target.get(field):
            raise ExtractionCompatibilityError(
                f"support manifest {labels[field]} identity is incompatible"
            )
    target_ids = tuple(row.get("sample_id") for row in _manifest_rows(target))
    support_ids = tuple(row.get("sample_id") for row in _manifest_rows(support))
    if support_ids != target_ids:
        raise ExtractionCompatibilityError(
            "support manifest sample membership/order is incompatible"
        )
    return fingerprint


def _support_map(
    target: Mapping[str, object],
    supporting: Mapping[str, Mapping[str, object]],
) -> dict[str, Mapping[str, object]]:
    result: dict[str, Mapping[str, object]] = {}
    for declared_id, manifest in supporting.items():
        if _condition_id(manifest) != declared_id:
            raise ExtractionCompatibilityError(
                "supporting manifest key differs from its condition_id"
            )
        _validate_compatible_manifest(target, manifest)
        result[declared_id] = manifest
    target_id = _condition_id(target)
    if target_id in result and result[target_id] is not target:
        if validate_condition_manifest(result[target_id]) != validate_condition_manifest(target):
            raise ExtractionCompatibilityError(
                "target condition has two incompatible manifest definitions"
            )
    result[target_id] = target
    return result


def _require_support(
    support: Mapping[str, Mapping[str, object]], condition_id: str
) -> Mapping[str, object]:
    try:
        return support[condition_id]
    except KeyError as error:
        raise ExtractionCompatibilityError(
            f"required supporting manifest is missing: {condition_id}"
        ) from error


def _validate_combined_component(
    target: Mapping[str, object],
    component: Mapping[str, object],
    *,
    modality: str,
) -> None:
    """Bind a component cache to the exact per-row combined instructions."""

    component_rows = {
        cast(str, row["sample_id"]): row for row in _manifest_rows(component)
    }
    compared_fields = (
        "affected_modality",
        "application_stage",
        "corruption_type",
        "random_seed",
        "severity",
        "severity_ordinal",
        "severity_value",
    )
    for target_row in _manifest_rows(target):
        sample_id = cast(str, target_row["sample_id"])
        embedded = target_row.get("components")
        if not isinstance(embedded, list):
            raise ExtractionCompatibilityError(
                "combined target row has no component instructions"
            )
        matches = [
            item
            for item in embedded
            if isinstance(item, Mapping)
            and item.get("affected_modality") == modality
        ]
        if len(matches) != 1:
            raise ExtractionCompatibilityError(
                f"combined target row must contain one {modality} component"
            )
        expected = matches[0]
        observed = component_rows[sample_id]
        if any(expected.get(field) != observed.get(field) for field in compared_fields):
            raise ExtractionCompatibilityError(
                f"combined {modality} component instructions are incompatible"
            )


def _modality_plans(
    target: Mapping[str, object],
    support: Mapping[str, Mapping[str, object]],
) -> tuple[_ModalityPlan, _ModalityPlan]:
    condition = cast(Mapping[str, object], target["condition"])
    condition_id = cast(str, condition["condition_id"])
    corruption_type = condition.get("corruption_type")
    affected = condition.get("affected_modality")
    clean = target if condition_id == "clean" else _require_support(support, "clean")

    if corruption_type == "combined_raw_degradation":
        component_ids = condition.get("component_condition_ids")
        if not isinstance(component_ids, list) or len(component_ids) != 2:
            raise ExtractionCompatibilityError("combined condition components are invalid")
        by_modality: dict[str, Mapping[str, object]] = {}
        for component_id in component_ids:
            if not isinstance(component_id, str):
                raise ExtractionCompatibilityError("combined component ID is invalid")
            component = _require_support(support, component_id)
            component_condition = cast(Mapping[str, object], component["condition"])
            component_modality = component_condition.get("affected_modality")
            if component_modality not in _MODALITIES or component_modality in by_modality:
                raise ExtractionCompatibilityError("combined component modalities are invalid")
            typed_component_modality = cast(str, component_modality)
            _validate_combined_component(
                target, component, modality=typed_component_modality
            )
            by_modality[typed_component_modality] = component
        if set(by_modality) != set(_MODALITIES):
            raise ExtractionCompatibilityError("combined condition needs image and text components")
        return (
            _ModalityPlan("image", "component", by_modality["image"]),
            _ModalityPlan("text", "component", by_modality["text"]),
        )

    plans: list[_ModalityPlan] = []
    for modality in _MODALITIES:
        typed_modality = cast(Literal["image", "text"], modality)
        if corruption_type == "missing_modality" and affected == modality:
            plans.append(_ModalityPlan(typed_modality, "missing", target))
        elif corruption_type == "semantic_conflict" and affected == modality:
            plans.append(_ModalityPlan(typed_modality, "donor_copy", target))
        elif condition_id == "clean":
            plans.append(_ModalityPlan(typed_modality, "raw", target))
        elif affected == modality:
            plans.append(_ModalityPlan(typed_modality, "raw", target))
        else:
            plans.append(_ModalityPlan(typed_modality, "clean_reuse", clean))
    return cast(tuple[_ModalityPlan, _ModalityPlan], tuple(plans))


def _dtype(dtype: str | torch.dtype) -> tuple[str, torch.dtype]:
    if isinstance(dtype, torch.dtype):
        name = str(dtype).removeprefix("torch.")
    elif isinstance(dtype, str):
        name = dtype.removeprefix("torch.").lower()
    else:
        raise TypeError("dtype must be a supported torch dtype or dtype name")
    try:
        return name, _SUPPORTED_DTYPES[name]
    except KeyError as error:
        raise ValueError(f"unsupported extraction dtype: {name}") from error


def _encoder_identity(encoder: object, modality: str) -> tuple[str, str, str, str, int]:
    values = []
    for field in (
        "encoder_id",
        "encoder_version",
        "preprocessing_fingerprint",
        "representation_kind",
    ):
        value = getattr(encoder, field, None)
        if not isinstance(value, str) or not value:
            raise ExtractionCompatibilityError(
                f"{modality} encoder {field} must be a non-empty string"
            )
        values.append(value)
    dimension = getattr(encoder, "output_dimension", None)
    if type(dimension) is not int or dimension < 1:
        raise ExtractionCompatibilityError(
            f"{modality} encoder output_dimension must be a positive integer"
        )
    return values[0], values[1], values[2], values[3], dimension


def _cache_for(
    *,
    paths: ProjectPaths,
    manifest: Mapping[str, object],
    modality: Literal["image", "text"],
    encoder: object,
    sample_ids: tuple[str, ...],
    shard_size: int,
    dtype_name: str,
) -> EmbeddingCache:
    encoder_id, encoder_version, preprocessing, representation, _ = _encoder_identity(
        encoder, modality
    )
    key = EmbeddingCacheKey(
        dataset=cast(str, manifest["dataset"]),
        split=cast(str, manifest["base_split"]),
        sample_manifest_sha256=cast(str, manifest["split_identity_sha256"]),
        encoder_id=encoder_id,
        encoder_version=encoder_version,
        preprocessing_fingerprint=preprocessing,
        corruption_fingerprint=validate_condition_manifest(manifest),
        dtype=dtype_name,
        representation_kind=f"{modality}_{representation}",
    )
    return open_or_create_embedding_cache(
        paths, key, sample_ids, shard_size=shard_size
    )


def _module_device(encoder: object) -> torch.device:
    parameters = getattr(encoder, "parameters", None)
    if callable(parameters):
        try:
            return next(parameters()).device
        except StopIteration:
            pass
    return torch.device("cpu")


def _validated_output(
    output: object,
    *,
    rows: int,
    dimension: int,
    dtype: torch.dtype,
    modality: str,
) -> torch.Tensor:
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"{modality} encoder must return a torch.Tensor")
    if output.shape != (rows, dimension):
        raise ValueError(
            f"{modality} encoder returned {tuple(output.shape)}, expected {(rows, dimension)}"
        )
    if not torch.is_floating_point(output) or not torch.all(torch.isfinite(output)):
        raise ValueError(f"{modality} encoder output must be finite floating point")
    return output.detach().to(device="cpu", dtype=dtype).contiguous()


def _row_corruption(row: Mapping[str, object], modality: str) -> Mapping[str, object]:
    components = row.get("components")
    if isinstance(components, list):
        for component in components:
            if isinstance(component, Mapping) and component.get("affected_modality") == modality:
                return component
        raise ExtractionCompatibilityError(f"combined row has no {modality} component")
    return row


def _encode_image_batch(
    samples: Sequence[MultimodalSample],
    rows: Sequence[Mapping[str, object]],
    encoder: _ImageEncoder,
    *,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    transform = encoder.build_preprocessing_transform()
    tensors: list[torch.Tensor] = []
    for sample, row in zip(samples, rows, strict=True):
        if sample.image_path is None or not sample.availability.image:
            raise ExtractionCompatibilityError(
                f"available raw image required for sample {sample.sample_id}"
            )
        image = load_rgb_image(sample.image_path)
        instruction = _row_corruption(row, "image")
        corrupted = corrupt_image(
            image,
            cast(str, instruction["corruption_type"]),
            cast(str | float, instruction["severity"]),
            cast(int, instruction["random_seed"]),
        )
        if not isinstance(corrupted, Image.Image):
            raise TypeError("PIL image corruption must return a PIL image")
        transformed = transform(corrupted)
        if not isinstance(transformed, torch.Tensor):
            raise TypeError("image preprocessing must return a torch.Tensor")
        tensors.append(transformed)
    batch = torch.stack(tensors).to(_module_device(encoder))
    output = encoder(batch)
    return _validated_output(
        output,
        rows=len(samples),
        dimension=encoder.output_dimension,
        dtype=output_dtype,
        modality="image",
    )


def _encode_text_batch(
    samples: Sequence[MultimodalSample],
    rows: Sequence[Mapping[str, object]],
    encoder: _TextEncoder,
    *,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    texts: list[str] = []
    for sample, row in zip(samples, rows, strict=True):
        if sample.text is None or not sample.availability.text:
            raise ExtractionCompatibilityError(
                f"available raw text required for sample {sample.sample_id}"
            )
        instruction = _row_corruption(row, "text")
        texts.append(
            corrupt_text(
                sample.text,
                cast(str, instruction["corruption_type"]),
                cast(str | float, instruction["severity"]),
                cast(int, instruction["random_seed"]),
            )
        )
    output = encoder.encode_texts(texts)
    return _validated_output(
        output,
        rows=len(samples),
        dimension=encoder.output_dimension,
        dtype=output_dtype,
        modality="text",
    )


def _extract_raw_cache(
    *,
    cache: EmbeddingCache,
    manifest: Mapping[str, object],
    samples: Sequence[MultimodalSample],
    encoder: object,
    modality: Literal["image", "text"],
    output_dtype: torch.dtype,
    batch_size: int,
) -> EmbeddingCache:
    rows_by_id = {cast(str, row["sample_id"]): row for row in _manifest_rows(manifest)}
    samples_by_id = {sample.sample_id: sample for sample in samples}
    for plan in pending_shards(cache):
        embeddings: list[torch.Tensor] = []
        for start in range(0, len(plan.sample_ids), batch_size):
            ids = plan.sample_ids[start : start + batch_size]
            batch_samples = [samples_by_id[sample_id] for sample_id in ids]
            batch_rows = [rows_by_id[sample_id] for sample_id in ids]
            if modality == "image":
                encoded = _encode_image_batch(
                    batch_samples,
                    batch_rows,
                    cast(_ImageEncoder, encoder),
                    output_dtype=output_dtype,
                )
            else:
                encoded = _encode_text_batch(
                    batch_samples,
                    batch_rows,
                    cast(_TextEncoder, encoder),
                    output_dtype=output_dtype,
                )
            embeddings.append(encoded)
        values = torch.cat(embeddings, dim=0)
        append_embedding_shard(
            cache,
            shard_index=plan.index,
            sample_ids=plan.sample_ids,
            embeddings=values,
            availability_mask=torch.ones(len(plan.sample_ids), dtype=torch.bool),
        )
    return cache


def _fill_missing_cache(
    cache: EmbeddingCache, *, dimension: int, output_dtype: torch.dtype
) -> EmbeddingCache:
    for plan in pending_shards(cache):
        append_embedding_shard(
            cache,
            shard_index=plan.index,
            sample_ids=plan.sample_ids,
            embeddings=torch.zeros(
                (len(plan.sample_ids), dimension), dtype=output_dtype
            ),
            availability_mask=torch.zeros(len(plan.sample_ids), dtype=torch.bool),
        )
    return cache


def _copy_donor_cache(
    cache: EmbeddingCache,
    *,
    source_cache: EmbeddingCache,
    manifest: Mapping[str, object],
) -> EmbeddingCache:
    if pending_shards(source_cache):
        raise ExtractionCompatibilityError("clean donor cache is incomplete")
    donor_by_recipient = {
        cast(str, row["sample_id"]): cast(str, row["source_sample_id_if_swapped"])
        for row in _manifest_rows(manifest)
    }
    pending = pending_shards(cache)
    for window_start in range(0, len(pending), _DONOR_COPY_WINDOW_SHARDS):
        window = pending[window_start : window_start + _DONOR_COPY_WINDOW_SHARDS]
        required = {
            donor_by_recipient[sample_id]
            for plan in window
            for sample_id in plan.sample_ids
        }
        found: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for source_shard in iter_embedding_shards(source_cache):
            for row_index, source_id in enumerate(source_shard.sample_ids):
                if source_id in required:
                    found[source_id] = (
                        source_shard.embeddings[row_index].clone(),
                        source_shard.availability_mask[row_index].clone(),
                    )
            if len(found) == len(required):
                break
        missing = sorted(required - set(found))
        if missing:
            raise ExtractionCompatibilityError(
                "semantic donor IDs are absent from the clean cache: "
                + ", ".join(missing[:5])
            )
        for plan in window:
            donor_ids = [
                donor_by_recipient[sample_id] for sample_id in plan.sample_ids
            ]
            append_embedding_shard(
                cache,
                shard_index=plan.index,
                sample_ids=plan.sample_ids,
                embeddings=torch.stack([found[donor][0] for donor in donor_ids]),
                availability_mask=torch.stack(
                    [found[donor][1] for donor in donor_ids]
                ).to(dtype=torch.bool),
            )
    return cache


def _ensure_raw_or_missing(
    *,
    paths: ProjectPaths,
    manifest: Mapping[str, object],
    samples: Sequence[MultimodalSample],
    encoder: object,
    modality: Literal["image", "text"],
    mode: Literal["raw", "missing"],
    sample_ids: tuple[str, ...],
    shard_size: int,
    batch_size: int,
    dtype_name: str,
    output_dtype: torch.dtype,
) -> EmbeddingCache:
    cache = _cache_for(
        paths=paths,
        manifest=manifest,
        modality=modality,
        encoder=encoder,
        sample_ids=sample_ids,
        shard_size=shard_size,
        dtype_name=dtype_name,
    )
    _, _, _, _, dimension = _encoder_identity(encoder, modality)
    if mode == "missing":
        return _fill_missing_cache(
            cache, dimension=dimension, output_dtype=output_dtype
        )
    return _extract_raw_cache(
        cache=cache,
        manifest=manifest,
        samples=samples,
        encoder=encoder,
        modality=modality,
        output_dtype=output_dtype,
        batch_size=batch_size,
    )


def _provenance_rows(
    target: Mapping[str, object],
    plans: Sequence[_ModalityPlan],
) -> list[dict[str, object]]:
    target_rows = _manifest_rows(target)
    fingerprints_by_manifest: dict[int, str] = {}
    plan_fingerprints: dict[str, str] = {}
    for plan in plans:
        manifest_key = id(plan.manifest)
        if manifest_key not in fingerprints_by_manifest:
            fingerprints_by_manifest[manifest_key] = validate_condition_manifest(
                plan.manifest
            )
        plan_fingerprints[plan.modality] = fingerprints_by_manifest[manifest_key]
    plan_rows = {
        plan.modality: {
            cast(str, row["sample_id"]): row for row in _manifest_rows(plan.manifest)
        }
        for plan in plans
    }
    output: list[dict[str, object]] = []
    for target_row in target_rows:
        sample_id = cast(str, target_row["sample_id"])
        modality_records: dict[str, object] = {}
        for plan in plans:
            source_row = plan_rows[plan.modality][sample_id]
            source_id: str | None
            if plan.mode == "missing":
                source_id = None
            elif plan.mode == "donor_copy":
                source_id = cast(str, target_row["source_sample_id_if_swapped"])
            else:
                source_id = sample_id
            modality_records[plan.modality] = {
                "strategy": plan.mode,
                "source_sample_id": source_id,
                "source_condition_id": _condition_id(plan.manifest),
                "source_corruption_fingerprint": plan_fingerprints[plan.modality],
                "availability": cast(Mapping[str, object], target_row["availability"])[
                    plan.modality
                ],
                "source_random_seed": source_row.get("random_seed"),
            }
        output.append(
            {
                "sample_id": sample_id,
                "image": modality_records["image"],
                "text": modality_records["text"],
            }
        )
    return output


def _write_provenance(
    *,
    paths: ProjectPaths,
    target: Mapping[str, object],
    plans: Sequence[_ModalityPlan],
    image_cache: EmbeddingCache,
    text_cache: EmbeddingCache,
) -> Path:
    payload: dict[str, object] = {
        "schema": {"name": "robust_mm.embedding_extraction_provenance", "version": 1},
        "completion_ledger": "Packet 016 modality cache manifests only",
        "dataset": target["dataset"],
        "base_split": target["base_split"],
        "population_identity_sha256": target["population_identity_sha256"],
        "split_identity_sha256": target["split_identity_sha256"],
        "condition_id": _condition_id(target),
        "condition_fingerprint_sha256": validate_condition_manifest(target),
        "ordered_sample_ids": [row["sample_id"] for row in _manifest_rows(target)],
        "modality_caches": {
            "image": {
                "cache_key": image_cache.key.digest,
                "identity": image_cache.key.to_dict(),
            },
            "text": {
                "cache_key": text_cache.key.digest,
                "identity": text_cache.key.to_dict(),
            },
        },
        "rows": _provenance_rows(target, plans),
    }
    payload["provenance_identity_sha256"] = sha256(
        _canonical_json_bytes(payload)
    ).hexdigest()
    directory = (
        paths.cache
        / "embeddings"
        / cast(str, target["dataset"])
        / "extractions"
    )
    path = directory / f"{payload['provenance_identity_sha256']}.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="ascii"))
        if existing != payload:
            raise ExtractionCompatibilityError(
                "existing extraction provenance contradicts its content identity"
            )
    else:
        _atomic_write_json(path, payload)
    return path


def _validate_complete_stream(
    cache: EmbeddingCache,
    *,
    expected_dimension: int,
    expected_availability: bool,
    modality: str,
) -> None:
    """Validate representation shape and authoritative availability on reuse."""

    if pending_shards(cache):
        raise ExtractionCompatibilityError(f"{modality} cache is incomplete")
    for shard in iter_embedding_shards(cache):
        if shard.embeddings.shape[1] != expected_dimension:
            raise ExtractionCompatibilityError(
                f"{modality} cache representation dimension is incompatible"
            )
        expected = torch.full_like(
            shard.availability_mask, expected_availability, dtype=torch.bool
        )
        if not torch.equal(shard.availability_mask, expected):
            raise ExtractionCompatibilityError(
                f"{modality} cache availability semantics are incompatible"
            )


def extract_multimodal_embeddings(
    *,
    paths: ProjectPaths,
    samples: Sequence[MultimodalSample],
    condition_manifest: Mapping[str, object],
    supporting_manifests: Mapping[str, Mapping[str, object]],
    image_encoder: _ImageEncoder,
    text_encoder: _TextEncoder,
    shard_size: int = DEFAULT_EXTRACTION_SHARD_SIZE,
    batch_size: int | None = None,
    dtype: str | torch.dtype = torch.float32,
) -> ExtractionResult:
    """Extract or reuse two aligned streams under one validated condition.

    Operational shard/batch sizes and runtime device never enter cache identity.
    Completed compatible shards are discovered exclusively through Packet 016's
    cache manifests; orphan files are therefore never treated as completed work.
    """

    if not isinstance(paths, ProjectPaths):
        raise TypeError("paths must be a ProjectPaths")
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        raise TypeError("samples must be a sequence of MultimodalSample values")
    if not samples or any(not isinstance(sample, MultimodalSample) for sample in samples):
        raise ValueError("samples must be a non-empty canonical sample sequence")
    if type(shard_size) is not int or shard_size < 1:
        raise ValueError("shard_size must be a positive integer")
    if batch_size is None:
        batch_size = shard_size
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    dtype_name, output_dtype = _dtype(dtype)
    target_fingerprint = validate_condition_manifest(condition_manifest)
    sample_ids = tuple(sample.sample_id for sample in samples)
    if len(set(sample_ids)) != len(sample_ids):
        raise ExtractionCompatibilityError("sample IDs must be unique")
    manifest_ids = tuple(
        cast(str, row["sample_id"]) for row in _manifest_rows(condition_manifest)
    )
    if sample_ids != manifest_ids:
        raise ExtractionCompatibilityError(
            "samples must exactly match manifest membership and row order"
        )
    dataset = condition_manifest.get("dataset")
    if any(sample.dataset != dataset for sample in samples):
        raise ExtractionCompatibilityError("sample dataset differs from manifest")

    support = _support_map(condition_manifest, supporting_manifests)
    plans = _modality_plans(condition_manifest, support)
    encoders: dict[str, object] = {"image": image_encoder, "text": text_encoder}
    caches: dict[str, EmbeddingCache] = {}

    for plan in plans:
        encoder = encoders[plan.modality]
        if plan.mode in ("raw", "missing", "component"):
            raw_mode = "missing" if plan.mode == "missing" else "raw"
            caches[plan.modality] = _ensure_raw_or_missing(
                paths=paths,
                manifest=plan.manifest,
                samples=samples,
                encoder=encoder,
                modality=plan.modality,
                mode=raw_mode,
                sample_ids=sample_ids,
                shard_size=shard_size,
                batch_size=batch_size,
                dtype_name=dtype_name,
                output_dtype=output_dtype,
            )
        elif plan.mode == "clean_reuse":
            caches[plan.modality] = _ensure_raw_or_missing(
                paths=paths,
                manifest=plan.manifest,
                samples=samples,
                encoder=encoder,
                modality=plan.modality,
                mode="raw",
                sample_ids=sample_ids,
                shard_size=shard_size,
                batch_size=batch_size,
                dtype_name=dtype_name,
                output_dtype=output_dtype,
            )
        else:
            clean = _require_support(support, "clean")
            source_cache = _ensure_raw_or_missing(
                paths=paths,
                manifest=clean,
                samples=samples,
                encoder=encoder,
                modality=plan.modality,
                mode="raw",
                sample_ids=sample_ids,
                shard_size=shard_size,
                batch_size=batch_size,
                dtype_name=dtype_name,
                output_dtype=output_dtype,
            )
            target_cache = _cache_for(
                paths=paths,
                manifest=plan.manifest,
                modality=plan.modality,
                encoder=encoder,
                sample_ids=sample_ids,
                shard_size=shard_size,
                dtype_name=dtype_name,
            )
            caches[plan.modality] = _copy_donor_cache(
                target_cache,
                source_cache=source_cache,
                manifest=plan.manifest,
            )

    image_cache = caches["image"]
    text_cache = caches["text"]
    if image_cache.ordered_sample_ids != text_cache.ordered_sample_ids:
        raise ExtractionCompatibilityError("image/text cache sample order is not aligned")
    target_condition = cast(Mapping[str, object], condition_manifest["condition"])
    target_availability = cast(Mapping[str, object], target_condition["availability"])
    _validate_complete_stream(
        image_cache,
        expected_dimension=image_encoder.output_dimension,
        expected_availability=cast(bool, target_availability["image"]),
        modality="image",
    )
    _validate_complete_stream(
        text_cache,
        expected_dimension=text_encoder.output_dimension,
        expected_availability=cast(bool, target_availability["text"]),
        modality="text",
    )
    provenance_path = _write_provenance(
        paths=paths,
        target=condition_manifest,
        plans=plans,
        image_cache=image_cache,
        text_cache=text_cache,
    )
    return ExtractionResult(
        dataset=cast(str, dataset),
        split=cast(str, condition_manifest["base_split"]),
        condition_id=_condition_id(condition_manifest),
        condition_fingerprint=target_fingerprint,
        image_cache=image_cache,
        text_cache=text_cache,
        provenance_path=provenance_path,
    )


def concatenate_multimodal_embeddings(
    result: ExtractionResult,
) -> AlignedMultimodalEmbeddings:
    """Materialize and strictly align the two completed modality streams."""

    if not isinstance(result, ExtractionResult):
        raise TypeError("result must be an ExtractionResult")
    image = concatenate_embedding_shards(result.image_cache)
    text = concatenate_embedding_shards(result.text_cache)
    if image.sample_ids != text.sample_ids:
        raise ExtractionCompatibilityError("image/text sample IDs are not aligned")
    return AlignedMultimodalEmbeddings(
        sample_ids=image.sample_ids,
        image_embeddings=image.embeddings,
        text_embeddings=text.embeddings,
        availability_mask=torch.stack(
            (image.availability_mask, text.availability_mask), dim=1
        ),
    )


__all__ = [
    "AlignedMultimodalEmbeddings",
    "DEFAULT_EXTRACTION_SHARD_SIZE",
    "ExtractionCompatibilityError",
    "ExtractionResult",
    "concatenate_multimodal_embeddings",
    "extract_multimodal_embeddings",
]
