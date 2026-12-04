"""Versioned, deterministic, resumable storage for frozen representations.

Cache identity contains only representation-affecting scientific metadata.
Operational choices such as shard/batch size, worker count, device, hostname,
and local/Drive paths never enter the cache-key digest.  Encoder callers must
encode their exact model weights/revision in ``encoder_id`` and use
``representation_kind`` plus ``preprocessing_fingerprint`` to distinguish
extraction layer, pooling, tokenization, and transform changes.  A corruption
fingerprint must be the SHA-256 of the deterministic corruption configuration
or pairing manifest, not merely a condition name or seed.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import time
import unicodedata
from uuid import uuid4

import torch

from robust_mm.config.paths import ProjectPaths


_SCHEMA_NAME = "robust_mm.embedding_cache_manifest"
_SCHEMA_VERSION = 1
_SHARD_SCHEMA_NAME = "robust_mm.embedding_cache_shard"
_SHARD_SCHEMA_VERSION = 1
_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SUPPORTED_DTYPES = frozenset({"float16", "float32", "float64", "bfloat16"})
_MISSING = object()


class CacheSchemaError(ValueError):
    """Raised when a cache uses an unsupported or malformed manifest schema."""


class CacheCompatibilityError(ValueError):
    """Raised when an existing cache contradicts its expected scientific identity."""


class CacheIntegrityError(RuntimeError):
    """Raised when accepted cache artifacts fail integrity validation."""


def _normalized_text(field_name: str, value: object, *, lower: bool = False) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    normalized = unicodedata.normalize("NFC", value.strip())
    return normalized.lower() if lower else normalized


def _normalized_token(field_name: str, value: object) -> str:
    normalized = _normalized_text(field_name, value, lower=True)
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    if not normalized:
        raise ValueError(f"{field_name} must contain letters or digits")
    return normalized


def _normalized_sha256(field_name: str, value: object) -> str:
    normalized = _normalized_text(field_name, value, lower=True)
    if not _HEX_SHA256.fullmatch(normalized):
        raise ValueError(f"{field_name} must be a 64-character SHA-256 hex digest")
    return normalized


def _normalized_dtype(value: object) -> str:
    normalized = _normalized_text("dtype", value, lower=True)
    if normalized.startswith("torch."):
        normalized = normalized.removeprefix("torch.")
    if normalized not in _SUPPORTED_DTYPES:
        allowed = ", ".join(sorted(_SUPPORTED_DTYPES))
        raise ValueError(f"dtype must be one of: {allowed}")
    return normalized


def _reject_absolute_path(field_name: str, value: str) -> None:
    posix_path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)
    if posix_path.is_absolute() or windows_path.is_absolute() or windows_path.drive:
        raise ValueError(
            f"{field_name} must be a portable identifier, not an absolute path"
        )


def _canonical_json_bytes(value: Mapping[str, object]) -> bytes:
    return json.dumps(
        dict(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


@dataclass(frozen=True, slots=True)
class EmbeddingCacheKey:
    """Stable scientific identity for one representation stream."""

    dataset: str
    split: str
    sample_manifest_sha256: str
    encoder_id: str
    encoder_version: str
    preprocessing_fingerprint: str
    corruption_fingerprint: str
    dtype: str
    representation_kind: str

    def __post_init__(self) -> None:
        dataset = _normalized_token("dataset", self.dataset)
        split = _normalized_token("split", self.split)
        encoder_id = _normalized_text("encoder_id", self.encoder_id)
        encoder_version = _normalized_text("encoder_version", self.encoder_version)
        _reject_absolute_path("encoder_id", encoder_id)
        _reject_absolute_path("encoder_version", encoder_version)
        object.__setattr__(self, "dataset", dataset)
        object.__setattr__(self, "split", split)
        object.__setattr__(
            self,
            "sample_manifest_sha256",
            _normalized_sha256(
                "sample_manifest_sha256", self.sample_manifest_sha256
            ),
        )
        object.__setattr__(self, "encoder_id", encoder_id)
        object.__setattr__(self, "encoder_version", encoder_version)
        object.__setattr__(
            self,
            "preprocessing_fingerprint",
            _normalized_sha256(
                "preprocessing_fingerprint", self.preprocessing_fingerprint
            ),
        )
        object.__setattr__(
            self,
            "corruption_fingerprint",
            _normalized_sha256(
                "corruption_fingerprint", self.corruption_fingerprint
            ),
        )
        object.__setattr__(self, "dtype", _normalized_dtype(self.dtype))
        object.__setattr__(
            self,
            "representation_kind",
            _normalized_token("representation_kind", self.representation_kind),
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "dataset": self.dataset,
            "split": self.split,
            "sample_manifest_sha256": self.sample_manifest_sha256,
            "encoder_id": self.encoder_id,
            "encoder_version": self.encoder_version,
            "preprocessing_fingerprint": self.preprocessing_fingerprint,
            "corruption_fingerprint": self.corruption_fingerprint,
            "dtype": self.dtype,
            "representation_kind": self.representation_kind,
        }

    @property
    def digest(self) -> str:
        """Full SHA-256 of normalized canonical JSON, never an object repr."""

        return sha256(_canonical_json_bytes(self.to_dict())).hexdigest()


@dataclass(frozen=True, slots=True)
class EmbeddingCache:
    """Resolved persistent cache plus the stored operational shard layout."""

    key: EmbeddingCacheKey
    cache_dir: Path
    manifest_path: Path
    shards_dir: Path
    ordered_sample_ids: tuple[str, ...]
    shard_size: int

    @property
    def shard_count(self) -> int:
        if not self.ordered_sample_ids:
            return 0
        return (len(self.ordered_sample_ids) + self.shard_size - 1) // self.shard_size


@dataclass(frozen=True, slots=True)
class ShardPlan:
    """Deterministic slice of the canonical sample sequence."""

    index: int
    start: int
    stop: int
    sample_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ShardRecord:
    """Manifest registration for one atomically committed shard."""

    index: int
    start: int
    stop: int
    sample_count: int
    file_name: str
    sha256: str
    size_bytes: int
    embedding_shape: tuple[int, int]
    availability_mask_shape: tuple[int]
    dtype: str

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "start": self.start,
            "stop": self.stop,
            "sample_count": self.sample_count,
            "file_name": self.file_name,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "embedding_shape": list(self.embedding_shape),
            "availability_mask_shape": list(self.availability_mask_shape),
            "dtype": self.dtype,
        }


@dataclass(frozen=True, slots=True)
class EmbeddingShard:
    """A validated shard loaded from persistent storage."""

    record: ShardRecord
    sample_ids: tuple[str, ...]
    embeddings: torch.Tensor
    availability_mask: torch.Tensor


@dataclass(frozen=True, slots=True)
class ConcatenatedEmbeddings:
    """A complete cache materialized in canonical sample order."""

    sample_ids: tuple[str, ...]
    embeddings: torch.Tensor
    availability_mask: torch.Tensor


def _ordered_ids(values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError("ordered_sample_ids must be a sequence of sample IDs")
    sample_ids = tuple(values)
    if not sample_ids:
        raise ValueError("ordered_sample_ids must not be empty")
    if any(not isinstance(item, str) or not item for item in sample_ids):
        raise ValueError("ordered_sample_ids must contain non-empty strings")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("ordered_sample_ids must be unique")
    return sample_ids


def _atomic_write(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_torch_save(path: Path, payload: Mapping[str, object]) -> None:
    """Commit a torch payload without exposing a partially written final file."""

    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as output:
            torch.save(dict(payload), output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_payload(
    key: EmbeddingCacheKey,
    ordered_sample_ids: tuple[str, ...],
    shard_size: int,
) -> dict[str, object]:
    return {
        "schema_name": _SCHEMA_NAME,
        "schema_version": _SCHEMA_VERSION,
        "cache_key": key.digest,
        "identity": key.to_dict(),
        "ordered_sample_ids": list(ordered_sample_ids),
        "storage": {
            "shard_size": shard_size,
            "shards_directory": "shards",
        },
        "representation_dimension": None,
        "shards": [],
    }


def _json_bytes(payload: Mapping[str, object]) -> bytes:
    return (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    ).encode("ascii")


def _read_manifest(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise CacheIntegrityError(f"Cache manifest is missing: {path}") from error
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CacheIntegrityError(f"Cache manifest is unreadable: {path}") from error
    if not isinstance(payload, dict):
        raise CacheSchemaError("Cache manifest root must be an object")
    schema_name = payload.get("schema_name", _MISSING)
    schema_version = payload.get("schema_version", _MISSING)
    if schema_name != _SCHEMA_NAME:
        raise CacheSchemaError(
            f"manifest schema_name: expected {_SCHEMA_NAME!r}, found {schema_name!r}"
        )
    if schema_version != _SCHEMA_VERSION:
        raise CacheSchemaError(
            "manifest schema_version: expected "
            f"{_SCHEMA_VERSION!r}, found {schema_version!r}"
        )
    return payload


def _display(value: object) -> str:
    return "<missing>" if value is _MISSING else repr(value)


def _differences(
    expected: object, found: object, *, path: str = ""
) -> list[tuple[str, object, object]]:
    if isinstance(expected, Mapping) and isinstance(found, Mapping):
        result: list[tuple[str, object, object]] = []
        for key in sorted(set(expected) | set(found)):
            child_path = f"{path}.{key}" if path else str(key)
            result.extend(
                _differences(
                    expected.get(key, _MISSING),
                    found.get(key, _MISSING),
                    path=child_path,
                )
            )
        return result
    if expected != found:
        return [(path, expected, found)]
    return []


def _raise_compatibility(differences: list[tuple[str, object, object]]) -> None:
    details = "\n".join(
        f"- {field}: expected {_display(expected)}; found {_display(found)}"
        for field, expected, found in differences
    )
    raise CacheCompatibilityError(
        "Existing cache is inconsistent with its expected scientific identity:\n"
        + details
    )


def shard_plans(cache: EmbeddingCache) -> tuple[ShardPlan, ...]:
    """Return the stored deterministic shard layout in canonical order."""

    if not isinstance(cache, EmbeddingCache):
        raise TypeError("cache must be an EmbeddingCache")
    plans = []
    for index in range(cache.shard_count):
        start = index * cache.shard_size
        stop = min(start + cache.shard_size, len(cache.ordered_sample_ids))
        plans.append(
            ShardPlan(index, start, stop, cache.ordered_sample_ids[start:stop])
        )
    return tuple(plans)


def _record_from_payload(
    value: object, plans: tuple[ShardPlan, ...]
) -> ShardRecord:
    if not isinstance(value, Mapping):
        raise CacheSchemaError("manifest shard record must be an object")
    index = value.get("index")
    if type(index) is not int or index < 0 or index >= len(plans):
        raise CacheSchemaError(f"manifest shard index is invalid: {index!r}")
    plan = plans[index]
    expected_name = f"shard_{index:05d}.pt"
    scalar_expectations = {
        "start": plan.start,
        "stop": plan.stop,
        "sample_count": len(plan.sample_ids),
        "file_name": expected_name,
    }
    differences = _differences(
        scalar_expectations,
        {field: value.get(field, _MISSING) for field in scalar_expectations},
    )
    if differences:
        details = ", ".join(field for field, _, _ in differences)
        raise CacheIntegrityError(
            f"Manifest shard {index} has inconsistent layout fields: {details}"
        )
    digest = value.get("sha256")
    if not isinstance(digest, str) or not _HEX_SHA256.fullmatch(digest):
        raise CacheSchemaError(f"manifest shard {index} sha256 is invalid")
    size_bytes = value.get("size_bytes")
    if type(size_bytes) is not int or size_bytes < 1:
        raise CacheSchemaError(f"manifest shard {index} size_bytes is invalid")
    embedding_shape = value.get("embedding_shape")
    if (
        not isinstance(embedding_shape, list)
        or len(embedding_shape) != 2
        or any(type(item) is not int or item < 1 for item in embedding_shape)
    ):
        raise CacheSchemaError(f"manifest shard {index} embedding_shape is invalid")
    mask_shape = value.get("availability_mask_shape")
    if (
        not isinstance(mask_shape, list)
        or len(mask_shape) != 1
        or type(mask_shape[0]) is not int
        or mask_shape[0] < 1
    ):
        raise CacheSchemaError(
            f"manifest shard {index} availability_mask_shape is invalid"
        )
    dtype = value.get("dtype")
    if dtype not in _SUPPORTED_DTYPES:
        raise CacheSchemaError(f"manifest shard {index} dtype is invalid")
    return ShardRecord(
        index=index,
        start=plan.start,
        stop=plan.stop,
        sample_count=len(plan.sample_ids),
        file_name=expected_name,
        sha256=digest,
        size_bytes=size_bytes,
        embedding_shape=(embedding_shape[0], embedding_shape[1]),
        availability_mask_shape=(mask_shape[0],),
        dtype=dtype,
    )


def _raise_validation(error_type: type[Exception], message: str) -> None:
    raise error_type(message)


def _validate_shard_values(
    *,
    sample_ids: object,
    embeddings: object,
    availability_mask: object,
    plan: ShardPlan,
    expected_dtype: str,
    expected_dimension: int | None,
    error_type: type[Exception] = ValueError,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(sample_ids, Sequence) or isinstance(sample_ids, (str, bytes)):
        _raise_validation(error_type, "sample_ids must be a sequence")
    actual_ids = tuple(sample_ids)
    if actual_ids != plan.sample_ids:
        _raise_validation(
            error_type,
            f"sample_ids do not match canonical shard {plan.index} order",
        )
    if not isinstance(embeddings, torch.Tensor):
        _raise_validation(error_type, "embeddings must be a torch.Tensor")
    if embeddings.ndim != 2:
        _raise_validation(error_type, "embeddings must have rank 2")
    if embeddings.shape[0] != len(plan.sample_ids):
        _raise_validation(
            error_type,
            "embedding sample count does not match the shard sample count",
        )
    if embeddings.shape[1] < 1:
        _raise_validation(error_type, "embedding dimension must be at least 1")
    actual_dtype = str(embeddings.dtype).removeprefix("torch.")
    if actual_dtype != expected_dtype:
        _raise_validation(
            error_type,
            f"embedding dtype must be {expected_dtype}, found {actual_dtype}",
        )
    if expected_dimension is not None and embeddings.shape[1] != expected_dimension:
        _raise_validation(
            error_type,
            "representation dimension mismatch: expected "
            f"{expected_dimension}, found {embeddings.shape[1]}",
        )
    if not isinstance(availability_mask, torch.Tensor):
        _raise_validation(error_type, "availability_mask must be a torch.Tensor")
    if availability_mask.dtype != torch.bool:
        _raise_validation(error_type, "availability_mask dtype must be bool")
    if tuple(availability_mask.shape) != (len(plan.sample_ids),):
        _raise_validation(
            error_type,
            "availability_mask shape must equal the shard sample count",
        )
    available = embeddings[availability_mask]
    if available.numel() and not bool(torch.isfinite(available).all().item()):
        _raise_validation(error_type, "available embeddings must be finite")
    unavailable = embeddings[~availability_mask]
    if unavailable.numel() and bool(torch.count_nonzero(unavailable).item()):
        _raise_validation(
            error_type,
            "scientifically unavailable embeddings must be exact zero vectors",
        )
    return embeddings, availability_mask


def _load_registered_shard(
    cache: EmbeddingCache, record: ShardRecord, plan: ShardPlan
) -> EmbeddingShard:
    path = cache.shards_dir / record.file_name
    try:
        size_bytes = path.stat().st_size
    except OSError as error:
        raise CacheIntegrityError(
            f"Registered shard is missing or unreadable: {record.file_name}"
        ) from error
    if size_bytes != record.size_bytes:
        raise CacheIntegrityError(
            f"Registered shard size mismatch: {record.file_name}"
        )
    try:
        actual_sha256 = _file_sha256(path)
    except OSError as error:
        raise CacheIntegrityError(
            f"Registered shard is unreadable: {record.file_name}"
        ) from error
    if actual_sha256 != record.sha256:
        raise CacheIntegrityError(
            f"Registered shard hash mismatch: {record.file_name}"
        )
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise CacheIntegrityError(
            f"Registered shard payload is unreadable: {record.file_name}"
        ) from error
    if not isinstance(payload, Mapping):
        raise CacheIntegrityError(
            f"Registered shard payload must be an object: {record.file_name}"
        )
    if payload.get("schema_name") != _SHARD_SCHEMA_NAME:
        raise CacheIntegrityError(
            f"Registered shard schema_name mismatch: {record.file_name}"
        )
    if payload.get("schema_version") != _SHARD_SCHEMA_VERSION:
        raise CacheIntegrityError(
            f"Registered shard schema_version mismatch: {record.file_name}"
        )
    if payload.get("cache_key") != cache.key.digest:
        raise CacheIntegrityError(
            f"Registered shard cache_key mismatch: {record.file_name}"
        )
    embeddings, availability = _validate_shard_values(
        sample_ids=payload.get("sample_ids", _MISSING),
        embeddings=payload.get("embeddings", _MISSING),
        availability_mask=payload.get("availability_mask", _MISSING),
        plan=plan,
        expected_dtype=cache.key.dtype,
        expected_dimension=record.embedding_shape[1],
        error_type=CacheIntegrityError,
    )
    if tuple(embeddings.shape) != record.embedding_shape:
        raise CacheIntegrityError(
            f"Registered shard embedding shape mismatch: {record.file_name}"
        )
    if tuple(availability.shape) != record.availability_mask_shape:
        raise CacheIntegrityError(
            f"Registered shard availability-mask shape mismatch: {record.file_name}"
        )
    if record.dtype != cache.key.dtype:
        raise CacheIntegrityError(
            f"Registered shard dtype mismatch: {record.file_name}"
        )
    return EmbeddingShard(
        record=record,
        sample_ids=plan.sample_ids,
        embeddings=embeddings,
        availability_mask=availability,
    )


def _registered_records(
    cache: EmbeddingCache, manifest: Mapping[str, object], *, verify_files: bool
) -> tuple[ShardRecord, ...]:
    raw_records = manifest.get("shards")
    if not isinstance(raw_records, list):
        raise CacheSchemaError("manifest shards must be a list")
    plans = shard_plans(cache)
    records = tuple(_record_from_payload(item, plans) for item in raw_records)
    indices = tuple(record.index for record in records)
    if len(set(indices)) != len(indices):
        raise CacheIntegrityError("manifest contains duplicate shard indices")
    records = tuple(sorted(records, key=lambda item: item.index))
    dimension = manifest.get("representation_dimension")
    if records:
        dimensions = {record.embedding_shape[1] for record in records}
        if len(dimensions) != 1 or dimension not in dimensions:
            raise CacheIntegrityError(
                "manifest representation_dimension is inconsistent with shards"
            )
    elif dimension is not None:
        raise CacheIntegrityError(
            "manifest representation_dimension must be null when no shards are registered"
        )
    if verify_files:
        for record in records:
            _load_registered_shard(cache, record, plans[record.index])
    return records


def _manifest_for_cache(cache: EmbeddingCache) -> dict[str, object]:
    """Reload and validate that a manifest still belongs to this open context."""

    if not isinstance(cache, EmbeddingCache):
        raise TypeError("cache must be an EmbeddingCache")
    manifest = _read_manifest(cache.manifest_path)
    differences = _differences(
        {
            "cache_key": cache.key.digest,
            "identity": cache.key.to_dict(),
            "ordered_sample_ids": list(cache.ordered_sample_ids),
        },
        {
            "cache_key": manifest.get("cache_key", _MISSING),
            "identity": manifest.get("identity", _MISSING),
            "ordered_sample_ids": manifest.get("ordered_sample_ids", _MISSING),
        },
    )
    if differences:
        _raise_compatibility(differences)
    storage = manifest.get("storage")
    expected_storage = {
        "shard_size": cache.shard_size,
        "shards_directory": "shards",
    }
    if not isinstance(storage, Mapping):
        raise CacheSchemaError("manifest storage must be an object")
    storage_differences = _differences(expected_storage, storage)
    if storage_differences:
        details = ", ".join(field for field, _, _ in storage_differences)
        raise CacheIntegrityError(
            f"Manifest storage changed after cache open: {details}"
        )
    if not isinstance(manifest.get("shards"), list):
        raise CacheSchemaError("manifest shards must be a list")
    dimension = manifest.get("representation_dimension")
    if dimension is not None and (type(dimension) is not int or dimension < 1):
        raise CacheSchemaError(
            "manifest representation_dimension must be null or an integer >= 1"
        )
    return manifest


def _initialize_cache_lock_file(lock_path: Path) -> None:
    """Atomically publish the byte required by Windows region locking.

    ``O_EXCL`` elects exactly one initializer across both threads and
    processes. Other contenders may observe the path before its byte is fully
    written, but they never write to it and must wait for initialization in
    :func:`_open_initialized_cache_lock_file`.
    """

    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    try:
        file_descriptor = os.open(lock_path, flags, 0o666)
    except FileExistsError:
        return
    try:
        try:
            written = os.write(file_descriptor, b"\0")
            if written != 1:
                raise OSError("cache lock initializer did not write one byte")
            os.fsync(file_descriptor)
        finally:
            os.close(file_descriptor)
    except BaseException:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass
        raise


def _open_initialized_cache_lock_file(lock_path: Path, *, deadline: float):
    """Open a complete lock file, waiting boundedly for another initializer."""

    _initialize_cache_lock_file(lock_path)
    last_error: OSError | None = None
    while True:
        try:
            lock_file = lock_path.open("r+b")
        except (FileNotFoundError, PermissionError) as error:
            last_error = error
        else:
            try:
                initialized = os.fstat(lock_file.fileno()).st_size >= 1
            except BaseException:
                lock_file.close()
                raise
            if initialized:
                return lock_file
            lock_file.close()
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for cache manifest lock initialization: {lock_path}"
            ) from last_error
        time.sleep(0.01)


@contextmanager
def _cache_write_lock(
    cache: EmbeddingCache, *, timeout_seconds: float = 120.0
) -> Iterator[None]:
    """Serialize manifest transactions across threads and local processes."""

    lock_path = cache.cache_dir / ".manifest.lock"
    deadline = time.monotonic() + timeout_seconds
    with _open_initialized_cache_lock_file(
        lock_path, deadline=deadline
    ) as lock_file:
        while True:
            try:
                lock_file.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(
                        lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
                    )
                break
            except OSError as error:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting for cache manifest lock: {lock_path}"
                    ) from error
                time.sleep(0.05)
        try:
            yield
        finally:
            lock_file.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def validate_cache_metadata(
    cache_dir: str | Path,
    expected_key: EmbeddingCacheKey,
    ordered_sample_ids: Sequence[str],
) -> EmbeddingCache:
    """Validate an existing manifest and return its stored shard layout."""

    if not isinstance(expected_key, EmbeddingCacheKey):
        raise TypeError("expected_key must be an EmbeddingCacheKey")
    directory = Path(cache_dir)
    expected_ids = _ordered_ids(ordered_sample_ids)
    manifest_path = directory / "manifest.json"
    manifest = _read_manifest(manifest_path)
    differences = _differences(
        {
            "cache_key": expected_key.digest,
            "identity": expected_key.to_dict(),
            "ordered_sample_ids": list(expected_ids),
        },
        {
            "cache_key": manifest.get("cache_key", _MISSING),
            "identity": manifest.get("identity", _MISSING),
            "ordered_sample_ids": manifest.get("ordered_sample_ids", _MISSING),
        },
    )
    if differences:
        _raise_compatibility(differences)
    storage = manifest.get("storage")
    if not isinstance(storage, Mapping):
        raise CacheSchemaError("manifest storage must be an object")
    shard_size = storage.get("shard_size")
    if type(shard_size) is not int or shard_size < 1:
        raise CacheSchemaError("manifest storage.shard_size must be an integer >= 1")
    if storage.get("shards_directory") != "shards":
        raise CacheSchemaError("manifest storage.shards_directory must be 'shards'")
    if not isinstance(manifest.get("shards"), list):
        raise CacheSchemaError("manifest shards must be a list")
    dimension = manifest.get("representation_dimension")
    if dimension is not None and (type(dimension) is not int or dimension < 1):
        raise CacheSchemaError(
            "manifest representation_dimension must be null or an integer >= 1"
        )
    shards_dir = directory / "shards"
    if not shards_dir.is_dir():
        raise CacheIntegrityError(f"Cache shards directory is missing: {shards_dir}")
    cache = EmbeddingCache(
        key=expected_key,
        cache_dir=directory,
        manifest_path=manifest_path,
        shards_dir=shards_dir,
        ordered_sample_ids=expected_ids,
        shard_size=shard_size,
    )
    _registered_records(cache, manifest, verify_files=True)
    return cache


def open_or_create_embedding_cache(
    paths: ProjectPaths,
    key: EmbeddingCacheKey,
    ordered_sample_ids: Sequence[str],
    *,
    shard_size: int,
) -> EmbeddingCache:
    """Create a new cache or reopen one using its stored operational layout."""

    if not isinstance(paths, ProjectPaths):
        raise TypeError("paths must be a ProjectPaths")
    if not isinstance(key, EmbeddingCacheKey):
        raise TypeError("key must be an EmbeddingCacheKey")
    if type(shard_size) is not int or shard_size < 1:
        raise ValueError("shard_size must be an integer >= 1")
    sample_ids = _ordered_ids(ordered_sample_ids)
    expected_cache = paths.project_root / "cache"
    if paths.cache != expected_cache:
        raise ValueError(
            "ProjectPaths.cache must use the canonical project layout: "
            f"expected {expected_cache}, found {paths.cache}"
        )
    cache_dir = paths.cache / "embeddings" / key.dataset / key.digest
    if cache_dir.exists():
        if not cache_dir.is_dir():
            raise CacheIntegrityError(f"Cache path is not a directory: {cache_dir}")
        return validate_cache_metadata(cache_dir, key, sample_ids)

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = cache_dir.with_name(f".{key.digest}.{uuid4().hex}.tmp")
    staging_dir.mkdir()
    try:
        (staging_dir / "shards").mkdir()
        _atomic_write(
            staging_dir / "manifest.json",
            _json_bytes(_manifest_payload(key, sample_ids, shard_size)),
        )
        try:
            staging_dir.rename(cache_dir)
        except OSError:
            if cache_dir.is_dir():
                shutil.rmtree(staging_dir)
                return validate_cache_metadata(cache_dir, key, sample_ids)
            raise
    except BaseException:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        raise
    return validate_cache_metadata(cache_dir, key, sample_ids)


def completed_shards(cache: EmbeddingCache) -> tuple[ShardRecord, ...]:
    """Return manifest-accepted shards after validating their persisted files."""

    manifest = _manifest_for_cache(cache)
    return _registered_records(cache, manifest, verify_files=True)


def completed_sample_ids(cache: EmbeddingCache) -> tuple[str, ...]:
    """Return accepted sample IDs in canonical order, independent of append order."""

    completed = {record.index for record in completed_shards(cache)}
    return tuple(
        sample_id
        for plan in shard_plans(cache)
        if plan.index in completed
        for sample_id in plan.sample_ids
    )


def pending_shards(cache: EmbeddingCache) -> tuple[ShardPlan, ...]:
    """Return planned shards not registered in the sole completion ledger."""

    completed = {record.index for record in completed_shards(cache)}
    return tuple(plan for plan in shard_plans(cache) if plan.index not in completed)


def orphan_shard_files(cache: EmbeddingCache) -> tuple[Path, ...]:
    """List final shard files that the manifest never accepted."""

    registered = {record.file_name for record in completed_shards(cache)}
    return tuple(
        path
        for path in sorted(cache.shards_dir.glob("shard_*.pt"), key=lambda item: item.name)
        if path.name not in registered
    )


def append_embedding_shard(
    cache: EmbeddingCache,
    *,
    shard_index: int,
    sample_ids: Sequence[str],
    embeddings: torch.Tensor,
    availability_mask: torch.Tensor,
) -> ShardRecord:
    """Atomically persist one shard, then register it in the manifest ledger."""

    if not isinstance(cache, EmbeddingCache):
        raise TypeError("cache must be an EmbeddingCache")
    if type(shard_index) is not int:
        raise TypeError("shard_index must be an integer")
    plans = shard_plans(cache)
    if shard_index < 0 or shard_index >= len(plans):
        raise ValueError(f"shard_index must be in [0, {len(plans) - 1}]")
    plan = plans[shard_index]
    with _cache_write_lock(cache):
        manifest = _manifest_for_cache(cache)
        records = _registered_records(cache, manifest, verify_files=True)
        if shard_index in {record.index for record in records}:
            raise CacheCompatibilityError(f"shard {shard_index} is already completed")
        stored_dimension = manifest.get("representation_dimension")
        validated_embeddings, validated_availability = _validate_shard_values(
            sample_ids=sample_ids,
            embeddings=embeddings,
            availability_mask=availability_mask,
            plan=plan,
            expected_dtype=cache.key.dtype,
            expected_dimension=stored_dimension,
        )
        persisted_embeddings = (
            validated_embeddings.detach().to(device="cpu").contiguous()
        )
        persisted_availability = (
            validated_availability.detach().to(device="cpu").contiguous()
        )
        file_name = f"shard_{shard_index:05d}.pt"
        shard_path = cache.shards_dir / file_name
        _atomic_torch_save(
            shard_path,
            {
                "schema_name": _SHARD_SCHEMA_NAME,
                "schema_version": _SHARD_SCHEMA_VERSION,
                "cache_key": cache.key.digest,
                "sample_ids": list(plan.sample_ids),
                "embeddings": persisted_embeddings,
                "availability_mask": persisted_availability,
            },
        )
        size_bytes = shard_path.stat().st_size
        record = ShardRecord(
            index=shard_index,
            start=plan.start,
            stop=plan.stop,
            sample_count=len(plan.sample_ids),
            file_name=file_name,
            sha256=_file_sha256(shard_path),
            size_bytes=size_bytes,
            embedding_shape=(
                persisted_embeddings.shape[0],
                persisted_embeddings.shape[1],
            ),
            availability_mask_shape=(persisted_availability.shape[0],),
            dtype=cache.key.dtype,
        )
        updated_manifest = dict(manifest)
        updated_manifest["representation_dimension"] = persisted_embeddings.shape[1]
        updated_manifest["shards"] = [
            item.to_dict()
            for item in sorted((*records, record), key=lambda item: item.index)
        ]
        _atomic_write(cache.manifest_path, _json_bytes(updated_manifest))
        return record


def iter_embedding_shards(cache: EmbeddingCache) -> Iterator[EmbeddingShard]:
    """Yield accepted shards in canonical order without full materialization."""

    manifest = _manifest_for_cache(cache)
    records = _registered_records(cache, manifest, verify_files=False)
    plans = shard_plans(cache)
    for record in records:
        yield _load_registered_shard(cache, record, plans[record.index])


def concatenate_embedding_shards(cache: EmbeddingCache) -> ConcatenatedEmbeddings:
    """Materialize a complete cache in its canonical sample order."""

    records = completed_shards(cache)
    completed = {record.index for record in records}
    missing = [plan.index for plan in shard_plans(cache) if plan.index not in completed]
    if missing:
        missing_text = ", ".join(f"shard {index}" for index in missing)
        raise CacheIntegrityError(f"Cannot concatenate incomplete cache; missing {missing_text}")
    shards = tuple(iter_embedding_shards(cache))
    return ConcatenatedEmbeddings(
        sample_ids=tuple(
            sample_id for shard in shards for sample_id in shard.sample_ids
        ),
        embeddings=torch.cat([shard.embeddings for shard in shards], dim=0),
        availability_mask=torch.cat(
            [shard.availability_mask for shard in shards], dim=0
        ),
    )
