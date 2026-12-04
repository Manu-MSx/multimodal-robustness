"""Manifest-backed deterministic preprocessing for the Fashion dataset.

The frozen Packet 019 manifest is the only membership and ordering authority.
Raw paths resolve relative to ``data/raw/fashion/archive``. Raw source files are
read only; processed metadata and label identity are written below
``data/processed/fashion``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Literal, overload

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from robust_mm.config.paths import ProjectPaths, resolve_paths
from robust_mm.data.schema import (
    AvailabilityMask,
    MultimodalSample,
    TaskTargetKind,
)
from robust_mm.data.transforms import (
    load_rgb_image,
    resnet50_preprocessing_metadata,
)


SplitName = Literal["train", "validation", "test"]
_SPLITS = ("train", "validation", "test")
_SPLIT_COLUMNS = ("sample_id", "split", "label", "image_relpath")
_PROCESSED_COLUMNS = (
    "sample_id",
    "split",
    "label",
    "label_index",
    "image_relpath",
    "text",
    "text_original",
    "text_whitespace_changed",
    "image_available",
    "text_available",
)

# Unicode White_Space code points, frozen explicitly rather than delegated to a
# runtime Unicode database. Each maximal run is replaced by one U+0020 SPACE;
# leading and trailing results are removed. No other code point is changed.
_FROZEN_WHITESPACE_CLASS = (
    "\u0009-\u000d\u0020\u0085\u00a0\u1680\u2000-\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)
_FROZEN_WHITESPACE_RUN = re.compile(f"[{_FROZEN_WHITESPACE_CLASS}]+")
_TEXT_PREPROCESSING = {
    "schema": {"name": "fashion_text_preprocessing", "version": 1},
    "protocol_id": "fashion_whitespace_v1",
    "protocol_version": "1.0.0",
    "source_field": "description",
    "rule": (
        "Replace each maximal run of the frozen Unicode White_Space code-point "
        "set with U+0020 SPACE, then remove leading/trailing U+0020 SPACE."
    ),
    "whitespace_code_points": [
        "U+0009-U+000D",
        "U+0020",
        "U+0085",
        "U+00A0",
        "U+1680",
        "U+2000-U+200A",
        "U+2028",
        "U+2029",
        "U+202F",
        "U+205F",
        "U+3000",
    ],
    "non_whitespace_changes": "none",
    "original_storage": "text_original is null unless normalization changed text",
    "empty_text_availability": "available; never interpreted as experimental missingness",
    "source_evidence": {
        "relative_path": (
            "research_data/dataset_documentation/fashion_predecessor_evidence.json"
        ),
        "sha256": "af848b6c2121f2d2a537d4206d7251065024b3efbaf9be154ef44c06b3084c99",
        "claim_ids": ["E004", "E020"],
        "interpretation": (
            "E004 establishes description as the predecessor text field; E020 "
            "records that the historical cleaning constructor is unrecoverable."
        ),
    },
}


@dataclass(frozen=True, slots=True)
class FashionSplitIdentity:
    """External anchor for one immutable split-protocol publication."""

    metadata_sha256: str
    manifest_sha256: str
    mapping_sha256: str
    protocol_id: str
    protocol_version: str
    protocol_status: str = "frozen"


CANONICAL_FASHION_SPLIT_IDENTITY = FashionSplitIdentity(
    metadata_sha256="d4a7bec303b56c39e773038fd09c1e65434b5f6c6d2b5e313b390eef860fc444",
    manifest_sha256="8108fa69d56be62b76e6d8c84e59c8fe11825682bd3d47d3d0fc9e7ec4af1994",
    mapping_sha256="c1b66a2e6fa14732213acc31c8dcccaaadd43cfd58d5896764c801ce3e4bdf0c",
    protocol_id="fashion_new_deterministic_group_stratified",
    protocol_version="1.0.0",
)


@dataclass(frozen=True, slots=True)
class FashionPreparationResult:
    """Paths and verified identities produced by one preprocessing run."""

    metadata_path: Path
    label_map_path: Path
    sample_count: int
    split_counts: Mapping[str, int]
    changed_text_count: int
    split_manifest_sha256: str
    raw_inventory_sha256_before: str
    raw_inventory_sha256_after: str


def fashion_text_preprocessing_metadata() -> dict[str, object]:
    """Return the stable text recipe without exposing mutable internal state."""

    return json.loads(json.dumps(_TEXT_PREPROCESSING, ensure_ascii=False))


def normalize_fashion_text(text: str) -> tuple[str, str | None]:
    """Normalize only the exact whitespace set frozen by protocol version 1."""

    if not isinstance(text, str):
        raise TypeError("Fashion description must be a raw string")
    normalized = _FROZEN_WHITESPACE_RUN.sub(" ", text).strip(" ")
    return normalized, text if normalized != text else None


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_sha256(value: object) -> str:
    serialized = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(serialized).hexdigest()


def _read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Required Fashion artifact is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _read_split_rows(split_path: Path) -> list[dict[str, str]]:
    if not split_path.is_file():
        raise FileNotFoundError(f"Frozen Fashion split manifest is missing: {split_path}")
    with split_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != _SPLIT_COLUMNS:
            raise ValueError("Frozen Fashion split manifest columns are incompatible")
        rows = list(reader)
    if not rows:
        raise ValueError("Frozen Fashion split manifest is empty")
    sample_ids = [row["sample_id"] for row in rows]
    if any(not sample_id for sample_id in sample_ids):
        raise ValueError("Frozen Fashion split contains an empty sample ID")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Frozen Fashion split contains duplicate sample IDs")
    if any(row["split"] not in _SPLITS for row in rows):
        raise ValueError("Frozen Fashion split contains an unknown partition")
    return rows


def _validate_split_identity(
    split_path: Path,
    split_metadata_path: Path,
    split_metadata: Mapping[str, object],
    expected: FashionSplitIdentity,
) -> str:
    protocol = split_metadata.get("split_protocol")
    if not isinstance(protocol, dict):
        raise ValueError("Packet 019 split metadata has no split protocol identity")
    observed_protocol = (
        protocol.get("id"),
        protocol.get("version"),
        protocol.get("status"),
    )
    expected_protocol = (
        expected.protocol_id,
        expected.protocol_version,
        expected.protocol_status,
    )
    if observed_protocol != expected_protocol:
        raise ValueError(
            "Packet 019 split protocol identity changed without an approved anchor"
        )
    manifest_identity = split_metadata.get("manifest")
    if not isinstance(manifest_identity, dict):
        raise ValueError("Packet 019 split metadata has no manifest identity")
    observed = _sha256_file(split_path)
    if (
        manifest_identity.get("sha256") != observed
        or observed != expected.manifest_sha256
    ):
        raise ValueError("Frozen Packet 019 split manifest hash does not match metadata")
    if _sha256_file(split_metadata_path) != expected.metadata_sha256:
        raise ValueError("Frozen Packet 019 split metadata hash changed")
    return observed


def _load_authoritative_mapping(
    split_metadata: Mapping[str, object],
    manifest_rows: Sequence[Mapping[str, str]],
    expected_mapping_sha256: str,
) -> tuple[list[str], dict[str, int], dict[str, object]]:
    value = split_metadata.get("label_mapping")
    if not isinstance(value, dict):
        raise ValueError("Missing authoritative Packet 019 label mapping")
    labels = value.get("labels")
    mapping = value.get("label_to_index")
    class_count = value.get("class_count")
    if (
        not isinstance(labels, list)
        or not labels
        or any(not isinstance(label, str) or not label for label in labels)
        or len(labels) != len(set(labels))
        or not isinstance(mapping, dict)
        or any(not isinstance(key, str) for key in mapping)
        or any(type(index) is not int for index in mapping.values())
        or type(class_count) is not int
    ):
        raise ValueError("Invalid authoritative Packet 019 label mapping")
    if class_count != len(labels) or len(mapping) != len(labels):
        raise ValueError("Invalid authoritative Packet 019 label mapping dimensions")
    if any(mapping.get(label) != index for index, label in enumerate(labels)):
        raise ValueError("Invalid authoritative Packet 019 label mapping order")
    if (
        value.get("sha256") != _canonical_json_sha256(mapping)
        or value.get("sha256") != expected_mapping_sha256
    ):
        raise ValueError("Invalid authoritative Packet 019 label mapping hash")
    manifest_labels = {row["label"] for row in manifest_rows}
    training_labels = {
        row["label"] for row in manifest_rows if row["split"] == "train"
    }
    if set(mapping) != manifest_labels or training_labels != manifest_labels:
        raise ValueError("Invalid authoritative Packet 019 label mapping coverage")
    return list(labels), dict(mapping), dict(value)


def _validate_relative_image_path(row: Mapping[str, str], raw_root: Path) -> None:
    relative = row["image_relpath"]
    posix = PurePosixPath(relative)
    if (
        not relative
        or posix.is_absolute()
        or "\\" in relative
        or any(part in ("", ".", "..") for part in posix.parts)
        or relative != f"data/{row['sample_id']}"
    ):
        raise ValueError(
            f"Invalid Packet 019 image_relpath for {row['sample_id']!r}: {relative!r}"
        )
    resolved = (raw_root / Path(*posix.parts)).resolve()
    try:
        resolved.relative_to(raw_root.resolve())
    except ValueError as error:
        raise ValueError("Fashion image path escapes the raw dataset root") from error
    if not resolved.is_file():
        raise FileNotFoundError(f"Frozen Fashion image is missing: {relative}")


def _read_raw_rows(raw_csv: Path) -> dict[str, dict[str, str]]:
    if not raw_csv.is_file():
        raise FileNotFoundError(f"Fashion raw CSV is missing: {raw_csv}")
    # The stdlib CSV reader performs no implicit NA inference. Literal strings
    # including NA, N/A and NULL therefore remain exact source observations.
    with raw_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        expected = ("image", "description", "display name", "category")
        if tuple(reader.fieldnames or ()) != expected:
            raise ValueError("Fashion raw CSV columns are incompatible")
        rows = list(reader)
    by_id: dict[str, dict[str, str]] = {}
    for row in rows:
        sample_id = row["image"]
        if not sample_id or sample_id in by_id:
            raise ValueError("Fashion raw CSV contains empty or duplicate image IDs")
        by_id[sample_id] = row
    return by_id


def _inventory_entry(root: Path, path: Path) -> dict[str, object]:
    return {
        "relative_path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }


def _build_raw_inventory(raw_root: Path) -> dict[str, object]:
    """Reuse Packet 002/018 canonical streaming inventory construction."""

    paths = sorted(
        (path for path in raw_root.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(raw_root).as_posix(),
    )
    worker_count = min(32, (os.cpu_count() or 1) + 4)
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        entries = list(executor.map(lambda path: _inventory_entry(raw_root, path), paths))
    digest = sha256()
    for entry in entries:
        digest.update(
            (
                f"{entry['relative_path']}\0{entry['size_bytes']}\0"
                f"{entry['sha256']}\n"
            ).encode("utf-8")
        )
    return {
        "file_count": len(entries),
        "aggregate_bytes": sum(int(entry["size_bytes"]) for entry in entries),
        "inventory_sha256": digest.hexdigest(),
        "files": entries,
    }


def _verify_raw_inventory(
    expected: Mapping[str, object], actual: Mapping[str, object], *, stage: str
) -> None:
    fields = ("file_count", "aggregate_bytes", "inventory_sha256", "files")
    if any(expected.get(field) != actual.get(field) for field in fields):
        raise ValueError(
            f"Fashion raw inventory mismatch {stage}; immutable raw data is not "
            "the Packet 002/018 source identity"
        )


def _artifact_paths(paths: ProjectPaths) -> tuple[Path, Path, Path, Path, Path]:
    raw_root = paths.raw_data / "fashion" / "archive"
    split_root = paths.manifests / "splits"
    processed_root = paths.processed_data / "fashion"
    return (
        raw_root,
        split_root / "fashion_split.csv",
        split_root / "fashion_split_metadata.json",
        paths.manifests / "fashion_raw_local.json",
        processed_root,
    )


def _write_text_temporary(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            stream.write(text)
            temporary = Path(stream.name)
        return temporary
    except BaseException:
        if temporary is not None and temporary.exists():
            temporary.unlink()
        raise


def _write_parquet_temporary(
    path: Path,
    columns: Mapping[str, Sequence[object]],
    *,
    schema_metadata: Mapping[bytes, bytes],
) -> Path:
    schema = _processed_arrow_schema().with_metadata(dict(schema_metadata))
    table = pa.Table.from_pydict(dict(columns), schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
        pq.write_table(
            table,
            temporary,
            compression="zstd",
            use_dictionary=("split", "label"),
            write_statistics=True,
        )
        return temporary
    except BaseException:
        if temporary is not None and temporary.exists():
            temporary.unlink()
        raise


def _processed_arrow_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("sample_id", pa.string(), nullable=False),
            pa.field("split", pa.string(), nullable=False),
            pa.field("label", pa.string(), nullable=False),
            pa.field("label_index", pa.int16(), nullable=False),
            pa.field("image_relpath", pa.string(), nullable=False),
            pa.field("text", pa.string(), nullable=False),
            pa.field("text_original", pa.string(), nullable=True),
            pa.field("text_whitespace_changed", pa.bool_(), nullable=False),
            pa.field("image_available", pa.bool_(), nullable=False),
            pa.field("text_available", pa.bool_(), nullable=False),
        ]
    )


def _logical_rows_sha256(columns: Mapping[str, Sequence[object]]) -> str:
    """Hash canonical logical rows without relying on Parquet serialization."""

    row_count = len(columns["sample_id"])
    if any(len(columns[column]) != row_count for column in _PROCESSED_COLUMNS):
        raise ValueError("Processed Fashion columns have inconsistent lengths")
    digest = sha256()
    for index in range(row_count):
        row = {column: columns[column][index] for column in _PROCESSED_COLUMNS}
        digest.update(
            json.dumps(
                row,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def prepare_fashion(
    project_root_override: str | Path | None = None,
    *,
    expected_split_identity: FashionSplitIdentity = CANONICAL_FASHION_SPLIT_IDENTITY,
) -> FashionPreparationResult:
    """Build canonical metadata from frozen membership without touching raw data."""

    paths = resolve_paths(project_root_override)
    raw_root, split_path, split_metadata_path, raw_manifest_path, output_root = (
        _artifact_paths(paths)
    )
    split_metadata = _read_json(split_metadata_path)
    split_sha256 = _validate_split_identity(
        split_path,
        split_metadata_path,
        split_metadata,
        expected_split_identity,
    )

    manifest_rows = _read_split_rows(split_path)
    labels, label_to_index, authoritative_mapping = _load_authoritative_mapping(
        split_metadata,
        manifest_rows,
        expected_split_identity.mapping_sha256,
    )
    raw_by_id = _read_raw_rows(raw_root / "data.csv")
    manifest_ids = {row["sample_id"] for row in manifest_rows}
    if set(raw_by_id) != manifest_ids:
        raise ValueError("Frozen Fashion split membership does not equal the raw CSV")

    expected_inventory = _read_json(raw_manifest_path)
    before_inventory = _build_raw_inventory(raw_root)
    _verify_raw_inventory(expected_inventory, before_inventory, stage="before preprocessing")

    processed: dict[str, list[object]] = {column: [] for column in _PROCESSED_COLUMNS}
    split_counts = {split: 0 for split in _SPLITS}
    changed_text_count = 0
    for manifest_row in manifest_rows:
        _validate_relative_image_path(manifest_row, raw_root)
        sample_id = manifest_row["sample_id"]
        raw_row = raw_by_id[sample_id]
        if raw_row["category"] != manifest_row["label"]:
            raise ValueError(f"Raw/frozen label mismatch for {sample_id!r}")
        normalized_text, original_text = normalize_fashion_text(raw_row["description"])
        changed = original_text is not None
        changed_text_count += int(changed)
        split_counts[manifest_row["split"]] += 1

        processed["sample_id"].append(sample_id)
        processed["split"].append(manifest_row["split"])
        processed["label"].append(manifest_row["label"])
        processed["label_index"].append(label_to_index[manifest_row["label"]])
        processed["image_relpath"].append(manifest_row["image_relpath"])
        processed["text"].append(normalized_text)
        processed["text_original"].append(original_text)
        processed["text_whitespace_changed"].append(changed)
        processed["image_available"].append(True)
        processed["text_available"].append(True)

    logical_rows_sha256 = _logical_rows_sha256(processed)
    label_map = {
        "schema": {"name": "fashion_label_map", "version": 1},
        "dataset": "fashion",
        "source": "Packet 019 frozen label_mapping",
        "source_split_manifest": {
            "relative_path": "manifests/splits/fashion_split.csv",
            "sha256": split_sha256,
        },
        "class_count": len(labels),
        "labels": labels,
        "label_to_index": label_to_index,
        "mapping_sha256": authoritative_mapping["sha256"],
        "ordering": authoritative_mapping.get("ordering"),
        "image_relpath_base": {
            "relative_path": "data/raw/fashion/archive",
            "rule": "Resolve Packet 019 image_relpath beneath this dataset root.",
        },
        "processed_metadata": {
            "schema": "fashion_processed_metadata_v1",
            "row_count": len(manifest_rows),
            "logical_rows_sha256": logical_rows_sha256,
        },
    }
    label_map_path = output_root / "label_map.json"
    metadata_path = output_root / "metadata.parquet"
    schema_metadata = {
        b"robust_mm.schema": b"fashion_processed_metadata_v1",
        b"robust_mm.dataset": b"fashion",
        b"robust_mm.source_split_manifest_sha256": split_sha256.encode("ascii"),
        b"robust_mm.raw_inventory_sha256": str(
            before_inventory["inventory_sha256"]
        ).encode("ascii"),
        b"robust_mm.label_mapping_sha256": str(
            authoritative_mapping["sha256"]
        ).encode("ascii"),
        b"robust_mm.image_relpath_base": b"data/raw/fashion/archive",
        b"robust_mm.logical_rows_sha256": logical_rows_sha256.encode("ascii"),
        b"robust_mm.text_preprocessing": json.dumps(
            _TEXT_PREPROCESSING,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        b"robust_mm.image_preprocessing": json.dumps(
            resnet50_preprocessing_metadata(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
    }
    temporary_label_map: Path | None = None
    temporary_metadata: Path | None = None
    try:
        temporary_label_map = _write_text_temporary(
            label_map_path,
            json.dumps(label_map, ensure_ascii=False, indent=2) + "\n",
        )
        temporary_metadata = _write_parquet_temporary(
            metadata_path,
            processed,
            schema_metadata=schema_metadata,
        )

        after_inventory = _build_raw_inventory(raw_root)
        _verify_raw_inventory(
            expected_inventory, after_inventory, stage="after preprocessing"
        )
        if before_inventory != after_inventory:
            raise RuntimeError("Fashion raw inventory changed during preprocessing")

        # Each replacement is atomic. The shared logical-row identity stored in
        # both outputs lets the loader reject a mixed pair after interruption.
        os.replace(temporary_metadata, metadata_path)
        temporary_metadata = None
        os.replace(temporary_label_map, label_map_path)
        temporary_label_map = None
    finally:
        for temporary in (temporary_metadata, temporary_label_map):
            if temporary is not None and temporary.exists():
                temporary.unlink()

    return FashionPreparationResult(
        metadata_path=metadata_path,
        label_map_path=label_map_path,
        sample_count=len(manifest_rows),
        split_counts=split_counts,
        changed_text_count=changed_text_count,
        split_manifest_sha256=split_sha256,
        raw_inventory_sha256_before=str(before_inventory["inventory_sha256"]),
        raw_inventory_sha256_after=str(after_inventory["inventory_sha256"]),
    )


class FashionDataset(Sequence[MultimodalSample]):
    """Ordered raw-schema view of the canonical processed Fashion metadata."""

    def __init__(
        self,
        project_root_override: str | Path | None = None,
        *,
        split: SplitName | None = None,
        expected_split_identity: FashionSplitIdentity = CANONICAL_FASHION_SPLIT_IDENTITY,
    ) -> None:
        if split is not None and split not in _SPLITS:
            raise ValueError(f"Fashion split must be one of {_SPLITS}")
        paths = resolve_paths(project_root_override)
        (
            raw_root,
            split_path,
            split_metadata_path,
            raw_manifest_path,
            output_root,
        ) = _artifact_paths(paths)
        split_metadata = _read_json(split_metadata_path)
        split_sha256 = _validate_split_identity(
            split_path,
            split_metadata_path,
            split_metadata,
            expected_split_identity,
        )
        frozen_rows = _read_split_rows(split_path)
        labels, label_to_index, authoritative_mapping = _load_authoritative_mapping(
            split_metadata,
            frozen_rows,
            expected_split_identity.mapping_sha256,
        )
        raw_manifest = _read_json(raw_manifest_path)
        raw_inventory_sha256 = raw_manifest.get("inventory_sha256")
        if not isinstance(raw_inventory_sha256, str) or len(raw_inventory_sha256) != 64:
            raise ValueError("Fashion raw manifest has no valid inventory identity")

        metadata_path = output_root / "metadata.parquet"
        label_map_path = output_root / "label_map.json"
        if not metadata_path.is_file() or not label_map_path.is_file():
            raise FileNotFoundError("Fashion processed artifacts are missing; run preparation")
        persisted_mapping = _read_json(label_map_path)
        processed_identity = persisted_mapping.get("processed_metadata")
        expected_label_fields = {
            "schema": {"name": "fashion_label_map", "version": 1},
            "dataset": "fashion",
            "source": "Packet 019 frozen label_mapping",
            "source_split_manifest": {
                "relative_path": "manifests/splits/fashion_split.csv",
                "sha256": split_sha256,
            },
            "class_count": len(labels),
            "labels": labels,
            "label_to_index": label_to_index,
            "mapping_sha256": authoritative_mapping["sha256"],
            "ordering": authoritative_mapping.get("ordering"),
            "image_relpath_base": {
                "relative_path": "data/raw/fashion/archive",
                "rule": "Resolve Packet 019 image_relpath beneath this dataset root.",
            },
        }
        if any(
            persisted_mapping.get(key) != value
            for key, value in expected_label_fields.items()
        ) or not isinstance(processed_identity, dict):
            raise ValueError("Processed Fashion label map is not Packet 019 identity")

        table = pq.read_table(metadata_path)
        if not table.schema.remove_metadata().equals(_processed_arrow_schema()):
            raise ValueError("Processed Fashion metadata columns are incompatible")
        actual_schema_metadata = table.schema.metadata or {}
        expected_schema_metadata = {
            b"robust_mm.schema": b"fashion_processed_metadata_v1",
            b"robust_mm.dataset": b"fashion",
            b"robust_mm.source_split_manifest_sha256": split_sha256.encode("ascii"),
            b"robust_mm.raw_inventory_sha256": raw_inventory_sha256.encode("ascii"),
            b"robust_mm.label_mapping_sha256": str(
                authoritative_mapping["sha256"]
            ).encode("ascii"),
            b"robust_mm.image_relpath_base": b"data/raw/fashion/archive",
            b"robust_mm.text_preprocessing": json.dumps(
                _TEXT_PREPROCESSING,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8"),
            b"robust_mm.image_preprocessing": json.dumps(
                resnet50_preprocessing_metadata(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8"),
        }
        if any(
            actual_schema_metadata.get(key) != value
            for key, value in expected_schema_metadata.items()
        ):
            raise ValueError("Processed Fashion Parquet identity metadata is invalid")
        columns = table.to_pydict()
        logical_rows_sha256 = _logical_rows_sha256(columns)
        if (
            actual_schema_metadata.get(b"robust_mm.logical_rows_sha256")
            != logical_rows_sha256.encode("ascii")
            or processed_identity.get("logical_rows_sha256")
            != logical_rows_sha256
            or processed_identity.get("schema") != "fashion_processed_metadata_v1"
            or processed_identity.get("row_count") != table.num_rows
        ):
            raise ValueError("Processed Fashion logical text/provenance identity is invalid")
        records = [
            {column: columns[column][index] for column in _PROCESSED_COLUMNS}
            for index in range(table.num_rows)
        ]
        if len(records) != len(frozen_rows):
            raise ValueError("Processed Fashion metadata membership is incomplete")
        raw_by_id = _read_raw_rows(raw_root / "data.csv")
        for record, frozen in zip(records, frozen_rows, strict=True):
            for field in _SPLIT_COLUMNS:
                if record[field] != frozen[field]:
                    raise ValueError(
                        "Processed Fashion metadata order/membership differs from Packet 019"
                    )
            if record["label_index"] != label_to_index[record["label"]]:
                raise ValueError("Processed Fashion label index differs from Packet 019")
            expected_text, expected_original = normalize_fashion_text(
                raw_by_id[str(record["sample_id"])]["description"]
            )
            if (
                record["text"] != expected_text
                or record["text_original"] != expected_original
                or record["text_whitespace_changed"]
                is not (expected_original is not None)
            ):
                raise ValueError("Processed Fashion text/provenance differs from raw source")
            if (
                record["image_available"] is not True
                or record["text_available"] is not True
            ):
                raise ValueError("Packet 020 metadata must not apply modality corruption")
        self._raw_root = raw_root
        self._records = (
            records if split is None else [row for row in records if row["split"] == split]
        )

    def __len__(self) -> int:
        return len(self._records)

    @overload
    def __getitem__(self, index: int) -> MultimodalSample: ...

    @overload
    def __getitem__(self, index: slice) -> list[MultimodalSample]: ...

    def __getitem__(
        self, index: int | slice
    ) -> MultimodalSample | list[MultimodalSample]:
        if isinstance(index, slice):
            return [self._sample_from_record(row) for row in self._records[index]]
        return self._sample_from_record(self._records[index])

    def _sample_from_record(self, row: Mapping[str, object]) -> MultimodalSample:
        provenance: dict[str, object] = {
            "split": row["split"],
            "label": row["label"],
            "image_relpath": row["image_relpath"],
            "text_whitespace_changed": row["text_whitespace_changed"],
            "text_preprocessing_protocol": _TEXT_PREPROCESSING["protocol_id"],
        }
        if row["text_original"] is not None:
            provenance["text_original"] = row["text_original"]
        image_parts = PurePosixPath(str(row["image_relpath"])).parts
        return MultimodalSample(
            sample_id=str(row["sample_id"]),
            image_path=self._raw_root / Path(*image_parts),
            text=str(row["text"]),
            target=int(row["label_index"]),
            dataset="fashion",
            target_kind=TaskTargetKind.MULTICLASS,
            availability=AvailabilityMask(image=True, text=True),
            provenance=provenance,
        )

    def load_image(self, index: int) -> Image.Image:
        """Decode a sample image on demand as RGB without altering raw bytes."""

        sample = self[index]
        if sample.image_path is None or not sample.availability.image:
            raise ValueError("Cannot load an unavailable Fashion image")
        return load_rgb_image(sample.image_path)
