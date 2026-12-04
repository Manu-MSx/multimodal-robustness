"""Deterministic manifest-backed preprocessing for the raw MM-IMDb dataset.

Packet 023's frozen manifest is the sole membership and row-order authority.
This module reads the paired raw JSON/poster records without modifying them and
publishes portable raw-reference metadata; it never uses historical word2vec or
VGG feature artifacts.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from typing import Literal, overload

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from robust_mm.config.paths import ProjectPaths, resolve_paths
from robust_mm.data.schema import AvailabilityMask, MultimodalSample, TaskTargetKind
from robust_mm.data.transforms import load_rgb_image, resnet50_preprocessing_metadata


SplitName = Literal["train", "validation", "test"]
_SPLITS = ("train", "validation", "test")
_SPLIT_COLUMNS = ("sample_id", "split", "labels_json", "image_relpath")
_PROCESSED_COLUMNS = (
    "sample_id",
    "split",
    "labels_json",
    "target_vector",
    "image_relpath",
    "text",
    "text_original",
    "text_whitespace_changed",
    "plot_entry_count",
    "selected_plot_index",
    "selected_raw_text_sha256",
    "selected_text_empty",
    "image_available",
    "text_available",
)

# Frozen explicitly so behavior does not drift with a runtime Unicode database.
_FROZEN_WHITESPACE_CLASS = (
    "\u0009-\u000d\u0020\u0085\u00a0\u1680\u2000-\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)
_FROZEN_WHITESPACE_RUN = re.compile(f"[{_FROZEN_WHITESPACE_CLASS}]+")
_TEXT_PREPROCESSING = {
    "schema": {"name": "mmimdb_text_preprocessing", "version": 1},
    "protocol_id": "mmimdb_longest_raw_plot_whitespace_v1",
    "protocol_version": "1.0.0",
    "source_field": "plot",
    "selection_rule": (
        "Select the raw list entry maximizing len(raw_plot_string) before "
        "normalization; ties resolve to the earliest source-list index."
    ),
    "source_list_order_preserved": True,
    "normalization_rule": (
        "On the selected string only, replace each maximal run of the frozen "
        "Unicode White_Space set with U+0020 SPACE, then strip leading/trailing "
        "U+0020 SPACE. No other code point changes."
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
    "historical_reproduction_boundary": {
        "selection_rule_reproduced": True,
        "historical_text_cleaning_reproduced": False,
        "reason": (
            "The new DistilBERT protocol preserves case, punctuation, digits and "
            "Unicode semantics; historical lowercasing/token cleaning is excluded."
        ),
    },
    "original_storage": (
        "text_original is null unless whitespace normalization changed the "
        "selected raw string"
    ),
    "empty_text_availability": (
        "available; an empty selected string is not experimental missingness"
    ),
}

_HISTORICAL_SOURCE_EVIDENCE = {
    "repository": "johnarevalo/gmu-mmimdb",
    "commit": "95226b0d265743e7a9330549bc35b95fcb60e1dd",
    "make_dataset": {
        "relative_path": "make_dataset.py",
        "url": (
            "https://github.com/johnarevalo/gmu-mmimdb/blob/"
            "95226b0d265743e7a9330549bc35b95fcb60e1dd/make_dataset.py"
        ),
        "sha256": "6191d779752d9204788aff2c2f0a3df9cd0e3f3d659910e33954fc1477a7efb9",
        "observed_rule": (
            "numpy argmax over raw plot-string lengths (earliest tie), then "
            "Counter(...).most_common() and the first n_classes targets"
        ),
    },
    "configuration": {
        "relative_path": "gmu.json",
        "url": (
            "https://github.com/johnarevalo/gmu-mmimdb/blob/"
            "95226b0d265743e7a9330549bc35b95fcb60e1dd/gmu.json"
        ),
        "sha256": "1f1a9581a41bb36c2bf98ff247840c582068b2065a38a5e0ae9028510875cb8b",
        "n_classes": 23,
    },
}


@dataclass(frozen=True, slots=True)
class MMIMDbSplitIdentity:
    """External anchor for one immutable Packet 023 split publication."""

    metadata_sha256: str
    manifest_sha256: str
    mapping_sha256: str
    protocol_id: str
    protocol_version: str
    protocol_status: str = "frozen"
    historical_model_class_count: int = 23


CANONICAL_MMIMDB_SPLIT_IDENTITY = MMIMDbSplitIdentity(
    metadata_sha256="defd42f6d7b93db8858a9b275ff13a682a7518ef563cfaa34fb2fefc10b58b54",
    manifest_sha256="dc631674eb992ebf3617715a0ac395c76ecb2048859b834c68afb9c198f5d422",
    mapping_sha256="986ad983fd99844ddf79f79fd2af5675352bfee138e89b94a12285541be040a2",
    protocol_id="mmimdb_released_split_reproduction",
    protocol_version="1.0.0",
)


@dataclass(frozen=True, slots=True)
class PlotSelection:
    entry_count: int
    selected_index: int
    raw_text: str
    raw_text_sha256: str
    normalized_text: str
    original_text: str | None


@dataclass(frozen=True, slots=True)
class MMIMDbPreparationResult:
    metadata_path: Path
    label_map_path: Path
    sample_count: int
    split_counts: Mapping[str, int]
    changed_text_count: int
    selected_empty_text_count: int
    split_manifest_sha256: str
    logical_rows_sha256: str
    raw_inventory_trusted_sha256: str
    raw_inventory_verified_sha256: str


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_sha256(value: object) -> str:
    serialized = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256(serialized).hexdigest()


def mmimdb_text_preprocessing_metadata() -> dict[str, object]:
    return json.loads(json.dumps(_TEXT_PREPROCESSING, ensure_ascii=False))


def normalize_mmimdb_text(text: str) -> tuple[str, str | None]:
    """Normalize only the protocol's frozen whitespace set."""

    if not isinstance(text, str):
        raise TypeError("MM-IMDb selected plot must be a raw string")
    normalized = _FROZEN_WHITESPACE_RUN.sub(" ", text).strip(" ")
    return normalized, text if normalized != text else None


def select_mmimdb_plot(plot: object) -> PlotSelection:
    """Reproduce historical raw-length selection, then normalize whitespace."""

    if not isinstance(plot, list) or not plot:
        raise ValueError("MM-IMDb plot must be a non-empty raw list")
    if any(not isinstance(entry, str) for entry in plot):
        raise ValueError("MM-IMDb plot entries must all be raw strings")
    selected_index = max(range(len(plot)), key=lambda index: len(plot[index]))
    raw_text = plot[selected_index]
    normalized_text, original_text = normalize_mmimdb_text(raw_text)
    return PlotSelection(
        entry_count=len(plot),
        selected_index=selected_index,
        raw_text=raw_text,
        raw_text_sha256=sha256(raw_text.encode("utf-8")).hexdigest(),
        normalized_text=normalized_text,
        original_text=original_text,
    )


def _read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Required MM-IMDb artifact is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _read_split_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Frozen MM-IMDb split manifest is missing: {path}")
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != _SPLIT_COLUMNS:
            raise ValueError("Frozen MM-IMDb split manifest columns are incompatible")
        rows = list(reader)
    sample_ids = [row["sample_id"] for row in rows]
    if not rows or any(not sample_id for sample_id in sample_ids):
        raise ValueError("Frozen MM-IMDb split has no complete membership")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Frozen MM-IMDb split contains duplicate sample IDs")
    if any(row["split"] not in _SPLITS for row in rows):
        raise ValueError("Frozen MM-IMDb split contains an unknown partition")
    return rows


def _validate_split_identity(
    split_path: Path,
    metadata_path: Path,
    metadata: Mapping[str, object],
    expected: MMIMDbSplitIdentity,
) -> str:
    protocol = metadata.get("split_protocol")
    if not isinstance(protocol, dict):
        raise ValueError("Packet 023 split metadata has no protocol identity")
    if (
        protocol.get("id"),
        protocol.get("version"),
        protocol.get("status"),
    ) != (
        expected.protocol_id,
        expected.protocol_version,
        expected.protocol_status,
    ):
        raise ValueError("Packet 023 split protocol identity changed")
    manifest = metadata.get("manifest")
    observed = _sha256_file(split_path)
    if (
        not isinstance(manifest, dict)
        or manifest.get("sha256") != observed
        or observed != expected.manifest_sha256
    ):
        raise ValueError("Frozen Packet 023 split manifest hash does not match metadata")
    if _sha256_file(metadata_path) != expected.metadata_sha256:
        raise ValueError("Frozen Packet 023 split metadata hash changed")
    return observed


def _load_raw_label_space(
    metadata: Mapping[str, object], expected_mapping_sha256: str
) -> tuple[list[str], dict[str, int], dict[str, object]]:
    value = metadata.get("raw_manifest_labels")
    if not isinstance(value, dict):
        raise ValueError("Packet 023 has no frozen raw label vocabulary")
    labels = value.get("vocabulary")
    mapping = value.get("label_to_index")
    class_count = value.get("class_count")
    if (
        not isinstance(labels, list)
        or not labels
        or any(not isinstance(label, str) or not label for label in labels)
        or len(labels) != len(set(labels))
        or not isinstance(mapping, dict)
        or any(type(index) is not int for index in mapping.values())
        or type(class_count) is not int
        or class_count != len(labels)
        or len(mapping) != len(labels)
        or any(mapping.get(label) != index for index, label in enumerate(labels))
        or value.get("sha256") != _canonical_json_sha256(mapping)
        or value.get("sha256") != expected_mapping_sha256
    ):
        raise ValueError("Packet 023 raw label vocabulary is invalid")
    return list(labels), dict(mapping), dict(value)


def _validate_relative_paths(row: Mapping[str, str], raw_root: Path) -> tuple[Path, Path]:
    relative = row["image_relpath"]
    posix = PurePosixPath(relative)
    expected = f"mmimdb/dataset/{row['sample_id']}.jpeg"
    if (
        not relative
        or posix.is_absolute()
        or "\\" in relative
        or any(part in ("", ".", "..") for part in posix.parts)
        or relative != expected
    ):
        raise ValueError(f"Invalid Packet 023 image_relpath: {relative!r}")
    image_path = (raw_root / Path(*posix.parts)).resolve()
    json_path = image_path.with_suffix(".json")
    try:
        image_path.relative_to(raw_root.resolve())
        json_path.relative_to(raw_root.resolve())
    except ValueError as error:
        raise ValueError("MM-IMDb raw reference escapes the dataset root") from error
    if not image_path.is_file():
        raise FileNotFoundError(f"Frozen MM-IMDb poster is missing: {relative}")
    if not json_path.is_file():
        raise FileNotFoundError(f"Frozen MM-IMDb JSON is missing: {json_path}")
    return image_path, json_path


def _parse_labels_json(value: str, mapping: Mapping[str, int]) -> list[str]:
    try:
        labels = json.loads(value)
    except json.JSONDecodeError as error:
        raise ValueError("Frozen MM-IMDb labels_json is invalid") from error
    if (
        not isinstance(labels, list)
        or not labels
        or any(not isinstance(label, str) or label not in mapping for label in labels)
        or len(labels) != len(set(labels))
        or labels != sorted(labels, key=mapping.__getitem__)
        or value != json.dumps(labels, ensure_ascii=False, separators=(",", ":"))
    ):
        raise ValueError("Frozen MM-IMDb labels_json is not canonical")
    return labels


def _inventory_entry(root: Path, path: Path) -> dict[str, object]:
    return {
        "relative_path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }


def _build_raw_inventory(raw_root: Path) -> dict[str, object]:
    """Reuse Packet 003/022's streaming inventory identity construction."""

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
            f"{entry['relative_path']}\0{entry['size_bytes']}\0{entry['sha256']}\n".encode(
                "utf-8"
            )
        )
    return {
        "file_count": len(entries),
        "aggregate_bytes": sum(int(entry["size_bytes"]) for entry in entries),
        "inventory_sha256": digest.hexdigest(),
        "files": entries,
    }


def _verify_raw_inventory(expected: Mapping[str, object], actual: Mapping[str, object]) -> None:
    fields = ("file_count", "aggregate_bytes", "inventory_sha256", "files")
    if any(expected.get(field) != actual.get(field) for field in fields):
        raise ValueError(
            "MM-IMDb post-preprocessing raw inventory differs from the trusted "
            "Packet 003/022 identity"
        )


def _artifact_paths(paths: ProjectPaths) -> tuple[Path, Path, Path, Path, Path]:
    split_root = paths.manifests / "splits"
    return (
        paths.raw_data / "mmimdb",
        split_root / "mmimdb_split.csv",
        split_root / "mmimdb_split_metadata.json",
        paths.manifests / "mmimdb_raw_local.json",
        paths.processed_data / "mmimdb",
    )


def _processed_arrow_schema(label_count: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("sample_id", pa.string(), nullable=False),
            pa.field("split", pa.string(), nullable=False),
            pa.field("labels_json", pa.string(), nullable=False),
            pa.field(
                "target_vector", pa.list_(pa.int8(), list_size=label_count), nullable=False
            ),
            pa.field("image_relpath", pa.string(), nullable=False),
            pa.field("text", pa.string(), nullable=False),
            pa.field("text_original", pa.string(), nullable=True),
            pa.field("text_whitespace_changed", pa.bool_(), nullable=False),
            pa.field("plot_entry_count", pa.int16(), nullable=False),
            pa.field("selected_plot_index", pa.int16(), nullable=False),
            pa.field("selected_raw_text_sha256", pa.string(), nullable=False),
            pa.field("selected_text_empty", pa.bool_(), nullable=False),
            pa.field("image_available", pa.bool_(), nullable=False),
            pa.field("text_available", pa.bool_(), nullable=False),
        ]
    )


def _logical_rows_sha256(columns: Mapping[str, Sequence[object]]) -> str:
    row_count = len(columns["sample_id"])
    if any(len(columns[column]) != row_count for column in _PROCESSED_COLUMNS):
        raise ValueError("Processed MM-IMDb columns have inconsistent lengths")
    digest = sha256()
    for index in range(row_count):
        row = {column: columns[column][index] for column in _PROCESSED_COLUMNS}
        digest.update(
            json.dumps(
                row, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def _image_preprocessing_record() -> dict[str, object]:
    recipe = resnet50_preprocessing_metadata()
    return {
        "shared_implementation": "robust_mm.data.transforms",
        "inherited_implementation_protocol_id": recipe["protocol_id"],
        "dataset_neutral_recipe_alias": "resnet50_imagenet1k_v2_shared_recipe_v1",
        "recipe_sha256": _canonical_json_sha256(recipe),
        "recipe": recipe,
        "identity_note": (
            "The inherited implementation ID contains 'fashion' but the recipe is "
            "shared and dataset-neutral; do not interpret that name as a different "
            "scientific transform. Resolve the alias before encoder/cache extraction."
        ),
        "resolution_required_before_packets": ["033", "034"],
    }


def _historical_projection(
    raw_records: Mapping[str, Mapping[str, object]],
    labels: Sequence[str],
    label_to_index: Mapping[str, int],
    class_count: int,
) -> tuple[dict[str, object], dict[str, int]]:
    if not 1 <= class_count <= len(labels):
        raise ValueError("Historical MM-IMDb model class count is invalid")
    counts = Counter[str]()
    first_seen: dict[str, int] = {}
    encounter = 0
    for sample_id in sorted(raw_records):
        genres = raw_records[sample_id]["genres"]
        assert isinstance(genres, list)
        for genre in genres:
            assert isinstance(genre, str)
            counts[genre] += 1
            if genre not in first_seen:
                first_seen[genre] = encounter
            encounter += 1
    ordered = sorted(labels, key=lambda label: (-counts[label], first_seen[label]))
    selected = ordered[:class_count]
    excluded = [label for label in labels if label not in set(selected)]
    projection = {
        "status": "frozen_predeclared_benchmark_modeling_space",
        "role": (
            "Later training/evaluation projection; not the stored lossless target vector"
        ),
        "class_count": class_count,
        "labels": selected,
        "model_label_to_index": {label: index for index, label in enumerate(selected)},
        "raw_indices": [label_to_index[label] for label in selected],
        "excluded_raw_labels": excluded,
        "excluded_raw_indices": [label_to_index[label] for label in excluded],
        "selection_basis": "raw label frequency only",
        "ordering_rule": (
            "Historical Counter.most_common frequency-descending order; source "
            "encounter order breaks ties. No model, validation or test performance used."
        ),
        "raw_frequency": {label: counts[label] for label in labels},
        "source_evidence": _HISTORICAL_SOURCE_EVIDENCE,
        "original_processed_artifact_verification": {
            "status": "not_available_locally",
            "used": False,
            "note": (
                "The historical HDF5/metadata.npy artifacts were deliberately not "
                "used; projection was independently reconstructed from frozen source "
                "code/configuration and current immutable raw records."
            ),
        },
    }
    return projection, dict(counts)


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
    label_count: int,
    schema_metadata: Mapping[bytes, bytes],
) -> Path:
    table = pa.Table.from_pydict(
        dict(columns),
        schema=_processed_arrow_schema(label_count).with_metadata(dict(schema_metadata)),
    )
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
            use_dictionary=("split",),
            write_statistics=True,
        )
        return temporary
    except BaseException:
        if temporary is not None and temporary.exists():
            temporary.unlink()
        raise


def prepare_mmimdb(
    project_root_override: str | Path | None = None,
    *,
    expected_split_identity: MMIMDbSplitIdentity = CANONICAL_MMIMDB_SPLIT_IDENTITY,
) -> MMIMDbPreparationResult:
    """Publish deterministic portable metadata from the frozen raw population."""

    paths = resolve_paths(project_root_override)
    raw_root, split_path, metadata_path, raw_manifest_path, output_root = (
        _artifact_paths(paths)
    )
    split_metadata = _read_json(metadata_path)
    split_sha256 = _validate_split_identity(
        split_path, metadata_path, split_metadata, expected_split_identity
    )
    manifest_rows = _read_split_rows(split_path)
    labels, label_to_index, raw_label_space = _load_raw_label_space(
        split_metadata, expected_split_identity.mapping_sha256
    )
    if len(manifest_rows) != split_metadata.get("manifest", {}).get("row_count"):
        raise ValueError("Packet 023 manifest row count changed")

    expected_inventory = _read_json(raw_manifest_path)
    trusted_inventory_sha256 = expected_inventory.get("inventory_sha256")
    if not isinstance(trusted_inventory_sha256, str) or len(trusted_inventory_sha256) != 64:
        raise ValueError("MM-IMDb trusted raw inventory has no valid identity")

    raw_records: dict[str, dict[str, object]] = {}
    parsed_manifest_labels: dict[str, list[str]] = {}
    for row in manifest_rows:
        _, json_path = _validate_relative_paths(row, raw_root)
        raw = _read_json(json_path)
        genres = raw.get("genres")
        if (
            not isinstance(genres, list)
            or not genres
            or any(not isinstance(label, str) or label not in label_to_index for label in genres)
            or len(genres) != len(set(genres))
        ):
            raise ValueError(f"Invalid raw MM-IMDb genres for {row['sample_id']}")
        manifest_labels = _parse_labels_json(row["labels_json"], label_to_index)
        ordered_raw_genres = sorted(genres, key=label_to_index.__getitem__)
        if ordered_raw_genres != manifest_labels:
            raise ValueError(f"Raw/frozen genre mismatch for {row['sample_id']}")
        raw_records[row["sample_id"]] = raw
        parsed_manifest_labels[row["sample_id"]] = manifest_labels
    if len(raw_records) != len(manifest_rows):
        raise ValueError("Frozen MM-IMDb membership is incomplete")

    projection, observed_counts = _historical_projection(
        raw_records,
        labels,
        label_to_index,
        expected_split_identity.historical_model_class_count,
    )
    expected_per_split = raw_label_space.get("per_split_frequency")
    observed_per_split = {
        split: {label: 0 for label in labels} for split in _SPLITS
    }

    processed: dict[str, list[object]] = {column: [] for column in _PROCESSED_COLUMNS}
    split_counts = {split: 0 for split in _SPLITS}
    changed_text_count = 0
    raw_empty_entry_count = 0
    records_with_empty_entries = 0
    selected_empty_text_count = 0
    for row in manifest_rows:
        raw = raw_records[row["sample_id"]]
        plot = raw.get("plot")
        selection = select_mmimdb_plot(plot)
        assert isinstance(plot, list)
        empty_entries = sum(entry == "" for entry in plot)
        raw_empty_entry_count += empty_entries
        records_with_empty_entries += int(empty_entries > 0)
        selected_empty = selection.normalized_text == ""
        selected_empty_text_count += int(selected_empty)
        changed = selection.original_text is not None
        changed_text_count += int(changed)
        split_counts[row["split"]] += 1

        target = [0] * len(labels)
        for label in parsed_manifest_labels[row["sample_id"]]:
            target[label_to_index[label]] = 1
            observed_per_split[row["split"]][label] += 1

        processed["sample_id"].append(row["sample_id"])
        processed["split"].append(row["split"])
        processed["labels_json"].append(row["labels_json"])
        processed["target_vector"].append(target)
        processed["image_relpath"].append(row["image_relpath"])
        processed["text"].append(selection.normalized_text)
        processed["text_original"].append(selection.original_text)
        processed["text_whitespace_changed"].append(changed)
        processed["plot_entry_count"].append(selection.entry_count)
        processed["selected_plot_index"].append(selection.selected_index)
        processed["selected_raw_text_sha256"].append(selection.raw_text_sha256)
        processed["selected_text_empty"].append(selected_empty)
        processed["image_available"].append(True)
        processed["text_available"].append(True)

    if expected_per_split != observed_per_split:
        raise ValueError("Raw label frequencies differ from Packet 023 evidence")
    if observed_counts != {
        label: sum(observed_per_split[split][label] for split in _SPLITS)
        for label in labels
    }:
        raise RuntimeError("Independent MM-IMDb raw label counts are inconsistent")

    logical_rows_sha256 = _logical_rows_sha256(processed)
    image_record = _image_preprocessing_record()
    plot_observations = {
        "raw_empty_entry_count": raw_empty_entry_count,
        "records_with_empty_entries": records_with_empty_entries,
        "selected_text_empty_count": selected_empty_text_count,
    }
    label_map = {
        "schema": {"name": "mmimdb_label_map", "version": 1},
        "dataset": "mmimdb",
        "source": "Packet 023 frozen raw-manifest label vocabulary",
        "source_split_manifest": {
            "relative_path": "manifests/splits/mmimdb_split.csv",
            "sha256": split_sha256,
        },
        "raw_label_space": {
            "role": raw_label_space.get("role"),
            "class_count": len(labels),
            "labels": labels,
            "label_to_index": label_to_index,
            "mapping_sha256": raw_label_space["sha256"],
            "ordering": raw_label_space.get("ordering"),
            "frequency_verified_from_raw": observed_counts,
        },
        "target_vector": {
            "role": "canonical lossless processed target",
            "width": len(labels),
            "dtype": "int8",
            "values": [0, 1],
            "order": "raw_label_space.labels",
        },
        "historical_gmu_modeling_projection": projection,
        "image_relpath_base": {
            "relative_path": "data/raw/mmimdb",
            "rule": "Resolve Packet 023 image_relpath beneath this dataset root.",
        },
        "text_preprocessing": _TEXT_PREPROCESSING,
        "plot_selection_observations": plot_observations,
        "image_preprocessing": image_record,
        "legacy_features": {
            "used": False,
            "excluded": ["word2vec", "VGG", "multimodal_imdb.hdf5", "metadata.npy"],
            "reason": "Core study extracts new ResNet-50/DistilBERT representations.",
        },
        "raw_inventory": {
            "trusted_manifest": "manifests/mmimdb_raw_local.json",
            "trusted_inventory_sha256": trusted_inventory_sha256,
            "verification_strategy": (
                "Use Packet 022 frozen inventory as trusted pre-state; recompute the "
                "complete inventory once after constructing temporary processed outputs."
            ),
            "verified_inventory_sha256": None,
        },
        "processed_metadata": {
            "schema": "mmimdb_processed_metadata_v1",
            "row_count": len(manifest_rows),
            "logical_rows_sha256": logical_rows_sha256,
            "parquet_byte_identity_is_scientific": False,
        },
    }
    output_metadata_path = output_root / "metadata.parquet"
    output_label_map_path = output_root / "label_map.json"
    schema_metadata = {
        b"robust_mm.schema": b"mmimdb_processed_metadata_v1",
        b"robust_mm.dataset": b"mmimdb",
        b"robust_mm.source_split_manifest_sha256": split_sha256.encode("ascii"),
        b"robust_mm.raw_inventory_sha256": trusted_inventory_sha256.encode("ascii"),
        b"robust_mm.raw_label_mapping_sha256": str(raw_label_space["sha256"]).encode(
            "ascii"
        ),
        b"robust_mm.image_relpath_base": b"data/raw/mmimdb",
        b"robust_mm.logical_rows_sha256": logical_rows_sha256.encode("ascii"),
        b"robust_mm.text_preprocessing": json.dumps(
            _TEXT_PREPROCESSING,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8"),
        b"robust_mm.image_preprocessing": json.dumps(
            image_record, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8"),
    }
    temporary_metadata: Path | None = None
    temporary_label_map: Path | None = None
    verified_inventory: dict[str, object] | None = None
    try:
        temporary_metadata = _write_parquet_temporary(
            output_metadata_path,
            processed,
            label_count=len(labels),
            schema_metadata=schema_metadata,
        )
        verified_inventory = _build_raw_inventory(raw_root)
        _verify_raw_inventory(expected_inventory, verified_inventory)
        label_map["raw_inventory"]["verified_inventory_sha256"] = verified_inventory[
            "inventory_sha256"
        ]
        temporary_label_map = _write_text_temporary(
            output_label_map_path,
            json.dumps(label_map, ensure_ascii=False, indent=2) + "\n",
        )
        os.replace(temporary_metadata, output_metadata_path)
        temporary_metadata = None
        os.replace(temporary_label_map, output_label_map_path)
        temporary_label_map = None
    finally:
        for temporary in (temporary_metadata, temporary_label_map):
            if temporary is not None and temporary.exists():
                temporary.unlink()
    assert verified_inventory is not None
    return MMIMDbPreparationResult(
        metadata_path=output_metadata_path,
        label_map_path=output_label_map_path,
        sample_count=len(manifest_rows),
        split_counts=split_counts,
        changed_text_count=changed_text_count,
        selected_empty_text_count=selected_empty_text_count,
        split_manifest_sha256=split_sha256,
        logical_rows_sha256=logical_rows_sha256,
        raw_inventory_trusted_sha256=trusted_inventory_sha256,
        raw_inventory_verified_sha256=str(verified_inventory["inventory_sha256"]),
    )


class MMIMDbDataset(Sequence[MultimodalSample]):
    """Ordered raw-schema view of canonical processed MM-IMDb metadata."""

    def __init__(
        self,
        project_root_override: str | Path | None = None,
        *,
        split: SplitName | None = None,
        expected_split_identity: MMIMDbSplitIdentity = CANONICAL_MMIMDB_SPLIT_IDENTITY,
    ) -> None:
        if split is not None and split not in _SPLITS:
            raise ValueError(f"MM-IMDb split must be one of {_SPLITS}")
        paths = resolve_paths(project_root_override)
        raw_root, split_path, split_metadata_path, raw_manifest_path, output_root = (
            _artifact_paths(paths)
        )
        split_metadata = _read_json(split_metadata_path)
        split_sha256 = _validate_split_identity(
            split_path, split_metadata_path, split_metadata, expected_split_identity
        )
        frozen_rows = _read_split_rows(split_path)
        labels, label_to_index, raw_label_space = _load_raw_label_space(
            split_metadata, expected_split_identity.mapping_sha256
        )
        raw_manifest = _read_json(raw_manifest_path)
        raw_inventory_sha256 = raw_manifest.get("inventory_sha256")
        if not isinstance(raw_inventory_sha256, str):
            raise ValueError("MM-IMDb raw inventory identity is invalid")
        label_map = _read_json(output_root / "label_map.json")
        raw_map = label_map.get("raw_label_space")
        processed_identity = label_map.get("processed_metadata")
        if (
            not isinstance(raw_map, dict)
            or raw_map.get("labels") != labels
            or raw_map.get("label_to_index") != label_to_index
            or raw_map.get("mapping_sha256") != raw_label_space["sha256"]
            or label_map.get("source_split_manifest", {}).get("sha256") != split_sha256
            or label_map.get("target_vector", {}).get("width") != len(labels)
            or label_map.get("raw_inventory", {}).get("trusted_inventory_sha256")
            != raw_inventory_sha256
            or label_map.get("raw_inventory", {}).get("verified_inventory_sha256")
            != raw_inventory_sha256
            or not isinstance(processed_identity, dict)
        ):
            raise ValueError("Processed MM-IMDb label map identity is invalid")

        table = pq.read_table(output_root / "metadata.parquet")
        if not table.schema.remove_metadata().equals(_processed_arrow_schema(len(labels))):
            raise ValueError("Processed MM-IMDb metadata columns are incompatible")
        image_record = _image_preprocessing_record()
        actual_metadata = table.schema.metadata or {}
        expected_metadata = {
            b"robust_mm.schema": b"mmimdb_processed_metadata_v1",
            b"robust_mm.dataset": b"mmimdb",
            b"robust_mm.source_split_manifest_sha256": split_sha256.encode("ascii"),
            b"robust_mm.raw_inventory_sha256": raw_inventory_sha256.encode("ascii"),
            b"robust_mm.raw_label_mapping_sha256": str(raw_label_space["sha256"]).encode(
                "ascii"
            ),
            b"robust_mm.image_relpath_base": b"data/raw/mmimdb",
            b"robust_mm.text_preprocessing": json.dumps(
                _TEXT_PREPROCESSING,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8"),
            b"robust_mm.image_preprocessing": json.dumps(
                image_record,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8"),
        }
        if any(actual_metadata.get(key) != value for key, value in expected_metadata.items()):
            raise ValueError("Processed MM-IMDb Parquet identity metadata is invalid")
        columns = table.to_pydict()
        logical_rows_sha256 = _logical_rows_sha256(columns)
        if (
            actual_metadata.get(b"robust_mm.logical_rows_sha256")
            != logical_rows_sha256.encode("ascii")
            or processed_identity.get("logical_rows_sha256") != logical_rows_sha256
            or processed_identity.get("schema") != "mmimdb_processed_metadata_v1"
            or processed_identity.get("row_count") != table.num_rows
        ):
            raise ValueError("Processed MM-IMDb logical identity is invalid")
        records = [
            {column: columns[column][index] for column in _PROCESSED_COLUMNS}
            for index in range(table.num_rows)
        ]
        if len(records) != len(frozen_rows):
            raise ValueError("Processed MM-IMDb membership is incomplete")
        for record, frozen in zip(records, frozen_rows, strict=True):
            for field in _SPLIT_COLUMNS:
                if record[field] != frozen[field]:
                    raise ValueError(
                        "Processed MM-IMDb order/membership differs from Packet 023"
                    )
            _, json_path = _validate_relative_paths(frozen, raw_root)
            raw = _read_json(json_path)
            selected = select_mmimdb_plot(raw.get("plot"))
            manifest_labels = _parse_labels_json(frozen["labels_json"], label_to_index)
            target = [0] * len(labels)
            for label in manifest_labels:
                target[label_to_index[label]] = 1
            if record["target_vector"] != target:
                raise ValueError("Processed MM-IMDb target differs from frozen genres")
            if (
                record["text"] != selected.normalized_text
                or record["text_original"] != selected.original_text
                or record["text_whitespace_changed"]
                is not (selected.original_text is not None)
                or record["plot_entry_count"] != selected.entry_count
                or record["selected_plot_index"] != selected.selected_index
                or record["selected_raw_text_sha256"] != selected.raw_text_sha256
                or record["selected_text_empty"]
                is not (selected.normalized_text == "")
            ):
                raise ValueError("Processed MM-IMDb text provenance differs from raw source")
            if (
                record["image_available"] is not True
                or record["text_available"] is not True
            ):
                raise ValueError("Packet 024 metadata must not apply modality corruption")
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
        image_parts = PurePosixPath(str(row["image_relpath"])).parts
        provenance: dict[str, object] = {
            "split": row["split"],
            "labels": json.loads(str(row["labels_json"])),
            "image_relpath": row["image_relpath"],
            "plot_entry_count": row["plot_entry_count"],
            "selected_plot_index": row["selected_plot_index"],
            "selected_raw_text_sha256": row["selected_raw_text_sha256"],
            "text_whitespace_changed": row["text_whitespace_changed"],
            "text_preprocessing_protocol": _TEXT_PREPROCESSING["protocol_id"],
        }
        if row["text_original"] is not None:
            provenance["text_original"] = row["text_original"]
        return MultimodalSample(
            sample_id=str(row["sample_id"]),
            image_path=self._raw_root / Path(*image_parts),
            text=str(row["text"]),
            target=tuple(int(value) for value in row["target_vector"]),
            dataset="mmimdb",
            target_kind=TaskTargetKind.MULTILABEL,
            availability=AvailabilityMask(image=True, text=True),
            provenance=provenance,
        )

    def load_image(self, index: int) -> Image.Image:
        sample = self[index]
        if sample.image_path is None or not sample.availability.image:
            raise ValueError("Cannot load an unavailable MM-IMDb poster")
        return load_rgb_image(sample.image_path)
