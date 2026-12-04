"""Deterministic N24News preprocessing before shared D3-010 registration.

The module publishes portable raw-reference metadata and the exact field mapping
that D3-010 will connect to :class:`MultimodalSample`.  It deliberately does not
modify the shared dataset registry or construct a parallel sample schema.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path, PurePath, PurePosixPath
import re
import tempfile
from typing import Literal, overload

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from robust_mm.config.paths import resolve_paths
from robust_mm.data.schema import AvailabilityMask, MultimodalSample, TaskTargetKind
from robust_mm.data.transforms import load_rgb_image, resnet50_preprocessing_metadata


PROCESSED_COLUMNS = (
    "sample_id",
    "split",
    "category",
    "label_id",
    "hard_component_id",
    "image_relpath",
    "text",
    "text_original",
    "text_whitespace_changed",
    "image_available",
    "text_available",
)
_SPLITS = ("train", "validation", "test")
_FROZEN_WHITESPACE_CLASS = (
    "\u0009-\u000d\u0020\u0085\u00a0\u1680\u2000-\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)
_FROZEN_WHITESPACE_RUN = re.compile(f"[{_FROZEN_WHITESPACE_CLASS}]+")
N24NEWS_TEXT_PROTOCOL = {
    "schema": {"name": "n24news_text_preprocessing", "version": 1},
    "protocol_id": "n24news_abstract_whitespace_v1",
    "protocol_version": "1.0.0",
    "source_field": "abstract",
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
}

_CANONICAL_RAW_SOURCE_SHA256 = (
    "5ce688e83a3dfcb3004421628858f10e6aca20e601c6a539ce00ed20031b9e79"
)
_CANONICAL_POPULATION_ARTIFACT_SHA256 = (
    "69d0278e264278c2406629bee6022f2e9a2b3ac2a5193d03ce2b72f635361ad8"
)
_CANONICAL_POPULATION_IDENTITY_SHA256 = (
    "e33ce7de5d07f000a12f14f94585715b9ea5db9590626427b8af9b02d1139025"
)
_CANONICAL_PROJECT_SPLIT_ARTIFACT_SHA256 = (
    "3668ca841c469959437357adde268f7e32eb1526d90cca6fa169f5fa6383f6d4"
)
_CANONICAL_PROJECT_SPLIT_IDENTITY_SHA256 = (
    "62295d4020c52332f3682e717d9459805ace7eb3b000f2ba3ecc6fd9e94b8ca9"
)
_CANONICAL_LABEL_MAP_ARTIFACT_SHA256 = (
    "0c5ab55aeabbc64fbc1fb1ad50f86dd4a200416b96b77ef981a79836b2e262e6"
)
_CANONICAL_LABEL_MAP_IDENTITY_SHA256 = (
    "e86a42f8f2a371a3f629ccc15d1e00732ab59821ce2af55b583d2ec836401ea8"
)
_CANONICAL_RAW_MANIFEST_ARTIFACT_SHA256 = (
    "bfbdf8c6aa9c90586fccd99bdb85cb8a7decc5a7491f0b4ff135f31fa39751a7"
)
_CANONICAL_RAW_INVENTORY_SHA256 = (
    "3f89e7795b2b7ff6cf233d3045acfb4c51afedfb686439f491ea469e84badf03"
)
_CANONICAL_SPLIT_COUNTS = {"train": 49_047, "validation": 6_092, "test": 6_096}
_PROJECT_SPLIT_COLUMNS = (
    "sample_id",
    "split",
    "category",
    "label_id",
    "hard_component_id",
)
_PREDECESSOR_SNAPSHOT_PATHS = (
    "manifests/n24news_raw_local.json",
    "manifests/n24news_raw_drive.json",
    "research_data/source_manifest/n24news_sources.json",
    "research_data/dataset_documentation/n24news_source_evidence.json",
    "results/data_audit/n24news_raw_summary.json",
    "results/data_audit/n24news_lexical_cue_summary.json",
    "results/data_audit/n24news_duplicate_split_summary.json",
    "results/data_audit/n24news_population_decision.json",
    "results/data_audit/n24news_manifest_freeze_summary.json",
    "notebooks/05_n24news_raw_audit.ipynb",
    "notebooks/06_n24news_lexical_cue_audit.ipynb",
    "notebooks/07_n24news_duplicate_split_audit.ipynb",
    "notebooks/08_n24news_population_decision.ipynb",
    "notebooks/09_n24news_manifest_freeze.ipynb",
    "manifests/n24news_population.json",
    "manifests/n24news_label_map.json",
    "manifests/splits/n24news_project_split.csv",
    "manifests/splits/n24news_released_split_reference.csv",
)


@dataclass(frozen=True, slots=True)
class N24NewsFrozenIdentity:
    """External anchors for one frozen N24News preparation protocol."""

    raw_source_sha256: str
    population_artifact_sha256: str
    population_identity_sha256: str
    project_split_artifact_sha256: str
    project_split_identity_sha256: str
    label_map_artifact_sha256: str
    label_map_identity_sha256: str
    raw_manifest_artifact_sha256: str
    raw_inventory_sha256: str
    raw_file_count: int
    raw_aggregate_bytes: int
    sample_count: int
    split_counts: Mapping[str, int]


CANONICAL_N24NEWS_IDENTITY = N24NewsFrozenIdentity(
    raw_source_sha256=_CANONICAL_RAW_SOURCE_SHA256,
    population_artifact_sha256=_CANONICAL_POPULATION_ARTIFACT_SHA256,
    population_identity_sha256=_CANONICAL_POPULATION_IDENTITY_SHA256,
    project_split_artifact_sha256=_CANONICAL_PROJECT_SPLIT_ARTIFACT_SHA256,
    project_split_identity_sha256=_CANONICAL_PROJECT_SPLIT_IDENTITY_SHA256,
    label_map_artifact_sha256=_CANONICAL_LABEL_MAP_ARTIFACT_SHA256,
    label_map_identity_sha256=_CANONICAL_LABEL_MAP_IDENTITY_SHA256,
    raw_manifest_artifact_sha256=_CANONICAL_RAW_MANIFEST_ARTIFACT_SHA256,
    raw_inventory_sha256=_CANONICAL_RAW_INVENTORY_SHA256,
    raw_file_count=61_243,
    raw_aggregate_bytes=7_694_364_128,
    sample_count=61_235,
    split_counts=_CANONICAL_SPLIT_COUNTS,
)


@dataclass(frozen=True, slots=True)
class N24NewsPreparationResult:
    metadata_path: Path
    label_map_path: Path
    summary_path: Path
    sample_count: int
    split_counts: Mapping[str, int]
    changed_text_count: int
    logical_rows_sha256: str
    processed_protocol_sha256: str
    published: bool
    reused_existing: bool


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _read_json_object(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Required N24News artifact is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _stream_records(path: Path) -> list[dict[str, object]]:
    """Read one top-level JSON array incrementally using only the stdlib.

    Keeping this small reader local avoids an undeclared runtime dependency while
    preserving D3-008's requirement not to load the 339-MiB source as one string.
    """

    records: list[dict[str, object]] = []
    decoder = json.JSONDecoder()
    chunk_size = 1024 * 1024
    buffer = ""
    cursor = 0
    started = False
    expecting_value = True
    finished = False

    with path.open("r", encoding="utf-8") as stream:
        end_of_file = False
        while not finished:
            if not end_of_file:
                chunk = stream.read(chunk_size)
                if chunk:
                    buffer += chunk
                else:
                    end_of_file = True

            made_progress = True
            while made_progress and not finished:
                made_progress = False
                while cursor < len(buffer) and buffer[cursor].isspace():
                    cursor += 1
                    made_progress = True

                if not started:
                    if cursor >= len(buffer):
                        break
                    if buffer[cursor] != "[":
                        raise ValueError("authoritative N24News source must be a JSON array")
                    cursor += 1
                    started = True
                    made_progress = True
                    continue

                if cursor >= len(buffer):
                    break

                if expecting_value:
                    if buffer[cursor] == "]":
                        cursor += 1
                        finished = True
                        break
                    try:
                        value, end = decoder.raw_decode(buffer, cursor)
                    except json.JSONDecodeError as error:
                        if end_of_file:
                            raise ValueError(
                                "authoritative N24News source contains invalid JSON"
                            ) from error
                        break
                    if not isinstance(value, dict):
                        raise ValueError(
                            "authoritative N24News source contains a non-object record"
                        )
                    records.append(value)
                    cursor = end
                    expecting_value = False
                    made_progress = True
                elif buffer[cursor] == ",":
                    cursor += 1
                    expecting_value = True
                    made_progress = True
                elif buffer[cursor] == "]":
                    cursor += 1
                    finished = True
                else:
                    raise ValueError(
                        "authoritative N24News source has invalid array separators"
                    )

            if cursor:
                buffer = buffer[cursor:]
                cursor = 0
            if end_of_file and not finished:
                raise ValueError("authoritative N24News source is an incomplete JSON array")

        if buffer.strip():
            raise ValueError("authoritative N24News source has trailing content")
    return records


def _read_split_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != _PROJECT_SPLIT_COLUMNS:
            raise ValueError("D3-007 project split columns are incompatible")
        return list(reader)


def _snapshot_files(project_root: Path) -> dict[str, dict[str, object]]:
    snapshot: dict[str, dict[str, object]] = {}
    for relative in _PREDECESSOR_SNAPSHOT_PATHS:
        path = project_root / Path(*PurePosixPath(relative).parts)
        if path.is_file():
            snapshot[relative] = {
                "bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
    return snapshot


def _artifact_paths(project_root: Path) -> dict[str, Path]:
    return {
        "raw_root": project_root / "data" / "raw" / "n24news" / "archive",
        "raw_source": project_root / "data" / "raw" / "n24news" / "archive" / "news" / "nytimes.json",
        "raw_manifest": project_root / "manifests" / "n24news_raw_local.json",
        "population": project_root / "manifests" / "n24news_population.json",
        "split": project_root / "manifests" / "splits" / "n24news_project_split.csv",
        "authoritative_label_map": project_root / "manifests" / "n24news_label_map.json",
        "metadata": project_root / "data" / "processed" / "n24news" / "metadata.parquet",
        "processed_label_map": project_root / "data" / "processed" / "n24news" / "label_map.json",
        "summary": project_root / "results" / "data_audit" / "n24news_processing_summary.json",
    }


def _verify_identity(
    paths: Mapping[str, Path], expected: N24NewsFrozenIdentity
) -> tuple[dict[str, object], list[str], list[dict[str, str]], dict[str, object]]:
    physical_expectations = {
        "raw_source": expected.raw_source_sha256,
        "raw_manifest": expected.raw_manifest_artifact_sha256,
        "population": expected.population_artifact_sha256,
        "split": expected.project_split_artifact_sha256,
        "authoritative_label_map": expected.label_map_artifact_sha256,
    }
    for name, expected_hash in physical_expectations.items():
        actual = _sha256_file(paths[name])
        if actual != expected_hash:
            raise ValueError(f"frozen {name} artifact identity differs")

    population = _read_json_object(paths["population"])
    population_ids = population.get("ordered_sample_ids")
    population_count = population.get("population_count", population.get("sample_count"))
    if (
        population.get("dataset_id") != "n24news"
        or population.get("population_identity_sha256") != expected.population_identity_sha256
        or not isinstance(population_ids, list)
        or population_count != expected.sample_count
        or len(population_ids) != expected.sample_count
    ):
        raise ValueError("frozen population identity or structure differs")

    split_rows = _read_split_rows(paths["split"])
    split_counts = Counter(row["split"] for row in split_rows)
    if len(split_rows) != expected.sample_count or dict(split_counts) != dict(expected.split_counts):
        raise ValueError("frozen project split count differs")

    label_map = _read_json_object(paths["authoritative_label_map"])
    _validate_label_map(label_map)
    if label_map.get("label_map_identity_sha256") != expected.label_map_identity_sha256:
        raise ValueError("frozen label-map logical identity differs")

    raw_manifest = _read_json_object(paths["raw_manifest"])
    if (
        raw_manifest.get("inventory_sha256") != expected.raw_inventory_sha256
        or raw_manifest.get("file_count") != expected.raw_file_count
        or raw_manifest.get("aggregate_bytes") != expected.raw_aggregate_bytes
    ):
        raise ValueError("frozen raw inventory identity differs")
    return population, list(population_ids), split_rows, label_map


def _processed_arrow_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("sample_id", pa.string(), nullable=False),
            pa.field("split", pa.string(), nullable=False),
            pa.field("category", pa.string(), nullable=False),
            pa.field("label_id", pa.int16(), nullable=False),
            pa.field("hard_component_id", pa.string(), nullable=False),
            pa.field("image_relpath", pa.string(), nullable=False),
            pa.field("text", pa.string(), nullable=False),
            pa.field("text_original", pa.string(), nullable=True),
            pa.field("text_whitespace_changed", pa.bool_(), nullable=False),
            pa.field("image_available", pa.bool_(), nullable=False),
            pa.field("text_available", pa.bool_(), nullable=False),
        ]
    )


def _rows_to_columns(rows: Sequence[Mapping[str, object]]) -> dict[str, list[object]]:
    return {column: [row[column] for row in rows] for column in PROCESSED_COLUMNS}


def _temporary_path(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        return Path(stream.name)


def _write_json_temporary(destination: Path, value: object) -> Path:
    temporary = _temporary_path(destination)
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return temporary
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _write_parquet_temporary(
    destination: Path,
    rows: Sequence[Mapping[str, object]],
    metadata: Mapping[bytes, bytes],
) -> Path:
    temporary = _temporary_path(destination)
    try:
        schema = _processed_arrow_schema().with_metadata(dict(metadata))
        table = pa.Table.from_pydict(_rows_to_columns(rows), schema=schema)
        pq.write_table(
            table,
            temporary,
            compression="zstd",
            use_dictionary=("split", "category"),
            write_statistics=True,
        )
        return temporary
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _validate_parquet(
    path: Path,
    *,
    expected_count: int,
    expected_logical_sha256: str,
) -> list[dict[str, object]]:
    table = pq.read_table(path)
    if not table.schema.remove_metadata().equals(_processed_arrow_schema()):
        raise ValueError("processed N24News metadata schema is incompatible")
    if table.num_rows != expected_count:
        raise ValueError("processed N24News metadata row count differs")
    columns = table.to_pydict()
    rows = [
        {column: columns[column][index] for column in PROCESSED_COLUMNS}
        for index in range(table.num_rows)
    ]
    if logical_rows_sha256(rows) != expected_logical_sha256:
        raise ValueError("processed N24News logical row identity differs")
    actual_metadata = table.schema.metadata or {}
    if actual_metadata.get(b"robust_mm.logical_rows_sha256") != expected_logical_sha256.encode("ascii"):
        raise ValueError("processed N24News Parquet identity metadata differs")
    return rows


def normalize_n24news_text(text: object) -> tuple[str, str | None]:
    """Normalize only the exact whitespace class frozen by D3-008."""

    if not isinstance(text, str):
        raise TypeError("N24News abstract must be a raw string")
    normalized = _FROZEN_WHITESPACE_RUN.sub(" ", text).strip(" ")
    if not normalized:
        raise ValueError("N24News abstract must remain non-empty after normalization")
    return normalized, text if normalized != text else None


def _validate_label_map(label_map: Mapping[str, object]) -> dict[str, int]:
    if label_map.get("dataset_id") != "n24news":
        raise ValueError("authoritative label map has the wrong dataset_id")
    if label_map.get("target_kind") != "multiclass":
        raise ValueError("authoritative label map has the wrong target kind")
    categories = label_map.get("categories_by_id")
    category_to_id = label_map.get("category_to_id")
    id_to_category = label_map.get("id_to_category")
    class_count = label_map.get("class_count")
    if (
        not isinstance(categories, list)
        or not categories
        or any(not isinstance(value, str) or not value for value in categories)
        or len(categories) != len(set(categories))
        or type(class_count) is not int
        or class_count != len(categories)
        or not isinstance(category_to_id, Mapping)
        or not isinstance(id_to_category, Mapping)
    ):
        raise ValueError("authoritative label map structure is invalid")
    expected_category_to_id = {category: index for index, category in enumerate(categories)}
    expected_id_to_category = {str(index): category for index, category in enumerate(categories)}
    if dict(category_to_id) != expected_category_to_id or dict(id_to_category) != expected_id_to_category:
        raise ValueError("authoritative label mapping is not exactly bidirectional")
    return expected_category_to_id


def _image_index(raw_root: Path) -> dict[str, list[Path]]:
    image_root = raw_root / "imgs"
    if not image_root.is_dir():
        raise FileNotFoundError(f"N24News image directory is missing: {image_root}")
    index: dict[str, list[Path]] = {}
    for path in sorted(image_root.iterdir(), key=lambda item: item.name):
        if path.is_file():
            index.setdefault(path.stem, []).append(path)
    return index


def _validate_image_id(image_id: object) -> str:
    if not isinstance(image_id, str) or not image_id:
        raise ValueError("N24News image_id must be a non-empty string")
    pure = PurePath(image_id)
    if (
        pure.is_absolute()
        or len(pure.parts) != 1
        or pure.name != image_id
        or "/" in image_id
        or "\\" in image_id
        or image_id in {".", ".."}
    ):
        raise ValueError("N24News image_id must be one safe filename stem")
    return image_id


def build_processed_rows(
    *,
    records: Sequence[Mapping[str, object]],
    population_ids: Sequence[str],
    split_rows: Sequence[Mapping[str, str]],
    authoritative_label_map: Mapping[str, object],
    raw_root: str | Path,
) -> list[dict[str, object]]:
    """Build canonical logical rows without writing files or loading images."""

    ordered_population = list(population_ids)
    if any(not isinstance(value, str) or not value for value in ordered_population):
        raise ValueError("population IDs must be non-empty strings")
    if len(ordered_population) != len(set(ordered_population)):
        raise ValueError("population IDs must be unique")

    record_ids = [record.get("article_id") for record in records]
    if any(not isinstance(value, str) or not value for value in record_ids):
        raise ValueError("authoritative records require non-empty article_id values")
    if len(record_ids) != len(set(record_ids)):
        raise ValueError("authoritative article_id values must be unique")
    if set(record_ids) != set(ordered_population):
        raise ValueError("authoritative record coverage differs from the population")
    if record_ids != ordered_population:
        raise ValueError("authoritative record order differs from the population order")

    split_ids = [row.get("sample_id") for row in split_rows]
    if len(split_ids) != len(set(split_ids)):
        raise ValueError("project split sample IDs must be unique")
    if set(split_ids) != set(ordered_population):
        raise ValueError("project split coverage differs from the population")
    if split_ids != ordered_population:
        raise ValueError("project split order differs from the population order")

    category_to_id = _validate_label_map(authoritative_label_map)
    root = Path(raw_root)
    images_by_stem = _image_index(root)
    rows: list[dict[str, object]] = []
    for record, split_row in zip(records, split_rows, strict=True):
        sample_id = str(record["article_id"])
        split = split_row.get("split")
        if split not in _SPLITS:
            raise ValueError(f"invalid project split for {sample_id!r}")
        raw_category = record.get("section")
        frozen_category = split_row.get("category")
        if not isinstance(raw_category, str) or raw_category not in category_to_id:
            raise ValueError(f"raw category is outside the authoritative label map for {sample_id!r}")
        if frozen_category != raw_category:
            raise ValueError(f"raw/frozen category mismatch for {sample_id!r}")
        try:
            frozen_label_id = int(str(split_row.get("label_id")))
        except ValueError as error:
            raise ValueError(f"invalid frozen label_id for {sample_id!r}") from error
        if frozen_label_id != category_to_id[raw_category]:
            raise ValueError(f"category/label mismatch for {sample_id!r}")
        component_id = split_row.get("hard_component_id")
        if not isinstance(component_id, str) or not component_id:
            raise ValueError(f"missing hard component ID for {sample_id!r}")

        image_id = _validate_image_id(record.get("image_id"))
        image_matches = images_by_stem.get(image_id, [])
        if not image_matches:
            raise ValueError(f"missing record-linked image for {sample_id!r}")
        if len(image_matches) != 1:
            raise ValueError(f"ambiguous record-linked image for {sample_id!r}")
        image_path = image_matches[0].resolve()
        try:
            relative_path = image_path.relative_to(root.resolve()).as_posix()
        except ValueError as error:
            raise ValueError(f"record-linked image escapes the raw root for {sample_id!r}") from error

        normalized_text, original_text = normalize_n24news_text(record.get("abstract"))
        row = {
            "sample_id": sample_id,
            "split": split,
            "category": raw_category,
            "label_id": frozen_label_id,
            "hard_component_id": component_id,
            "image_relpath": relative_path,
            "text": normalized_text,
            "text_original": original_text,
            "text_whitespace_changed": original_text is not None,
            "image_available": True,
            "text_available": True,
        }
        if tuple(row) != PROCESSED_COLUMNS:
            raise RuntimeError("internal processed row order changed")
        rows.append(row)
    return rows


def logical_rows_sha256(rows: Sequence[Mapping[str, object]]) -> str:
    """Hash ordered logical rows independently of Parquet or local paths."""

    digest = sha256()
    for row in rows:
        if tuple(row) != PROCESSED_COLUMNS:
            raise ValueError("processed row columns or order are incompatible")
        digest.update(
            json.dumps(
                dict(row),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def canonical_sample_fields(
    row: Mapping[str, object], raw_root: str | Path
) -> dict[str, object]:
    """Map one row to Packet 017 fields without constructing a sample yet."""

    if tuple(row) != PROCESSED_COLUMNS:
        raise ValueError("processed row columns or order are incompatible")
    relpath = PurePosixPath(str(row["image_relpath"]))
    if relpath.is_absolute() or ".." in relpath.parts:
        raise ValueError("image_relpath must remain a safe POSIX relative path")
    provenance: dict[str, object] = {
        "split": row["split"],
        "category": row["category"],
        "hard_component_id": row["hard_component_id"],
        "image_relpath": row["image_relpath"],
        "text_whitespace_changed": row["text_whitespace_changed"],
        "text_preprocessing_protocol": N24NEWS_TEXT_PROTOCOL["protocol_id"],
    }
    if row["text_original"] is not None:
        provenance["text_original"] = row["text_original"]
    return {
        "sample_id": str(row["sample_id"]),
        "image_path": Path(raw_root) / Path(*relpath.parts),
        "text": str(row["text"]),
        "target": int(row["label_id"]),
        "dataset": "n24news",
        "target_kind": TaskTargetKind.MULTICLASS,
        "availability": AvailabilityMask(image=True, text=True),
        "provenance": provenance,
    }


def prepare_n24news(
    project_root_override: str | Path | None = None,
    *,
    expected_identity: N24NewsFrozenIdentity = CANONICAL_N24NEWS_IDENTITY,
    publish: bool = True,
) -> N24NewsPreparationResult:
    """Build deterministic N24News raw-reference metadata.

    ``publish=False`` performs the complete in-memory construction and validation
    without creating output directories or canonical artifacts.
    """

    project_root = resolve_paths(project_root_override).project_root
    paths = _artifact_paths(project_root)
    canonical_outputs = (
        paths["metadata"],
        paths["processed_label_map"],
        paths["summary"],
    )
    existing_outputs = [path.exists() for path in canonical_outputs]
    if publish and any(existing_outputs) and not all(existing_outputs):
        raise ValueError("canonical D3-008 outputs are partial or conflicting")

    predecessor_before = _snapshot_files(project_root)
    population, population_ids, split_rows, authoritative_label_map = _verify_identity(
        paths, expected_identity
    )
    source_hash_before = _sha256_file(paths["raw_source"])
    records = _stream_records(paths["raw_source"])
    rows = build_processed_rows(
        records=records,
        population_ids=population_ids,
        split_rows=split_rows,
        authoritative_label_map=authoritative_label_map,
        raw_root=paths["raw_root"],
    )
    if len(rows) != expected_identity.sample_count:
        raise ValueError("processed N24News row count differs")
    split_counts = Counter(str(row["split"]) for row in rows)
    if dict(split_counts) != dict(expected_identity.split_counts):
        raise ValueError("processed N24News split counts differ")

    second_rows = build_processed_rows(
        records=records,
        population_ids=population_ids,
        split_rows=split_rows,
        authoritative_label_map=authoritative_label_map,
        raw_root=paths["raw_root"],
    )
    logical_sha256 = logical_rows_sha256(rows)
    second_logical_sha256 = logical_rows_sha256(second_rows)
    if logical_sha256 != second_logical_sha256 or rows != second_rows:
        raise ValueError("deterministic N24News row reconstruction failed")

    transform_metadata = resnet50_preprocessing_metadata()
    protocol_record = {
        "schema": "n24news_processed_metadata_v1",
        "dataset_id": "n24news",
        "population_identity_sha256": expected_identity.population_identity_sha256,
        "project_split_identity_sha256": expected_identity.project_split_identity_sha256,
        "label_map_identity_sha256": expected_identity.label_map_identity_sha256,
        "raw_inventory_sha256": expected_identity.raw_inventory_sha256,
        "columns": list(PROCESSED_COLUMNS),
        "canonical_order": "D3-007 authoritative population/source order",
        "image_relpath_base": "data/raw/n24news/archive",
        "text_preprocessing": N24NEWS_TEXT_PROTOCOL,
        "target": {"kind": "multiclass", "dtype": "non-boolean integer", "class_count": authoritative_label_map["class_count"]},
        "image_preprocessing_compatibility": transform_metadata,
        "logical_rows_sha256": logical_sha256,
        "shared_registration_status": "prepared_not_registered_until_d3_010",
    }
    processed_protocol_sha256 = _canonical_json_sha256(protocol_record)
    changed_text_count = sum(bool(row["text_whitespace_changed"]) for row in rows)
    class_counts = {
        split: {category: 0 for category in authoritative_label_map["categories_by_id"]}
        for split in _SPLITS
    }
    for row in rows:
        class_counts[str(row["split"])][str(row["category"])] += 1

    source_hash_after_build = _sha256_file(paths["raw_source"])
    predecessor_after_build = _snapshot_files(project_root)
    if source_hash_before != source_hash_after_build:
        raise ValueError("authoritative raw source changed during preparation")
    if predecessor_before != predecessor_after_build:
        raise ValueError("a frozen predecessor artifact changed during preparation")

    if not publish:
        return N24NewsPreparationResult(
            metadata_path=paths["metadata"],
            label_map_path=paths["processed_label_map"],
            summary_path=paths["summary"],
            sample_count=len(rows),
            split_counts=dict(split_counts),
            changed_text_count=changed_text_count,
            logical_rows_sha256=logical_sha256,
            processed_protocol_sha256=processed_protocol_sha256,
            published=False,
            reused_existing=False,
        )

    if all(existing_outputs):
        existing_summary = _read_json_object(paths["summary"])
        if (
            existing_summary.get("processed_identity", {}).get("logical_rows_sha256")
            != logical_sha256
            or existing_summary.get("processed_identity", {}).get("processed_protocol_sha256")
            != processed_protocol_sha256
        ):
            raise ValueError("canonical D3-008 outputs are partial or conflicting")
        _validate_parquet(
            paths["metadata"],
            expected_count=len(rows),
            expected_logical_sha256=logical_sha256,
        )
        existing_label = _read_json_object(paths["processed_label_map"])
        if existing_label.get("label_map_identity_sha256") != expected_identity.label_map_identity_sha256:
            raise ValueError("canonical D3-008 outputs are partial or conflicting")
        return N24NewsPreparationResult(
            metadata_path=paths["metadata"],
            label_map_path=paths["processed_label_map"],
            summary_path=paths["summary"],
            sample_count=len(rows),
            split_counts=dict(split_counts),
            changed_text_count=changed_text_count,
            logical_rows_sha256=logical_sha256,
            processed_protocol_sha256=processed_protocol_sha256,
            published=True,
            reused_existing=True,
        )

    schema_metadata = {
        b"robust_mm.schema": b"n24news_processed_metadata_v1",
        b"robust_mm.dataset": b"n24news",
        b"robust_mm.raw_inventory_sha256": expected_identity.raw_inventory_sha256.encode("ascii"),
        b"robust_mm.population_identity_sha256": expected_identity.population_identity_sha256.encode("ascii"),
        b"robust_mm.project_split_identity_sha256": expected_identity.project_split_identity_sha256.encode("ascii"),
        b"robust_mm.label_map_identity_sha256": expected_identity.label_map_identity_sha256.encode("ascii"),
        b"robust_mm.image_relpath_base": b"data/raw/n24news/archive",
        b"robust_mm.logical_rows_sha256": logical_sha256.encode("ascii"),
        b"robust_mm.processed_protocol_sha256": processed_protocol_sha256.encode("ascii"),
        b"robust_mm.text_preprocessing": json.dumps(N24NEWS_TEXT_PROTOCOL, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        b"robust_mm.image_preprocessing": json.dumps(transform_metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        b"robust_mm.shared_registration_status": b"prepared_not_registered_until_d3_010",
    }
    derived_label_map = json.loads(json.dumps(authoritative_label_map, ensure_ascii=False))
    derived_label_map["processed_compatibility"] = {
        "schema": "n24news_processed_label_compatibility_v1",
        "scientific_authority": "manifests/n24news_label_map.json",
        "authoritative_artifact_sha256": expected_identity.label_map_artifact_sha256,
        "authoritative_logical_identity_sha256": expected_identity.label_map_identity_sha256,
        "independent_scientific_meaning": False,
        "mapping_copied_exactly": True,
        "processed_schema": "n24news_processed_metadata_v1",
        "processed_row_count": len(rows),
        "logical_rows_sha256": logical_sha256,
        "processed_protocol_sha256": processed_protocol_sha256,
        "raw_inventory_sha256": expected_identity.raw_inventory_sha256,
    }

    temporary_metadata: Path | None = None
    temporary_label: Path | None = None
    temporary_summary: Path | None = None
    try:
        temporary_metadata = _write_parquet_temporary(paths["metadata"], rows, schema_metadata)
        temporary_label = _write_json_temporary(paths["processed_label_map"], derived_label_map)
        reopened_rows = _validate_parquet(
            temporary_metadata,
            expected_count=len(rows),
            expected_logical_sha256=logical_sha256,
        )
        if reopened_rows != rows:
            raise ValueError("temporary processed metadata differs after reopening")
        reopened_label = _read_json_object(temporary_label)
        for field in (
            "categories_by_id",
            "category_to_id",
            "id_to_category",
            "label_map_identity_sha256",
        ):
            if reopened_label.get(field) != authoritative_label_map.get(field):
                raise ValueError("derived processed label mapping differs from D3-007")

        metadata_hash = _sha256_file(temporary_metadata)
        label_hash = _sha256_file(temporary_label)
        summary = {
            "schema_version": "n24news-processing-summary/v1",
            "protocol_version": "d3-008-processing/v1",
            "packet_id": "D3-008",
            "dataset_id": "n24news",
            "target_kind": "multiclass",
            "frozen_inputs": {
                "raw_source": {"relative_path": "data/raw/n24news/archive/news/nytimes.json", "sha256": expected_identity.raw_source_sha256},
                "raw_inventory": {"file_count": expected_identity.raw_file_count, "aggregate_bytes": expected_identity.raw_aggregate_bytes, "inventory_sha256": expected_identity.raw_inventory_sha256},
                "population": {"relative_path": "manifests/n24news_population.json", "artifact_sha256": expected_identity.population_artifact_sha256, "logical_identity_sha256": expected_identity.population_identity_sha256},
                "project_split": {"relative_path": "manifests/splits/n24news_project_split.csv", "artifact_sha256": expected_identity.project_split_artifact_sha256, "logical_identity_sha256": expected_identity.project_split_identity_sha256},
                "authoritative_label_map": {"relative_path": "manifests/n24news_label_map.json", "artifact_sha256": expected_identity.label_map_artifact_sha256, "logical_identity_sha256": expected_identity.label_map_identity_sha256, "sole_scientific_authority": True},
            },
            "processed_data": {
                "row_count": len(rows),
                "columns": list(PROCESSED_COLUMNS),
                "canonical_order": "D3-007 authoritative population/source order",
                "split_counts": dict(split_counts),
                "class_counts_by_split": class_counts,
                "image_reference_count": len(rows),
                "image_relpath_base": "data/raw/n24news/archive",
                "nonempty_text_count": sum(bool(row["text"]) for row in rows),
                "changed_text_count": changed_text_count,
                "image_available_count": sum(bool(row["image_available"]) for row in rows),
                "text_available_count": sum(bool(row["text_available"]) for row in rows),
            },
            "text_preprocessing": N24NEWS_TEXT_PROTOCOL,
            "image_preprocessing_compatibility": {
                "record": transform_metadata,
                "inherited_protocol_id_is_dataset_neutral_pending_d3_010": True,
                "raw_images_copied_or_transformed": False,
            },
            "processed_identity": {
                "logical_rows_sha256": logical_sha256,
                "second_reconstruction_logical_rows_sha256": second_logical_sha256,
                "processed_protocol_sha256": processed_protocol_sha256,
                "parquet_byte_identity_is_scientific": False,
            },
            "raw_immutability": {
                "verification_protocol": "frozen source/manifests plus every required record-linked reference",
                "source_sha256_before": source_hash_before,
                "source_sha256_after": source_hash_after_build,
                "required_record_image_references_checked": len(rows),
                "complete_inventory_rehash_performed": False,
                "reason": "D3-002/D3-003 already froze and audited the complete 7.7-GB raw tree; no inconsistency was detected.",
                "predecessor_snapshot_before": predecessor_before,
                "predecessor_snapshot_after": predecessor_after_build,
            },
            "shared_registration": {
                "status": "prepared_not_registered_until_d3_010",
                "shared_schema_modified": False,
                "parallel_sample_schema_created": False,
                "canonical_field_mapping_frozen": True,
            },
            "artifacts": {
                "data/processed/n24news/metadata.parquet": {"bytes": temporary_metadata.stat().st_size, "sha256": metadata_hash},
                "data/processed/n24news/label_map.json": {"bytes": temporary_label.stat().st_size, "sha256": label_hash, "role": "derived compatibility record; D3-007 remains sole label authority"},
            },
            "scope_boundary": {
                "d3_009_executed": False,
                "d3_010_executed": False,
                "packet_026_executed": False,
                "tokenization_or_encoder_execution": False,
                "corruption_or_embedding_materialization": False,
                "model_training_or_evaluation": False,
            },
            "validation": {
                "population_membership_and_order_exact": True,
                "sample_ids_unique": len(rows) == len({row["sample_id"] for row in rows}),
                "project_split_exact": dict(split_counts) == dict(expected_identity.split_counts),
                "label_map_exact": True,
                "all_record_linked_images_resolved": True,
                "all_abstracts_nonempty": all(bool(row["text"]) for row in rows),
                "clean_availability_exact": all(row["image_available"] is True and row["text_available"] is True for row in rows),
                "deterministic_second_reconstruction": logical_sha256 == second_logical_sha256,
                "temporary_artifacts_reopened": True,
                "predecessors_unchanged": predecessor_before == predecessor_after_build,
                "raw_source_unchanged": source_hash_before == source_hash_after_build,
                "all_checks_passed": True,
            },
        }
        temporary_summary = _write_json_temporary(paths["summary"], summary)
        _read_json_object(temporary_summary)

        os.replace(temporary_metadata, paths["metadata"])
        temporary_metadata = None
        os.replace(temporary_label, paths["processed_label_map"])
        temporary_label = None
        os.replace(temporary_summary, paths["summary"])
        temporary_summary = None
    finally:
        for temporary in (temporary_metadata, temporary_label, temporary_summary):
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    published_rows = _validate_parquet(
        paths["metadata"],
        expected_count=len(rows),
        expected_logical_sha256=logical_sha256,
    )
    if published_rows != rows:
        raise ValueError("published processed metadata differs after reopening")
    published_label = _read_json_object(paths["processed_label_map"])
    published_summary = _read_json_object(paths["summary"])
    if (
        published_label.get("label_map_identity_sha256") != expected_identity.label_map_identity_sha256
        or published_summary.get("validation", {}).get("all_checks_passed") is not True
    ):
        raise ValueError("published N24News artifacts failed independent reopening")
    predecessor_final = _snapshot_files(project_root)
    source_hash_final = _sha256_file(paths["raw_source"])
    if predecessor_final != predecessor_before or source_hash_final != source_hash_before:
        raise ValueError("raw/predecessor identity changed during publication")

    return N24NewsPreparationResult(
        metadata_path=paths["metadata"],
        label_map_path=paths["processed_label_map"],
        summary_path=paths["summary"],
        sample_count=len(rows),
        split_counts=dict(split_counts),
        changed_text_count=changed_text_count,
        logical_rows_sha256=logical_sha256,
        processed_protocol_sha256=processed_protocol_sha256,
        published=True,
        reused_existing=False,
    )


SplitName = Literal["train", "validation", "test"]


class N24NewsDataset(Sequence[MultimodalSample]):
    """Ordered canonical sample view of the frozen D3-008 processed rows."""

    def __init__(
        self,
        project_root_override: str | Path | None = None,
        *,
        split: SplitName | None = None,
        expected_identity: N24NewsFrozenIdentity = CANONICAL_N24NEWS_IDENTITY,
    ) -> None:
        if split is not None and split not in _SPLITS:
            raise ValueError(f"N24News split must be one of {_SPLITS}")
        project_root = resolve_paths(project_root_override).project_root
        paths = _artifact_paths(project_root)
        _, population_ids, split_rows, authoritative_label_map = _verify_identity(
            paths, expected_identity
        )
        processed_label = _read_json_object(paths["processed_label_map"])
        for field in (
            "categories_by_id",
            "category_to_id",
            "id_to_category",
            "label_map_identity_sha256",
        ):
            if processed_label.get(field) != authoritative_label_map.get(field):
                raise ValueError("processed label compatibility record differs from D3-007")
        compatibility = processed_label.get("processed_compatibility")
        if (
            not isinstance(compatibility, Mapping)
            or compatibility.get("independent_scientific_meaning") is not False
            or compatibility.get("authoritative_logical_identity_sha256")
            != expected_identity.label_map_identity_sha256
        ):
            raise ValueError("processed label compatibility authority is invalid")
        logical_sha256 = compatibility.get("logical_rows_sha256")
        if not isinstance(logical_sha256, str):
            raise ValueError("processed logical row identity is missing")
        records = _validate_parquet(
            paths["metadata"],
            expected_count=expected_identity.sample_count,
            expected_logical_sha256=logical_sha256,
        )
        if [str(row["sample_id"]) for row in records] != population_ids:
            raise ValueError("processed N24News order differs from D3-007 population")
        for record, frozen in zip(records, split_rows, strict=True):
            for field in _PROJECT_SPLIT_COLUMNS:
                processed_field = "label_id" if field == "label_id" else field
                expected_value: object = int(frozen[field]) if field == "label_id" else frozen[field]
                if record[processed_field] != expected_value:
                    raise ValueError("processed N24News row differs from D3-007 split")
            image_parts = PurePosixPath(str(record["image_relpath"])).parts
            if not (paths["raw_root"] / Path(*image_parts)).is_file():
                raise ValueError("processed N24News image reference is missing")
            if not record["text"]:
                raise ValueError("processed N24News text is empty")
        self._raw_root = paths["raw_root"]
        self._records = records if split is None else [row for row in records if row["split"] == split]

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
        return MultimodalSample(**canonical_sample_fields(row, self._raw_root))

    def canonical_sample_fields(self, index: int) -> dict[str, object]:
        """Return the exact canonical kwargs used for this sample."""

        return canonical_sample_fields(self._records[index], self._raw_root)

    def load_image(self, index: int) -> Image.Image:
        """Decode a sample image on demand as RGB without altering raw bytes."""

        sample = self[index]
        if sample.image_path is None or not sample.availability.image:
            raise ValueError("Cannot load an unavailable N24News image")
        return load_rgb_image(sample.image_path)
