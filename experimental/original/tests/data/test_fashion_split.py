from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "fashion" / "archive" / "data.csv"
RAW_IMAGE_ROOT = RAW_CSV.parent / "data"
RAW_MANIFEST = ROOT / "manifests" / "fashion_raw_local.json"
RAW_AUDIT = ROOT / "results" / "data_audit" / "fashion_raw_summary.json"
PREDECESSOR_EVIDENCE = (
    ROOT / "research_data" / "dataset_documentation" / "fashion_predecessor_evidence.json"
)
SPLIT_CSV = ROOT / "manifests" / "splits" / "fashion_split.csv"
METADATA_JSON = ROOT / "manifests" / "splits" / "fashion_split_metadata.json"

EXPECTED_COLUMNS = ["sample_id", "split", "label", "image_relpath"]
EXPECTED_COUNTS = {"train": 31_997, "validation": 8_889, "test": 3_555}
SPLIT_ORDER = tuple(EXPECTED_COUNTS)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _membership_sha256(rows: list[dict[str, str]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(
            (
                f"{row['sample_id']}\0{row['split']}\0{row['label']}\0"
                f"{row['image_relpath']}\n"
            ).encode("utf-8")
        )
    return digest.hexdigest()


def _load_artifacts() -> tuple[list[dict[str, str]], dict[str, object]]:
    assert SPLIT_CSV.is_file(), "Packet 019 split manifest is missing"
    assert METADATA_JSON.is_file(), "Packet 019 split metadata is missing"
    with SPLIT_CSV.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == EXPECTED_COLUMNS
        rows = list(reader)
    metadata = json.loads(METADATA_JSON.read_text(encoding="utf-8"))
    return rows, metadata


def test_fashion_split_has_exact_population_counts_and_training_label_coverage() -> None:
    """Catches dropped/duplicated rows, count drift, and evaluation-only labels."""
    rows, metadata = _load_artifacts()
    sample_ids = [row["sample_id"] for row in rows]
    split_counts = Counter(row["split"] for row in rows)
    all_labels = {row["label"] for row in rows}
    train_labels = {row["label"] for row in rows if row["split"] == "train"}

    assert len(rows) == 44_441
    assert len(sample_ids) == len(set(sample_ids))
    assert dict(split_counts) == EXPECTED_COUNTS
    assert len(all_labels) == 142
    assert train_labels == all_labels
    assert metadata["population"] == {
        "sample_count": 44_441,
        "observed_class_count": 142,
        "preserved_all_verified_samples": True,
        "preserved_raw_labels_without_renaming_merging_or_removal": True,
        "excluded_sample_ids": [],
    }
    assert metadata["splits"]["counts"] == EXPECTED_COUNTS
    assert metadata["splits"]["labels_absent_from_training"] == []


def test_fashion_split_rows_match_the_verified_raw_source_and_files_exist() -> None:
    """Catches invented IDs, label changes, nonportable paths, and missing images."""
    rows, _ = _load_artifacts()
    with RAW_CSV.open("r", encoding="utf-8-sig", newline="") as stream:
        raw_rows = list(csv.DictReader(stream))
    raw_by_id = {row["image"]: row for row in raw_rows}

    assert len(raw_by_id) == 44_441
    assert set(row["sample_id"] for row in rows) == set(raw_by_id)
    for row in rows:
        sample_id = row["sample_id"]
        assert row["label"] == raw_by_id[sample_id]["category"]
        assert row["image_relpath"] == f"data/{sample_id}"
        assert (RAW_CSV.parent / Path(row["image_relpath"])).is_file()


def test_duplicate_content_groups_are_atomic_and_cross_label_groups_are_recorded() -> None:
    """Catches exact-image leakage and silent single-label assumptions for conflicts."""
    rows, metadata = _load_artifacts()
    split_by_id = {row["sample_id"]: row["split"] for row in rows}
    label_by_id = {row["sample_id"]: row["label"] for row in rows}
    audit = json.loads(RAW_AUDIT.read_text(encoding="utf-8"))
    groups = audit["anomalies"]["duplicate_image_content"]["groups"]

    cross_label_groups: list[dict[str, object]] = []
    for group in groups:
        sample_ids = [Path(value).name for value in group["relative_paths"]]
        assigned_splits = {split_by_id[sample_id] for sample_id in sample_ids}
        labels = sorted({label_by_id[sample_id] for sample_id in sample_ids})
        assert len(assigned_splits) == 1
        if len(labels) > 1:
            cross_label_groups.append(
                {
                    "sha256": group["sha256"],
                    "sample_ids": sorted(sample_ids),
                    "labels": labels,
                    "assigned_split": next(iter(assigned_splits)),
                }
            )

    duplicate_metadata = metadata["duplicate_content_policy"]
    assert duplicate_metadata["group_count"] == 652
    assert duplicate_metadata["affected_sample_count"] == 1_431
    assert duplicate_metadata["atomicity_verified"] is True
    assert duplicate_metadata["cross_label_group_count"] == 7
    assert duplicate_metadata["cross_label_groups"] == sorted(
        cross_label_groups, key=lambda item: item["sha256"]
    )


def test_fashion_split_hashes_mapping_and_canonical_order_are_stable() -> None:
    """Catches byte drift, encounter-order mappings, and membership reordering."""
    rows, metadata = _load_artifacts()
    labels = sorted({row["label"] for row in rows if row["split"] == "train"})
    expected_mapping = {label: index for index, label in enumerate(labels)}
    mapping = metadata["label_mapping"]

    assert mapping["source"] == "training_partition_only"
    assert mapping["ordering"] == "Unicode code-point lexical order"
    assert mapping["class_count"] == 142
    assert mapping["labels"] == labels
    assert mapping["label_to_index"] == expected_mapping
    assert mapping["sha256"] == _canonical_json_sha256(expected_mapping)

    manifest = metadata["manifest"]
    assert manifest["columns"] == EXPECTED_COLUMNS
    assert manifest["encoding"] == "UTF-8"
    assert manifest["line_ending"] == "LF"
    assert manifest["sha256"] == _sha256_file(SPLIT_CSV)
    assert rows == sorted(
        rows,
        key=lambda row: (SPLIT_ORDER.index(row["split"]), row["sample_id"]),
    )
    assert metadata["splits"]["ordered_membership_sha256"]["all"] == _membership_sha256(rows)
    assert metadata["splits"]["ordered_membership_serialization"] == (
        "For each canonical manifest row, UTF-8 encode "
        "sample_id + U+0000 + split + U+0000 + label + U+0000 + image_relpath + LF; "
        "concatenate in canonical manifest order, then SHA-256."
    )
    for split in SPLIT_ORDER:
        split_rows = [row for row in rows if row["split"] == split]
        assert (
            metadata["splits"]["ordered_membership_sha256"][split]
            == _membership_sha256(split_rows)
        )


def test_fashion_split_metadata_records_sources_departure_and_immutability() -> None:
    """Catches false continuity claims, environmental paths, and protocol overwrite drift."""
    _, metadata = _load_artifacts()
    protocol = metadata["split_protocol"]
    continuity = metadata["predecessor_continuity"]
    sources = metadata["source_identity"]

    assert metadata["schema"] == {"name": "fashion_split_metadata", "version": 1}
    assert protocol["id"] == "fashion_new_deterministic_group_stratified"
    assert protocol["version"] == "1.0.0"
    assert protocol["status"] == "frozen"
    assert protocol["seed"] == 42
    assert protocol["algorithm"]["assignment"] == "label_stratified_group_atomic_deficit_apportionment"
    assert protocol["algorithm"]["hash_role"] == "portable ordering and deterministic tie-breaking only"
    assert protocol["algorithm"]["hash_payload_separator"] == "U+0000 NUL byte"
    assert protocol["algorithm"]["hash_payload_fields"] == [
        "fashion_new_deterministic_group_stratified",
        "version=1.0.0",
        "seed=42",
        "purpose={purpose}",
        "unit={atomic_group_key}",
    ]
    assert protocol["algorithm"]["on_infeasible_exact_counts"] == "abort_without_publication"
    assert continuity["exact_predecessor_split_ids_recovered"] is False
    assert continuity["initial_predecessor_split_algorithm_recovered"] is False
    assert continuity["classification"] == "new_deterministic_departure_not_predecessor_reconstruction"
    assert continuity["reported_counts"] == {
        "train": 31_992,
        "validation": 8_889,
        "test": 3_555,
    }
    assert continuity["reported_union_class_count"] == 138

    assert sources["raw_csv"]["sha256"] == _sha256_file(RAW_CSV)
    assert sources["raw_manifest"]["sha256"] == _sha256_file(RAW_MANIFEST)
    assert sources["packet_018_audit"]["sha256"] == _sha256_file(RAW_AUDIT)
    assert sources["predecessor_evidence"]["sha256"] == _sha256_file(PREDECESSOR_EVIDENCE)
    assert metadata["immutability"]["test_membership_frozen"] is True
    assert metadata["immutability"]["protocol_version_required_for_change"] is True
    assert metadata["immutability"]["replacement_policy"] == (
        "Any scientifically necessary membership change requires a new explicit "
        "split protocol version and new manifest identity; never overwrite silently."
    )

    serialized = json.dumps(metadata, ensure_ascii=False)
    assert "D:\\" not in serialized
    assert "C:\\" not in serialized
    assert "/content/" not in serialized
