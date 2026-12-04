from __future__ import annotations

from collections import Counter
import csv
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = ROOT / "data" / "raw" / "mmimdb"
RELEASED_ROOT = RAW_ROOT / "mmimdb"
DATASET_DIR = RELEASED_ROOT / "dataset"
RELEASED_SPLIT = RELEASED_ROOT / "split.json"
RAW_INVENTORY = ROOT / "manifests" / "mmimdb_raw_local.json"
RAW_AUDIT = ROOT / "results" / "data_audit" / "mmimdb_raw_summary.json"
PROTOCOL_FREEZE = ROOT / "research_data" / "source_manifest" / "protocol_freeze.json"
SOURCE_RECORD = ROOT / "research_data" / "dataset_documentation" / "mmimdb_source.md"
SPLIT_CSV = ROOT / "manifests" / "splits" / "mmimdb_split.csv"
METADATA_JSON = ROOT / "manifests" / "splits" / "mmimdb_split_metadata.json"

EXPECTED_COLUMNS = ["sample_id", "split", "labels_json", "image_relpath"]
SOURCE_TO_PROJECT = {"train": "train", "dev": "validation", "test": "test"}
SOURCE_COUNTS = {"train": 15_552, "dev": 2_608, "test": 7_799}
PROJECT_COUNTS = {"train": 15_552, "validation": 2_608, "test": 7_799}
PROJECT_SPLIT_ORDER = tuple(PROJECT_COUNTS)
EXPECTED_VOCABULARY = [
    "Action",
    "Adult",
    "Adventure",
    "Animation",
    "Biography",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "Film-Noir",
    "History",
    "Horror",
    "Music",
    "Musical",
    "Mystery",
    "News",
    "Reality-TV",
    "Romance",
    "Sci-Fi",
    "Short",
    "Sport",
    "Talk-Show",
    "Thriller",
    "War",
    "Western",
]
EXPECTED_COVERAGE = {"train": 26, "validation": 25, "test": 25}
EXPECTED_ABSENT = {
    "train": ["Adult"],
    "validation": ["Reality-TV", "Talk-Show"],
    "test": ["Reality-TV", "Talk-Show"],
}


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
                f"{row['sample_id']}\0{row['split']}\0{row['labels_json']}\0"
                f"{row['image_relpath']}\n"
            ).encode("utf-8")
        )
    return digest.hexdigest()


def _load_artifacts() -> tuple[list[dict[str, str]], dict[str, object]]:
    assert SPLIT_CSV.is_file(), "Packet 023 split manifest is missing"
    assert METADATA_JSON.is_file(), "Packet 023 split metadata is missing"
    with SPLIT_CSV.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == EXPECTED_COLUMNS
        rows = list(reader)
    metadata = json.loads(METADATA_JSON.read_text(encoding="utf-8"))
    return rows, metadata


def _load_released_split() -> dict[str, list[str]]:
    released = json.loads(RELEASED_SPLIT.read_text(encoding="utf-8"))
    assert list(released) == ["train", "dev", "test"]
    return released


@lru_cache(maxsize=None)
def _labels_for(sample_id: str) -> list[str]:
    record = json.loads((DATASET_DIR / f"{sample_id}.json").read_text(encoding="utf-8"))
    return sorted(set(record["genres"]))


def test_mmimdb_split_reproduces_released_membership_with_documented_name_translation() -> None:
    """Catches fallback/reassignment, dropped IDs, overlap, and undocumented dev renaming."""
    rows, metadata = _load_artifacts()
    released = _load_released_split()
    expected_by_id = {
        sample_id: SOURCE_TO_PROJECT[source_split]
        for source_split, sample_ids in released.items()
        for sample_id in sample_ids
    }
    actual_by_id = {row["sample_id"]: row["split"] for row in rows}

    assert {key: len(value) for key, value in released.items()} == SOURCE_COUNTS
    assert len(expected_by_id) == sum(SOURCE_COUNTS.values()) == 25_959
    assert len(rows) == len(actual_by_id) == 25_959
    assert actual_by_id == expected_by_id
    assert dict(Counter(row["split"] for row in rows)) == PROJECT_COUNTS

    protocol = metadata["split_protocol"]
    assert protocol["id"] == "mmimdb_released_split_reproduction"
    assert protocol["version"] == "1.0.0"
    assert protocol["status"] == "frozen"
    assert protocol["classification"] == (
        "reproduced_authoritative_released_split_with_known_inherited_"
        "cross_partition_exact_poster_duplication"
    )
    assert protocol["source_membership_preserved_exactly"] is True
    assert protocol["primary_benchmark_split"] is True
    assert protocol["fallback_used"] is False
    assert protocol["fallback_status"] == (
        "not_permitted_or_needed_because_released_membership_is_fully_reconstructible"
    )
    assert protocol["source_terms"] == ["train", "dev", "test"]
    assert protocol["project_terms"] == ["train", "validation", "test"]
    assert protocol["name_translation"] == SOURCE_TO_PROJECT


def test_mmimdb_manifest_has_complete_portable_modality_references_and_canonical_rows() -> None:
    """Catches missing poster/JSON pairs, absolute paths, row drift, and unstable ordering."""
    rows, metadata = _load_artifacts()
    assert rows == sorted(
        rows,
        key=lambda row: (PROJECT_SPLIT_ORDER.index(row["split"]), row["sample_id"]),
    )

    for row in rows:
        sample_id = row["sample_id"]
        expected_relpath = f"mmimdb/dataset/{sample_id}.jpeg"
        assert row["image_relpath"] == expected_relpath
        assert not Path(row["image_relpath"]).is_absolute()
        assert (RAW_ROOT / Path(row["image_relpath"])).is_file()
        assert (DATASET_DIR / f"{sample_id}.json").is_file()

    manifest = metadata["manifest"]
    assert manifest["columns"] == EXPECTED_COLUMNS
    assert manifest["encoding"] == "UTF-8"
    assert manifest["line_ending"] == "LF"
    assert manifest["csv_dialect"] == "RFC 4180 quoting with explicit LF records"
    assert manifest["canonical_row_order"] == (
        "project split order train, validation, test; then sample_id Unicode lexical order"
    )
    assert manifest["image_relpath_base"] == "data/raw/mmimdb"
    assert manifest["row_count"] == 25_959


def test_mmimdb_raw_labels_and_vectorization_order_are_complete_and_stable() -> None:
    """Catches silent 23-label projection, label reordering, malformed JSON, and width drift."""
    rows, metadata = _load_artifacts()
    label_metadata = metadata["raw_manifest_labels"]
    label_to_index = {label: index for index, label in enumerate(EXPECTED_VOCABULARY)}
    frequencies = {split: Counter() for split in PROJECT_SPLIT_ORDER}

    assert label_metadata["role"] == (
        "raw_manifest_vocabulary_for_reproducibility_not_final_benchmark_modeling_label_space"
    )
    assert label_metadata["ordering"] == "Unicode code-point lexical order"
    assert label_metadata["class_count"] == 27
    assert label_metadata["vocabulary"] == EXPECTED_VOCABULARY
    assert label_metadata["label_to_index"] == label_to_index
    assert label_metadata["sha256"] == _canonical_json_sha256(label_to_index)
    assert label_metadata["labels_json_semantics"] == (
        "Compact JSON array of unique raw genre strings in raw-vocabulary order; "
        "derive the 27-wide binary vector using label_to_index."
    )

    for row in rows:
        labels = json.loads(row["labels_json"])
        expected_labels = _labels_for(row["sample_id"])
        assert isinstance(labels, list)
        assert all(isinstance(label, str) for label in labels)
        assert all(label in label_to_index for label in labels)
        assert len(labels) == len(set(labels))
        vector = [int(label in labels) for label in EXPECTED_VOCABULARY]
        assert labels == expected_labels
        assert labels == sorted(labels, key=label_to_index.__getitem__)
        assert len(vector) == 27
        assert set(vector) <= {0, 1}
        assert sum(vector) == len(labels)
        frequencies[row["split"]].update(labels)

    coverage = {split: len(counter) for split, counter in frequencies.items()}
    absent = {
        split: [label for label in EXPECTED_VOCABULARY if counter[label] == 0]
        for split, counter in frequencies.items()
    }
    assert coverage == EXPECTED_COVERAGE
    assert absent == EXPECTED_ABSENT
    assert label_metadata["per_split_frequency"] == {
        split: {label: frequencies[split][label] for label in EXPECTED_VOCABULARY}
        for split in PROJECT_SPLIT_ORDER
    }
    assert label_metadata["per_split_coverage_count"] == EXPECTED_COVERAGE
    assert label_metadata["labels_absent_from_split"] == EXPECTED_ABSENT
    convention = label_metadata["common_23_label_benchmark_convention"]
    assert convention["status"] == "unresolved_not_applied"
    assert convention["raw_observed_genre_count"] == 27
    assert convention["common_benchmark_genre_count"] == 23
    assert convention["silent_projection_allowed"] is False
    assert convention["later_resolution_requirement"] == (
        "Any modeling-label projection requires explicit source evidence and a separately "
        "versioned MM-IMDb preprocessing or protocol decision."
    )


def test_mmimdb_manifest_bytes_and_membership_hashes_are_deterministic() -> None:
    """Catches nondeterministic serialization, byte drift, and self-inconsistent hashes."""
    rows, metadata = _load_artifacts()
    released = _load_released_split()
    expected_rows: list[list[str]] = []
    for source_split in ("train", "dev", "test"):
        project_split = SOURCE_TO_PROJECT[source_split]
        for sample_id in sorted(released[source_split]):
            labels_json = json.dumps(
                _labels_for(sample_id), ensure_ascii=False, separators=(",", ":")
            )
            expected_rows.append(
                [
                    sample_id,
                    project_split,
                    labels_json,
                    f"mmimdb/dataset/{sample_id}.jpeg",
                ]
            )

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(EXPECTED_COLUMNS)
    writer.writerows(expected_rows)
    expected_bytes = buffer.getvalue().encode("utf-8")
    assert SPLIT_CSV.read_bytes() == expected_bytes

    manifest = metadata["manifest"]
    assert manifest["sha256"] == hashlib.sha256(expected_bytes).hexdigest()
    assert manifest["sha256"] == _sha256_file(SPLIT_CSV)
    assert manifest["size_bytes"] == len(expected_bytes)
    assert metadata["splits"]["ordered_membership_sha256"]["all"] == _membership_sha256(rows)
    for split in PROJECT_SPLIT_ORDER:
        split_rows = [row for row in rows if row["split"] == split]
        assert metadata["splits"]["ordered_membership_sha256"][split] == _membership_sha256(
            split_rows
        )


def test_mmimdb_metadata_records_authoritative_sources_and_test_governance() -> None:
    """Catches source substitution, environmental identity, and test-informed decisions."""
    _, metadata = _load_artifacts()
    sources = metadata["source_identity"]

    assert metadata["schema"] == {"name": "mmimdb_split_metadata", "version": 1}
    assert metadata["packet_id"] == "PACKET_023"
    assert sources["released_split"] == {
        "path": "data/raw/mmimdb/mmimdb/split.json",
        "sha256": _sha256_file(RELEASED_SPLIT),
        "source_counts": SOURCE_COUNTS,
    }
    assert sources["packet_022_raw_audit"]["path"] == (
        "results/data_audit/mmimdb_raw_summary.json"
    )
    assert sources["packet_022_raw_audit"]["sha256"] == _sha256_file(RAW_AUDIT)
    assert sources["raw_inventory"]["path"] == "manifests/mmimdb_raw_local.json"
    assert sources["raw_inventory"]["sha256"] == _sha256_file(RAW_INVENTORY)
    assert sources["protocol_freeze"]["sha256"] == _sha256_file(PROTOCOL_FREEZE)
    assert sources["dataset_source_record"]["sha256"] == _sha256_file(SOURCE_RECORD)

    governance = metadata["governance"]
    assert governance["test_set_role"] == "evaluation_only"
    assert governance["test_influenced_split_membership"] is False
    assert governance["test_informed_model_selection_decisions"] is False
    assert governance["validation_only_selection_enforced"] is True
    assert "classification_threshold_selection" in governance["validation_only_decisions"]

    serialized = json.dumps(metadata, ensure_ascii=False)
    assert "D:\\" not in serialized
    assert "C:\\" not in serialized
    assert "/content/" not in serialized


def test_mmimdb_released_split_duplicate_content_risk_is_complete_and_not_mislabelled() -> None:
    """Catches a false leakage-free claim or omission of inherited crossing poster groups."""
    _, metadata = _load_artifacts()
    audit = json.loads(RAW_AUDIT.read_text(encoding="utf-8"))
    audit_groups = audit["observed_raw_facts"]["poster_integrity"]["exact_duplicate_groups"]
    crossing = [group for group in audit_groups if group["crosses_released_split"]]
    leakage = metadata["inherited_exact_poster_duplication"]

    assert len(audit_groups) == 63
    assert sum(group["sample_count"] for group in audit_groups) == 151
    assert len(crossing) == 46
    assert len({sample_id for group in crossing for sample_id in group["sample_ids"]}) == 116
    assert leakage["sample_id_overlap_free"] is True
    assert leakage["exact_poster_content_leakage_free"] is False
    assert leakage["must_not_be_described_as_content_leakage_free"] is True
    assert leakage["all_exact_duplicate_group_count"] == 63
    assert leakage["all_exact_duplicate_record_count"] == 151
    assert leakage["cross_partition_group_count"] == 46
    assert leakage["cross_partition_affected_record_count"] == 116
    assert leakage["affected_records_by_source_split"] == {
        "train": 55,
        "dev": 20,
        "test": 41,
    }
    assert leakage["affected_records_by_project_split"] == {
        "train": 55,
        "validation": 20,
        "test": 41,
    }
    assert leakage["exact_source_split_set_group_counts"] == {
        "train-dev": 12,
        "train-test": 26,
        "dev-test": 7,
        "train-dev-test": 1,
    }
    assert leakage["pairwise_source_boundary_group_counts"] == {
        "train-dev": 13,
        "train-test": 27,
        "dev-test": 8,
    }
    assert leakage["label_relation_group_counts"] == {
        "identical_label_sets": 16,
        "nonidentical_all_pairs_overlap": 26,
        "nonidentical_all_pairs_disjoint": 2,
        "nonidentical_mixed_overlap_and_disjoint_pairs": 2,
    }

    released = _load_released_split()
    source_by_id = {
        sample_id: source_split
        for source_split, sample_ids in released.items()
        for sample_id in sample_ids
    }
    expected_by_hash = {group["sha256"]: group for group in audit_groups}
    recorded_groups = leakage["all_exact_duplicate_groups"]
    assert [group["sha256"] for group in recorded_groups] == sorted(expected_by_hash)
    assert leakage["cross_partition_group_sha256"] == sorted(
        group["sha256"] for group in crossing
    )
    for group in recorded_groups:
        audit_group = expected_by_hash[group["sha256"]]
        assert group["sample_ids"] == sorted(audit_group["sample_ids"])
        assert group["sample_count"] == audit_group["sample_count"]
        assert group["source_splits"] == audit_group["released_splits"]
        assert group["project_splits"] == [
            SOURCE_TO_PROJECT[value] for value in audit_group["released_splits"]
        ]
        assert group["crosses_released_partition"] == audit_group["crosses_released_split"]
        assert group["source_boundary_type"] == "-".join(audit_group["released_splits"])
        assert len(group["samples"]) == group["sample_count"]
        assert [sample["sample_id"] for sample in group["samples"]] == group["sample_ids"]
        for sample in group["samples"]:
            assert sample["source_split"] == source_by_id[sample["sample_id"]]
            assert sample["labels"] == _labels_for(sample["sample_id"])
            assert sample["project_split"] == SOURCE_TO_PROJECT[sample["source_split"]]

        expected_pairs: list[dict[str, object]] = []
        any_overlap = False
        any_disjoint = False
        label_keys = {tuple(sample["labels"]) for sample in group["samples"]}
        for left_index in range(len(group["samples"])):
            for right_index in range(left_index + 1, len(group["samples"])):
                left = group["samples"][left_index]
                right = group["samples"][right_index]
                intersection = sorted(set(left["labels"]) & set(right["labels"]))
                if left["labels"] == right["labels"]:
                    relation = "identical"
                    any_overlap = True
                elif intersection:
                    relation = "overlap"
                    any_overlap = True
                else:
                    relation = "disjoint"
                    any_disjoint = True
                expected_pairs.append(
                    {
                        "sample_ids": [left["sample_id"], right["sample_id"]],
                        "relation": relation,
                        "intersection_labels": intersection,
                    }
                )
        if len(label_keys) == 1:
            expected_relation = "identical_label_sets"
        elif any_overlap and any_disjoint:
            expected_relation = "nonidentical_mixed_overlap_and_disjoint_pairs"
        elif any_overlap:
            expected_relation = "nonidentical_all_pairs_overlap"
        else:
            expected_relation = "nonidentical_all_pairs_disjoint"
        assert group["label_relation"] == expected_relation
        assert group["pairwise_label_relations"] == expected_pairs


def test_mmimdb_later_leakage_control_is_predeclared_but_not_implemented() -> None:
    """Catches priority drift, premature split mutation, or an incomplete sensitivity rule."""
    _, metadata = _load_artifacts()
    sensitivity = metadata["later_leakage_control_sensitivity"]

    assert sensitivity["status"] == "predeclared_not_implemented_by_packet_023"
    assert sensitivity["partition_priority"] == ["train", "validation", "test"]
    assert sensitivity["training_rule"] == "retain_all_training_records_unchanged"
    assert sensitivity["validation_rule"] == (
        "exclude_validation_records_whose_exact_poster_sha256_occurs_in_training"
    )
    assert sensitivity["test_rule"] == (
        "exclude_test_records_whose_exact_poster_sha256_occurs_in_training_or_retained_validation"
    )
    assert sensitivity["required_retained_subset_invariant"] == (
        "no_cross_partition_byte_identical_poster_content"
    )
    assert sensitivity["primary_released_split_membership_unchanged"] is True
    assert sensitivity["sensitivity_subset_materialized"] is False
    assert sensitivity["implementation_owner"] == "later_explicitly_authorized_packet"
    assert sensitivity["test_performance_viewed_by_packet_023"] is False
