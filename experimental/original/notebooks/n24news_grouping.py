"""Definitions extracted from the N24News population and split notebook. See the input-source index."""

from __future__ import annotations

from collections import Counter, defaultdict

from hashlib import sha256

import json

import unicodedata

HARD_RELATION_TYPES = (
    "article_url_exact",
    "raw_abstract_exact",
    "normalized_abstract_exact",
    "image_bytes_exact",
)

TARGET_PROPORTIONS = {"train": 0.80, "validation": 0.10, "test": 0.10}

def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")

def canonical_sha256(value: object) -> str:
    return sha256(canonical_json_bytes(value)).hexdigest()

def frozen_normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold().replace("&", " and ")
    normalized = "".join(
        " " if unicodedata.category(character)[0] in {"P", "S"} else character
        for character in normalized
    )
    return " ".join(normalized.split())

def build_label_map(raw_categories: list[str] | tuple[str, ...] | set[str]) -> dict[str, object]:
    if any(not isinstance(category, str) or not category for category in raw_categories):
        raise ValueError("categories must be exact non-empty strings")
    categories = sorted(set(raw_categories))
    category_to_id = {category: index for index, category in enumerate(categories)}
    id_to_category = {str(index): category for index, category in enumerate(categories)}
    return {
        "categories_by_id": categories,
        "category_to_id": category_to_id,
        "id_to_category": id_to_category,
    }

class _UnionFind:
    def __init__(self, values: list[str]):
        self.parent = {value: value for value in values}
        self.rank = {value: 0 for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1

def _nonempty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())

def _eligible_equality_key(
    duplicate_type: str,
    member_records: list[dict[str, object]],
) -> tuple[bool, object]:
    if duplicate_type == "image_bytes_exact":
        return True, "verified_by_d3_005_image_sha256"
    if duplicate_type == "article_url_exact":
        values = [record.get("article_url") for record in member_records]
        if not all(_nonempty_string(value) for value in values):
            return False, None
        if len(set(values)) != 1:
            raise ValueError("article_url_exact group does not have one exact URL")
        return True, values[0]
    if duplicate_type == "raw_abstract_exact":
        values = [record.get("abstract") for record in member_records]
        if not all(_nonempty_string(value) for value in values):
            return False, None
        if len(set(values)) != 1:
            raise ValueError("raw_abstract_exact group does not have one exact abstract")
        return True, values[0]
    if duplicate_type == "normalized_abstract_exact":
        raw_values = [record.get("abstract") for record in member_records]
        if not all(isinstance(value, str) for value in raw_values):
            return False, None
        values = [frozen_normalize_text(value) for value in raw_values]
        if not all(values):
            return False, None
        if len(set(values)) != 1:
            raise ValueError("normalized_abstract_exact group does not have one normalized abstract")
        return True, values[0]
    raise ValueError(f"unsupported hard relation: {duplicate_type}")

def build_hard_components(
    records: list[dict[str, object]],
    group_rows: list[dict[str, str]],
) -> dict[str, object]:
    sample_ids = [record.get("article_id") for record in records]
    if any(not isinstance(sample_id, str) or not sample_id for sample_id in sample_ids):
        raise ValueError("all records require a non-empty article_id")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("authoritative article_id values must be unique")
    record_by_id = {record["article_id"]: record for record in records}
    union_find = _UnionFind(sample_ids)
    accepted_groups: list[tuple[str, tuple[str, ...]]] = []
    excluded_by_reason: Counter[str] = Counter()
    diagnostic_rows: Counter[str] = Counter()
    hard_rows: Counter[str] = Counter()

    for row in group_rows:
        duplicate_type = row.get("duplicate_type")
        evidence_class = row.get("evidence_class")
        if duplicate_type not in HARD_RELATION_TYPES:
            diagnostic_rows[str(duplicate_type)] += 1
            continue
        if evidence_class != "hard_exact_duplicate":
            raise ValueError(f"hard relation {duplicate_type} has wrong evidence class")
        try:
            members_raw = json.loads(row["member_article_ids_json"])
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError("malformed member_article_ids_json") from error
        if not isinstance(members_raw, list) or len(members_raw) < 2:
            raise ValueError("hard group must contain at least two members")
        if any(not isinstance(member, str) or not member for member in members_raw):
            raise ValueError("hard group members must be non-empty strings")
        if len(members_raw) != len(set(members_raw)):
            raise ValueError("hard group contains repeated member IDs")
        unknown = sorted(set(members_raw) - set(record_by_id))
        if unknown:
            raise ValueError(f"unknown authoritative ID in hard group: {unknown[0]}")
        members = tuple(members_raw)
        eligible, _ = _eligible_equality_key(
            duplicate_type,
            [record_by_id[member] for member in members],
        )
        if not eligible:
            excluded_by_reason["empty_or_missing_key"] += 1
            continue
        anchor = members[0]
        for member in members[1:]:
            union_find.union(anchor, member)
        accepted_groups.append((duplicate_type, members))
        hard_rows[duplicate_type] += 1

    members_by_root: dict[str, list[str]] = defaultdict(list)
    for sample_id in sample_ids:
        members_by_root[union_find.find(sample_id)].append(sample_id)

    component_by_sample_id: dict[str, str] = {}
    component_rows: list[dict[str, object]] = []
    relations_by_component: dict[str, set[str]] = defaultdict(set)
    for members in members_by_root.values():
        ordered_members = sorted(members)
        component_id = canonical_sha256(ordered_members)
        for member in ordered_members:
            component_by_sample_id[member] = component_id
        category_counts = Counter(
            str(record_by_id[member].get("category"))
            for member in ordered_members
            if record_by_id[member].get("category") is not None
        )
        component_rows.append(
            {
                "hard_component_id": component_id,
                "member_ids": ordered_members,
                "size": len(ordered_members),
                "category_counts": dict(sorted(category_counts.items())),
            }
        )

    for duplicate_type, members in accepted_groups:
        component_id = component_by_sample_id[members[0]]
        if any(component_by_sample_id[member] != component_id for member in members):
            raise AssertionError("accepted hard group was not unioned atomically")
        relations_by_component[component_id].add(duplicate_type)

    for row in component_rows:
        row["relation_types"] = sorted(relations_by_component[row["hard_component_id"]])
    component_rows.sort(key=lambda row: row["hard_component_id"])

    return {
        "component_by_sample_id": component_by_sample_id,
        "component_rows": component_rows,
        "accepted_groups": accepted_groups,
        "audit": {
            "hard_group_rows_by_relation": dict(sorted(hard_rows.items())),
            "accepted_hard_group_row_count": len(accepted_groups),
            "excluded_group_rows_by_reason": dict(sorted(excluded_by_reason.items())),
            "diagnostic_group_rows": dict(sorted(diagnostic_rows.items())),
        },
    }

def validate_project_split(
    records: list[dict[str, object]],
    component_by_sample_id: dict[str, str],
    split_by_sample_id: dict[str, str],
    categories: list[str],
) -> dict[str, object]:
    sample_ids = [str(record["article_id"]) for record in records]
    expected_ids = set(sample_ids)
    actual_ids = set(split_by_sample_id)
    allowed_splits = set(TARGET_PROPORTIONS)
    coverage_exact = expected_ids == actual_ids and len(sample_ids) == len(expected_ids)
    allowed_values = set(split_by_sample_id.values()) == allowed_splits
    split_counts = Counter(split_by_sample_id.values())
    split_proportions = {split: split_counts[split] / len(records) for split in TARGET_PROPORTIONS}
    overall_deviations = {
        split: abs(split_proportions[split] - TARGET_PROPORTIONS[split])
        for split in TARGET_PROPORTIONS
    }
    components_to_splits: dict[str, set[str]] = defaultdict(set)
    for sample_id in sample_ids:
        components_to_splits[component_by_sample_id[sample_id]].add(split_by_sample_id[sample_id])
    component_atomic = all(len(splits) == 1 for splits in components_to_splits.values())

    class_counts = {
        category: {split: 0 for split in TARGET_PROPORTIONS}
        for category in categories
    }
    class_totals = Counter()
    for record in records:
        category = str(record["category"])
        split = split_by_sample_id[str(record["article_id"])]
        class_counts[category][split] += 1
        class_totals[category] += 1
    class_shares = {
        category: {
            split: class_counts[category][split] / class_totals[category]
            for split in TARGET_PROPORTIONS
        }
        for category in categories
    }
    class_deviations = {
        category: {
            split: abs(class_shares[category][split] - TARGET_PROPORTIONS[split])
            for split in TARGET_PROPORTIONS
        }
        for category in categories
    }
    all_class_coverage = all(
        class_counts[category][split] > 0
        for category in categories
        for split in TARGET_PROPORTIONS
    )
    overall_tolerance_passed = all(value <= 0.02 for value in overall_deviations.values())
    per_class_tolerance_passed = all(
        value <= 0.05
        for by_split in class_deviations.values()
        for value in by_split.values()
    )
    checks = {
        "coverage_exact_and_unique": coverage_exact,
        "allowed_split_values_complete": allowed_values,
        "component_atomic": component_atomic,
        "all_24_or_supplied_classes_in_every_split": all_class_coverage,
        "overall_tolerance_passed": overall_tolerance_passed,
        "per_class_tolerance_passed": per_class_tolerance_passed,
    }
    return {
        "all_checks_passed": all(checks.values()),
        "checks": checks,
        "split_counts": dict(split_counts),
        "split_proportions": split_proportions,
        "overall_absolute_deviations": overall_deviations,
        "class_counts": class_counts,
        "class_shares": class_shares,
        "class_absolute_deviations": class_deviations,
        "maximum_overall_absolute_deviation": max(overall_deviations.values()),
        "maximum_per_class_absolute_deviation": max(
            value for by_split in class_deviations.values() for value in by_split.values()
        ),
    }
