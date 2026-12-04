"""Immutable per-sample manifests for the frozen robustness conditions.

This module records *instructions* only.  It never decodes or corrupts raw
inputs, tokenizes text, extracts embeddings, or trains a model.  Raw image and
text degradations are explicitly staged before their frozen encoders; missing
modalities are represented separately as availability-mask operations.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import socket
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal, TypeAlias

from robust_mm.data.conflict import (
    CONFLICT_DONOR_PROTOCOL,
    MMIMDB_MODELLING_RAW_INDICES,
    ConflictSource,
    generate_semantic_conflict,
)
from robust_mm.data.image_corruptions import load_image_corruption_config
from robust_mm.data.text_corruptions import load_text_corruption_config


ManifestRole: TypeAlias = Literal["training", "evaluation"]

CORRUPTION_MANIFEST_PROTOCOL = "corruption-manifest-v1"
CORRUPTION_SEED_PROTOCOL = "corruption-seed-v1"
DEFAULT_GLOBAL_CORRUPTION_SEED = 42
_MAX_SEED = (1 << 63) - 1
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DATASETS = frozenset({"fashion", "mmimdb", "n24news"})
_SPLITS = frozenset({"train", "validation", "test"})
_REQUIRED_ROW_FIELDS = frozenset(
    {
        "sample_id",
        "base_split",
        "corruption_type",
        "severity",
        "random_seed",
        "source_sample_id_if_swapped",
    }
)
_SEED_DERIVATION_RECORD = {
    "protocol": CORRUPTION_SEED_PROTOCOL,
    "components": [
        "sample_id",
        "corruption_family",
        "severity",
        "global_seed",
    ],
    "digest": "SHA-256",
    "integer_mapping": "first_64_bits_big_endian_with_high_bit_cleared",
}
_DONOR_PROVENANCE_FIELDS = frozenset(
    {
        "protocol",
        "dataset_id",
        "split_manifest_hash",
        "base_split",
        "direction",
        "corruption_seed",
        "target_sample_id",
        "source_sample_id_if_swapped",
        "label_space",
        "intersection_cardinality",
        "jaccard_overlap",
        "zero_overlap",
        "tie_break_sha256",
        "availability",
    }
)
_PUBLICATION_LOCK_STALE_SECONDS = 300.0


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _require_nonempty_string(field_name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_sha256(field_name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{field_name} must be a lowercase SHA-256 digest")
    return value


def _require_seed(field_name: str, value: object) -> int:
    if type(value) is not int or not 0 <= value <= _MAX_SEED:
        raise ValueError(
            f"{field_name} must be a non-negative non-boolean integer <= {_MAX_SEED}"
        )
    return value


@dataclass(frozen=True, slots=True)
class DatasetManifestIdentity:
    """Frozen dataset population and project-split identities."""

    dataset_id: str
    population_identity_sha256: str
    split_identity_sha256: str

    def __post_init__(self) -> None:
        if self.dataset_id not in _DATASETS:
            raise ValueError("dataset_id must be fashion, mmimdb, or n24news")
        _require_sha256(
            "population_identity_sha256", self.population_identity_sha256
        )
        _require_sha256("split_identity_sha256", self.split_identity_sha256)


@dataclass(frozen=True, slots=True)
class ConditionDefinition:
    """One frozen stress condition without any materialized corruption."""

    condition_id: str
    corruption_type: str
    affected_modality: str
    severity: str
    severity_ordinal: int | None
    severity_value: int | float | None
    application_stage: str
    availability: tuple[bool, bool]
    roles: tuple[ManifestRole, ...]
    component_condition_ids: tuple[str, ...] = ()

    def to_record(self) -> dict[str, object]:
        return {
            "condition_id": self.condition_id,
            "corruption_type": self.corruption_type,
            "affected_modality": self.affected_modality,
            "severity": self.severity,
            "severity_ordinal": self.severity_ordinal,
            "severity_value": self.severity_value,
            "application_stage": self.application_stage,
            "availability": {
                "image": self.availability[0],
                "text": self.availability[1],
            },
            "roles": list(self.roles),
            "component_condition_ids": list(self.component_condition_ids),
        }


@dataclass(frozen=True, slots=True)
class ManifestWriteResult:
    path: Path
    file_sha256: str
    created: bool
    corruption_fingerprint_sha256: str


def derive_corruption_seed(
    *,
    sample_id: str,
    corruption_family: str,
    severity: str,
    global_seed: int,
) -> int:
    """Derive one portable PCG64-compatible seed from scientific controls.

    The first 64 digest bits are interpreted as an unsigned big-endian integer
    and the high bit is cleared, yielding the existing corruption APIs' signed
    63-bit seed domain.
    """

    _require_nonempty_string("sample_id", sample_id)
    _require_nonempty_string("corruption_family", corruption_family)
    _require_nonempty_string("severity", severity)
    _require_seed("global_seed", global_seed)
    payload = {
        "protocol": CORRUPTION_SEED_PROTOCOL,
        "sample_id": sample_id,
        "corruption_family": corruption_family,
        "severity": severity,
        "global_seed": global_seed,
    }
    digest = hashlib.sha256(_canonical_json_bytes(payload)).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) & _MAX_SEED


def _frozen_condition_catalog() -> tuple[ConditionDefinition, ...]:
    image = load_image_corruption_config()
    text = load_text_corruption_config()
    both_roles: tuple[ManifestRole, ...] = ("training", "evaluation")
    evaluation_only: tuple[ManifestRole, ...] = ("evaluation",)
    image_values = image["corruptions"]
    text_values = text["corruptions"]
    definitions: list[ConditionDefinition] = [
        ConditionDefinition(
            "clean",
            "clean",
            "none",
            "clean",
            0,
            None,
            "identity_before_encoding",
            (True, True),
            both_roles,
        ),
        ConditionDefinition(
            "missing_image",
            "missing_modality",
            "image",
            "missing_image",
            None,
            None,
            "representation_mask_before_fusion",
            (False, True),
            both_roles,
        ),
        ConditionDefinition(
            "missing_text",
            "missing_modality",
            "text",
            "missing_text",
            None,
            None,
            "representation_mask_before_fusion",
            (True, False),
            both_roles,
        ),
    ]
    for ordinal, severity in enumerate(("mild", "medium", "severe"), start=1):
        definitions.append(
            ConditionDefinition(
                f"gaussian_noise_{severity}",
                "gaussian_noise",
                "image",
                severity,
                ordinal,
                image_values["gaussian_noise"]["values"][severity],
                "decoded_raw_rgb_before_resnet_preprocessing",
                (True, True),
                both_roles,
            )
        )
    for family in ("gaussian_blur", "jpeg"):
        for ordinal, severity in enumerate(("mild", "medium", "severe"), start=1):
            definitions.append(
                ConditionDefinition(
                    f"{family}_{severity}",
                    family,
                    "image",
                    severity,
                    ordinal,
                    image_values[family]["values"][severity],
                    "decoded_raw_rgb_before_resnet_preprocessing",
                    (True, True),
                    evaluation_only,
                )
            )
    for ordinal, severity in enumerate(("mild", "medium", "severe"), start=1):
        definitions.append(
            ConditionDefinition(
                f"token_deletion_{severity}",
                "token_deletion",
                "text",
                severity,
                ordinal,
                text_values["token_deletion"]["values"][severity],
                "raw_text_before_distilbert_tokenization",
                (True, True),
                both_roles,
            )
        )
    for ordinal, severity in enumerate(("mild", "medium", "severe"), start=1):
        definitions.append(
            ConditionDefinition(
                f"truncation_{severity}",
                "truncation",
                "text",
                severity,
                ordinal,
                text_values["truncation"]["values"][severity],
                "raw_text_before_distilbert_tokenization",
                (True, True),
                evaluation_only,
            )
        )
    for direction, modality in (("wrong_image", "image"), ("wrong_text", "text")):
        definitions.append(
            ConditionDefinition(
                direction,
                "semantic_conflict",
                modality,
                direction,
                None,
                None,
                "raw_modality_replacement_before_frozen_encoders",
                (True, True),
                evaluation_only,
            )
        )
    definitions.append(
        ConditionDefinition(
            "combined_medium",
            "combined_raw_degradation",
            "image+text",
            "medium",
            2,
            None,
            "raw_modalities_before_frozen_encoders",
            (True, True),
            evaluation_only,
            ("gaussian_noise_medium", "token_deletion_medium"),
        )
    )
    return tuple(definitions)


def get_condition_definitions(role: ManifestRole) -> tuple[ConditionDefinition, ...]:
    """Return the frozen ordered subset for training or evaluation."""

    if role not in ("training", "evaluation"):
        raise ValueError("role must be training or evaluation")
    return tuple(item for item in _frozen_condition_catalog() if role in item.roles)


def _catalog_by_id() -> dict[str, ConditionDefinition]:
    return {item.condition_id: item for item in _frozen_condition_catalog()}


def _component_records(
    *, sample_id: str, condition: ConditionDefinition, global_seed: int
) -> list[dict[str, object]]:
    if not condition.component_condition_ids:
        return []
    catalog = _catalog_by_id()
    records: list[dict[str, object]] = []
    for component_id in condition.component_condition_ids:
        component = catalog[component_id]
        records.append(
            {
                "corruption_type": component.corruption_type,
                "affected_modality": component.affected_modality,
                "severity": component.severity,
                "severity_ordinal": component.severity_ordinal,
                "severity_value": component.severity_value,
                "random_seed": derive_corruption_seed(
                    sample_id=sample_id,
                    corruption_family=component.corruption_type,
                    severity=component.severity,
                    global_seed=global_seed,
                ),
                "application_stage": component.application_stage,
            }
        )
    return records


def _basic_row(
    *,
    source: ConflictSource,
    condition: ConditionDefinition,
    global_seed: int,
) -> dict[str, object]:
    row: dict[str, object] = {
        "sample_id": source.sample.sample_id,
        "base_split": source.base_split,
        "condition": condition.condition_id,
        "corruption_type": condition.corruption_type,
        "affected_modality": condition.affected_modality,
        "severity": condition.severity,
        "severity_ordinal": condition.severity_ordinal,
        "severity_value": condition.severity_value,
        "random_seed": derive_corruption_seed(
            sample_id=source.sample.sample_id,
            corruption_family=condition.corruption_type,
            severity=condition.severity,
            global_seed=global_seed,
        ),
        "source_sample_id_if_swapped": None,
        "application_stage": condition.application_stage,
        "availability": {
            "image": condition.availability[0],
            "text": condition.availability[1],
        },
    }
    components = _component_records(
        sample_id=source.sample.sample_id,
        condition=condition,
        global_seed=global_seed,
    )
    if components:
        row["components"] = components
    return row


def _validate_sources(
    sources: Sequence[ConflictSource], identity: DatasetManifestIdentity
) -> tuple[tuple[ConflictSource, ...], str]:
    if isinstance(sources, (str, bytes)) or not isinstance(sources, Sequence):
        raise TypeError("sources must be a sequence of ConflictSource records")
    ordered = tuple(sources)
    if not ordered:
        raise ValueError("sources must contain at least one frozen sample")
    if any(not isinstance(source, ConflictSource) for source in ordered):
        raise TypeError("every source must be a ConflictSource")
    datasets = {source.sample.dataset for source in ordered}
    if datasets != {identity.dataset_id}:
        raise ValueError("sources and frozen identity must use one matching dataset")
    splits = {source.base_split for source in ordered}
    if len(splits) != 1:
        raise ValueError("all sources must use one frozen base split")
    sample_ids = [source.sample.sample_id for source in ordered]
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sources contain a duplicate sample_id")
    return ordered, next(iter(splits))


def _conflict_label_set(source: ConflictSource) -> frozenset[int]:
    if source.sample.dataset in ("fashion", "n24news"):
        assert isinstance(source.sample.target, int)
        return frozenset({source.sample.target})
    target = source.sample.target
    if not isinstance(target, tuple) or len(target) != 27:
        raise ValueError("MM-IMDb conflict ranking requires a lossless 27-wide target")
    return frozenset(
        raw_index
        for raw_index in MMIMDB_MODELLING_RAW_INDICES
        if target[raw_index] == 1
    )


def _fast_conflict_tie_sha256(
    *,
    corruption_seed: int,
    dataset_json: str,
    direction_json: str,
    donor_sample_id_json: str,
    split_identity_json: str,
    target_sample_id_json: str,
) -> str:
    # Keys and separators exactly match Packet 030's canonical sort_keys JSON.
    payload = (
        '{"corruption_seed":'
        + str(corruption_seed)
        + ',"dataset_id":'
        + dataset_json
        + ',"direction":'
        + direction_json
        + ',"donor_sample_id":'
        + donor_sample_id_json
        + ',"protocol":"conflict-donor-v1","split_manifest_hash":'
        + split_identity_json
        + ',"target_sample_id":'
        + target_sample_id_json
        + "}"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _select_conflict_donor(
    *,
    recipient: ConflictSource,
    sources: tuple[ConflictSource, ...],
    encoded_sample_ids: Mapping[str, str],
    label_sets: Mapping[str, frozenset[int]],
    dataset_json: str,
    split_identity_json: str,
    direction: Literal["wrong_image", "wrong_text"],
    direction_json: str,
    corruption_seed: int,
) -> ConflictSource:
    """Batch-oriented equivalent of Packet 030's exhaustive ranking.

    Only stable JSON string encodings are precomputed.  The selected donor is
    passed back through ``generate_semantic_conflict`` by the caller, so Packet
    030 remains authoritative for the materialized pair and provenance record.
    """

    recipient_labels = label_sets[recipient.sample.sample_id]
    if not recipient_labels:
        raise ValueError("recipient label projection is empty and invalid for ranking")
    target_json = encoded_sample_ids[recipient.sample.sample_id]
    best_rank: tuple[int, int, Fraction, str] | None = None
    best_donor: ConflictSource | None = None
    for donor in sources:
        if donor.sample.sample_id == recipient.sample.sample_id:
            continue
        if direction == "wrong_image":
            if not donor.sample.availability.image or donor.sample.image_path is None:
                continue
            recipient_component = recipient.image_duplicate_component
            donor_component = donor.image_duplicate_component
        else:
            if not donor.sample.availability.text or donor.sample.text is None:
                continue
            recipient_component = recipient.text_duplicate_component
            donor_component = donor.text_duplicate_component
        if (
            recipient_component is not None
            and donor_component is not None
            and recipient_component == donor_component
        ):
            continue
        donor_labels = label_sets[donor.sample.sample_id]
        if not donor_labels:
            continue
        intersection = len(recipient_labels & donor_labels)
        if recipient.sample.dataset in ("fashion", "n24news") and intersection:
            continue
        union = len(recipient_labels | donor_labels)
        if union == 0:
            continue
        jaccard = Fraction(intersection, union)
        tie_break = _fast_conflict_tie_sha256(
            corruption_seed=corruption_seed,
            dataset_json=dataset_json,
            direction_json=direction_json,
            donor_sample_id_json=encoded_sample_ids[donor.sample.sample_id],
            split_identity_json=split_identity_json,
            target_sample_id_json=target_json,
        )
        rank = (
            0 if intersection == 0 else 1,
            intersection,
            jaccard,
            tie_break,
        )
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_donor = donor
    if best_donor is None:
        raise ValueError(
            "No eligible semantic-conflict donor exists under the frozen protocol"
        )
    return best_donor


def build_condition_manifest(
    *,
    sources: Sequence[ConflictSource],
    identity: DatasetManifestIdentity,
    condition: ConditionDefinition,
    global_seed: int = DEFAULT_GLOBAL_CORRUPTION_SEED,
) -> dict[str, object]:
    """Build one deterministic condition manifest without materializing data."""

    if not isinstance(identity, DatasetManifestIdentity):
        raise TypeError("identity must be a DatasetManifestIdentity")
    if not isinstance(condition, ConditionDefinition):
        raise TypeError("condition must be a ConditionDefinition")
    _require_seed("global_seed", global_seed)
    frozen_condition = _catalog_by_id().get(condition.condition_id)
    if frozen_condition != condition:
        raise ValueError("condition does not match the frozen condition catalog")
    ordered, base_split = _validate_sources(sources, identity)
    required_role: ManifestRole = "training" if base_split == "train" else "evaluation"
    if required_role not in condition.roles:
        raise ValueError(
            f"condition {condition.condition_id!r} is not allowed for the "
            f"{required_role} split role"
        )

    rows: list[dict[str, object]] = []
    if condition.corruption_type == "semantic_conflict":
        direction = condition.condition_id
        assert direction in ("wrong_image", "wrong_text")
        encoded_sample_ids = {
            source.sample.sample_id: json.dumps(
                source.sample.sample_id, ensure_ascii=True
            )
            for source in ordered
        }
        label_sets = {
            source.sample.sample_id: _conflict_label_set(source)
            for source in ordered
        }
        dataset_json = json.dumps(identity.dataset_id, ensure_ascii=True)
        direction_json = json.dumps(direction, ensure_ascii=True)
        split_identity_json = json.dumps(
            identity.split_identity_sha256, ensure_ascii=True
        )
        for source in ordered:
            per_sample_seed = derive_corruption_seed(
                sample_id=source.sample.sample_id,
                corruption_family=condition.corruption_type,
                severity=condition.severity,
                global_seed=global_seed,
            )
            selected_donor = _select_conflict_donor(
                recipient=source,
                sources=ordered,
                encoded_sample_ids=encoded_sample_ids,
                label_sets=label_sets,
                dataset_json=dataset_json,
                split_identity_json=split_identity_json,
                direction=direction,
                direction_json=direction_json,
                corruption_seed=per_sample_seed,
            )
            selection = generate_semantic_conflict(
                source,
                [selected_donor],
                direction=direction,
                split_manifest_hash=identity.split_identity_sha256,
                corruption_seed=per_sample_seed,
            )
            row = _basic_row(
                source=source,
                condition=condition,
                global_seed=global_seed,
            )
            row["source_sample_id_if_swapped"] = (
                selection.source_sample_id_if_swapped
            )
            row["donor_provenance"] = selection.mapping_record()
            rows.append(row)
    else:
        rows.extend(
            _basic_row(
                source=source,
                condition=condition,
                global_seed=global_seed,
            )
            for source in ordered
        )

    manifest: dict[str, object] = {
        "schema": {"name": "corruption_condition_manifest", "version": 1},
        "protocol": {"id": CORRUPTION_MANIFEST_PROTOCOL, "version": "1.0.0"},
        "dataset": identity.dataset_id,
        "population_identity_sha256": identity.population_identity_sha256,
        "split_identity_sha256": identity.split_identity_sha256,
        "base_split": base_split,
        "split_role": required_role,
        "global_corruption_seed": global_seed,
        "seed_derivation": dict(_SEED_DERIVATION_RECORD),
        "condition": condition.to_record(),
        "row_order": "frozen source-manifest order; no internal sorting",
        "row_count": len(rows),
        "rows": rows,
    }
    manifest["corruption_fingerprint_sha256"] = _canonical_sha256(manifest)
    validate_condition_manifest(manifest)
    return manifest


def validate_condition_manifest(manifest: Mapping[str, object]) -> str:
    """Validate schema, split isolation, seed contract, and fingerprint."""

    if not isinstance(manifest, Mapping):
        raise TypeError("manifest must be a mapping")
    if manifest.get("schema") != {
        "name": "corruption_condition_manifest",
        "version": 1,
    }:
        raise ValueError("unsupported corruption manifest schema")
    if manifest.get("protocol") != {
        "id": CORRUPTION_MANIFEST_PROTOCOL,
        "version": "1.0.0",
    }:
        raise ValueError("unsupported corruption manifest protocol")
    dataset = manifest.get("dataset")
    if dataset not in _DATASETS:
        raise ValueError("manifest dataset is not a frozen thesis dataset")
    _require_sha256(
        "population_identity_sha256", manifest.get("population_identity_sha256")
    )
    _require_sha256("split_identity_sha256", manifest.get("split_identity_sha256"))
    base_split = manifest.get("base_split")
    if base_split not in _SPLITS:
        raise ValueError("manifest base_split is invalid")
    expected_role = "training" if base_split == "train" else "evaluation"
    if manifest.get("split_role") != expected_role:
        raise ValueError("manifest split role differs from its frozen base split")
    global_seed = _require_seed(
        "global_corruption_seed", manifest.get("global_corruption_seed")
    )
    if manifest.get("seed_derivation") != _SEED_DERIVATION_RECORD:
        raise ValueError("manifest seed derivation differs from the frozen contract")
    condition_record = manifest.get("condition")
    if not isinstance(condition_record, Mapping):
        raise ValueError("manifest condition must be a mapping")
    condition_id = condition_record.get("condition_id")
    catalog = _catalog_by_id()
    if condition_id not in catalog or condition_record != catalog[condition_id].to_record():
        raise ValueError("manifest condition differs from the frozen catalog")
    condition = catalog[condition_id]
    if expected_role not in condition.roles:
        raise ValueError("manifest condition is invalid for its split role")

    rows = manifest.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("manifest rows must be a non-empty list")
    if manifest.get("row_count") != len(rows):
        raise ValueError("manifest row_count does not match rows")
    sample_ids: list[str] = []
    for row in rows:
        if not isinstance(row, Mapping) or not _REQUIRED_ROW_FIELDS.issubset(row):
            raise ValueError("manifest row is missing required perturbation fields")
        sample_id = _require_nonempty_string("sample_id", row.get("sample_id"))
        sample_ids.append(sample_id)
        if row.get("base_split") != base_split:
            raise ValueError("manifest row crosses its frozen base split")
        if row.get("condition") != condition.condition_id:
            raise ValueError("manifest row condition differs from header")
        if row.get("corruption_type") != condition.corruption_type:
            raise ValueError("manifest row corruption_type differs from header")
        if row.get("severity") != condition.severity:
            raise ValueError("manifest row severity differs from header")
        if row.get("severity_ordinal") != condition.severity_ordinal:
            raise ValueError("manifest row severity ordinal differs from header")
        if row.get("severity_value") != condition.severity_value:
            raise ValueError("manifest row severity value differs from header")
        if row.get("affected_modality") != condition.affected_modality:
            raise ValueError("manifest row affected modality differs from header")
        if row.get("application_stage") != condition.application_stage:
            raise ValueError("manifest row application stage differs from header")
        if row.get("availability") != condition.to_record()["availability"]:
            raise ValueError("manifest row availability differs from header")
        expected_seed = derive_corruption_seed(
            sample_id=sample_id,
            corruption_family=condition.corruption_type,
            severity=condition.severity,
            global_seed=global_seed,
        )
        if row.get("random_seed") != expected_seed:
            raise ValueError("manifest row random_seed differs from seed contract")
        if "target" in row or "target_override" in row:
            raise ValueError("corruption manifests may not override recipient targets")
        expected_components = _component_records(
            sample_id=sample_id,
            condition=condition,
            global_seed=global_seed,
        )
        if expected_components:
            if row.get("components") != expected_components:
                raise ValueError("combined condition components are incomplete")
        elif "components" in row:
            raise ValueError("non-combined condition may not contain components")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("manifest contains duplicate (sample_id, condition) rows")

    source_ids = set(sample_ids)
    if condition.corruption_type == "semantic_conflict":
        for row in rows:
            donor = row.get("source_sample_id_if_swapped")
            if donor not in source_ids or donor == row["sample_id"]:
                raise ValueError(
                    "semantic donor must belong to the same manifest split and differ "
                    "from the recipient"
                )
            provenance = row.get("donor_provenance")
            if not isinstance(provenance, Mapping):
                raise ValueError("semantic conflict donor provenance is missing")
            if set(provenance) != _DONOR_PROVENANCE_FIELDS:
                raise ValueError("semantic conflict donor provenance fields are incomplete")
            expected_label_space = (
                "mmimdb_historical_23_projection"
                if dataset == "mmimdb"
                else "multiclass_class_index"
            )
            intersection = provenance.get("intersection_cardinality")
            jaccard = provenance.get("jaccard_overlap")
            zero_overlap = provenance.get("zero_overlap")
            tie_break = provenance.get("tie_break_sha256")
            if (
                provenance.get("protocol") != CONFLICT_DONOR_PROTOCOL
                or provenance.get("target_sample_id") != row["sample_id"]
                or provenance.get("source_sample_id_if_swapped") != donor
                or provenance.get("base_split") != base_split
                or provenance.get("dataset_id") != dataset
                or provenance.get("split_manifest_hash")
                != manifest["split_identity_sha256"]
                or provenance.get("direction") != condition.condition_id
                or provenance.get("corruption_seed") != row["random_seed"]
                or provenance.get("label_space") != expected_label_space
                or type(intersection) is not int
                or intersection < 0
                or isinstance(jaccard, bool)
                or not isinstance(jaccard, (int, float))
                or not math.isfinite(float(jaccard))
                or not 0.0 <= float(jaccard) <= 1.0
                or type(zero_overlap) is not bool
                or zero_overlap is not (intersection == 0)
                or (intersection == 0 and float(jaccard) != 0.0)
                or provenance.get("availability")
                != {"image": True, "text": True}
                or not isinstance(tie_break, str)
                or _SHA256.fullmatch(tie_break) is None
            ):
                raise ValueError("semantic conflict donor provenance is inconsistent")
            expected_tie_break = _fast_conflict_tie_sha256(
                corruption_seed=row["random_seed"],
                dataset_json=json.dumps(dataset, ensure_ascii=True),
                direction_json=json.dumps(condition.condition_id, ensure_ascii=True),
                donor_sample_id_json=json.dumps(donor, ensure_ascii=True),
                split_identity_json=json.dumps(
                    manifest["split_identity_sha256"], ensure_ascii=True
                ),
                target_sample_id_json=json.dumps(row["sample_id"], ensure_ascii=True),
            )
            if tie_break != expected_tie_break:
                raise ValueError("semantic conflict donor provenance tie-break is invalid")
    else:
        for row in rows:
            if row.get("source_sample_id_if_swapped") is not None:
                raise ValueError("non-conflict row may not contain a donor ID")
            if "donor_provenance" in row:
                raise ValueError("non-conflict row may not contain donor provenance")

    fingerprint = _require_sha256(
        "corruption_fingerprint_sha256",
        manifest.get("corruption_fingerprint_sha256"),
    )
    identity_payload = dict(manifest)
    del identity_payload["corruption_fingerprint_sha256"]
    if _canonical_sha256(identity_payload) != fingerprint:
        raise ValueError("corruption manifest fingerprint mismatch")
    return fingerprint


def corruption_manifest_filename(manifest: Mapping[str, object]) -> str:
    """Return a portable filename for one validated condition manifest."""

    validate_condition_manifest(manifest)
    condition = manifest["condition"]
    assert isinstance(condition, Mapping)
    return (
        f"{manifest['dataset']}__{manifest['base_split']}__"
        f"{condition['condition_id']}__seed-{manifest['global_corruption_seed']}.json"
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _process_is_alive(pid: object) -> bool:
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _recover_stale_publication_lock(lock_path: Path) -> bool:
    """Remove only an aged lock whose recorded owner cannot still own it."""

    try:
        age_seconds = time.time() - lock_path.stat().st_mtime
    except FileNotFoundError:
        return True
    if age_seconds < _PUBLICATION_LOCK_STALE_SECONDS:
        return False
    try:
        owner = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        owner = None
    if isinstance(owner, Mapping):
        owner_host = owner.get("hostname")
        if owner_host == socket.gethostname() and _process_is_alive(owner.get("pid")):
            return False
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass
    return True


def write_condition_manifest(
    manifest: Mapping[str, object], path: str | Path
) -> ManifestWriteResult:
    """Publish atomically, reuse byte-identical output, and reject replacement."""

    fingerprint = validate_condition_manifest(manifest)
    target = Path(path)
    payload = _canonical_json_bytes(dict(manifest)) + b"\n"
    artifact_sha256 = hashlib.sha256(payload).hexdigest()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.is_file() and _file_sha256(target) == artifact_sha256:
            return ManifestWriteResult(target, artifact_sha256, False, fingerprint)
        raise FileExistsError(f"immutable corruption manifest already differs: {target}")

    temporary: Path | None = None
    lock_path = target.with_name(f".{target.name}.publication.lock")
    lock_fd: int | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{target.name}.", suffix=".tmp", dir=target.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(500):
            try:
                lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                lock_record = _canonical_json_bytes(
                    {
                        "hostname": socket.gethostname(),
                        "pid": os.getpid(),
                        "protocol": "immutable-publication-lock-v1",
                    }
                )
                os.write(lock_fd, lock_record)
                os.fsync(lock_fd)
                break
            except FileExistsError:
                if target.is_file():
                    if _file_sha256(target) == artifact_sha256:
                        return ManifestWriteResult(
                            target, artifact_sha256, False, fingerprint
                        )
                    raise FileExistsError(
                        "immutable corruption manifest was concurrently created "
                        f"differently: {target}"
                    )
                if _recover_stale_publication_lock(lock_path):
                    continue
                if attempt == 499:
                    raise FileExistsError(
                        f"corruption manifest publication lock is busy: {lock_path}"
                    )
                time.sleep(0.01)
        if target.exists():
            if target.is_file() and _file_sha256(target) == artifact_sha256:
                return ManifestWriteResult(target, artifact_sha256, False, fingerprint)
            raise FileExistsError(
                f"immutable corruption manifest was concurrently created differently: {target}"
            )
        os.replace(temporary, target)
        return ManifestWriteResult(target, artifact_sha256, True, fingerprint)
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
            lock_path.unlink(missing_ok=True)
        if temporary is not None and temporary.exists():
            temporary.unlink()


__all__ = [
    "CORRUPTION_MANIFEST_PROTOCOL",
    "CORRUPTION_SEED_PROTOCOL",
    "DEFAULT_GLOBAL_CORRUPTION_SEED",
    "ConditionDefinition",
    "DatasetManifestIdentity",
    "ManifestWriteResult",
    "build_condition_manifest",
    "corruption_manifest_filename",
    "derive_corruption_seed",
    "get_condition_definitions",
    "validate_condition_manifest",
    "write_condition_manifest",
]
