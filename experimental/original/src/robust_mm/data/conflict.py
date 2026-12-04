"""Deterministic raw-pair semantic-conflict selection.

The recipient remains the supervised example: its stable ID and target are not
changed.  A donor supplies exactly one raw modality from the same frozen base
split, before encoder preprocessing or frozen feature extraction.  Availability
therefore remains ``(image=True, text=True)``; this module does not implement
missingness, low-quality corruption, embedding replacement, or split creation.

For MM-IMDb, overlap is computed only in the frozen historical 23-label
modelling projection.  The lossless stored target remains 27-wide and is never
rewritten by this module.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, TypeAlias

from robust_mm.data.schema import (
    AvailabilityMask,
    MultimodalSample,
    TaskTargetKind,
)


ConflictDirection: TypeAlias = Literal["wrong_image", "wrong_text"]

CONFLICT_DONOR_PROTOCOL = "conflict-donor-v1"
_ALLOWED_DATASETS = frozenset({"fashion", "mmimdb", "n24news"})
_ALLOWED_SPLITS = frozenset({"train", "validation", "test"})
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

# Frozen by Packet 024. Values are raw 27-label indices, in the historical
# 23-label modelling order. Raw-only indices 1, 17, 18, and 23 are excluded.
MMIMDB_MODELLING_RAW_INDICES: tuple[int, ...] = (
    8,
    5,
    19,
    24,
    6,
    0,
    2,
    13,
    7,
    16,
    20,
    10,
    9,
    4,
    25,
    12,
    14,
    3,
    15,
    26,
    22,
    21,
    11,
)


def _canonical_json_bytes(value: object) -> bytes:
    """Match the established canonical JSON convention used by fingerprints."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _optional_component(value: str | None, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string or None")
    normalized = value.strip()
    return normalized or None


@dataclass(frozen=True, slots=True)
class ConflictSource:
    """One frozen-split record plus modality-specific exact-duplicate evidence.

    Duplicate component IDs are caller-supplied from the frozen dataset audit.
    ``None`` and blank strings mean that no component evidence is available and
    never create an equality edge.
    """

    sample: MultimodalSample
    base_split: str
    image_duplicate_component: str | None = None
    text_duplicate_component: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.sample, MultimodalSample):
            raise TypeError("sample must be a canonical MultimodalSample")
        if self.sample.dataset not in _ALLOWED_DATASETS:
            raise ValueError("semantic conflict supports only frozen thesis datasets")
        if self.base_split not in _ALLOWED_SPLITS:
            raise ValueError("base_split must be train, validation, or test")
        object.__setattr__(
            self,
            "image_duplicate_component",
            _optional_component(
                self.image_duplicate_component,
                field_name="image_duplicate_component",
            ),
        )
        object.__setattr__(
            self,
            "text_duplicate_component",
            _optional_component(
                self.text_duplicate_component,
                field_name="text_duplicate_component",
            ),
        )


@dataclass(frozen=True, slots=True)
class ConflictSelection:
    """A materialized mismatched raw pair and explicit donor-selection record."""

    conflicted_sample: MultimodalSample
    dataset_id: str
    split_manifest_hash: str
    base_split: str
    direction: ConflictDirection
    corruption_seed: int
    target_sample_id: str
    source_sample_id_if_swapped: str
    label_space: str
    intersection_cardinality: int
    jaccard_overlap: float
    zero_overlap: bool
    tie_break_sha256: str

    def mapping_record(self) -> dict[str, object]:
        """Return the complete JSON-compatible replacement mapping record.

        Packet 031 can persist these records directly in a corruption manifest;
        their full content is available for downstream cache identity.
        """

        return {
            "protocol": CONFLICT_DONOR_PROTOCOL,
            "dataset_id": self.dataset_id,
            "split_manifest_hash": self.split_manifest_hash,
            "base_split": self.base_split,
            "direction": self.direction,
            "corruption_seed": self.corruption_seed,
            "target_sample_id": self.target_sample_id,
            "source_sample_id_if_swapped": self.source_sample_id_if_swapped,
            "label_space": self.label_space,
            "intersection_cardinality": self.intersection_cardinality,
            "jaccard_overlap": self.jaccard_overlap,
            "zero_overlap": self.zero_overlap,
            "tie_break_sha256": self.tie_break_sha256,
            "availability": {"image": True, "text": True},
        }


def _validate_controls(
    direction: object, split_manifest_hash: object, corruption_seed: object
) -> ConflictDirection:
    if direction not in ("wrong_image", "wrong_text"):
        raise ValueError("direction must be 'wrong_image' or 'wrong_text'")
    if (
        not isinstance(split_manifest_hash, str)
        or _SHA256_PATTERN.fullmatch(split_manifest_hash) is None
    ):
        raise ValueError("split_manifest_hash must be a lowercase SHA-256 digest")
    if type(corruption_seed) is not int or corruption_seed < 0:
        raise ValueError("corruption_seed must be a non-negative non-boolean integer")
    return direction


def _label_set(sample: MultimodalSample) -> tuple[frozenset[int], str]:
    if sample.dataset in ("fashion", "n24news"):
        if sample.target_kind is not TaskTargetKind.MULTICLASS:
            raise ValueError("multiclass conflict source has an invalid target kind")
        assert isinstance(sample.target, int)
        return frozenset({sample.target}), "multiclass_class_index"

    if sample.dataset != "mmimdb":
        raise ValueError("semantic conflict supports only frozen thesis datasets")
    if sample.target_kind is not TaskTargetKind.MULTILABEL:
        raise ValueError("MM-IMDb conflict source must be multilabel")
    if not isinstance(sample.target, tuple) or len(sample.target) != 27:
        raise ValueError("MM-IMDb conflict ranking requires a lossless 27-wide target")
    projected = frozenset(
        raw_index
        for raw_index in MMIMDB_MODELLING_RAW_INDICES
        if sample.target[raw_index] == 1
    )
    return projected, "mmimdb_historical_23_projection"


def _tie_break_sha256(
    *,
    dataset_id: str,
    split_manifest_hash: str,
    direction: ConflictDirection,
    corruption_seed: int,
    target_sample_id: str,
    donor_sample_id: str,
) -> str:
    return _canonical_sha256(
        {
            "protocol": CONFLICT_DONOR_PROTOCOL,
            "dataset_id": dataset_id,
            "split_manifest_hash": split_manifest_hash,
            "direction": direction,
            "corruption_seed": corruption_seed,
            "target_sample_id": target_sample_id,
            "donor_sample_id": donor_sample_id,
        }
    )


def _same_swapped_modality_component(
    recipient: ConflictSource,
    donor: ConflictSource,
    direction: ConflictDirection,
) -> bool:
    if direction == "wrong_image":
        recipient_component = recipient.image_duplicate_component
        donor_component = donor.image_duplicate_component
    else:
        recipient_component = recipient.text_duplicate_component
        donor_component = donor.text_duplicate_component
    return (
        recipient_component is not None
        and donor_component is not None
        and recipient_component == donor_component
    )


def _has_required_donor_modality(
    donor: ConflictSource, direction: ConflictDirection
) -> bool:
    if direction == "wrong_image":
        return donor.sample.availability.image and donor.sample.image_path is not None
    return donor.sample.availability.text and donor.sample.text is not None


def generate_semantic_conflict(
    recipient: ConflictSource,
    donors: Sequence[ConflictSource],
    *,
    direction: ConflictDirection,
    split_manifest_hash: str,
    corruption_seed: int,
) -> ConflictSelection:
    """Select one deterministic donor and materialize a mismatched raw pair.

    Eligibility is restricted to the recipient's frozen base split and excludes
    self-pairs and same exact-duplicate components for the swapped modality.
    Fashion and N24News additionally require a different multiclass target.
    MM-IMDb prefers zero overlap in the frozen 23-label modelling projection,
    then minimizes intersection cardinality, Jaccard overlap, and the canonical
    SHA-256 tie-break key in that order.
    """

    if not isinstance(recipient, ConflictSource):
        raise TypeError("recipient must be a ConflictSource")
    if isinstance(donors, (str, bytes)) or not isinstance(donors, Sequence):
        raise TypeError("donors must be a sequence of ConflictSource records")
    resolved_direction = _validate_controls(
        direction, split_manifest_hash, corruption_seed
    )
    if not (
        recipient.sample.availability.image
        and recipient.sample.availability.text
    ):
        raise ValueError(
            "semantic-conflict recipient must have both modalities available"
        )

    recipient_labels, label_space = _label_set(recipient.sample)
    if not recipient_labels:
        raise ValueError("recipient label projection is empty and invalid for ranking")

    ranked: list[
        tuple[
            int,
            int,
            Fraction,
            str,
            ConflictSource,
            float,
        ]
    ] = []
    for donor in donors:
        if not isinstance(donor, ConflictSource):
            raise TypeError("every donor must be a ConflictSource")
        if donor.sample.sample_id == recipient.sample.sample_id:
            continue
        if donor.sample.dataset != recipient.sample.dataset:
            continue
        if donor.base_split != recipient.base_split:
            continue
        if not _has_required_donor_modality(donor, resolved_direction):
            continue
        if _same_swapped_modality_component(
            recipient, donor, resolved_direction
        ):
            continue

        donor_labels, donor_label_space = _label_set(donor.sample)
        if donor_label_space != label_space or not donor_labels:
            continue
        intersection = len(recipient_labels & donor_labels)
        if recipient.sample.dataset in ("fashion", "n24news") and intersection:
            continue
        union = len(recipient_labels | donor_labels)
        if union == 0:
            continue
        jaccard_fraction = Fraction(intersection, union)
        tie_break = _tie_break_sha256(
            dataset_id=recipient.sample.dataset,
            split_manifest_hash=split_manifest_hash,
            direction=resolved_direction,
            corruption_seed=corruption_seed,
            target_sample_id=recipient.sample.sample_id,
            donor_sample_id=donor.sample.sample_id,
        )
        ranked.append(
            (
                0 if intersection == 0 else 1,
                intersection,
                jaccard_fraction,
                tie_break,
                donor,
                float(jaccard_fraction),
            )
        )

    if not ranked:
        raise ValueError(
            "No eligible semantic-conflict donor exists under the frozen protocol"
        )
    _, intersection, _, tie_break, donor, jaccard = min(
        ranked, key=lambda item: item[:4]
    )

    if resolved_direction == "wrong_image":
        image_path = donor.sample.image_path
        text = recipient.sample.text
    else:
        image_path = recipient.sample.image_path
        text = donor.sample.text
    conflicted = MultimodalSample(
        sample_id=recipient.sample.sample_id,
        image_path=image_path,
        text=text,
        target=recipient.sample.target,
        dataset=recipient.sample.dataset,
        target_kind=recipient.sample.target_kind,
        availability=AvailabilityMask(image=True, text=True),
        provenance=recipient.sample.provenance,
    )
    return ConflictSelection(
        conflicted_sample=conflicted,
        dataset_id=recipient.sample.dataset,
        split_manifest_hash=split_manifest_hash,
        base_split=recipient.base_split,
        direction=resolved_direction,
        corruption_seed=corruption_seed,
        target_sample_id=recipient.sample.sample_id,
        source_sample_id_if_swapped=donor.sample.sample_id,
        label_space=label_space,
        intersection_cardinality=intersection,
        jaccard_overlap=jaccard,
        zero_overlap=intersection == 0,
        tie_break_sha256=tie_break,
    )


def conflict_mapping_sha256(selections: Sequence[ConflictSelection]) -> str:
    """Hash a complete replacement mapping using canonical, stable ordering."""

    if isinstance(selections, (str, bytes)) or not isinstance(selections, Sequence):
        raise TypeError("selections must be a sequence of ConflictSelection records")
    records: list[dict[str, object]] = []
    identities: set[tuple[str, str, str]] = set()
    for selection in selections:
        if not isinstance(selection, ConflictSelection):
            raise TypeError("every selection must be a ConflictSelection")
        identity = (
            selection.dataset_id,
            selection.direction,
            selection.target_sample_id,
        )
        if identity in identities:
            raise ValueError("replacement mapping contains a duplicate recipient")
        identities.add(identity)
        records.append(selection.mapping_record())
    records.sort(
        key=lambda record: (
            str(record["dataset_id"]),
            str(record["base_split"]),
            str(record["direction"]),
            str(record["target_sample_id"]),
            str(record["source_sample_id_if_swapped"]),
        )
    )
    return _canonical_sha256(records)


__all__ = [
    "CONFLICT_DONOR_PROTOCOL",
    "MMIMDB_MODELLING_RAW_INDICES",
    "ConflictDirection",
    "ConflictSelection",
    "ConflictSource",
    "conflict_mapping_sha256",
    "generate_semantic_conflict",
]
