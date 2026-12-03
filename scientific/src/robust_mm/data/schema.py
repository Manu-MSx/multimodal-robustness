"""Canonical raw image-text sample and batch contracts.

Availability is authoritative: a retained raw reference is descriptive when its
mask bit is false and must not be consumed by downstream collators or encoders.
Provenance is descriptive only. It may record an already-resolved audit tag such
as the applied condition, but no schema field or downstream scientific choice may
be derived from it; controlling split, corruption, and training definitions belong
in their explicit manifests or configuration objects.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path



class TaskTargetKind(str, Enum):
    """Explicit supervised target semantics; never inferred from tensor shape."""

    MULTICLASS = "multiclass"
    MULTILABEL = "multilabel"


_DATASET_TARGET_KINDS = {
    "fashion": TaskTargetKind.MULTICLASS,
    "mmimdb": TaskTargetKind.MULTILABEL,
    "n24news": TaskTargetKind.MULTICLASS,
}


@dataclass(frozen=True, slots=True)
class AvailabilityMask:
    """Scientific modality availability in fixed ``(image, text)`` order."""

    image: bool
    text: bool

    def __post_init__(self) -> None:
        if type(self.image) is not bool or type(self.text) is not bool:
            raise ValueError("availability values must be actual booleans")

    def as_tuple(self) -> tuple[bool, bool]:
        """Return the fixed image-first, text-second representation."""

        return self.image, self.text


MulticlassTarget = int
MultilabelTarget = tuple[int, ...]
SampleTarget = MulticlassTarget | MultilabelTarget
Provenance = Mapping[str, object] | None


def _validate_sample_id(sample_id: object) -> None:
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("sample_id must be an explicit non-empty string")


def _validate_dataset_and_kind(
    dataset: object, target_kind: object
) -> TaskTargetKind:
    if not isinstance(dataset, str) or dataset not in _DATASET_TARGET_KINDS:
        allowed = ", ".join(sorted(_DATASET_TARGET_KINDS))
        raise ValueError(
            f"dataset must be an exact stable identifier from: {allowed}"
        )
    if not isinstance(target_kind, TaskTargetKind):
        raise ValueError("target kind must be an explicit TaskTargetKind")
    expected = _DATASET_TARGET_KINDS[dataset]
    if target_kind is not expected:
        raise ValueError(
            f"task kind for dataset {dataset!r} must be {expected.value!r}"
        )
    return target_kind


def _validate_target(target: object, target_kind: TaskTargetKind) -> None:
    if target_kind is TaskTargetKind.MULTICLASS:
        if type(target) is not int or target < 0:
            raise ValueError(
                "multiclass target must be one non-negative non-boolean integer"
            )
        return
    if (
        not isinstance(target, tuple)
        or not target
        or any(type(value) is not int or value not in (0, 1) for value in target)
    ):
        raise ValueError(
            "multilabel target must be a non-empty dense fixed-length tuple "
            "containing only integer 0/1 values"
        )


def _validate_raw_references(
    image_path: object, text: object, availability: object
) -> None:
    if image_path is not None and not isinstance(image_path, Path):
        raise ValueError("image_path must be a pathlib.Path or None")
    if text is not None and not isinstance(text, str):
        raise ValueError("text must be a raw string or None")
    if not isinstance(availability, AvailabilityMask):
        raise ValueError("availability must be an AvailabilityMask")
    if not availability.image and not availability.text:
        raise ValueError(
            "a supervised sample requires at least one available modality"
        )
    if availability.image and image_path is None:
        raise ValueError("available image requires an image_path reference")
    if availability.text and text is None:
        raise ValueError("available text requires a raw text reference")


def _validate_provenance(provenance: object) -> None:
    if provenance is None:
        return
    if not isinstance(provenance, Mapping):
        raise ValueError("provenance must be a mapping or None")
    if any(not isinstance(key, str) for key in provenance):
        raise ValueError("provenance keys must be strings")


@dataclass(frozen=True, slots=True)
class MultimodalSample:
    """One supervised raw image-text record before loading or tokenization.

    Empty text (``""``) remains an available but empty observation and is not
    silently converted to missing text (``None`` with ``availability.text=False``).
    Dataset adapters must provide stable IDs and normalize raw labels into the
    canonical target representation before constructing this record.
    """

    sample_id: str
    image_path: Path | None
    text: str | None
    target: SampleTarget
    dataset: str
    target_kind: TaskTargetKind
    availability: AvailabilityMask
    provenance: Provenance = None

    def __post_init__(self) -> None:
        _validate_sample_id(self.sample_id)
        target_kind = _validate_dataset_and_kind(self.dataset, self.target_kind)
        _validate_target(self.target, target_kind)
        _validate_raw_references(self.image_path, self.text, self.availability)
        _validate_provenance(self.provenance)
