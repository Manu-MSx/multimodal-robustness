"""Canonical raw image-text sample and batch contracts.

Availability is authoritative: a retained raw reference is descriptive when its
mask bit is false and must not be consumed by downstream collators or encoders.
Provenance is descriptive only. It may record an already-resolved audit tag such
as the applied condition, but no schema field or downstream scientific choice may
be derived from it; controlling split, corruption, and training definitions belong
in their explicit manifests or configuration objects.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Self

import torch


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


@dataclass(frozen=True, slots=True)
class MultimodalBatch:
    """Ordered raw-schema batch carrying the authoritative availability tensor."""

    sample_ids: tuple[str, ...]
    image_paths: tuple[Path | None, ...]
    texts: tuple[str | None, ...]
    targets: torch.Tensor
    availability_mask: torch.Tensor
    dataset: str
    target_kind: TaskTargetKind
    provenance: tuple[Provenance, ...]

    def __post_init__(self) -> None:
        for field_name in ("sample_ids", "image_paths", "texts", "provenance"):
            value = getattr(self, field_name)
            if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
                raise TypeError(f"{field_name} must be an ordered sequence")
            object.__setattr__(self, field_name, tuple(value))
        count = len(self.sample_ids)
        if count < 1:
            raise ValueError("a multimodal batch requires at least one sample")
        for sample_id in self.sample_ids:
            _validate_sample_id(sample_id)
        if len(set(self.sample_ids)) != count:
            raise ValueError("batch sample IDs must be unique")
        if not (
            len(self.image_paths)
            == len(self.texts)
            == len(self.provenance)
            == count
        ):
            raise ValueError("all raw batch fields must match the sample count")
        _validate_dataset_and_kind(self.dataset, self.target_kind)
        if not isinstance(self.targets, torch.Tensor):
            raise TypeError("batch targets must be a torch.Tensor")
        if self.targets.layout != torch.strided:
            raise ValueError("batch targets must use a dense strided tensor layout")
        object.__setattr__(
            self,
            "targets",
            self.targets.detach().clone(memory_format=torch.contiguous_format),
        )
        if self.target_kind is TaskTargetKind.MULTICLASS:
            if tuple(self.targets.shape) != (count,):
                raise ValueError(
                    "batch target shape does not match its explicit task kind"
                )
            if self.targets.dtype != torch.int64:
                raise ValueError(
                    "batch target dtype does not match its explicit task kind"
                )
            if bool((self.targets < 0).any().item()):
                raise ValueError("multiclass batch targets must be non-negative")
        else:
            if self.targets.ndim != 2 or self.targets.shape[0] != count:
                raise ValueError(
                    "batch target shape does not match its explicit task kind"
                )
            if self.targets.shape[1] < 1:
                raise ValueError("multilabel batch targets must have a fixed width")
            if self.targets.dtype != torch.float32:
                raise ValueError(
                    "batch target dtype does not match its explicit task kind"
                )
            binary = (self.targets == 0.0) | (self.targets == 1.0)
            if not bool(binary.all().item()):
                raise ValueError(
                    "multilabel batch targets must remain binary after conversion"
                )
        if not isinstance(self.availability_mask, torch.Tensor):
            raise ValueError(
                "availability_mask must be a boolean tensor shaped [batch, 2]"
            )
        if self.availability_mask.layout != torch.strided:
            raise ValueError(
                "availability_mask must use a dense strided tensor layout"
            )
        if (
            self.availability_mask.dtype != torch.bool
            or tuple(self.availability_mask.shape) != (count, 2)
        ):
            raise ValueError(
                "availability_mask must be a boolean tensor shaped [batch, 2]"
            )
        object.__setattr__(
            self,
            "availability_mask",
            self.availability_mask.detach().clone(
                memory_format=torch.contiguous_format
            ),
        )
        for index, (image_path, text, provenance) in enumerate(
            zip(self.image_paths, self.texts, self.provenance, strict=True)
        ):
            image_available = bool(self.availability_mask[index, 0].item())
            text_available = bool(self.availability_mask[index, 1].item())
            _validate_raw_references(
                image_path,
                text,
                AvailabilityMask(image=image_available, text=text_available),
            )
            _validate_provenance(provenance)

    @classmethod
    def from_samples(cls, samples: Sequence[MultimodalSample]) -> Self:
        """Batch samples without sorting, loading images, or tokenizing text."""

        if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
            raise TypeError("samples must be a sequence of MultimodalSample records")
        ordered = tuple(samples)
        if not ordered:
            raise ValueError("from_samples requires at least one sample")
        if any(not isinstance(sample, MultimodalSample) for sample in ordered):
            raise TypeError("every batch member must be a MultimodalSample")
        datasets = {sample.dataset for sample in ordered}
        if len(datasets) != 1:
            raise ValueError("all samples in a batch must use the same dataset")
        target_kinds = {sample.target_kind for sample in ordered}
        if len(target_kinds) != 1:
            raise ValueError("all samples in a batch must use the same target kind")
        target_kind = ordered[0].target_kind
        if target_kind is TaskTargetKind.MULTILABEL:
            widths = {len(sample.target) for sample in ordered}
            if len(widths) != 1:
                raise ValueError(
                    "multilabel targets in a batch must have the same fixed length"
                )
            targets = torch.tensor(
                [sample.target for sample in ordered], dtype=torch.float32
            )
        else:
            targets = torch.tensor(
                [sample.target for sample in ordered], dtype=torch.int64
            )
        availability = torch.tensor(
            [sample.availability.as_tuple() for sample in ordered],
            dtype=torch.bool,
        )
        return cls(
            sample_ids=tuple(sample.sample_id for sample in ordered),
            image_paths=tuple(sample.image_path for sample in ordered),
            texts=tuple(sample.text for sample in ordered),
            targets=targets,
            availability_mask=availability,
            dataset=ordered[0].dataset,
            target_kind=target_kind,
            provenance=tuple(sample.provenance for sample in ordered),
        )
