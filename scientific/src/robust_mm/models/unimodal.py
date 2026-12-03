"""Configuration-only subset for validating modality projections and task labels."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal


from robust_mm.data.schema import TaskTargetKind
from robust_mm.evaluation.task_metrics import (
    FASHION_LABEL_SPACE_IDENTITY,
    MMIMDB_MODELING_LABEL_SPACE_IDENTITY,
    N24NEWS_LABEL_SPACE_IDENTITY,
)


IMAGE_INPUT_DIMENSION = 2048
TEXT_INPUT_DIMENSION = 768
PROJECTION_DIMENSION = 256
MODEL_FAMILY = "unimodal_projection_classifier"

DatasetId = Literal["fashion", "mmimdb", "n24news"]
Modality = Literal["image", "text"]

_DATASET_CONTRACTS: Mapping[
    str, tuple[TaskTargetKind, int, str]
] = {
    "fashion": (
        TaskTargetKind.MULTICLASS,
        142,
        FASHION_LABEL_SPACE_IDENTITY,
    ),
    "mmimdb": (
        TaskTargetKind.MULTILABEL,
        23,
        MMIMDB_MODELING_LABEL_SPACE_IDENTITY,
    ),
    "n24news": (
        TaskTargetKind.MULTICLASS,
        24,
        N24NEWS_LABEL_SPACE_IDENTITY,
    ),
}
_MODALITY_DIMENSIONS = {
    "image": IMAGE_INPUT_DIMENSION,
    "text": TEXT_INPUT_DIMENSION,
}


@dataclass(frozen=True, slots=True)
class UnimodalHeadConfig:
    """One fully resolved scientific head contract."""

    dataset_id: DatasetId
    modality: Modality
    target_kind: TaskTargetKind
    input_dimension: int
    projection_dimension: int
    output_dimension: int
    label_space_identity: str
    model_family: str = MODEL_FAMILY

    def __post_init__(self) -> None:
        if self.dataset_id not in _DATASET_CONTRACTS:
            raise ValueError(f"unsupported dataset_id: {self.dataset_id!r}")
        if self.modality not in _MODALITY_DIMENSIONS:
            raise ValueError(f"unsupported modality: {self.modality!r}")
        expected_target, expected_output, expected_label_identity = (
            _DATASET_CONTRACTS[self.dataset_id]
        )
        if self.target_kind is not expected_target:
            raise ValueError(
                f"target kind for {self.dataset_id} must be {expected_target.value}"
            )
        expected_input = _MODALITY_DIMENSIONS[self.modality]
        if self.input_dimension != expected_input:
            raise ValueError(
                f"input dimension for {self.modality} must be {expected_input}"
            )
        if self.projection_dimension != PROJECTION_DIMENSION:
            raise ValueError(
                f"projection dimension must be {PROJECTION_DIMENSION}"
            )
        if self.output_dimension != expected_output:
            raise ValueError(
                f"output dimension for {self.dataset_id} must be {expected_output}"
            )
        if self.label_space_identity != expected_label_identity:
            raise ValueError(
                f"label-space identity for {self.dataset_id} does not match the "
                "frozen task-metric contract"
            )
        if self.model_family != MODEL_FAMILY:
            raise ValueError(f"model family must be {MODEL_FAMILY!r}")

    def checkpoint_metadata(self) -> dict[str, str | int]:
        """Return the scientific architecture metadata."""

        return {
            "model_family": self.model_family,
            "task": self.target_kind.value,
            "class_count": self.output_dimension,
            "projection_dim": self.projection_dimension,
            "dataset_id": self.dataset_id,
            "modality": self.modality,
            "input_dimension": self.input_dimension,
            "label_space_identity": self.label_space_identity,
        }
