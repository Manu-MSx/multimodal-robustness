"""Minimal immutable registry for the three frozen thesis datasets."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from robust_mm.data.schema import TaskTargetKind


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Static facts required to select an existing dataset adapter."""

    dataset_id: str
    modalities: tuple[str, ...]
    target_kind: TaskTargetKind
    target_width: int
    adapter_import_path: str


DATASET_SPECS: Mapping[str, DatasetSpec] = MappingProxyType(
    {
        "fashion": DatasetSpec(
            dataset_id="fashion",
            modalities=("image", "text"),
            target_kind=TaskTargetKind.MULTICLASS,
            target_width=142,
            adapter_import_path="robust_mm.data.fashion.FashionDataset",
        ),
        "mmimdb": DatasetSpec(
            dataset_id="mmimdb",
            modalities=("image", "text"),
            target_kind=TaskTargetKind.MULTILABEL,
            target_width=27,
            adapter_import_path="robust_mm.data.mmimdb.MMIMDbDataset",
        ),
        "n24news": DatasetSpec(
            dataset_id="n24news",
            modalities=("image", "text"),
            target_kind=TaskTargetKind.MULTICLASS,
            target_width=24,
            adapter_import_path="robust_mm.data.n24news.N24NewsDataset",
        ),
    }
)


def get_dataset_spec(dataset_id: str) -> DatasetSpec:
    """Return one exact dataset specification and reject unknown identifiers."""

    try:
        return DATASET_SPECS[dataset_id]
    except (KeyError, TypeError) as error:
        raise ValueError(f"unknown dataset ID: {dataset_id!r}") from error
