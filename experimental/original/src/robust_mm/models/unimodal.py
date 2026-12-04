"""Dataset-neutral unimodal projection and classifier heads.

The module consumes already-extracted frozen-backbone representations.  It
therefore detaches its inputs before the learned projection and exposes the
projected representation separately from task logits.  Calibration and fusion
remain downstream responsibilities.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

import torch
from torch import Tensor, nn
import yaml

from robust_mm.data.schema import TaskTargetKind
from robust_mm.encoders.image_encoder import RESNET50_REPRESENTATION_DIMENSION
from robust_mm.encoders.text_encoder import DISTILBERT_REPRESENTATION_DIMENSION
from robust_mm.evaluation.task_metrics import (
    FASHION_LABEL_SPACE_IDENTITY,
    MMIMDB_MODELING_LABEL_SPACE_IDENTITY,
    N24NEWS_LABEL_SPACE_IDENTITY,
)


IMAGE_INPUT_DIMENSION = RESNET50_REPRESENTATION_DIMENSION
TEXT_INPUT_DIMENSION = DISTILBERT_REPRESENTATION_DIMENSION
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
        """Return Packet 015-compatible scientific architecture metadata."""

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


@dataclass(frozen=True, slots=True)
class UnimodalForwardOutput:
    """Projected representation, task logits, and authoritative availability."""

    z: Tensor
    logits: Tensor
    available: Tensor


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML loader that rejects duplicate mapping keys."""


def _construct_unique_mapping(
    loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"duplicate YAML key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def _require_mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise ValueError(f"{field} keys must be strings")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], *, expected: set[str], field: str
) -> None:
    actual = set(value)
    if actual != expected:
        raise ValueError(
            f"{field} keys must be exactly {sorted(expected)}; found {sorted(actual)}"
        )


def load_unimodal_head_config(
    path: Path | str, *, dataset_id: str, modality: str
) -> UnimodalHeadConfig:
    """Load and strictly validate one head from the frozen YAML contract."""

    config_path = Path(path)
    try:
        raw = yaml.load(config_path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot load unimodal configuration: {config_path}") from exc

    document = _require_mapping(raw, field="configuration")
    _require_exact_keys(
        document,
        expected={"schema", "model", "projection", "modalities", "datasets"},
        field="configuration",
    )

    schema = _require_mapping(document["schema"], field="schema")
    _require_exact_keys(schema, expected={"name", "version"}, field="schema")
    if schema != {"name": "robust_mm.unimodal_model_config", "version": 1}:
        raise ValueError("unsupported unimodal configuration schema")

    model = _require_mapping(document["model"], field="model")
    _require_exact_keys(model, expected={"family"}, field="model")
    if model["family"] != MODEL_FAMILY:
        raise ValueError(f"model.family must be {MODEL_FAMILY!r}")

    projection = _require_mapping(document["projection"], field="projection")
    _require_exact_keys(
        projection,
        expected={"dimension", "implementation", "activation"},
        field="projection",
    )
    if projection != {
        "dimension": PROJECTION_DIMENSION,
        "implementation": "torch.nn.Linear",
        "activation": "none",
    }:
        raise ValueError("projection must be the frozen linear 256-dimensional recipe")

    modalities = _require_mapping(document["modalities"], field="modalities")
    _require_exact_keys(
        modalities, expected=set(_MODALITY_DIMENSIONS), field="modalities"
    )
    for modality_name, expected_dimension in _MODALITY_DIMENSIONS.items():
        entry = _require_mapping(
            modalities[modality_name], field=f"modalities.{modality_name}"
        )
        _require_exact_keys(
            entry,
            expected={"input_dimension"},
            field=f"modalities.{modality_name}",
        )
        if entry["input_dimension"] != expected_dimension:
            raise ValueError(
                f"input dimension for {modality_name} must be {expected_dimension}"
            )

    datasets = _require_mapping(document["datasets"], field="datasets")
    _require_exact_keys(datasets, expected=set(_DATASET_CONTRACTS), field="datasets")
    for name, (expected_target, expected_output, expected_identity) in (
        _DATASET_CONTRACTS.items()
    ):
        entry = _require_mapping(datasets[name], field=f"datasets.{name}")
        _require_exact_keys(
            entry,
            expected={"target_kind", "output_dimension", "label_space_identity"},
            field=f"datasets.{name}",
        )
        if entry["target_kind"] != expected_target.value:
            raise ValueError(
                f"target kind for {name} must be {expected_target.value}"
            )
        if entry["output_dimension"] != expected_output:
            raise ValueError(f"output dimension for {name} must be {expected_output}")
        if entry["label_space_identity"] != expected_identity:
            raise ValueError(
                f"label-space identity for {name} does not match the frozen contract"
            )

    if dataset_id not in datasets:
        raise ValueError(f"unsupported dataset_id: {dataset_id!r}")
    if modality not in modalities:
        raise ValueError(f"unsupported modality: {modality!r}")
    dataset_entry = datasets[dataset_id]
    modality_entry = modalities[modality]
    return UnimodalHeadConfig(
        dataset_id=dataset_id,  # type: ignore[arg-type]
        modality=modality,  # type: ignore[arg-type]
        target_kind=TaskTargetKind(dataset_entry["target_kind"]),
        input_dimension=modality_entry["input_dimension"],
        projection_dimension=projection["dimension"],
        output_dimension=dataset_entry["output_dimension"],
        label_space_identity=dataset_entry["label_space_identity"],
        model_family=model["family"],
    )


class UnimodalProjectionClassifier(nn.Module):
    """Learned projection plus task classifier for one cached modality."""

    def __init__(self, config: UnimodalHeadConfig, *, seed: int) -> None:
        super().__init__()
        if not isinstance(config, UnimodalHeadConfig):
            raise TypeError("config must be an UnimodalHeadConfig")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be an integer >= 0")
        self.config = config
        self.seed = seed
        self._frozen = False
        # Module construction must be reproducible without perturbing caller RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.projection = nn.Linear(
                config.input_dimension, config.projection_dimension
            )
            self.classifier = nn.Linear(
                config.projection_dimension, config.output_dimension
            )

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def checkpoint_metadata(self) -> dict[str, str | int]:
        return self.config.checkpoint_metadata()

    def freeze(self) -> Self:
        """Freeze the complete auxiliary path for later gate fitting."""

        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self._frozen = True
        super().train(False)
        return self

    def train(self, mode: bool = True) -> Self:
        """Keep a frozen auxiliary path in evaluation mode."""

        if self._frozen:
            super().train(False)
        else:
            super().train(mode)
        return self

    def _validate_features(self, features: Tensor) -> None:
        if not isinstance(features, Tensor):
            raise TypeError("features must be a torch.Tensor")
        if features.ndim != 2:
            raise ValueError("features must have shape [batch, input_dimension]")
        if features.shape[0] < 1:
            raise ValueError("features batch must not be empty")
        if features.shape[1] != self.config.input_dimension:
            raise ValueError(
                f"features width must be {self.config.input_dimension}; "
                f"found {features.shape[1]}"
            )
        if not features.is_floating_point():
            raise TypeError("features must use a floating-point dtype")
        if not torch.isfinite(features).all().item():
            raise ValueError("features must contain only finite values")

    def _validate_targets(self, targets: Tensor, *, batch_size: int) -> None:
        if not isinstance(targets, Tensor):
            raise TypeError("targets must be a torch.Tensor")
        if self.config.target_kind is TaskTargetKind.MULTICLASS:
            if targets.dtype is not torch.int64:
                raise TypeError("multiclass targets must use torch.int64")
            if targets.shape != (batch_size,):
                raise ValueError("multiclass targets must have shape [batch]")
            if torch.any(targets < 0).item() or torch.any(
                targets >= self.config.output_dimension
            ).item():
                raise ValueError(
                    "multiclass targets must be within the configured label space"
                )
            return

        if targets.dtype is not torch.float32:
            raise TypeError("multilabel targets must use torch.float32")
        if targets.shape != (batch_size, self.config.output_dimension):
            raise ValueError(
                "multilabel targets must have shape "
                f"[batch, {self.config.output_dimension}]"
            )
        if not torch.all((targets == 0.0) | (targets == 1.0)).item():
            raise ValueError("multilabel targets must contain only binary 0/1 values")

    def _resolve_availability(
        self, availability_mask: Tensor | None, *, batch_size: int, device: torch.device
    ) -> Tensor:
        if availability_mask is None:
            return torch.ones(batch_size, dtype=torch.bool, device=device)
        if not isinstance(availability_mask, Tensor):
            raise TypeError("availability_mask must be a torch.Tensor")
        if availability_mask.dtype is not torch.bool:
            raise TypeError("availability_mask must use torch.bool")
        if availability_mask.shape != (batch_size, 2):
            raise ValueError("availability_mask must have shape [batch, 2]")
        if availability_mask.device != device:
            raise ValueError("availability_mask must be on the same device as features")
        if torch.any(~availability_mask.any(dim=1)).item():
            raise ValueError("each sample must have at least one available modality")
        modality_index = 0 if self.config.modality == "image" else 1
        return availability_mask[:, modality_index]

    def forward(
        self,
        features: Tensor,
        *,
        targets: Tensor | None = None,
        availability_mask: Tensor | None = None,
    ) -> UnimodalForwardOutput:
        """Project cached features, apply availability, and produce logits."""

        self._validate_features(features)
        if targets is not None:
            self._validate_targets(targets, batch_size=features.shape[0])
        available = self._resolve_availability(
            availability_mask,
            batch_size=features.shape[0],
            device=features.device,
        )
        z = self.projection(features.detach())
        z = torch.where(available.unsqueeze(1), z, torch.zeros_like(z))
        logits = self.classifier(z)
        return UnimodalForwardOutput(z=z, logits=logits, available=available)


__all__ = [
    "IMAGE_INPUT_DIMENSION",
    "MODEL_FAMILY",
    "PROJECTION_DIMENSION",
    "TEXT_INPUT_DIMENSION",
    "UnimodalForwardOutput",
    "UnimodalHeadConfig",
    "UnimodalProjectionClassifier",
    "load_unimodal_head_config",
]
