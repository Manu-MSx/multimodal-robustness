"""Static early feature-concatenation fusion.

The model consumes cached frozen-backbone image and text representations,
projects each stream independently to 256 dimensions, applies the canonical
availability mask, appends the same two availability bits supplied to every
learned fusion family, and classifies the resulting 514-dimensional tensor.
It intentionally contains no reliability estimate or adaptive weighting.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor, nn
import yaml

from robust_mm.data.missingness import apply_availability_mask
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
AVAILABILITY_DIMENSION = 2
FUSION_INPUT_DIMENSION = 2 * PROJECTION_DIMENSION + AVAILABILITY_DIMENSION
HIDDEN_DIMENSION = 256
MODEL_FAMILY = "early_feature_concatenation"

DatasetId = Literal["fashion", "mmimdb", "n24news"]

_DATASET_CONTRACTS: Mapping[str, tuple[TaskTargetKind, int, str]] = {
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


@dataclass(frozen=True, slots=True)
class EarlyFusionConfig:
    """One resolved static early-fusion architecture contract."""

    dataset_id: DatasetId
    target_kind: TaskTargetKind
    image_input_dimension: int
    text_input_dimension: int
    projection_dimension: int
    fusion_input_dimension: int
    hidden_dimension: int
    output_dimension: int
    label_space_identity: str
    model_family: str = MODEL_FAMILY

    def __post_init__(self) -> None:
        if self.dataset_id not in _DATASET_CONTRACTS:
            raise ValueError(f"unsupported dataset_id: {self.dataset_id!r}")
        expected_target, expected_output, expected_identity = _DATASET_CONTRACTS[
            self.dataset_id
        ]
        if self.target_kind is not expected_target:
            raise ValueError(
                f"target kind for {self.dataset_id} must be {expected_target.value}"
            )
        if self.image_input_dimension != IMAGE_INPUT_DIMENSION:
            raise ValueError(
                f"image input dimension must be {IMAGE_INPUT_DIMENSION}"
            )
        if self.text_input_dimension != TEXT_INPUT_DIMENSION:
            raise ValueError(f"text input dimension must be {TEXT_INPUT_DIMENSION}")
        if self.projection_dimension != PROJECTION_DIMENSION:
            raise ValueError(
                f"projection dimension must be {PROJECTION_DIMENSION}"
            )
        if self.fusion_input_dimension != FUSION_INPUT_DIMENSION:
            raise ValueError(
                f"fusion input dimension must be {FUSION_INPUT_DIMENSION}"
            )
        if self.hidden_dimension != HIDDEN_DIMENSION:
            raise ValueError(f"classifier hidden dimension must be {HIDDEN_DIMENSION}")
        if self.output_dimension != expected_output:
            raise ValueError(
                f"output dimension for {self.dataset_id} must be {expected_output}"
            )
        if self.label_space_identity != expected_identity:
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
            "image_input_dimension": self.image_input_dimension,
            "text_input_dimension": self.text_input_dimension,
            "fusion_input_dimension": self.fusion_input_dimension,
            "hidden_dimension": self.hidden_dimension,
            "label_space_identity": self.label_space_identity,
        }


@dataclass(frozen=True, slots=True)
class EarlyFusionOutput:
    """Inspectable projected streams, classifier input, and task logits."""

    z_image: Tensor
    z_text: Tensor
    fused: Tensor
    logits: Tensor
    availability_mask: Tensor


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


def load_early_fusion_config(
    path: Path | str, *, dataset_id: str
) -> EarlyFusionConfig:
    """Load and strictly validate one dataset's early-fusion contract."""

    config_path = Path(path)
    try:
        raw = yaml.load(config_path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot load early-fusion configuration: {config_path}") from exc

    document = _require_mapping(raw, field="configuration")
    _require_exact_keys(
        document,
        expected={
            "schema",
            "model",
            "projection",
            "fusion",
            "classifier",
            "modalities",
            "datasets",
        },
        field="configuration",
    )

    schema = _require_mapping(document["schema"], field="schema")
    _require_exact_keys(schema, expected={"name", "version"}, field="schema")
    if schema != {"name": "robust_mm.early_fusion_model_config", "version": 1}:
        raise ValueError("unsupported early-fusion configuration schema")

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

    fusion = _require_mapping(document["fusion"], field="fusion")
    _require_exact_keys(
        fusion,
        expected={
            "concatenation_order",
            "availability_mask_order",
            "input_dimension",
        },
        field="fusion",
    )
    if fusion != {
        "concatenation_order": ["z_image", "z_text", "m_image", "m_text"],
        "availability_mask_order": ["image", "text"],
        "input_dimension": FUSION_INPUT_DIMENSION,
    }:
        raise ValueError("fusion must preserve the frozen masked-concatenation recipe")

    classifier = _require_mapping(document["classifier"], field="classifier")
    _require_exact_keys(
        classifier,
        expected={
            "hidden_dimension",
            "hidden_implementation",
            "activation",
            "output_implementation",
            "dropout",
        },
        field="classifier",
    )
    if classifier != {
        "hidden_dimension": HIDDEN_DIMENSION,
        "hidden_implementation": "torch.nn.Linear",
        "activation": "torch.nn.ReLU",
        "output_implementation": "torch.nn.Linear",
        "dropout": "none",
    }:
        raise ValueError("classifier must be the frozen 514-to-256 static MLP recipe")

    modalities = _require_mapping(document["modalities"], field="modalities")
    _require_exact_keys(
        modalities, expected={"image", "text"}, field="modalities"
    )
    expected_modality_dimensions = {
        "image": IMAGE_INPUT_DIMENSION,
        "text": TEXT_INPUT_DIMENSION,
    }
    for modality, expected_dimension in expected_modality_dimensions.items():
        entry = _require_mapping(
            modalities[modality], field=f"modalities.{modality}"
        )
        _require_exact_keys(
            entry,
            expected={"input_dimension"},
            field=f"modalities.{modality}",
        )
        if entry["input_dimension"] != expected_dimension:
            raise ValueError(
                f"input dimension for {modality} must be {expected_dimension}"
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
    dataset_entry = datasets[dataset_id]
    return EarlyFusionConfig(
        dataset_id=dataset_id,  # type: ignore[arg-type]
        target_kind=TaskTargetKind(dataset_entry["target_kind"]),
        image_input_dimension=modalities["image"]["input_dimension"],
        text_input_dimension=modalities["text"]["input_dimension"],
        projection_dimension=projection["dimension"],
        fusion_input_dimension=fusion["input_dimension"],
        hidden_dimension=classifier["hidden_dimension"],
        output_dimension=dataset_entry["output_dimension"],
        label_space_identity=dataset_entry["label_space_identity"],
        model_family=model["family"],
    )


class EarlyFusionClassifier(nn.Module):
    """Static masked feature-concatenation baseline."""

    def __init__(self, config: EarlyFusionConfig, *, seed: int) -> None:
        super().__init__()
        if not isinstance(config, EarlyFusionConfig):
            raise TypeError("config must be an EarlyFusionConfig")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be an integer >= 0")
        self.config = config
        self.seed = seed
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.image_projection = nn.Linear(
                config.image_input_dimension, config.projection_dimension
            )
            self.text_projection = nn.Linear(
                config.text_input_dimension, config.projection_dimension
            )
            self.classifier = nn.Sequential(
                nn.Linear(config.fusion_input_dimension, config.hidden_dimension),
                nn.ReLU(),
                nn.Linear(config.hidden_dimension, config.output_dimension),
            )

    def checkpoint_metadata(self) -> dict[str, str | int]:
        return self.config.checkpoint_metadata()

    def _validate_features(
        self, image_features: Tensor, text_features: Tensor
    ) -> None:
        expected = (
            ("image_features", image_features, self.config.image_input_dimension),
            ("text_features", text_features, self.config.text_input_dimension),
        )
        for name, features, width in expected:
            if not isinstance(features, Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            if features.ndim != 2:
                raise ValueError(f"{name} must have shape [batch, {width}]")
            if features.shape[0] < 1:
                raise ValueError(f"{name} batch must not be empty")
            if features.shape[1] != width:
                raise ValueError(f"{name} width must be {width}; found {features.shape[1]}")
            if not features.is_floating_point():
                raise TypeError(f"{name} must use a floating-point dtype")
            if not torch.isfinite(features).all().item():
                raise ValueError(f"{name} must contain only finite values")
        if image_features.shape[0] != text_features.shape[0]:
            raise ValueError("image and text feature batch sizes must match")
        if image_features.device != text_features.device:
            raise ValueError("image and text features must be on the same device")
        if image_features.dtype != text_features.dtype:
            raise ValueError("image and text features must use the same dtype")

    def _validate_availability(
        self, availability_mask: Tensor, *, batch_size: int, device: torch.device
    ) -> None:
        if not isinstance(availability_mask, Tensor):
            raise TypeError("availability_mask must be a torch.Tensor")
        if availability_mask.dtype is not torch.bool:
            raise TypeError("availability_mask must use torch.bool")
        if availability_mask.shape != (batch_size, 2):
            raise ValueError("availability_mask must have shape [batch, 2]")
        if availability_mask.device != device:
            raise ValueError(
                "availability_mask must be on the same device as the features"
            )
        if torch.any(~availability_mask.any(dim=1)).item():
            raise ValueError("each sample must have at least one available modality")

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

    def forward(
        self,
        image_features: Tensor,
        text_features: Tensor,
        *,
        availability_mask: Tensor,
        targets: Tensor | None = None,
    ) -> EarlyFusionOutput:
        """Project, mask, concatenate, and classify cached representations."""

        self._validate_features(image_features, text_features)
        self._validate_availability(
            availability_mask,
            batch_size=image_features.shape[0],
            device=image_features.device,
        )
        if targets is not None:
            self._validate_targets(targets, batch_size=image_features.shape[0])

        z_image_raw = self.image_projection(image_features.detach())
        z_text_raw = self.text_projection(text_features.detach())
        z_image, z_text, propagated_mask = apply_availability_mask(
            z_image_raw, z_text_raw, availability_mask
        )
        mask_features = propagated_mask.to(dtype=z_image.dtype)
        fused = torch.cat((z_image, z_text, mask_features), dim=1)
        logits = self.classifier(fused)
        return EarlyFusionOutput(
            z_image=z_image,
            z_text=z_text,
            fused=fused,
            logits=logits,
            availability_mask=propagated_mask,
        )


__all__ = [
    "AVAILABILITY_DIMENSION",
    "EarlyFusionClassifier",
    "EarlyFusionConfig",
    "EarlyFusionOutput",
    "FUSION_INPUT_DIMENSION",
    "HIDDEN_DIMENSION",
    "IMAGE_INPUT_DIMENSION",
    "MODEL_FAMILY",
    "PROJECTION_DIMENSION",
    "TEXT_INPUT_DIMENSION",
    "load_early_fusion_config",
]
