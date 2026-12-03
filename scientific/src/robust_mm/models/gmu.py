"""Classical two-modality gated multimodal unit baseline.

The model consumes cached frozen-backbone features, learns independent
256-dimensional modality projections and tanh states, and combines them with
a sample-dependent sigmoid gate. Availability hard-masking removes an absent
branch before the gate and renormalizes the effective weights so the sole
present branch has exact unit weight. No reliability or agreement features
enter this baseline.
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
from robust_mm.models.unimodal import (
    IMAGE_INPUT_DIMENSION,
    PROJECTION_DIMENSION,
    TEXT_INPUT_DIMENSION,
    UnimodalHeadConfig,
)


AVAILABILITY_DIMENSION = 2
GATE_INPUT_DIMENSION = 2 * PROJECTION_DIMENSION + AVAILABILITY_DIMENSION
MODEL_FAMILY = "gmu_style_gated_fusion"
DatasetId = Literal["fashion", "mmimdb", "n24news"]


@dataclass(frozen=True, slots=True)
class GMUConfig:
    """One resolved GMU architecture and task contract."""

    dataset_id: DatasetId
    target_kind: TaskTargetKind
    image_input_dimension: int
    text_input_dimension: int
    projection_dimension: int
    gate_input_dimension: int
    output_dimension: int
    label_space_identity: str
    model_family: str = MODEL_FAMILY

    def __post_init__(self) -> None:
        if self.dataset_id not in {"fashion", "mmimdb", "n24news"}:
            raise ValueError(f"unsupported dataset_id: {self.dataset_id!r}")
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
        if self.gate_input_dimension != GATE_INPUT_DIMENSION:
            raise ValueError(f"gate input dimension must be {GATE_INPUT_DIMENSION}")
        if self.model_family != MODEL_FAMILY:
            raise ValueError(f"model family must be {MODEL_FAMILY!r}")
        self.unimodal_contract("image")
        self.unimodal_contract("text")

    def unimodal_contract(
        self, modality: Literal["image", "text"]
    ) -> UnimodalHeadConfig:
        """Validate dimensions and label identity through the unimodal head configuration."""

        input_dimension = (
            self.image_input_dimension
            if modality == "image"
            else self.text_input_dimension
        )
        return UnimodalHeadConfig(
            dataset_id=self.dataset_id,
            modality=modality,
            target_kind=self.target_kind,
            input_dimension=input_dimension,
            projection_dimension=self.projection_dimension,
            output_dimension=self.output_dimension,
            label_space_identity=self.label_space_identity,
        )

    def checkpoint_metadata(self) -> dict[str, str | int]:
        """Return the scientific architecture metadata."""

        return {
            "model_family": self.model_family,
            "task": self.target_kind.value,
            "class_count": self.output_dimension,
            "projection_dim": self.projection_dimension,
            "dataset_id": self.dataset_id,
            "image_input_dimension": self.image_input_dimension,
            "text_input_dimension": self.text_input_dimension,
            "gate_input_dimension": self.gate_input_dimension,
            "gate_dimension": self.projection_dimension,
            "label_space_identity": self.label_space_identity,
        }


@dataclass(frozen=True, slots=True)
class GMUOutput:
    """Inspectable modality states, gate, contributions, fusion, and logits."""

    z_image: Tensor
    z_text: Tensor
    h_image: Tensor
    h_text: Tensor
    gate: Tensor
    modality_weights: Tensor
    image_contribution: Tensor
    text_contribution: Tensor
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


def load_gmu_config(path: Path | str, *, dataset_id: str) -> GMUConfig:
    """Load and strictly validate one dataset's frozen GMU contract."""

    config_path = Path(path)
    try:
        raw = yaml.load(config_path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot load GMU configuration: {config_path}") from exc

    document = _require_mapping(raw, field="configuration")
    _require_exact_keys(
        document,
        expected={
            "schema",
            "model",
            "projection",
            "modality_state",
            "gate",
            "fusion",
            "classifier",
            "modalities",
            "datasets",
        },
        field="configuration",
    )

    schema = _require_mapping(document["schema"], field="schema")
    _require_exact_keys(schema, expected={"name", "version"}, field="schema")
    if schema != {"name": "robust_mm.gmu_model_config", "version": 1}:
        raise ValueError("unsupported GMU configuration schema")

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

    state = _require_mapping(document["modality_state"], field="modality_state")
    _require_exact_keys(
        state,
        expected={"dimension", "implementation", "activation"},
        field="modality_state",
    )
    if state != {
        "dimension": PROJECTION_DIMENSION,
        "implementation": "torch.nn.Linear",
        "activation": "torch.tanh",
    }:
        raise ValueError("modality state must be the frozen 256-D tanh recipe")

    gate = _require_mapping(document["gate"], field="gate")
    _require_exact_keys(
        gate,
        expected={
            "inputs",
            "input_dimension",
            "output_dimension",
            "implementation",
            "activation",
            "clean_rule",
            "missing_rule",
        },
        field="gate",
    )
    if gate != {
        "inputs": ["z_image", "z_text", "m_image", "m_text"],
        "input_dimension": GATE_INPUT_DIMENSION,
        "output_dimension": PROJECTION_DIMENSION,
        "implementation": "torch.nn.Linear",
        "activation": "torch.sigmoid",
        "clean_rule": "image_gate_and_one_minus_gate",
        "missing_rule": "hard_mask_then_availability_renormalize",
    }:
        raise ValueError("gate must preserve the frozen classical masked recipe")

    fusion = _require_mapping(document["fusion"], field="fusion")
    _require_exact_keys(
        fusion,
        expected={"operation", "output_dimension"},
        field="fusion",
    )
    if fusion != {
        "operation": "elementwise_weighted_sum",
        "output_dimension": PROJECTION_DIMENSION,
    }:
        raise ValueError("fusion must be the frozen elementwise weighted sum")

    classifier = _require_mapping(document["classifier"], field="classifier")
    _require_exact_keys(
        classifier,
        expected={"input_dimension", "implementation"},
        field="classifier",
    )
    if classifier != {
        "input_dimension": PROJECTION_DIMENSION,
        "implementation": "torch.nn.Linear",
    }:
        raise ValueError("classifier must consume the 256-D fused state")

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
    _require_exact_keys(
        datasets, expected={"fashion", "mmimdb", "n24news"}, field="datasets"
    )
    for name, entry_value in datasets.items():
        entry = _require_mapping(entry_value, field=f"datasets.{name}")
        _require_exact_keys(
            entry,
            expected={"target_kind", "output_dimension", "label_space_identity"},
            field=f"datasets.{name}",
        )
        try:
            task_kind = TaskTargetKind(entry["target_kind"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid target kind for {name}") from exc
        for modality in ("image", "text"):
            UnimodalHeadConfig(
                dataset_id=name,  # type: ignore[arg-type]
                modality=modality,
                target_kind=task_kind,
                input_dimension=modalities[modality]["input_dimension"],
                projection_dimension=projection["dimension"],
                output_dimension=entry["output_dimension"],
                label_space_identity=entry["label_space_identity"],
            )

    if dataset_id not in datasets:
        raise ValueError(f"unsupported dataset_id: {dataset_id!r}")
    dataset_entry = datasets[dataset_id]
    return GMUConfig(
        dataset_id=dataset_id,  # type: ignore[arg-type]
        target_kind=TaskTargetKind(dataset_entry["target_kind"]),
        image_input_dimension=modalities["image"]["input_dimension"],
        text_input_dimension=modalities["text"]["input_dimension"],
        projection_dimension=projection["dimension"],
        gate_input_dimension=gate["input_dimension"],
        output_dimension=dataset_entry["output_dimension"],
        label_space_identity=dataset_entry["label_space_identity"],
        model_family=model["family"],
    )


class GatedMultimodalUnit(nn.Module):
    """Two-modality vector-gated GMU with hard availability masking."""

    def __init__(self, config: GMUConfig, *, seed: int) -> None:
        super().__init__()
        if not isinstance(config, GMUConfig):
            raise TypeError("config must be a GMUConfig")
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
            self.image_state = nn.Linear(
                config.projection_dimension, config.projection_dimension
            )
            self.text_state = nn.Linear(
                config.projection_dimension, config.projection_dimension
            )
            self.gate_layer = nn.Linear(
                config.gate_input_dimension, config.projection_dimension
            )
            self.classifier = nn.Linear(
                config.projection_dimension, config.output_dimension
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

    def _validate_available_values(
        self,
        image_features: Tensor,
        text_features: Tensor,
        availability_mask: Tensor,
    ) -> None:
        for name, features, modality_index in (
            ("image_features", image_features, 0),
            ("text_features", text_features, 1),
        ):
            available_values = features[availability_mask[:, modality_index]]
            if not torch.isfinite(available_values).all().item():
                raise ValueError(f"available {name} must contain only finite values")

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
    ) -> GMUOutput:
        """Project, transform, hard-mask, gate, fuse, and classify."""

        self._validate_features(image_features, text_features)
        self._validate_availability(
            availability_mask,
            batch_size=image_features.shape[0],
            device=image_features.device,
        )
        self._validate_available_values(
            image_features, text_features, availability_mask
        )
        if targets is not None:
            self._validate_targets(targets, batch_size=image_features.shape[0])

        image_input = torch.where(
            availability_mask[:, 0:1],
            image_features.detach(),
            torch.zeros_like(image_features),
        )
        text_input = torch.where(
            availability_mask[:, 1:2],
            text_features.detach(),
            torch.zeros_like(text_features),
        )
        z_image_raw = self.image_projection(image_input)
        z_text_raw = self.text_projection(text_input)
        z_image, z_text, propagated_mask = apply_availability_mask(
            z_image_raw, z_text_raw, availability_mask
        )

        h_image_raw = torch.tanh(self.image_state(z_image))
        h_text_raw = torch.tanh(self.text_state(z_text))
        h_image, h_text, _ = apply_availability_mask(
            h_image_raw, h_text_raw, propagated_mask
        )

        mask_features = propagated_mask.to(dtype=z_image.dtype)
        gate_input = torch.cat((z_image, z_text, mask_features), dim=1)
        gate = torch.sigmoid(self.gate_layer(gate_input))
        clean_weights = torch.stack((gate, 1.0 - gate), dim=1)
        masked_weights = clean_weights * mask_features.unsqueeze(2)
        modality_weights = masked_weights / masked_weights.sum(
            dim=1, keepdim=True
        )

        image_contribution = modality_weights[:, 0] * h_image
        text_contribution = modality_weights[:, 1] * h_text
        fused = image_contribution + text_contribution
        logits = self.classifier(fused)
        return GMUOutput(
            z_image=z_image,
            z_text=z_text,
            h_image=h_image,
            h_text=h_text,
            gate=gate,
            modality_weights=modality_weights,
            image_contribution=image_contribution,
            text_contribution=text_contribution,
            fused=fused,
            logits=logits,
            availability_mask=propagated_mask,
        )


__all__ = [
    "AVAILABILITY_DIMENSION",
    "GATE_INPUT_DIMENSION",
    "GMUConfig",
    "GMUOutput",
    "GatedMultimodalUnit",
    "IMAGE_INPUT_DIMENSION",
    "MODEL_FAMILY",
    "PROJECTION_DIMENSION",
    "TEXT_INPUT_DIMENSION",
    "load_gmu_config",
]
