"""Static availability-aware decision-level late fusion.

Two independent Packet 038 unimodal pathways produce modality-specific
predictions. Their task probabilities are combined by an arithmetic mean
renormalized over only the available modalities. The fusion layer has no
learned, entropy-derived, reliability-derived, or sample-adaptive weight.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor, nn
import yaml

from robust_mm.data.schema import TaskTargetKind
from robust_mm.models.unimodal import (
    IMAGE_INPUT_DIMENSION,
    PROJECTION_DIMENSION,
    TEXT_INPUT_DIMENSION,
    UnimodalHeadConfig,
    UnimodalProjectionClassifier,
)


MODEL_FAMILY = "availability_aware_late_fusion"
FUSION_RULE = "availability_normalized_arithmetic_mean_of_predictive_probabilities"
DatasetId = Literal["fashion", "mmimdb", "n24news"]


@dataclass(frozen=True, slots=True)
class LateFusionConfig:
    """One resolved decision-level late-fusion contract."""

    dataset_id: DatasetId
    target_kind: TaskTargetKind
    image_input_dimension: int
    text_input_dimension: int
    projection_dimension: int
    output_dimension: int
    label_space_identity: str
    fusion_rule: str = FUSION_RULE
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
        if self.fusion_rule != FUSION_RULE:
            raise ValueError(f"fusion rule must be {FUSION_RULE!r}")
        if self.model_family != MODEL_FAMILY:
            raise ValueError(f"model family must be {MODEL_FAMILY!r}")
        # Reuse the frozen Packet 038 task and label-space validation instead
        # of defining a second task contract in this module.
        self.unimodal_config("image")
        self.unimodal_config("text")

    def unimodal_config(self, modality: Literal["image", "text"]) -> UnimodalHeadConfig:
        """Resolve one branch through the authoritative unimodal contract."""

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
        """Return Packet 015-compatible scientific architecture metadata."""

        return {
            "model_family": self.model_family,
            "task": self.target_kind.value,
            "class_count": self.output_dimension,
            "projection_dim": self.projection_dimension,
            "dataset_id": self.dataset_id,
            "image_input_dimension": self.image_input_dimension,
            "text_input_dimension": self.text_input_dimension,
            "label_space_identity": self.label_space_identity,
            "fusion_rule": self.fusion_rule,
        }


@dataclass(frozen=True, slots=True)
class LateFusionOutput:
    """Inspectable unimodal and availability-normalized fused decisions."""

    z_image: Tensor
    z_text: Tensor
    image_logits: Tensor
    text_logits: Tensor
    image_probabilities: Tensor
    text_probabilities: Tensor
    weights: Tensor
    fused_probabilities: Tensor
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


def load_late_fusion_config(
    path: Path | str, *, dataset_id: str
) -> LateFusionConfig:
    """Load and strictly validate one dataset's late-fusion contract."""

    config_path = Path(path)
    try:
        raw = yaml.load(config_path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot load late-fusion configuration: {config_path}") from exc

    document = _require_mapping(raw, field="configuration")
    _require_exact_keys(
        document,
        expected={
            "schema",
            "model",
            "unimodal_pathways",
            "fusion",
            "modalities",
            "datasets",
        },
        field="configuration",
    )

    schema = _require_mapping(document["schema"], field="schema")
    _require_exact_keys(schema, expected={"name", "version"}, field="schema")
    if schema != {"name": "robust_mm.late_fusion_model_config", "version": 1}:
        raise ValueError("unsupported late-fusion configuration schema")

    model = _require_mapping(document["model"], field="model")
    _require_exact_keys(model, expected={"family"}, field="model")
    if model["family"] != MODEL_FAMILY:
        raise ValueError(f"model.family must be {MODEL_FAMILY!r}")

    pathways = _require_mapping(
        document["unimodal_pathways"], field="unimodal_pathways"
    )
    _require_exact_keys(
        pathways,
        expected={"implementation", "projection_dimension"},
        field="unimodal_pathways",
    )
    if pathways != {
        "implementation": "robust_mm.models.unimodal.UnimodalProjectionClassifier",
        "projection_dimension": PROJECTION_DIMENSION,
    }:
        raise ValueError("unimodal pathways must reuse the frozen Packet 038 heads")

    fusion = _require_mapping(document["fusion"], field="fusion")
    _require_exact_keys(
        fusion,
        expected={
            "rule",
            "availability_mask_order",
            "multiclass_link",
            "multilabel_link",
            "logit_reconstruction",
        },
        field="fusion",
    )
    if fusion != {
        "rule": FUSION_RULE,
        "availability_mask_order": ["image", "text"],
        "multiclass_link": "softmax",
        "multilabel_link": "sigmoid",
        "logit_reconstruction": "stable_log_probability_mixture",
    }:
        raise ValueError("fusion must preserve the frozen availability-aware rule")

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
        # Construction delegates exact task/output/label identity checking to
        # the Packet 038 contract for both modalities.
        for modality in ("image", "text"):
            UnimodalHeadConfig(
                dataset_id=name,  # type: ignore[arg-type]
                modality=modality,
                target_kind=task_kind,
                input_dimension=modalities[modality]["input_dimension"],
                projection_dimension=pathways["projection_dimension"],
                output_dimension=entry["output_dimension"],
                label_space_identity=entry["label_space_identity"],
            )

    if dataset_id not in datasets:
        raise ValueError(f"unsupported dataset_id: {dataset_id!r}")
    dataset_entry = datasets[dataset_id]
    return LateFusionConfig(
        dataset_id=dataset_id,  # type: ignore[arg-type]
        target_kind=TaskTargetKind(dataset_entry["target_kind"]),
        image_input_dimension=modalities["image"]["input_dimension"],
        text_input_dimension=modalities["text"]["input_dimension"],
        projection_dimension=pathways["projection_dimension"],
        output_dimension=dataset_entry["output_dimension"],
        label_space_identity=dataset_entry["label_space_identity"],
        fusion_rule=fusion["rule"],
        model_family=model["family"],
    )


def _log_weights(weights: Tensor) -> Tensor:
    negative_infinity = torch.full_like(weights, float("-inf"))
    return torch.where(weights > 0, torch.log(weights), negative_infinity)


class AvailabilityAwareLateFusion(nn.Module):
    """Equal-probability late fusion renormalized over available branches."""

    def __init__(self, config: LateFusionConfig, *, seed: int) -> None:
        super().__init__()
        if not isinstance(config, LateFusionConfig):
            raise TypeError("config must be a LateFusionConfig")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be an integer >= 0")
        self.config = config
        self.seed = seed
        self.image_head = UnimodalProjectionClassifier(
            config.unimodal_config("image"), seed=seed
        )
        self.text_head = UnimodalProjectionClassifier(
            config.unimodal_config("text"), seed=seed
        )

    def checkpoint_metadata(self) -> dict[str, str | int]:
        return self.config.checkpoint_metadata()

    def _weights(self, availability_mask: Tensor, *, dtype: torch.dtype) -> Tensor:
        availability = availability_mask.to(dtype=dtype)
        return availability / availability.sum(dim=1, keepdim=True)

    def _multiclass_fusion(
        self, image_logits: Tensor, text_logits: Tensor, weights: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        image_probabilities = torch.softmax(image_logits, dim=1)
        text_probabilities = torch.softmax(text_logits, dim=1)
        fused_probabilities = (
            weights[:, 0:1] * image_probabilities
            + weights[:, 1:2] * text_probabilities
        )
        component_log_probabilities = torch.stack(
            (
                torch.log_softmax(image_logits, dim=1),
                torch.log_softmax(text_logits, dim=1),
            ),
            dim=1,
        )
        logits = torch.logsumexp(
            component_log_probabilities + _log_weights(weights).unsqueeze(2),
            dim=1,
        )
        return image_probabilities, text_probabilities, fused_probabilities, logits

    def _multilabel_fusion(
        self, image_logits: Tensor, text_logits: Tensor, weights: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        image_probabilities = torch.sigmoid(image_logits)
        text_probabilities = torch.sigmoid(text_logits)
        fused_probabilities = (
            weights[:, 0:1] * image_probabilities
            + weights[:, 1:2] * text_probabilities
        )
        log_weight = _log_weights(weights).unsqueeze(2)
        stacked_logits = torch.stack((image_logits, text_logits), dim=1)
        log_positive = torch.logsumexp(
            log_weight + torch.nn.functional.logsigmoid(stacked_logits), dim=1
        )
        log_negative = torch.logsumexp(
            log_weight + torch.nn.functional.logsigmoid(-stacked_logits), dim=1
        )
        logits = log_positive - log_negative
        return image_probabilities, text_probabilities, fused_probabilities, logits

    def forward(
        self,
        image_features: Tensor,
        text_features: Tensor,
        *,
        availability_mask: Tensor,
        targets: Tensor | None = None,
    ) -> LateFusionOutput:
        """Produce branch decisions and their availability-normalized fusion."""

        image_output = self.image_head(
            image_features,
            targets=targets,
            availability_mask=availability_mask,
        )
        text_output = self.text_head(
            text_features,
            targets=targets,
            availability_mask=availability_mask,
        )
        if image_output.logits.device != text_output.logits.device:
            raise ValueError("image and text pathways must be on the same device")
        if image_output.logits.dtype != text_output.logits.dtype:
            raise ValueError("image and text pathways must use the same dtype")

        propagated_mask = availability_mask.detach().clone(
            memory_format=torch.contiguous_format
        )
        weights = self._weights(propagated_mask, dtype=image_output.logits.dtype)
        if self.config.target_kind is TaskTargetKind.MULTICLASS:
            (
                image_probabilities,
                text_probabilities,
                fused_probabilities,
                logits,
            ) = self._multiclass_fusion(
                image_output.logits, text_output.logits, weights
            )
        else:
            (
                image_probabilities,
                text_probabilities,
                fused_probabilities,
                logits,
            ) = self._multilabel_fusion(
                image_output.logits, text_output.logits, weights
            )

        return LateFusionOutput(
            z_image=image_output.z,
            z_text=text_output.z,
            image_logits=image_output.logits,
            text_logits=text_output.logits,
            image_probabilities=image_probabilities,
            text_probabilities=text_probabilities,
            weights=weights,
            fused_probabilities=fused_probabilities,
            logits=logits,
            availability_mask=propagated_mask,
        )


__all__ = [
    "AvailabilityAwareLateFusion",
    "FUSION_RULE",
    "IMAGE_INPUT_DIMENSION",
    "LateFusionConfig",
    "LateFusionOutput",
    "MODEL_FAMILY",
    "PROJECTION_DIMENSION",
    "TEXT_INPUT_DIMENSION",
    "load_late_fusion_config",
]
