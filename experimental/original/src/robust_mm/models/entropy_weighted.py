"""Transparent entropy-weighted late fusion over frozen unimodal predictions.

The module owns no trainable parameter. It consumes logits from the exact
frozen image/text heads and their matching Packet 044 temperature artifacts,
derives normalized entropy reliability, and fuses only available evidence.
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
from robust_mm.evaluation.calibration import (
    CALIBRATION_IMPLEMENTATION_VERSION,
    FIT_ROLE,
    CalibrationCompatibilityError,
    CalibrationContext,
    TemperatureArtifact,
    calibrated_reliability,
)
from robust_mm.models.unimodal import (
    IMAGE_INPUT_DIMENSION,
    PROJECTION_DIMENSION,
    TEXT_INPUT_DIMENSION,
    UnimodalHeadConfig,
)


MODEL_FAMILY = "entropy_weighted_late_fusion"
FUSION_RULE = "availability_normalized_entropy_reliability"
ZERO_RELIABILITY_FALLBACK = "availability_normalized_equal_weights"
ZERO_RELIABILITY_TOLERANCE = 1e-12
DatasetId = Literal["fashion", "mmimdb", "n24news"]


@dataclass(frozen=True, slots=True)
class EntropyWeightedConfig:
    """One resolved entropy-weighted baseline contract."""

    dataset_id: DatasetId
    target_kind: TaskTargetKind
    projection_dimension: int
    output_dimension: int
    label_space_identity: str
    calibration_implementation: str = CALIBRATION_IMPLEMENTATION_VERSION
    calibration_fit_role: str = FIT_ROLE
    fusion_rule: str = FUSION_RULE
    zero_reliability_fallback: str = ZERO_RELIABILITY_FALLBACK
    zero_reliability_tolerance: float = ZERO_RELIABILITY_TOLERANCE
    model_family: str = MODEL_FAMILY

    def __post_init__(self) -> None:
        if self.dataset_id not in {"fashion", "mmimdb", "n24news"}:
            raise ValueError(f"unsupported dataset_id: {self.dataset_id!r}")
        if self.projection_dimension != PROJECTION_DIMENSION:
            raise ValueError(f"projection dimension must be {PROJECTION_DIMENSION}")
        if self.calibration_implementation != CALIBRATION_IMPLEMENTATION_VERSION:
            raise ValueError("calibration implementation must match Packet 044")
        if self.calibration_fit_role != FIT_ROLE:
            raise ValueError(f"calibration fit role must be {FIT_ROLE}")
        if self.fusion_rule != FUSION_RULE:
            raise ValueError(f"fusion rule must be {FUSION_RULE!r}")
        if self.zero_reliability_fallback != ZERO_RELIABILITY_FALLBACK:
            raise ValueError(
                "zero-reliability fallback must remain availability-normalized"
            )
        if self.zero_reliability_tolerance != ZERO_RELIABILITY_TOLERANCE:
            raise ValueError(
                f"zero-reliability tolerance must be {ZERO_RELIABILITY_TOLERANCE}"
            )
        if self.model_family != MODEL_FAMILY:
            raise ValueError(f"model family must be {MODEL_FAMILY!r}")
        # Delegate all dataset/task/output/label validation to Packet 038.
        for modality, input_dimension in (
            ("image", IMAGE_INPUT_DIMENSION),
            ("text", TEXT_INPUT_DIMENSION),
        ):
            UnimodalHeadConfig(
                dataset_id=self.dataset_id,
                modality=modality,
                target_kind=self.target_kind,
                input_dimension=input_dimension,
                projection_dimension=self.projection_dimension,
                output_dimension=self.output_dimension,
                label_space_identity=self.label_space_identity,
            )

    def checkpoint_metadata(self) -> dict[str, str | int | float]:
        return {
            "model_family": self.model_family,
            "task": self.target_kind.value,
            "class_count": self.output_dimension,
            "projection_dim": self.projection_dimension,
            "dataset_id": self.dataset_id,
            "label_space_identity": self.label_space_identity,
            "fusion_rule": self.fusion_rule,
            "calibration_implementation": self.calibration_implementation,
            "calibration_fit_role": self.calibration_fit_role,
            "zero_reliability_fallback": self.zero_reliability_fallback,
            "zero_reliability_tolerance": self.zero_reliability_tolerance,
        }


@dataclass(frozen=True, slots=True)
class EntropyWeightedOutput:
    image_calibrated_logits: Tensor
    text_calibrated_logits: Tensor
    image_probabilities: Tensor
    text_probabilities: Tensor
    image_reliability: Tensor
    text_reliability: Tensor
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


def _mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(
        isinstance(key, str) for key in value
    ):
        raise ValueError(f"{field} must be a string-keyed mapping")
    return value


def _exact_keys(
    value: Mapping[str, Any], *, expected: set[str], field: str
) -> None:
    if set(value) != expected:
        raise ValueError(
            f"{field} keys must be exactly {sorted(expected)}; "
            f"found {sorted(value)}"
        )


def load_entropy_weighted_config(
    path: Path | str, *, dataset_id: str
) -> EntropyWeightedConfig:
    """Load and strictly validate the parameter-free fusion contract."""

    source = Path(path)
    try:
        raw = yaml.load(source.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f"cannot load entropy-weighted configuration: {source}") from error
    document = _mapping(raw, field="configuration")
    _exact_keys(
        document,
        expected={"schema", "model", "inputs", "calibration", "fusion", "datasets"},
        field="configuration",
    )

    schema = _mapping(document["schema"], field="schema")
    _exact_keys(schema, expected={"name", "version"}, field="schema")
    if schema != {"name": "robust_mm.entropy_weighted_model_config", "version": 1}:
        raise ValueError("unsupported entropy-weighted configuration schema")

    model = _mapping(document["model"], field="model")
    _exact_keys(model, expected={"family"}, field="model")
    if model["family"] != MODEL_FAMILY:
        raise ValueError("model family does not match entropy-weighted late fusion")

    inputs = _mapping(document["inputs"], field="inputs")
    _exact_keys(
        inputs,
        expected={"kind", "modalities", "projection_dimension"},
        field="inputs",
    )
    if inputs != {
        "kind": "precomputed_unimodal_logits",
        "modalities": ["image", "text"],
        "projection_dimension": PROJECTION_DIMENSION,
    }:
        raise ValueError("inputs must be the frozen image/text unimodal logits")

    calibration = _mapping(document["calibration"], field="calibration")
    _exact_keys(
        calibration,
        expected={"implementation_version", "fit_role", "reliability_function"},
        field="calibration",
    )
    if calibration != {
        "implementation_version": CALIBRATION_IMPLEMENTATION_VERSION,
        "fit_role": FIT_ROLE,
        "reliability_function": (
            "robust_mm.evaluation.calibration.calibrated_reliability"
        ),
    }:
        raise ValueError("calibration must reuse the exact Packet 044 contract")

    fusion = _mapping(document["fusion"], field="fusion")
    _exact_keys(
        fusion,
        expected={
            "rule",
            "availability_mask_order",
            "zero_reliability_fallback",
            "zero_reliability_tolerance",
            "multiclass_link",
            "multilabel_link",
            "logit_reconstruction",
        },
        field="fusion",
    )
    if fusion != {
        "rule": FUSION_RULE,
        "availability_mask_order": ["image", "text"],
        "zero_reliability_fallback": ZERO_RELIABILITY_FALLBACK,
        "zero_reliability_tolerance": ZERO_RELIABILITY_TOLERANCE,
        "multiclass_link": "softmax",
        "multilabel_link": "sigmoid",
        "logit_reconstruction": "stable_log_probability_mixture",
    }:
        raise ValueError("fusion does not match the approved entropy-weighted rule")

    datasets = _mapping(document["datasets"], field="datasets")
    _exact_keys(
        datasets, expected={"fashion", "mmimdb", "n24news"}, field="datasets"
    )
    resolved: dict[str, EntropyWeightedConfig] = {}
    for name, raw_entry in datasets.items():
        entry = _mapping(raw_entry, field=f"datasets.{name}")
        _exact_keys(
            entry,
            expected={"target_kind", "output_dimension", "label_space_identity"},
            field=f"datasets.{name}",
        )
        try:
            target_kind = TaskTargetKind(entry["target_kind"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid target kind for {name}") from error
        resolved[name] = EntropyWeightedConfig(
            dataset_id=name,  # type: ignore[arg-type]
            target_kind=target_kind,
            projection_dimension=inputs["projection_dimension"],
            output_dimension=entry["output_dimension"],
            label_space_identity=entry["label_space_identity"],
            calibration_implementation=calibration["implementation_version"],
            calibration_fit_role=calibration["fit_role"],
            fusion_rule=fusion["rule"],
            zero_reliability_fallback=fusion["zero_reliability_fallback"],
            zero_reliability_tolerance=fusion["zero_reliability_tolerance"],
            model_family=model["family"],
        )
    if dataset_id not in resolved:
        raise ValueError(f"unsupported dataset_id: {dataset_id!r}")
    return resolved[dataset_id]


def _identity_differences(
    config: EntropyWeightedConfig,
    image: CalibrationContext,
    text: CalibrationContext,
) -> list[str]:
    differences: list[str] = []
    if image.modality != "image" or text.modality != "text":
        differences.append("modality")
    config_values = {
        "dataset_id": config.dataset_id,
        "target_kind": config.target_kind.value,
        "output_dimension": config.output_dimension,
        "label_space_identity": config.label_space_identity,
    }
    for field_name, expected in config_values.items():
        if getattr(image, field_name) != expected or getattr(text, field_name) != expected:
            differences.append(field_name)
    for field_name in (
        "dataset_id",
        "target_kind",
        "output_dimension",
        "training_regime",
        "run_seed",
        "label_space_identity",
        "role_manifest_sha256",
    ):
        if getattr(image, field_name) != getattr(text, field_name):
            differences.append(field_name)
    return list(dict.fromkeys(differences))


class EntropyWeightedLateFusion(nn.Module):
    """Parameter-free, availability-normalized entropy-reliability fusion."""

    def __init__(self, config: EntropyWeightedConfig) -> None:
        super().__init__()
        if not isinstance(config, EntropyWeightedConfig):
            raise TypeError("config must be an EntropyWeightedConfig")
        self.config = config

    def checkpoint_metadata(self) -> dict[str, str | int]:
        return self.config.checkpoint_metadata()

    def _weights(
        self,
        image_reliability: Tensor,
        text_reliability: Tensor,
        availability_mask: Tensor,
    ) -> Tensor:
        reliability = torch.stack((image_reliability, text_reliability), dim=1)
        availability = availability_mask.to(dtype=reliability.dtype)
        raw = reliability * availability
        total = raw.sum(dim=1, keepdim=True)
        available_weights = availability / availability.sum(dim=1, keepdim=True)
        normalized = raw / total.clamp_min(torch.finfo(raw.dtype).tiny)
        return torch.where(
            total > self.config.zero_reliability_tolerance,
            normalized,
            available_weights,
        )

    def forward(
        self,
        image_logits: Tensor,
        text_logits: Tensor,
        *,
        availability_mask: Tensor,
        image_temperature: TemperatureArtifact,
        text_temperature: TemperatureArtifact,
        image_context: CalibrationContext,
        text_context: CalibrationContext,
    ) -> EntropyWeightedOutput:
        """Fuse two compatible calibrated predictions without learned gating."""

        if not isinstance(image_context, CalibrationContext) or not isinstance(
            text_context, CalibrationContext
        ):
            raise TypeError("image_context and text_context must be CalibrationContext")
        differences = _identity_differences(self.config, image_context, text_context)
        if differences:
            raise CalibrationCompatibilityError(
                "image/text calibration identities are incompatible: "
                + ", ".join(differences)
            )
        image = calibrated_reliability(
            image_logits,
            artifact=image_temperature,
            expected_context=image_context,
            availability_mask=availability_mask,
        )
        text = calibrated_reliability(
            text_logits,
            artifact=text_temperature,
            expected_context=text_context,
            availability_mask=availability_mask,
        )
        weights = self._weights(
            image.reliability, text.reliability, availability_mask
        )
        fused_probabilities = (
            weights[:, 0:1] * image.probabilities
            + weights[:, 1:2] * text.probabilities
        )
        if self.config.target_kind is TaskTargetKind.MULTICLASS:
            logits = torch.log(fused_probabilities.clamp_min(1e-15))
        else:
            safe = fused_probabilities.clamp(min=1e-15, max=1.0 - 1e-15)
            logits = torch.log(safe) - torch.log1p(-safe)
        return EntropyWeightedOutput(
            image_calibrated_logits=image.calibrated_logits,
            text_calibrated_logits=text.calibrated_logits,
            image_probabilities=image.probabilities,
            text_probabilities=text.probabilities,
            image_reliability=image.reliability,
            text_reliability=text.reliability,
            weights=weights,
            fused_probabilities=fused_probabilities,
            logits=logits,
            availability_mask=availability_mask.detach().clone(
                memory_format=torch.contiguous_format
            ),
        )


__all__ = [
    "FUSION_RULE",
    "MODEL_FAMILY",
    "ZERO_RELIABILITY_FALLBACK",
    "ZERO_RELIABILITY_TOLERANCE",
    "EntropyWeightedConfig",
    "EntropyWeightedLateFusion",
    "EntropyWeightedOutput",
    "load_entropy_weighted_config",
]
