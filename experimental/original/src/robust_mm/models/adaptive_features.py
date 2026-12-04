"""Identity-bound, non-learned evidence features for Adaptive Fusion.

Packet 056 deliberately operates in calibrated task-output space.  It does not
compare independently trained latent coordinates and has no trainable state.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Mapping, Self

import torch
from torch import Tensor

from robust_mm.evaluation import calibration
from robust_mm.evaluation.calibration import CalibrationContext, TemperatureArtifact


FEATURE_SCHEMA_ID = "adaptive-gate-features-v1"
FEATURE_NAMES = (
    "r_image",
    "r_text",
    "predictive_disagreement",
    "m_image",
    "m_text",
)
FEATURE_SCHEMA = {
    "id": FEATURE_SCHEMA_ID,
    "dtype": "float32",
    "features": [
        {
            "index": 0,
            "name": "r_image",
            "producer_version": "calibrated-reliability-v1",
            "range": [0.0, 1.0],
            "semantic_type": "continuous_reliability",
            "sentinel": 0.0,
        },
        {
            "index": 1,
            "name": "r_text",
            "producer_version": "calibrated-reliability-v1",
            "range": [0.0, 1.0],
            "semantic_type": "continuous_reliability",
            "sentinel": 0.0,
        },
        {
            "index": 2,
            "name": "predictive_disagreement",
            "producer_version": (
                "mean-absolute-calibrated-probability-difference-v1"
            ),
            "range": [0.0, 1.0],
            "semantic_type": "continuous_task_space_disagreement",
            "sentinel": 0.0,
        },
        {
            "boolean_encoding": {"false": 0.0, "true": 1.0},
            "index": 3,
            "name": "m_image",
            "producer_version": "boolean-image-text-v1",
            "range": [0.0, 1.0],
            "semantic_type": "boolean_availability",
            "sentinel": 0.0,
        },
        {
            "boolean_encoding": {"false": 0.0, "true": 1.0},
            "index": 4,
            "name": "m_text",
            "producer_version": "boolean-image-text-v1",
            "range": [0.0, 1.0],
            "semantic_type": "boolean_availability",
            "sentinel": 0.0,
        },
    ],
}


def _canonical_sha256(payload: object) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return sha256(canonical).hexdigest()


FEATURE_SCHEMA_SHA256 = _canonical_sha256(FEATURE_SCHEMA)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_EXPECTED_IDENTITIES = {
    (dataset, seed, modality)
    for dataset in ("fashion", "mmimdb", "n24news")
    for seed in (17, 23, 42)
    for modality in ("image", "text")
}
_EXPECTED_OUTPUTS = {
    "fashion": ("multiclass", 142),
    "mmimdb": ("multilabel", 23),
    "n24news": ("multiclass", 24),
}


class ProducerCompatibilityError(ValueError):
    """Raised when runtime evidence is not bound to the frozen producer manifest."""


def _require_sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


@dataclass(frozen=True, slots=True)
class ProducerManifest:
    """Validated Packet 056 inventory of the 18 frozen reliability producers."""

    producers: tuple[dict[str, object], ...]
    coverage: dict[str, int]
    source_sha256: str

    @property
    def identities(self) -> set[tuple[str, int, str]]:
        return {
            (str(entry["dataset_id"]), int(entry["seed"]), str(entry["modality"]))
            for entry in self.producers
        }

    @classmethod
    def load(cls, path: Path | str) -> Self:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("producer manifest must be readable JSON") from error
        return cls.from_payload(payload)

    @classmethod
    def from_payload(cls, payload: object) -> Self:
        if not isinstance(payload, dict):
            raise ValueError("producer manifest must be a JSON object")
        if payload.get("schema") != {
            "name": "packet056_adaptive_feature_producers",
            "version": 1,
        }:
            raise ValueError("unsupported producer manifest schema")
        expected_roles = {
            "auxiliary_head_fit_role": "head_fit",
            "temperature_fit_role": "temperature_fit",
            "future_adaptive_gate_fit_role": "gate_fit",
            "feature_extraction_uses_targets": False,
            "held_out_application_refits_calibration": False,
        }
        if payload.get("role_contract") != expected_roles:
            raise ValueError("producer manifest role contract mismatch")
        expected_definitions = {
            "reliability": "calibrated-reliability-v1",
            "predictive_disagreement": (
                "mean-absolute-calibrated-probability-difference-v1"
            ),
            "availability": "boolean-image-text-v1",
            "missing_sentinel": "zero-with-authoritative-availability-v1",
        }
        if payload.get("feature_definitions") != expected_definitions:
            raise ValueError("producer manifest feature-definition mismatch")
        raw_producers = payload.get("producers")
        if not isinstance(raw_producers, list):
            raise ValueError("producer manifest producers must be a list")

        producers: list[dict[str, object]] = []
        identities: list[tuple[str, int, str]] = []
        for raw in raw_producers:
            if not isinstance(raw, dict):
                raise ValueError("each producer must be an object")
            try:
                dataset = raw["dataset_id"]
                seed = raw["seed"]
                modality = raw["modality"]
                regime = raw["training_regime"]
                checkpoint = raw["auxiliary_checkpoint"]
                temperature = raw["temperature_artifact"]
                output = raw["output_contract"]
                role_sha = raw["role_manifest_sha256"]
                cache_identity = raw["cache_identity"]
            except KeyError as error:
                raise ValueError(f"producer field is missing: {error.args[0]}") from error
            identity = (dataset, seed, modality)
            if identity not in _EXPECTED_IDENTITIES:
                raise ValueError(f"unexpected producer identity: {identity!r}")
            if regime != "clean":
                raise ValueError("reliability producer training regime must be clean")
            if not isinstance(checkpoint, dict) or not isinstance(temperature, dict):
                raise ValueError("producer artifact identities must be objects")
            if not isinstance(output, dict) or not isinstance(cache_identity, dict):
                raise ValueError("producer output/cache identities must be objects")
            if checkpoint.get("training_role") != "head_fit":
                raise ValueError("auxiliary producer role must be head_fit")
            if checkpoint.get("head_implementation") != (
                "robust_mm.models.unimodal.UnimodalProjectionClassifier"
            ):
                raise ValueError("unsupported auxiliary head implementation")
            if temperature.get("fit_role") != "temperature_fit":
                raise ValueError("temperature producer role must be temperature_fit")
            if temperature.get("implementation_version") != (
                calibration.CALIBRATION_IMPLEMENTATION_VERSION
            ):
                raise ValueError("calibration implementation identity mismatch")
            expected_target, expected_dimension = _EXPECTED_OUTPUTS[str(dataset)]
            if (
                output.get("target_kind") != expected_target
                or output.get("output_dimension") != expected_dimension
            ):
                raise ValueError("producer output contract mismatch")
            for name, value in (
                ("checkpoint SHA", checkpoint.get("sha256")),
                ("config fingerprint", checkpoint.get("config_fingerprint")),
                ("head fingerprint", checkpoint.get("head_checkpoint_fingerprint")),
                ("temperature SHA", temperature.get("sha256")),
                ("temperature membership SHA", temperature.get("membership_sha256")),
                ("label-space identity", output.get("label_space_identity")),
                ("role-manifest identity", role_sha),
            ):
                _require_sha256(name, value)
            for split in ("train", "validation", "test"):
                _require_sha256(f"{split} cache identity", cache_identity.get(split))
            if not checkpoint.get("path") or not temperature.get("path"):
                raise ValueError("producer artifact paths must be non-empty")
            identities.append(identity)  # type: ignore[arg-type]
            producers.append(raw)

        identity_set = set(identities)
        if len(producers) != 18 or len(identity_set) != len(identities):
            raise ValueError("producer manifest must contain 18 unique identities")
        if identity_set != _EXPECTED_IDENTITIES:
            raise ValueError("producer manifest coverage is incomplete")
        expected_coverage = {
            "expected": 18,
            "present": 18,
            "duplicates": 0,
            "missing": 0,
            "checkpoint_sha_mismatches": 0,
            "temperature_sha_mismatches": 0,
            "role_mismatches": 0,
            "label_order_mismatches": 0,
        }
        if payload.get("coverage") != expected_coverage:
            raise ValueError("producer manifest coverage diagnostics do not pass")
        source = payload.get("source")
        if not isinstance(source, dict):
            raise ValueError("producer manifest source must be an object")
        source_sha = _require_sha256("source summary SHA", source.get("summary_sha256"))
        return cls(tuple(producers), expected_coverage, source_sha)

    def require(
        self,
        *,
        context: CalibrationContext,
        artifact: TemperatureArtifact,
        checkpoint_sha256: str,
    ) -> dict[str, object]:
        _require_sha256("checkpoint_sha256", checkpoint_sha256)
        identity = (context.dataset_id, context.run_seed, context.modality)
        matches = [
            entry
            for entry in self.producers
            if (entry["dataset_id"], entry["seed"], entry["modality"]) == identity
        ]
        if len(matches) != 1:
            raise ProducerCompatibilityError(
                f"producer identity is not uniquely bound: {identity!r}"
            )
        entry = matches[0]
        checkpoint = entry["auxiliary_checkpoint"]
        temperature = entry["temperature_artifact"]
        output = entry["output_contract"]
        assert isinstance(checkpoint, dict)
        assert isinstance(temperature, dict)
        assert isinstance(output, dict)
        if checkpoint_sha256 != checkpoint["sha256"]:
            raise ProducerCompatibilityError("checkpoint identity mismatch")
        if context.role_manifest_sha256 != entry["role_manifest_sha256"]:
            raise ProducerCompatibilityError("role manifest mismatch")
        if context.label_space_identity != output["label_space_identity"]:
            raise ProducerCompatibilityError("label-order mismatch")
        if (
            context.target_kind != output["target_kind"]
            or context.output_dimension != output["output_dimension"]
        ):
            raise ProducerCompatibilityError("output contract mismatch")
        if context.training_regime != entry["training_regime"]:
            raise ProducerCompatibilityError("training-regime mismatch")
        if (
            context.head_checkpoint_fingerprint
            != checkpoint["head_checkpoint_fingerprint"]
        ):
            raise ProducerCompatibilityError("head fingerprint mismatch")
        if artifact.sha256 != temperature["sha256"]:
            raise ProducerCompatibilityError("temperature identity mismatch")
        if artifact.fit_role != temperature["fit_role"]:
            raise ProducerCompatibilityError("temperature fitting role mismatch")
        artifact.assert_compatible(context)
        return entry


@dataclass(frozen=True, slots=True)
class AdaptiveFeatureOutput:
    values: Tensor
    reliabilities: Tensor
    predictive_disagreement: Tensor
    availability: Tensor
    image_probabilities: Tensor
    text_probabilities: Tensor


def construct_feature_tensor(features: Mapping[str, Tensor]) -> Tensor:
    if not isinstance(features, Mapping):
        raise TypeError("features must be a mapping")
    supplied = set(features)
    expected = set(FEATURE_NAMES)
    missing = sorted(expected - supplied)
    unexpected = sorted(supplied - expected)
    if missing:
        raise ValueError("missing feature fields: " + ", ".join(missing))
    if unexpected:
        raise ValueError("unexpected feature fields: " + ", ".join(unexpected))
    ordered = [features[name] for name in FEATURE_NAMES]
    if any(not isinstance(value, Tensor) for value in ordered):
        raise TypeError("all feature fields must be torch.Tensor values")
    shape = ordered[0].shape
    if len(shape) != 1 or any(value.shape != shape for value in ordered):
        raise ValueError("all feature fields must have the same one-dimensional shape")
    if any(value.device != ordered[0].device for value in ordered):
        raise ValueError("all feature fields must be on the same device")
    return torch.stack([value.to(torch.float32) for value in ordered], dim=1)


def _validate_context_pair(
    image_context: CalibrationContext, text_context: CalibrationContext
) -> None:
    if image_context.modality != "image" or text_context.modality != "text":
        raise ProducerCompatibilityError("contexts must use canonical image/text order")
    if image_context.dataset_id != text_context.dataset_id:
        raise ProducerCompatibilityError("dataset identity mismatch")
    if image_context.run_seed != text_context.run_seed:
        raise ProducerCompatibilityError("seed identity mismatch")
    if image_context.training_regime != text_context.training_regime:
        raise ProducerCompatibilityError("training-regime mismatch")
    if image_context.role_manifest_sha256 != text_context.role_manifest_sha256:
        raise ProducerCompatibilityError("role manifest mismatch")
    if image_context.label_space_identity != text_context.label_space_identity:
        raise ProducerCompatibilityError("label-order mismatch")
    if (
        image_context.target_kind != text_context.target_kind
        or image_context.output_dimension != text_context.output_dimension
    ):
        raise ProducerCompatibilityError("output contract mismatch")


def build_adaptive_features(
    *,
    image_logits: Tensor,
    text_logits: Tensor,
    image_temperature: TemperatureArtifact,
    text_temperature: TemperatureArtifact,
    image_context: CalibrationContext,
    text_context: CalibrationContext,
    availability_mask: Tensor,
    producer_manifest: ProducerManifest,
    image_checkpoint_sha256: str,
    text_checkpoint_sha256: str,
) -> AdaptiveFeatureOutput:
    """Build the five target-free Adaptive Fusion evidence features."""

    if not isinstance(producer_manifest, ProducerManifest):
        raise TypeError("producer_manifest must be a ProducerManifest")
    _validate_context_pair(image_context, text_context)
    producer_manifest.require(
        context=image_context,
        artifact=image_temperature,
        checkpoint_sha256=image_checkpoint_sha256,
    )
    producer_manifest.require(
        context=text_context,
        artifact=text_temperature,
        checkpoint_sha256=text_checkpoint_sha256,
    )
    if not isinstance(image_logits, Tensor) or not isinstance(text_logits, Tensor):
        raise TypeError("image_logits and text_logits must be torch.Tensor values")
    if image_logits.shape[0] != text_logits.shape[0]:
        raise ValueError("image and text logits must have the same batch size")
    if image_logits.device != text_logits.device:
        raise ValueError("image and text logits must be on the same device")
    if not isinstance(availability_mask, Tensor):
        raise TypeError("availability_mask must be a torch.Tensor")
    if availability_mask.dtype is not torch.bool:
        raise TypeError("availability_mask must use torch.bool")
    if availability_mask.shape != (image_logits.shape[0], 2):
        raise ValueError("availability_mask must have shape [batch, 2]")
    if availability_mask.device != image_logits.device:
        raise ValueError("availability_mask must be on the logits device")
    if torch.any(~availability_mask.any(dim=1)).item():
        raise ValueError("each sample must have at least one available modality")

    image_output = calibration.calibrated_reliability(
        image_logits,
        artifact=image_temperature,
        expected_context=image_context,
        availability_mask=availability_mask,
    )
    text_output = calibration.calibrated_reliability(
        text_logits,
        artifact=text_temperature,
        expected_context=text_context,
        availability_mask=availability_mask,
    )
    if image_output.probabilities.shape != text_output.probabilities.shape:
        raise ProducerCompatibilityError("calibrated output dimensions do not match")
    both_available = availability_mask[:, 0] & availability_mask[:, 1]
    raw_disagreement = torch.mean(
        torch.abs(image_output.probabilities - text_output.probabilities), dim=1
    )
    disagreement = torch.where(
        both_available,
        raw_disagreement,
        torch.zeros_like(raw_disagreement),
    ).clamp(0.0, 1.0)
    reliabilities = torch.stack(
        [image_output.reliability, text_output.reliability], dim=1
    ).to(torch.float32)
    values = construct_feature_tensor(
        {
            "r_image": image_output.reliability,
            "r_text": text_output.reliability,
            "predictive_disagreement": disagreement,
            "m_image": availability_mask[:, 0],
            "m_text": availability_mask[:, 1],
        }
    )
    return AdaptiveFeatureOutput(
        values=values,
        reliabilities=reliabilities,
        predictive_disagreement=disagreement.to(torch.float32),
        availability=availability_mask.detach(),
        image_probabilities=image_output.probabilities,
        text_probabilities=text_output.probabilities,
    )


@dataclass(frozen=True, slots=True)
class AblationMask:
    name: str
    schema_sha256: str
    active_indices: tuple[int, ...]
    masked_indices: tuple[int, ...]
    replacement_values: tuple[float, ...]
    sha256: str


def _ablation(name: str, active_indices: tuple[int, ...]) -> AblationMask:
    masked = tuple(index for index in range(len(FEATURE_NAMES)) if index not in active_indices)
    replacements = (0.0,) * len(FEATURE_NAMES)
    payload = {
        "name": name,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
        "active_indices": list(active_indices),
        "masked_indices": list(masked),
        "replacement_values": list(replacements),
    }
    return AblationMask(
        name=name,
        schema_sha256=FEATURE_SCHEMA_SHA256,
        active_indices=active_indices,
        masked_indices=masked,
        replacement_values=replacements,
        sha256=_canonical_sha256(payload),
    )


ABLATION_MASKS = {
    "availability_only": _ablation("availability_only", (3, 4)),
    "availability_reliability": _ablation(
        "availability_reliability", (0, 1, 3, 4)
    ),
    "full": _ablation("full", (0, 1, 2, 3, 4)),
}


def apply_feature_ablation(features: Tensor, name: str) -> Tensor:
    if not isinstance(features, Tensor):
        raise TypeError("features must be a torch.Tensor")
    if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES):
        raise ValueError("features must have shape [batch, 5]")
    if not features.is_floating_point():
        raise TypeError("features must use a floating-point dtype")
    try:
        mask = ABLATION_MASKS[name]
    except KeyError as error:
        raise ValueError(f"unknown Packet 056 ablation: {name}") from error
    result = features.clone()
    for index in mask.masked_indices:
        result[:, index] = mask.replacement_values[index]
    return result


__all__ = [
    "ABLATION_MASKS",
    "FEATURE_NAMES",
    "FEATURE_SCHEMA",
    "FEATURE_SCHEMA_ID",
    "FEATURE_SCHEMA_SHA256",
    "AblationMask",
    "AdaptiveFeatureOutput",
    "ProducerCompatibilityError",
    "ProducerManifest",
    "apply_feature_ablation",
    "build_adaptive_features",
    "construct_feature_tensor",
]
