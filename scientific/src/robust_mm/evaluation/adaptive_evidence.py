"""Temperature-scaled predictive evidence for the original full-feature Adaptive classifier."""
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
from math import log

import torch
from torch import Tensor
from robust_mm.data.schema import TaskTargetKind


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


@dataclass(frozen=True, slots=True)
class AdaptiveFeatureOutput:
    values: Tensor
    reliabilities: Tensor
    predictive_disagreement: Tensor
    availability: Tensor
    image_probabilities: Tensor
    text_probabilities: Tensor


@dataclass(frozen=True, slots=True)
class ReliabilityOutput:
    calibrated_logits: Tensor
    probabilities: Tensor
    reliability: Tensor
    available: Tensor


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


FULL_MASK = _ablation("full", (0, 1, 2, 3, 4))


def branch_evidence(logits, temperature, availability_mask, modality_index, target_kind):
    """Apply one supplied temperature, retaining float64 through normalized entropy."""
    available = availability_mask[:, modality_index].detach()
    with torch.no_grad():
        calibrated_logits = logits.detach().to(torch.float64) / temperature
        if target_kind is TaskTargetKind.MULTICLASS:
            probabilities = torch.softmax(calibrated_logits, dim=1)
            entropy = -torch.sum(
                probabilities * torch.log(probabilities.clamp_min(1e-15)), dim=1
            )
            reliability = 1.0 - entropy / log(logits.shape[1])
        else:
            if logits.shape[1] != 23:
                raise ValueError("multilabel reliability requires MM-IMDb's 23 labels")
            probabilities = torch.sigmoid(calibrated_logits)
            safe = probabilities.clamp(min=1e-15, max=1.0 - 1e-15)
            bernoulli_entropy = -(
                safe * torch.log(safe) + (1.0 - safe) * torch.log(1.0 - safe)
            )
            reliability = 1.0 - bernoulli_entropy.mean(dim=1) / log(2.0)
        reliability = reliability.clamp(0.0, 1.0)
        reliability = torch.where(available, reliability, torch.zeros_like(reliability))
        row_available = available.unsqueeze(1)
        calibrated_logits = torch.where(
            row_available, calibrated_logits, torch.zeros_like(calibrated_logits)
        )
        probabilities = torch.where(
            row_available, probabilities, torch.zeros_like(probabilities)
        )
    return ReliabilityOutput(
        calibrated_logits=calibrated_logits,
        probabilities=probabilities,
        reliability=reliability,
        available=available,
    )


def combine_evidence(image_output, text_output, availability_mask):
    """Combine the two branch measurements in the original five-column order."""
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
