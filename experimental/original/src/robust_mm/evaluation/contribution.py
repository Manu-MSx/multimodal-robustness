"""Conditional modality-contribution diagnostics for Packet 050.

The module operates on saved metrics, logits, and cached representations.  It
does not run encoders, select checkpoints, fit thresholds or temperatures, or
declare modality collapse.  Signed contributions and utilisation imbalance
remain separate from per-sample loss and prediction-change diagnostics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Literal

import torch
from torch import Tensor
import torch.nn.functional as F

from robust_mm.data.schema import TaskTargetKind


UTILIZATION_EPSILON = 1e-8
DIAGNOSTIC_SCHEMA = "packet050_contribution_diagnostic"
DIAGNOSTIC_VERSION = 1
H3_ASYMMETRIC_CONDITION_IDS = (
    "gaussian_noise_severe",
    "gaussian_blur_severe",
    "jpeg_severe",
    "token_deletion_severe",
    "prefix_retention_severe",
)

Modality = Literal["image", "text"]
Severity = str | int | float | None


def _finite_number(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite numeric value")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _require_nonempty_identity(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty identity string")
    return value


@dataclass(frozen=True, slots=True)
class ContributionDiagnosticIdentity:
    """Frozen scientific identities consumed by one diagnostic evaluation."""

    target_kind: TaskTargetKind
    label_count: int
    checkpoint_identity: str
    threshold: float | None
    threshold_identity: str | None
    temperature_identity: str
    epsilon: float = UTILIZATION_EPSILON

    def __post_init__(self) -> None:
        if not isinstance(self.target_kind, TaskTargetKind):
            raise TypeError("target_kind must be an explicit TaskTargetKind")
        if type(self.label_count) is not int or self.label_count < 2:
            raise ValueError("label_count must be an integer >= 2")
        _require_nonempty_identity(
            self.checkpoint_identity, name="checkpoint_identity"
        )
        _require_nonempty_identity(
            self.temperature_identity, name="temperature_identity"
        )
        epsilon = _finite_number(self.epsilon, name="epsilon")
        if epsilon != UTILIZATION_EPSILON:
            raise ValueError(
                f"epsilon must equal the frozen Packet 050 value {UTILIZATION_EPSILON}"
            )

        if self.target_kind is TaskTargetKind.MULTICLASS:
            if self.threshold is not None or self.threshold_identity is not None:
                raise ValueError(
                    "multiclass diagnostics do not accept a multilabel threshold"
                )
            return

        if self.threshold is None:
            raise ValueError("multilabel diagnostics require a frozen threshold")
        threshold = _finite_number(self.threshold, name="threshold")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        _require_nonempty_identity(
            self.threshold_identity, name="threshold_identity"
        )

    @property
    def fingerprint_sha256(self) -> str:
        """Return a deterministic identity including the frozen epsilon."""

        payload = {
            "schema": DIAGNOSTIC_SCHEMA,
            "version": DIAGNOSTIC_VERSION,
            "target_kind": self.target_kind.value,
            "label_count": self.label_count,
            "checkpoint_identity": self.checkpoint_identity,
            "threshold": self.threshold,
            "threshold_identity": self.threshold_identity,
            "temperature_identity": self.temperature_identity,
            "epsilon": self.epsilon,
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class SignedContributionResult:
    """Signed aggregate contributions and their non-categorical imbalance."""

    image: float
    text: float
    utilization: float
    epsilon: float = UTILIZATION_EPSILON


def compute_signed_contributions(
    full_metric: float,
    without_image_metric: float,
    without_text_metric: float,
) -> SignedContributionResult:
    """Compute signed image/text contribution for one matched model condition."""

    full = _finite_number(full_metric, name="full_metric")
    without_image = _finite_number(
        without_image_metric, name="without_image_metric"
    )
    without_text = _finite_number(
        without_text_metric, name="without_text_metric"
    )
    image = full - without_image
    text = full - without_text
    utilization = abs(image - text) / (
        abs(image) + abs(text) + UTILIZATION_EPSILON
    )
    return SignedContributionResult(
        image=image,
        text=text,
        utilization=utilization,
    )


def _validate_representation(name: str, value: object) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.layout != torch.strided:
        raise ValueError(f"{name} must use a dense strided layout")
    if value.ndim != 2 or value.shape[0] < 1 or value.shape[1] < 1:
        raise ValueError(f"{name} must have non-empty shape [batch, dimension]")
    if not value.is_floating_point():
        raise TypeError(f"{name} must use a floating-point dtype")
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} must contain only finite values")
    return value


@dataclass(frozen=True, slots=True)
class ModalityRemovalResult:
    """One out-of-place representation intervention with frozen identities."""

    image: Tensor
    text: Tensor
    availability_mask: Tensor
    removed_modality: Modality
    identity: ContributionDiagnosticIdentity


def remove_modality(
    image_representation: Tensor,
    text_representation: Tensor,
    availability_mask: Tensor,
    *,
    modality: Modality,
    identity: ContributionDiagnosticIdentity,
) -> ModalityRemovalResult:
    """Zero one supplied modality while preserving the other exactly.

    Packet 050 removal is admissible only from a starting condition in which
    both modalities are supplied for every sample.
    """

    image = _validate_representation("image_representation", image_representation)
    text = _validate_representation("text_representation", text_representation)
    if image.shape[0] != text.shape[0]:
        raise ValueError("image and text batch sizes must match")
    if image.device != text.device:
        raise ValueError("image and text representations must share a device")
    if not isinstance(availability_mask, Tensor):
        raise TypeError("availability_mask must be a torch.Tensor")
    if availability_mask.layout != torch.strided:
        raise ValueError("availability_mask must use a dense strided layout")
    if availability_mask.dtype != torch.bool:
        raise TypeError("availability_mask must use torch.bool")
    if availability_mask.shape != (image.shape[0], 2):
        raise ValueError("availability_mask must have shape [batch, 2]")
    if availability_mask.device != image.device:
        raise ValueError("availability_mask must share the representation device")
    if not bool(availability_mask.all().item()):
        raise ValueError("starting condition must supply both modalities")
    if modality not in {"image", "text"}:
        raise ValueError("modality must be 'image' or 'text'")
    if not isinstance(identity, ContributionDiagnosticIdentity):
        raise TypeError("identity must be a ContributionDiagnosticIdentity")

    output_image = image.detach().clone(memory_format=torch.contiguous_format)
    output_text = text.detach().clone(memory_format=torch.contiguous_format)
    output_mask = availability_mask.detach().clone(
        memory_format=torch.contiguous_format
    )
    index = 0 if modality == "image" else 1
    if modality == "image":
        output_image.zero_()
    else:
        output_text.zero_()
    output_mask[:, index] = False
    return ModalityRemovalResult(
        image=output_image,
        text=output_text,
        availability_mask=output_mask,
        removed_modality=modality,
        identity=identity,
    )


def _validate_logits_pair(
    full_logits: object,
    ablated_logits: object,
    *,
    expected_width: int | None = None,
) -> tuple[Tensor, Tensor]:
    if not isinstance(full_logits, Tensor) or not isinstance(ablated_logits, Tensor):
        raise TypeError("full_logits and ablated_logits must be torch.Tensor values")
    if full_logits.layout != torch.strided or ablated_logits.layout != torch.strided:
        raise ValueError("logits must use dense strided layouts")
    if full_logits.ndim != 2 or full_logits.shape[0] < 1:
        raise ValueError("logits must have non-empty shape [batch, labels]")
    if full_logits.shape != ablated_logits.shape:
        raise ValueError("full and ablated logits must have identical shape")
    if expected_width is not None and full_logits.shape[1] != expected_width:
        raise ValueError(f"logits width must equal frozen label_count {expected_width}")
    if not full_logits.is_floating_point() or not ablated_logits.is_floating_point():
        raise TypeError("logits must use floating-point dtypes")
    if full_logits.device != ablated_logits.device:
        raise ValueError("full and ablated logits must share a device")
    if not bool(torch.isfinite(full_logits).all().item()) or not bool(
        torch.isfinite(ablated_logits).all().item()
    ):
        raise ValueError("logits must contain only finite values")
    return full_logits, ablated_logits


@dataclass(frozen=True, slots=True)
class SampleLossContribution:
    """Per-sample canonical losses and signed ablation-minus-full delta."""

    full_loss: Tensor
    ablated_loss: Tensor
    delta: Tensor


def sample_loss_contribution(
    full_logits: Tensor,
    ablated_logits: Tensor,
    targets: Tensor,
    *,
    target_kind: TaskTargetKind,
) -> SampleLossContribution:
    """Compute per-sample canonical task-loss contribution."""

    full, ablated = _validate_logits_pair(full_logits, ablated_logits)
    if not isinstance(target_kind, TaskTargetKind):
        raise TypeError("target_kind must be an explicit TaskTargetKind")
    if not isinstance(targets, Tensor):
        raise TypeError("targets must be a torch.Tensor")
    if targets.device != full.device:
        raise ValueError("targets and logits must share a device")

    if target_kind is TaskTargetKind.MULTICLASS:
        if targets.dtype != torch.int64 or targets.shape != (full.shape[0],):
            raise ValueError("multiclass targets must be int64 with shape [batch]")
        if bool((targets < 0).any().item()) or bool(
            (targets >= full.shape[1]).any().item()
        ):
            raise ValueError("multiclass targets must be valid class indices")
        full_loss = F.cross_entropy(full, targets, reduction="none")
        ablated_loss = F.cross_entropy(ablated, targets, reduction="none")
    else:
        if not targets.is_floating_point() or targets.shape != full.shape:
            raise ValueError(
                "multilabel targets must be floating binary values shaped like logits"
            )
        if not bool(((targets == 0.0) | (targets == 1.0)).all().item()):
            raise ValueError("multilabel targets must contain only binary 0/1 values")
        if not bool(torch.isfinite(targets).all().item()):
            raise ValueError("multilabel targets must contain only finite values")
        full_loss = F.binary_cross_entropy_with_logits(
            full, targets, reduction="none"
        ).mean(dim=1)
        ablated_loss = F.binary_cross_entropy_with_logits(
            ablated, targets, reduction="none"
        ).mean(dim=1)

    return SampleLossContribution(
        full_loss=full_loss,
        ablated_loss=ablated_loss,
        delta=ablated_loss - full_loss,
    )


@dataclass(frozen=True, slots=True)
class PredictionChangeResult:
    """Task-appropriate per-sample decision changes and aggregate mean."""

    metric_name: Literal[
        "prediction_flip_rate", "mean_normalized_hamming_change"
    ]
    per_sample: tuple[int, ...] | tuple[float, ...]
    aggregate: float
    identity: ContributionDiagnosticIdentity


def prediction_change(
    full_logits: Tensor,
    ablated_logits: Tensor,
    *,
    identity: ContributionDiagnosticIdentity,
) -> PredictionChangeResult:
    """Compute the frozen task-specific Packet 050 decision-change diagnostic."""

    if not isinstance(identity, ContributionDiagnosticIdentity):
        raise TypeError("identity must be a ContributionDiagnosticIdentity")
    full, ablated = _validate_logits_pair(
        full_logits,
        ablated_logits,
        expected_width=identity.label_count,
    )

    if identity.target_kind is TaskTargetKind.MULTICLASS:
        changed = torch.argmax(full, dim=1) != torch.argmax(ablated, dim=1)
        values = tuple(int(value) for value in changed.to(torch.int8).tolist())
        return PredictionChangeResult(
            metric_name="prediction_flip_rate",
            per_sample=values,
            aggregate=float(changed.to(torch.float64).mean().item()),
            identity=identity,
        )

    threshold = float(identity.threshold)  # validated by the identity contract
    full_binary = torch.sigmoid(full) >= threshold
    ablated_binary = torch.sigmoid(ablated) >= threshold
    per_sample = (full_binary != ablated_binary).to(torch.float64).mean(dim=1)
    values = tuple(float(value) for value in per_sample.tolist())
    return PredictionChangeResult(
        metric_name="mean_normalized_hamming_change",
        per_sample=values,
        aggregate=float(per_sample.mean().item()),
        identity=identity,
    )


@dataclass(frozen=True, slots=True)
class H3UtilizationResult:
    """Clean, five-condition asymmetric mean, and their signed difference."""

    clean: float
    asymmetric: float
    delta: float
    condition_values: tuple[tuple[str, float], ...]


def compute_h3_utilization(
    condition_utilization: Mapping[str, float],
) -> H3UtilizationResult:
    """Aggregate the five MDF-authorized condition-specific U values."""

    if not isinstance(condition_utilization, Mapping):
        raise TypeError("condition_utilization must be a mapping")
    if any(not isinstance(key, str) for key in condition_utilization):
        raise ValueError("condition_utilization keys must be strings")
    validated = {
        key: _finite_number(value, name=f"condition_utilization[{key!r}]")
        for key, value in condition_utilization.items()
    }
    required = ("clean", *H3_ASYMMETRIC_CONDITION_IDS)
    missing = [key for key in required if key not in validated]
    if missing:
        raise ValueError(f"missing required H3 condition values: {missing}")
    if any(not 0.0 <= validated[key] <= 1.0 for key in required):
        raise ValueError("H3 utilization values must be in [0, 1]")

    condition_values = tuple(
        (key, validated[key]) for key in H3_ASYMMETRIC_CONDITION_IDS
    )
    asymmetric = sum(value for _, value in condition_values) / len(
        condition_values
    )
    clean = validated["clean"]
    return H3UtilizationResult(
        clean=clean,
        asymmetric=asymmetric,
        delta=asymmetric - clean,
        condition_values=condition_values,
    )


@dataclass(frozen=True, slots=True)
class ConditionContribution:
    """One signed contribution observation with grouping fields."""

    condition: str
    severity: Severity
    image: float
    text: float

    def __post_init__(self) -> None:
        if not isinstance(self.condition, str) or not self.condition.strip():
            raise ValueError("condition must be a non-empty string")
        if isinstance(self.severity, bool) or not (
            self.severity is None
            or isinstance(self.severity, (str, int, float))
        ):
            raise TypeError("severity must be a string, number, or None")
        if isinstance(self.severity, float) and not math.isfinite(self.severity):
            raise ValueError("severity must be finite")
        _finite_number(self.image, name="image")
        _finite_number(self.text, name="text")


@dataclass(frozen=True, slots=True)
class GroupedContribution:
    """Condition/severity aggregate preserving signed contribution means."""

    condition: str
    severity: Severity
    count: int
    mean_image: float
    mean_text: float
    mean_utilization: float


def group_contributions(
    records: Sequence[ConditionContribution],
) -> tuple[GroupedContribution, ...]:
    """Group contribution observations by condition and raw severity."""

    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be an ordered sequence")
    if any(not isinstance(record, ConditionContribution) for record in records):
        raise TypeError("every record must be a ConditionContribution")

    groups: dict[tuple[str, str], list[ConditionContribution]] = {}
    severities: dict[tuple[str, str], Severity] = {}
    for record in records:
        severity_key = json.dumps(
            record.severity,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        key = (record.condition, severity_key)
        groups.setdefault(key, []).append(record)
        severities[key] = record.severity

    output: list[GroupedContribution] = []
    for key in sorted(groups):
        members = groups[key]
        image_values = [member.image for member in members]
        text_values = [member.text for member in members]
        utilization_values = [
            abs(member.image - member.text)
            / (abs(member.image) + abs(member.text) + UTILIZATION_EPSILON)
            for member in members
        ]
        output.append(
            GroupedContribution(
                condition=key[0],
                severity=severities[key],
                count=len(members),
                mean_image=sum(image_values) / len(image_values),
                mean_text=sum(text_values) / len(text_values),
                mean_utilization=sum(utilization_values)
                / len(utilization_values),
            )
        )
    return tuple(output)


__all__ = [
    "ConditionContribution",
    "ContributionDiagnosticIdentity",
    "DIAGNOSTIC_SCHEMA",
    "DIAGNOSTIC_VERSION",
    "GroupedContribution",
    "H3UtilizationResult",
    "H3_ASYMMETRIC_CONDITION_IDS",
    "ModalityRemovalResult",
    "PredictionChangeResult",
    "SampleLossContribution",
    "SignedContributionResult",
    "UTILIZATION_EPSILON",
    "compute_h3_utilization",
    "compute_signed_contributions",
    "group_contributions",
    "prediction_change",
    "remove_modality",
    "sample_loss_contribution",
]
