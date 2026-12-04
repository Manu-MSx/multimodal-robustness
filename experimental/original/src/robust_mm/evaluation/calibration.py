"""Identity-bound scalar temperature calibration and entropy reliability.

Temperature fitting is restricted to the training-only ``temperature_fit``
membership from Packet 039.  The fitted scalar is an immutable artifact bound
to one frozen unimodal head, dataset, modality, regime, experimental seed,
label space, and role manifest.  Outer validation and test data are therefore
application-only inputs and cannot enter this fitting API.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from hashlib import sha256
import json
from math import exp, isfinite, log, sqrt
import os
from pathlib import Path
import re
from typing import Literal, Self
from uuid import uuid4

import torch
from torch import Tensor
from torch.nn import functional as F

from robust_mm.data.schema import TaskTargetKind
from robust_mm.models.unimodal import UnimodalProjectionClassifier
from robust_mm.training.roles import TrainingRoleManifest


CALIBRATION_IMPLEMENTATION_VERSION = "scalar_temperature_golden_section_v1"
FIT_ROLE = "temperature_fit"
TRAINING_REGIMES = ("clean", "modality_dropout", "robust_mixed_quality")
_SCHEMA_NAME = "robust_mm.temperature_artifact"
_SCHEMA_VERSION = 1
_SHA256 = re.compile(r"[0-9a-f]{64}")

TrainingRegime = Literal["clean", "modality_dropout", "robust_mixed_quality"]
Modality = Literal["image", "text"]


class CalibrationCompatibilityError(ValueError):
    """Raised before application when a temperature identity is incompatible."""


def _require_sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def frozen_head_fingerprint(head: UnimodalProjectionClassifier) -> str:
    """Hash the exact frozen head configuration and tensor state."""

    _require_frozen_head(head)
    digest = sha256()
    metadata = json.dumps(
        head.checkpoint_metadata(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    digest.update(len(metadata).to_bytes(8, "big"))
    digest.update(metadata)
    for name, value in sorted(head.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        descriptor = json.dumps(
            {
                "dtype": str(tensor.dtype),
                "name": name,
                "shape": list(tensor.shape),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        raw = tensor.numpy().tobytes(order="C")
        digest.update(len(descriptor).to_bytes(8, "big"))
        digest.update(descriptor)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def _require_frozen_head(head: UnimodalProjectionClassifier) -> None:
    if not isinstance(head, UnimodalProjectionClassifier):
        raise TypeError("head must be a UnimodalProjectionClassifier")
    if (
        not head.is_frozen
        or head.training
        or any(parameter.requires_grad for parameter in head.parameters())
    ):
        raise ValueError("temperature fitting requires an already-trained frozen head")


@dataclass(frozen=True, slots=True)
class CalibrationContext:
    """Scientific identity of one regime-specific unimodal calibration."""

    dataset_id: str
    modality: Modality
    target_kind: str
    output_dimension: int
    training_regime: TrainingRegime
    run_seed: int
    head_checkpoint_fingerprint: str
    label_space_identity: str
    role_manifest_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_id, str) or not self.dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if self.modality not in {"image", "text"}:
            raise ValueError("modality must be image or text")
        if self.target_kind not in {
            TaskTargetKind.MULTICLASS.value,
            TaskTargetKind.MULTILABEL.value,
        }:
            raise ValueError("target_kind must be multiclass or multilabel")
        if type(self.output_dimension) is not int or self.output_dimension < 2:
            raise ValueError("output_dimension must be an integer >= 2")
        if self.training_regime not in TRAINING_REGIMES:
            raise ValueError(
                "training_regime must be clean, modality_dropout, or "
                "robust_mixed_quality"
            )
        if type(self.run_seed) is not int or self.run_seed < 0:
            raise ValueError("run_seed must be an integer >= 0")
        _require_sha256(
            "head_checkpoint_fingerprint", self.head_checkpoint_fingerprint
        )
        _require_sha256("label_space_identity", self.label_space_identity)
        _require_sha256("role_manifest_sha256", self.role_manifest_sha256)
        if self.dataset_id == "mmimdb" and (
            self.target_kind != TaskTargetKind.MULTILABEL.value
            or self.output_dimension != 23
        ):
            raise ValueError("MM-IMDb calibration must use the frozen 23-label task")
        if self.dataset_id in {"fashion", "n24news"} and self.target_kind != (
            TaskTargetKind.MULTICLASS.value
        ):
            raise ValueError(f"{self.dataset_id} calibration must be multiclass")

    @classmethod
    def from_frozen_head(
        cls,
        head: UnimodalProjectionClassifier,
        *,
        training_regime: TrainingRegime,
        run_seed: int,
        role_manifest: TrainingRoleManifest,
    ) -> Self:
        _require_frozen_head(head)
        if not isinstance(role_manifest, TrainingRoleManifest):
            raise TypeError("role_manifest must be a TrainingRoleManifest")
        config = head.config
        if role_manifest.dataset_id != config.dataset_id:
            raise ValueError("role manifest dataset does not match the frozen head")
        if role_manifest.target_kind != config.target_kind.value:
            raise ValueError("role manifest target kind does not match the frozen head")
        if role_manifest.label_count != config.output_dimension:
            raise ValueError("role manifest label count does not match the frozen head")
        return cls(
            dataset_id=config.dataset_id,
            modality=config.modality,
            target_kind=config.target_kind.value,
            output_dimension=config.output_dimension,
            training_regime=training_regime,
            run_seed=run_seed,
            head_checkpoint_fingerprint=frozen_head_fingerprint(head),
            label_space_identity=config.label_space_identity,
            role_manifest_sha256=role_manifest.sha256,
        )

    def to_payload(self) -> dict[str, str | int]:
        return {
            "dataset_id": self.dataset_id,
            "modality": self.modality,
            "target_kind": self.target_kind,
            "output_dimension": self.output_dimension,
            "training_regime": self.training_regime,
            "run_seed": self.run_seed,
            "head_checkpoint_fingerprint": self.head_checkpoint_fingerprint,
            "label_space_identity": self.label_space_identity,
            "role_manifest_sha256": self.role_manifest_sha256,
        }


def _membership_sha256(context: CalibrationContext, sample_ids: tuple[str, ...]) -> str:
    payload = {
        "fit_role": FIT_ROLE,
        "role_manifest_sha256": context.role_manifest_sha256,
        "sample_ids": list(sample_ids),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class TemperatureArtifact:
    """Immutable fitted temperature plus complete fitting provenance."""

    context: CalibrationContext
    sample_ids: tuple[str, ...]
    temperature: float
    nll_before: float
    nll_after: float
    implementation_version: str = CALIBRATION_IMPLEMENTATION_VERSION
    fit_role: str = FIT_ROLE

    def __post_init__(self) -> None:
        if not isinstance(self.context, CalibrationContext):
            raise TypeError("context must be a CalibrationContext")
        if self.fit_role != FIT_ROLE:
            raise ValueError(f"fit_role must be {FIT_ROLE}")
        if self.implementation_version != CALIBRATION_IMPLEMENTATION_VERSION:
            raise ValueError("unsupported calibration implementation version")
        if not self.sample_ids:
            raise ValueError("sample_ids must not be empty")
        if any(not isinstance(value, str) or not value for value in self.sample_ids):
            raise ValueError("sample_ids must contain non-empty strings")
        if self.sample_ids != tuple(sorted(set(self.sample_ids))):
            raise ValueError("sample_ids must be unique and canonically sorted")
        if not isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError("temperature must be finite and positive")
        if not isfinite(self.nll_before) or not isfinite(self.nll_after):
            raise ValueError("NLL diagnostics must be finite")
        if self.nll_after > self.nll_before + 1e-10:
            raise ValueError("fitted temperature must not increase fitting NLL")

    @property
    def membership_sha256(self) -> str:
        return _membership_sha256(self.context, self.sample_ids)

    def to_payload(self) -> dict[str, object]:
        return {
            "schema": {"name": _SCHEMA_NAME, "version": _SCHEMA_VERSION},
            "implementation_version": self.implementation_version,
            "context": self.context.to_payload(),
            "fit": {
                "role": self.fit_role,
                "sample_count": len(self.sample_ids),
                "sample_ids": list(self.sample_ids),
                "membership_sha256": self.membership_sha256,
            },
            "result": {
                "temperature": self.temperature,
                "nll_before": self.nll_before,
                "nll_after": self.nll_after,
            },
        }

    def canonical_bytes(self) -> bytes:
        return (
            json.dumps(
                self.to_payload(),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")

    @property
    def sha256(self) -> str:
        return sha256(self.canonical_bytes()).hexdigest()

    def assert_compatible(self, expected: CalibrationContext) -> None:
        if not isinstance(expected, CalibrationContext):
            raise TypeError("expected_context must be a CalibrationContext")
        differences = [
            field.name
            for field in fields(CalibrationContext)
            if getattr(self.context, field.name) != getattr(expected, field.name)
        ]
        if differences:
            raise CalibrationCompatibilityError(
                "temperature artifact identity mismatch: " + ", ".join(differences)
            )


@dataclass(frozen=True, slots=True)
class ReliabilityOutput:
    calibrated_logits: Tensor
    probabilities: Tensor
    reliability: Tensor
    available: Tensor


def _validate_context_for_fit(
    *,
    head: UnimodalProjectionClassifier,
    role_manifest: TrainingRoleManifest,
    context: CalibrationContext,
) -> None:
    derived = CalibrationContext.from_frozen_head(
        head,
        training_regime=context.training_regime,
        run_seed=context.run_seed,
        role_manifest=role_manifest,
    )
    differences = [
        field.name
        for field in fields(CalibrationContext)
        if getattr(context, field.name) != getattr(derived, field.name)
    ]
    if differences:
        raise CalibrationCompatibilityError(
            "calibration context does not match frozen inputs: "
            + ", ".join(differences)
        )


def _validate_logits(logits: Tensor, context: CalibrationContext) -> None:
    if not isinstance(logits, Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if not logits.is_floating_point():
        raise TypeError("logits must use a floating-point dtype")
    if logits.ndim != 2 or logits.shape[0] < 1:
        raise ValueError("logits must have shape [batch, output_dimension]")
    if logits.shape[1] != context.output_dimension:
        raise ValueError(
            f"logits width must be {context.output_dimension}; found {logits.shape[1]}"
        )
    if not torch.isfinite(logits).all().item():
        raise ValueError("logits must contain only finite values")


def _validate_targets(targets: Tensor, context: CalibrationContext, batch: int) -> None:
    if not isinstance(targets, Tensor):
        raise TypeError("targets must be a torch.Tensor")
    if context.target_kind == TaskTargetKind.MULTICLASS.value:
        if targets.dtype is not torch.int64 or targets.shape != (batch,):
            raise ValueError("multiclass targets must be int64 with shape [batch]")
        if torch.any(targets < 0).item() or torch.any(
            targets >= context.output_dimension
        ).item():
            raise ValueError("multiclass targets are outside the frozen label space")
        return
    if targets.dtype is not torch.float32 or targets.shape != (
        batch,
        context.output_dimension,
    ):
        raise ValueError(
            "multilabel targets must be float32 with shape "
            f"[batch, {context.output_dimension}]"
        )
    if not torch.all((targets == 0.0) | (targets == 1.0)).item():
        raise ValueError("multilabel targets must contain only binary 0/1 values")


def _nll(
    logits: Tensor, targets: Tensor, *, target_kind: str, temperature: float
) -> float:
    scaled = logits / temperature
    if target_kind == TaskTargetKind.MULTICLASS.value:
        loss = F.cross_entropy(scaled, targets)
    else:
        loss = F.binary_cross_entropy_with_logits(scaled, targets)
    return float(loss.item())


def _fit_positive_scalar(logits: Tensor, targets: Tensor, target_kind: str) -> tuple[float, float, float]:
    """Deterministically minimize fitting NLL over one log-temperature scalar."""

    fitting_logits = logits.detach().cpu().to(torch.float64)
    fitting_targets = targets.detach().cpu()
    if target_kind == TaskTargetKind.MULTILABEL.value:
        fitting_targets = fitting_targets.to(torch.float64)
    before = _nll(
        fitting_logits,
        fitting_targets,
        target_kind=target_kind,
        temperature=1.0,
    )
    lower, upper = -8.0, 8.0
    ratio = (sqrt(5.0) - 1.0) / 2.0
    left = upper - ratio * (upper - lower)
    right = lower + ratio * (upper - lower)

    def objective(log_temperature: float) -> float:
        return _nll(
            fitting_logits,
            fitting_targets,
            target_kind=target_kind,
            temperature=exp(log_temperature),
        )

    left_loss, right_loss = objective(left), objective(right)
    for _ in range(56):
        if left_loss <= right_loss:
            upper, right, right_loss = right, left, left_loss
            left = upper - ratio * (upper - lower)
            left_loss = objective(left)
        else:
            lower, left, left_loss = left, right, right_loss
            right = lower + ratio * (upper - lower)
            right_loss = objective(right)
    candidates = [(before, 0.0), (left_loss, left), (right_loss, right)]
    after, selected_log_temperature = min(
        candidates, key=lambda item: (item[0], abs(item[1]), item[1])
    )
    if after > before:
        return 1.0, before, before
    return exp(selected_log_temperature), before, after


def fit_temperature(
    *,
    head: UnimodalProjectionClassifier,
    logits: Tensor,
    targets: Tensor,
    sample_ids: object,
    role_manifest: TrainingRoleManifest,
    context: CalibrationContext,
) -> TemperatureArtifact:
    """Fit one scalar using the complete frozen ``temperature_fit`` membership."""

    _require_frozen_head(head)
    if not isinstance(role_manifest, TrainingRoleManifest):
        raise TypeError("role_manifest must be a TrainingRoleManifest")
    if not isinstance(context, CalibrationContext):
        raise TypeError("context must be a CalibrationContext")
    _validate_context_for_fit(head=head, role_manifest=role_manifest, context=context)
    try:
        supplied_ids = tuple(sample_ids)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError("sample_ids must be an iterable of strings") from error
    if any(not isinstance(value, str) or not value for value in supplied_ids):
        raise ValueError("sample_ids must contain non-empty strings")
    expected_ids = tuple(
        assignment.sample_id
        for assignment in role_manifest.assignments
        if assignment.role == FIT_ROLE
    )
    if len(set(supplied_ids)) != len(supplied_ids) or set(supplied_ids) != set(
        expected_ids
    ):
        raise ValueError("calibration requires exact temperature_fit membership")
    _validate_logits(logits, context)
    if logits.shape[0] != len(supplied_ids):
        raise ValueError("logits rows must match sample_ids")
    _validate_targets(targets, context, len(supplied_ids))
    temperature, nll_before, nll_after = _fit_positive_scalar(
        logits, targets, context.target_kind
    )
    return TemperatureArtifact(
        context=context,
        sample_ids=tuple(sorted(supplied_ids)),
        temperature=temperature,
        nll_before=nll_before,
        nll_after=nll_after,
    )


def calibrated_reliability(
    logits: Tensor,
    *,
    artifact: TemperatureArtifact,
    expected_context: CalibrationContext,
    availability_mask: Tensor,
) -> ReliabilityOutput:
    """Apply a compatible frozen temperature and compute normalized reliability."""

    if not isinstance(artifact, TemperatureArtifact):
        raise TypeError("artifact must be a TemperatureArtifact")
    artifact.assert_compatible(expected_context)
    _validate_logits(logits, expected_context)
    if not isinstance(availability_mask, Tensor):
        raise TypeError("availability_mask must be a torch.Tensor")
    if availability_mask.dtype is not torch.bool:
        raise TypeError("availability_mask must use torch.bool")
    if availability_mask.shape != (logits.shape[0], 2):
        raise ValueError("availability_mask must have shape [batch, 2]")
    if availability_mask.device != logits.device:
        raise ValueError("availability_mask must be on the logits device")
    if torch.any(~availability_mask.any(dim=1)).item():
        raise ValueError("each sample must have at least one available modality")
    modality_index = 0 if expected_context.modality == "image" else 1
    available = availability_mask[:, modality_index].detach()
    with torch.no_grad():
        calibrated_logits = logits.detach().to(torch.float64) / artifact.temperature
        if expected_context.target_kind == TaskTargetKind.MULTICLASS.value:
            probabilities = torch.softmax(calibrated_logits, dim=1)
            entropy = -torch.sum(
                probabilities * torch.log(probabilities.clamp_min(1e-15)), dim=1
            )
            reliability = 1.0 - entropy / log(expected_context.output_dimension)
        else:
            if expected_context.dataset_id != "mmimdb" or (
                expected_context.output_dimension != 23
            ):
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


def write_temperature_artifact(
    artifact: TemperatureArtifact, path: Path | str
) -> None:
    if not isinstance(artifact, TemperatureArtifact):
        raise TypeError("artifact must be a TemperatureArtifact")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as output:
            output.write(artifact.canonical_bytes())
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_temperature_artifact(
    path: Path | str,
    *,
    expected_context: CalibrationContext | None = None,
    expected_sha256: str | None = None,
) -> TemperatureArtifact:
    raw = Path(path).read_bytes()
    observed_sha256 = sha256(raw).hexdigest()
    if expected_sha256 is not None:
        _require_sha256("expected_sha256", expected_sha256)
        if observed_sha256 != expected_sha256:
            raise ValueError(
                "Temperature artifact SHA-256 mismatch: expected "
                f"{expected_sha256}, found {observed_sha256}"
            )
    try:
        payload = json.loads(raw.decode("utf-8"))
        if payload["schema"] != {"name": _SCHEMA_NAME, "version": _SCHEMA_VERSION}:
            raise ValueError("unsupported temperature artifact schema")
        context = CalibrationContext(**payload["context"])
        fit = payload["fit"]
        result = payload["result"]
        artifact = TemperatureArtifact(
            context=context,
            sample_ids=tuple(fit["sample_ids"]),
            temperature=result["temperature"],
            nll_before=result["nll_before"],
            nll_after=result["nll_after"],
            implementation_version=payload["implementation_version"],
            fit_role=fit["role"],
        )
        if fit["sample_count"] != len(artifact.sample_ids):
            raise ValueError("temperature artifact sample count is inconsistent")
        if fit["membership_sha256"] != artifact.membership_sha256:
            raise ValueError("temperature artifact membership identity is inconsistent")
    except (KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError("temperature artifact must be valid canonical JSON") from error
    if raw != artifact.canonical_bytes():
        raise ValueError("temperature artifact is not in canonical serialized form")
    if expected_context is not None:
        artifact.assert_compatible(expected_context)
    return artifact


__all__ = [
    "CALIBRATION_IMPLEMENTATION_VERSION",
    "FIT_ROLE",
    "TRAINING_REGIMES",
    "CalibrationCompatibilityError",
    "CalibrationContext",
    "ReliabilityOutput",
    "TemperatureArtifact",
    "calibrated_reliability",
    "fit_temperature",
    "frozen_head_fingerprint",
    "load_temperature_artifact",
    "write_temperature_artifact",
]
