"""Packet 057 five-feature reliability-adaptive fusion.

The module is deliberately narrow: it implements the frozen auxiliary forward
path, exact availability-constrained gate, deterministic trainable topology,
and the MM-IMDb validation/checkpoint selection state.  It does not own a
production training loop or any held-out evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Iterator, Mapping, Self

import numpy as np
import torch
from torch import Tensor, nn
import yaml

from robust_mm.evaluation.calibration import CalibrationContext, TemperatureArtifact
from robust_mm.evaluation.task_metrics import (
    MMIMDB_MODELING_LABEL_SPACE_IDENTITY,
    MultilabelThresholdSelection,
    select_global_multilabel_threshold,
)
from robust_mm.models.adaptive_features import (
    AblationMask,
    AdaptiveFeatureOutput,
    FEATURE_NAMES,
    FEATURE_SCHEMA_SHA256,
    ProducerManifest,
    build_adaptive_features,
)
from robust_mm.models.unimodal import UnimodalProjectionClassifier


PACKET056_AUTHORITY_SHA256 = (
    "2af9a634750467367825ba203fdbda24827dfed0faf9da63ab26827aab737fac"
)
PRODUCER_MANIFEST_SHA256 = (
    "6525e06406e33cfd2cfa64d0856d5150b6fb1cb922b9ad0685e548f2f61111f0"
)
MMIMDB_THRESHOLD_GRID = (0.3, 0.4, 0.5, 0.6, 0.7)
MISSING_SEMANTICS_VERSION = "zero-with-authoritative-availability-v1"
BATCH_PROTOCOL_ID = "packet057-gate-fit-batches-v1"
CHECKPOINT_FORMAT_VERSION = 1
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _require_sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def assert_manifest_sha256(path: Path | str, expected_sha256: str) -> str:
    """Read and hash one manifest, failing before parsing on identity drift."""

    expected = _require_sha256("expected_sha256", expected_sha256)
    try:
        actual = sha256(Path(path).read_bytes()).hexdigest()
    except OSError as error:
        raise ValueError("producer manifest must be readable") from error
    if actual != expected:
        raise ValueError(
            f"producer manifest SHA-256 mismatch: expected {expected}, found {actual}"
        )
    return actual


def masked_softmax_gate_weights(gate_logits: Tensor, availability: Tensor) -> Tensor:
    """Normalize gate logits over available modalities only, exactly.

    Unavailable logits are set to IEEE ``-inf`` before the two-way softmax.
    A second mask and renormalization is retained as the explicit postcondition
    required by the Packet 057 contract.
    """

    if not isinstance(gate_logits, Tensor) or gate_logits.shape[-1:] != (2,):
        raise ValueError("gate_logits must have shape [batch, 2]")
    if gate_logits.ndim != 2 or gate_logits.shape[0] < 1:
        raise ValueError("gate_logits must have shape [batch, 2]")
    if not gate_logits.is_floating_point():
        raise TypeError("gate_logits must use a floating-point dtype")
    if not torch.isfinite(gate_logits).all().item():
        raise ValueError("gate_logits must contain only finite values")
    if not isinstance(availability, Tensor) or availability.dtype is not torch.bool:
        raise TypeError("availability must be a torch.bool tensor")
    if availability.shape != gate_logits.shape:
        raise ValueError("availability must have shape [batch, 2]")
    if availability.device != gate_logits.device:
        raise ValueError("availability must be on the gate-logit device")
    if torch.any(~availability.any(dim=1)).item():
        raise ValueError("each sample must have at least one available modality")

    logits32 = gate_logits.to(torch.float32)
    masked_logits = logits32.masked_fill(~availability, -torch.inf)
    weights = torch.softmax(masked_logits, dim=1)
    available_float = availability.to(torch.float32)
    weights = weights * available_float
    denominator = weights.sum(dim=1, keepdim=True)
    if not torch.isfinite(denominator).all().item() or torch.any(
        denominator <= 0.0
    ).item():
        raise RuntimeError("masked gate normalization produced an invalid denominator")
    weights = weights / denominator
    # ``where`` makes the exact-zero postcondition independent of future kernel
    # changes while retaining gradients only through available weights.
    return torch.where(availability, weights, torch.zeros_like(weights))


@dataclass(frozen=True, slots=True)
class AdaptiveFusionConfig:
    feature_width: int
    gate_hidden: int
    gate_output: int
    projection_width: int
    fused_width: int
    classifier_hidden: int
    activation: str
    bias: bool
    dropout: float
    normalization: str
    role: str
    regimes: tuple[str, ...]
    seeds: tuple[int, ...]
    batch_size: int
    validation_batch_size: int
    learning_rate: float
    weight_decay: float
    max_epochs: int
    patience: int
    threshold_grid: tuple[float, ...]
    feature_schema_sha256: str
    producer_manifest_sha256: str
    missing_semantics: str

    @classmethod
    def authoritative(cls) -> Self:
        return cls(
            feature_width=5,
            gate_hidden=32,
            gate_output=2,
            projection_width=256,
            fused_width=512,
            classifier_hidden=256,
            activation="relu",
            bias=True,
            dropout=0.0,
            normalization="none",
            role="gate_fit",
            regimes=("clean", "modality_dropout", "robust_mixed_quality"),
            seeds=(17, 23, 42),
            batch_size=64,
            validation_batch_size=256,
            learning_rate=0.0001,
            weight_decay=0.01,
            max_epochs=20,
            patience=5,
            threshold_grid=MMIMDB_THRESHOLD_GRID,
            feature_schema_sha256=FEATURE_SCHEMA_SHA256,
            producer_manifest_sha256=PRODUCER_MANIFEST_SHA256,
            missing_semantics=MISSING_SEMANTICS_VERSION,
        )


def _config_payload(config: AdaptiveFusionConfig) -> dict[str, object]:
    return {
        "schema": {"name": "packet057_adaptive_fusion", "version": 1},
        "architecture": {
            "feature_width": config.feature_width,
            "gate_hidden": config.gate_hidden,
            "gate_output": config.gate_output,
            "projection_width": config.projection_width,
            "fused_width": config.fused_width,
            "classifier_hidden": config.classifier_hidden,
            "activation": config.activation,
            "bias": config.bias,
            "dropout": config.dropout,
            "normalization": config.normalization,
        },
        "training": {
            "role": config.role,
            "regimes": list(config.regimes),
            "seeds": list(config.seeds),
            "batch_size": config.batch_size,
            "validation_batch_size": config.validation_batch_size,
            "optimizer": {
                "name": "AdamW",
                "learning_rate": config.learning_rate,
                "weight_decay": config.weight_decay,
                "betas": [0.9, 0.999],
                "eps": 1.0e-8,
                "amsgrad": False,
            },
            "scheduler": {
                "name": "CosineAnnealingLR",
                "t_max": 20,
                "eta_min": 0.0,
            },
            "max_epochs": config.max_epochs,
            "patience": config.patience,
            "min_delta": 0.0,
            "mixed_precision": False,
            "gradient_clipping": None,
            "drop_last": False,
        },
        "mmimdb": {
            "threshold_grid": list(config.threshold_grid),
            "selection_split": "validation",
            "selection_metric": "macro_f1",
            "tie_rule": "earliest_grid_value",
            "checkpoint_metric": "threshold_selected_validation_macro_f1",
        },
        "identity": {
            "packet056_authority_sha256": PACKET056_AUTHORITY_SHA256,
            "producer_manifest_sha256": config.producer_manifest_sha256,
            "feature_schema_sha256": config.feature_schema_sha256,
            "missing_semantics": config.missing_semantics,
            "batch_protocol": BATCH_PROTOCOL_ID,
        },
    }


def load_adaptive_fusion_config(path: Path | str) -> AdaptiveFusionConfig:
    try:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise ValueError("adaptive-fusion config must be readable YAML") from error
    expected = AdaptiveFusionConfig.authoritative()
    if payload != _config_payload(expected):
        raise ValueError("config does not match the authoritative Packet 057 contract")
    return expected


@dataclass(frozen=True, slots=True)
class AdaptiveFusionOutput:
    logits: Tensor
    image_auxiliary_logits: Tensor
    text_auxiliary_logits: Tensor
    image_probabilities: Tensor
    text_probabilities: Tensor
    reliabilities: Tensor
    predictive_disagreement: Tensor
    availability: Tensor
    features: Tensor
    gate_logits: Tensor
    alphas: Tensor
    image_z: Tensor
    text_z: Tensor
    image_contribution: Tensor
    text_contribution: Tensor
    classifier_input: Tensor
    feature_mask: AblationMask

    def gate_trace_record(
        self, *, sample_id: str, condition_id: str, row: int = 0
    ) -> dict[str, object]:
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("sample_id must be non-empty")
        if not isinstance(condition_id, str) or not condition_id:
            raise ValueError("condition_id must be non-empty")
        if type(row) is not int or not 0 <= row < self.features.shape[0]:
            raise ValueError("row is outside the batch")
        return {
            "sample_id": sample_id,
            "condition_id": condition_id,
            "feature_names": list(FEATURE_NAMES),
            "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
            "feature_mask_name": self.feature_mask.name,
            "feature_mask_sha256": self.feature_mask.sha256,
            "features": self.features[row].detach().cpu().tolist(),
            "availability": self.availability[row].detach().cpu().tolist(),
            "gate_logits": self.gate_logits[row].detach().cpu().tolist(),
            "alphas": self.alphas[row].detach().cpu().tolist(),
        }


class AdaptiveFusionClassifier(nn.Module):
    """Frozen Packet 046 pathways plus the trainable Packet 057 gate/classifier."""

    def __init__(
        self,
        *,
        image_pathway: UnimodalProjectionClassifier,
        text_pathway: UnimodalProjectionClassifier,
        image_temperature: TemperatureArtifact,
        text_temperature: TemperatureArtifact,
        image_context: CalibrationContext,
        text_context: CalibrationContext,
        producer_manifest: ProducerManifest,
        image_checkpoint_sha256: str,
        text_checkpoint_sha256: str,
        feature_mask: AblationMask,
        run_seed: int,
    ) -> None:
        super().__init__()
        if not isinstance(image_pathway, UnimodalProjectionClassifier) or not isinstance(
            text_pathway, UnimodalProjectionClassifier
        ):
            raise TypeError("pathways must be UnimodalProjectionClassifier instances")
        if image_pathway.config.modality != "image" or text_pathway.config.modality != (
            "text"
        ):
            raise ValueError("pathways must use canonical image/text order")
        if not image_pathway.is_frozen or not text_pathway.is_frozen:
            raise ValueError("adaptive fusion requires already-frozen pathways")
        if image_pathway.config.dataset_id != text_pathway.config.dataset_id:
            raise ValueError("pathway dataset identities differ")
        if image_pathway.config.output_dimension != text_pathway.config.output_dimension:
            raise ValueError("pathway output dimensions differ")
        if image_pathway.config.projection_dimension != 256 or (
            text_pathway.config.projection_dimension != 256
        ):
            raise ValueError("Packet 057 requires 256-D frozen projections")
        if type(run_seed) is not int or run_seed not in (17, 23, 42):
            raise ValueError("run_seed must be one of 17, 23, 42")
        if not isinstance(feature_mask, AblationMask) or (
            feature_mask.schema_sha256 != FEATURE_SCHEMA_SHA256
        ):
            raise ValueError("feature mask is not bound to the Packet 056 schema")
        _require_sha256("image checkpoint SHA", image_checkpoint_sha256)
        _require_sha256("text checkpoint SHA", text_checkpoint_sha256)

        self.image_pathway = image_pathway.freeze()
        self.text_pathway = text_pathway.freeze()
        self.image_temperature = image_temperature
        self.text_temperature = text_temperature
        self.image_context = image_context
        self.text_context = text_context
        self.producer_manifest = producer_manifest
        self.image_checkpoint_sha256 = image_checkpoint_sha256
        self.text_checkpoint_sha256 = text_checkpoint_sha256
        self.feature_mask = feature_mask
        self.run_seed = run_seed
        output_dimension = image_pathway.config.output_dimension

        # Construction order and RNG isolation are part of the scientific identity.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(run_seed)
            gate_input = nn.Linear(5, 32, bias=True)
            gate_output = nn.Linear(32, 2, bias=True)
            classifier_hidden = nn.Linear(512, 256, bias=True)
            classifier_output = nn.Linear(256, output_dimension, bias=True)
        self.gate = nn.Sequential(gate_input, nn.ReLU(), gate_output)
        self.classifier = nn.Sequential(
            classifier_hidden, nn.ReLU(), classifier_output
        )

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        self.image_pathway.train(False)
        self.text_pathway.train(False)
        return self

    def named_trainable_parameters(self) -> Iterator[tuple[str, nn.Parameter]]:
        for name, parameter in self.named_parameters():
            if parameter.requires_grad:
                yield name, parameter

    def constructor_bindings(self) -> dict[str, object]:
        return {
            "image_pathway": self.image_pathway,
            "text_pathway": self.text_pathway,
            "image_temperature": self.image_temperature,
            "text_temperature": self.text_temperature,
            "image_context": self.image_context,
            "text_context": self.text_context,
            "producer_manifest": self.producer_manifest,
            "image_checkpoint_sha256": self.image_checkpoint_sha256,
            "text_checkpoint_sha256": self.text_checkpoint_sha256,
            "run_seed": self.run_seed,
        }

    def trainable_state_sha256(self) -> str:
        digest = sha256()
        for name, value in self.named_trainable_parameters():
            tensor = value.detach().cpu().contiguous()
            descriptor = json.dumps(
                {"name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape)},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("ascii")
            digest.update(len(descriptor).to_bytes(8, "big"))
            digest.update(descriptor)
            raw = tensor.numpy().tobytes(order="C")
            digest.update(len(raw).to_bytes(8, "big"))
            digest.update(raw)
        return digest.hexdigest()

    def _apply_feature_mask(self, features: Tensor) -> Tensor:
        active = torch.zeros(5, dtype=torch.bool, device=features.device)
        active[list(self.feature_mask.active_indices)] = True
        replacements = torch.tensor(
            self.feature_mask.replacement_values,
            dtype=torch.float32,
            device=features.device,
        )
        return torch.where(active.unsqueeze(0), features, replacements.unsqueeze(0))

    def forward(
        self,
        image_embeddings: Tensor,
        text_embeddings: Tensor,
        *,
        availability_mask: Tensor,
    ) -> AdaptiveFusionOutput:
        if not isinstance(availability_mask, Tensor) or (
            availability_mask.dtype is not torch.bool
        ):
            raise TypeError("availability_mask must be a torch.bool tensor")
        if availability_mask.shape != (image_embeddings.shape[0], 2):
            raise ValueError("availability_mask must have shape [batch, 2]")
        if availability_mask.device != image_embeddings.device or (
            text_embeddings.device != image_embeddings.device
        ):
            raise ValueError("all forward tensors must be on the same device")
        if torch.any(~availability_mask.any(dim=1)).item():
            raise ValueError("each sample must have at least one available modality")

        with torch.no_grad():
            image_output = self.image_pathway(
                image_embeddings, availability_mask=availability_mask
            )
            text_output = self.text_pathway(
                text_embeddings, availability_mask=availability_mask
            )
            feature_output: AdaptiveFeatureOutput = build_adaptive_features(
                image_logits=image_output.logits,
                text_logits=text_output.logits,
                image_temperature=self.image_temperature,
                text_temperature=self.text_temperature,
                image_context=self.image_context,
                text_context=self.text_context,
                availability_mask=availability_mask,
                producer_manifest=self.producer_manifest,
                image_checkpoint_sha256=self.image_checkpoint_sha256,
                text_checkpoint_sha256=self.text_checkpoint_sha256,
            )
            image_z = image_output.z.detach()
            text_z = text_output.z.detach()
            raw_features = feature_output.values.detach().to(torch.float32)

        features = self._apply_feature_mask(raw_features).detach()
        gate_logits = self.gate(features)
        alphas = masked_softmax_gate_weights(gate_logits, availability_mask)
        image_contribution = torch.where(
            availability_mask[:, :1],
            alphas[:, :1] * image_z,
            torch.zeros_like(image_z),
        )
        text_contribution = torch.where(
            availability_mask[:, 1:],
            alphas[:, 1:] * text_z,
            torch.zeros_like(text_z),
        )
        classifier_input = torch.cat(
            [image_contribution, text_contribution], dim=1
        )
        logits = self.classifier(classifier_input)
        return AdaptiveFusionOutput(
            logits=logits,
            image_auxiliary_logits=image_output.logits.detach(),
            text_auxiliary_logits=text_output.logits.detach(),
            image_probabilities=feature_output.image_probabilities.detach(),
            text_probabilities=feature_output.text_probabilities.detach(),
            reliabilities=feature_output.reliabilities.detach(),
            predictive_disagreement=feature_output.predictive_disagreement.detach(),
            availability=availability_mask.detach(),
            features=features,
            gate_logits=gate_logits,
            alphas=alphas,
            image_z=image_z,
            text_z=text_z,
            image_contribution=image_contribution,
            text_contribution=text_contribution,
            classifier_input=classifier_input,
            feature_mask=self.feature_mask,
        )


@dataclass(frozen=True, slots=True)
class Packet057ScientificIdentity:
    packet056_authority_sha256: str
    producer_manifest_sha256: str
    feature_schema_sha256: str
    feature_mask_name: str
    feature_mask_sha256: str
    dataset_id: str
    run_seed: int
    training_regime: str
    regime_protocol_sha256: str
    role_manifest_sha256: str
    gate_fit_membership_sha256: str
    label_space_identity: str
    split_manifest_sha256: str
    cache_identities: tuple[str, ...]
    config_sha256: str

    def __post_init__(self) -> None:
        for field_name in (
            "packet056_authority_sha256",
            "producer_manifest_sha256",
            "feature_schema_sha256",
            "feature_mask_sha256",
            "regime_protocol_sha256",
            "role_manifest_sha256",
            "gate_fit_membership_sha256",
            "label_space_identity",
            "split_manifest_sha256",
            "config_sha256",
        ):
            _require_sha256(field_name, getattr(self, field_name))
        if not self.cache_identities:
            raise ValueError("cache_identities must not be empty")
        for value in self.cache_identities:
            _require_sha256("cache identity", value)
        if self.training_regime not in (
            "clean",
            "modality_dropout",
            "robust_mixed_quality",
        ):
            raise ValueError("unsupported training_regime")
        if type(self.run_seed) is not int or self.run_seed not in (17, 23, 42):
            raise ValueError("unsupported run_seed")


def validate_resume_identity(
    expected: Packet057ScientificIdentity, stored: Packet057ScientificIdentity
) -> None:
    if not isinstance(expected, Packet057ScientificIdentity) or not isinstance(
        stored, Packet057ScientificIdentity
    ):
        raise TypeError("resume identities must be Packet057ScientificIdentity")
    differences = [
        field.name
        for field in fields(Packet057ScientificIdentity)
        if getattr(expected, field.name) != getattr(stored, field.name)
    ]
    if differences:
        raise ValueError("resume scientific identity mismatch: " + ", ".join(differences))


def select_mmimdb_epoch_threshold(
    targets: object,
    logits: object,
    *,
    split: str,
    label_space_identity: str,
) -> MultilabelThresholdSelection:
    return select_global_multilabel_threshold(
        targets,
        logits,
        MMIMDB_THRESHOLD_GRID,
        split=split,
        label_space_identity=label_space_identity,
    )


@dataclass(frozen=True, slots=True)
class ThresholdSelectionState:
    completed_epoch: int
    current_epoch_threshold: float | None
    current_epoch_metric: float | None
    best_epoch: int | None
    best_threshold: float | None
    best_metric: float | None
    non_improving_epochs: int

    @classmethod
    def initial(cls) -> Self:
        return cls(0, None, None, None, None, None, 0)

    def to_checkpoint_metadata(self) -> dict[str, object]:
        return {
            "schema": {"name": "packet057_mmimdb_selection_state", "version": 1},
            "completed_epoch": self.completed_epoch,
            "next_epoch": self.completed_epoch + 1,
            "current_epoch_threshold": self.current_epoch_threshold,
            "current_epoch_metric": self.current_epoch_metric,
            "best_epoch": self.best_epoch,
            "best_threshold": self.best_threshold,
            "best_metric": self.best_metric,
            "non_improving_epochs": self.non_improving_epochs,
            "patience": 5,
            "min_delta": 0.0,
            "threshold_grid": list(MMIMDB_THRESHOLD_GRID),
            "threshold_tie_rule": "earliest_grid_value",
            "checkpoint_improvement_rule": "metric > best_metric + 0.0",
            "selection_split": "validation",
            "selection_metric": "macro_f1",
        }

    @classmethod
    def from_checkpoint_metadata(cls, payload: Mapping[str, object]) -> Self:
        if payload.get("schema") != {
            "name": "packet057_mmimdb_selection_state",
            "version": 1,
        }:
            raise ValueError("selection-state schema mismatch")
        if payload.get("threshold_grid") != list(MMIMDB_THRESHOLD_GRID):
            raise ValueError("threshold grid mismatch")
        if payload.get("threshold_tie_rule") != "earliest_grid_value":
            raise ValueError("threshold tie rule mismatch")
        if payload.get("checkpoint_improvement_rule") != (
            "metric > best_metric + 0.0"
        ):
            raise ValueError("checkpoint improvement rule mismatch")
        if payload.get("selection_split") != "validation" or payload.get(
            "selection_metric"
        ) != "macro_f1":
            raise ValueError("validation selection contract mismatch")
        completed = payload.get("completed_epoch")
        if type(completed) is not int or completed < 0:
            raise ValueError("completed_epoch is invalid")
        if payload.get("next_epoch") != completed + 1:
            raise ValueError("next_epoch is inconsistent")
        return cls(
            completed_epoch=completed,
            current_epoch_threshold=_optional_float(
                payload.get("current_epoch_threshold")
            ),
            current_epoch_metric=_optional_float(payload.get("current_epoch_metric")),
            best_epoch=_optional_int(payload.get("best_epoch")),
            best_threshold=_optional_float(payload.get("best_threshold")),
            best_metric=_optional_float(payload.get("best_metric")),
            non_improving_epochs=_required_nonnegative_int(
                "non_improving_epochs", payload.get("non_improving_epochs")
            ),
        )


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("selection metric/threshold must be numeric or null")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError("selection metric/threshold must be finite")
    return result


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 1:
        raise ValueError("best_epoch must be a positive integer or null")
    return value


def _required_nonnegative_int(name: str, value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def update_mmimdb_selection(
    state: ThresholdSelectionState,
    *,
    epoch: int,
    selection: MultilabelThresholdSelection,
) -> tuple[ThresholdSelectionState, bool]:
    if not isinstance(state, ThresholdSelectionState):
        raise TypeError("state must be ThresholdSelectionState")
    if type(epoch) is not int or epoch != state.completed_epoch + 1:
        raise ValueError("epoch must be the next epoch after completed_epoch")
    if not isinstance(selection, MultilabelThresholdSelection):
        raise TypeError("selection must be MultilabelThresholdSelection")
    if selection.threshold not in MMIMDB_THRESHOLD_GRID:
        raise ValueError("selection threshold is outside the frozen grid")
    metric = float(selection.validation_macro_f1)
    improved = state.best_metric is None or metric > state.best_metric + 0.0
    return (
        ThresholdSelectionState(
            completed_epoch=epoch,
            current_epoch_threshold=float(selection.threshold),
            current_epoch_metric=metric,
            best_epoch=epoch if improved else state.best_epoch,
            best_threshold=(
                float(selection.threshold) if improved else state.best_threshold
            ),
            best_metric=metric if improved else state.best_metric,
            non_improving_epochs=0 if improved else state.non_improving_epochs + 1,
        ),
        improved,
    )


__all__ = [
    "AdaptiveFusionClassifier",
    "AdaptiveFusionConfig",
    "AdaptiveFusionOutput",
    "BATCH_PROTOCOL_ID",
    "CHECKPOINT_FORMAT_VERSION",
    "MMIMDB_THRESHOLD_GRID",
    "MISSING_SEMANTICS_VERSION",
    "PACKET056_AUTHORITY_SHA256",
    "PRODUCER_MANIFEST_SHA256",
    "Packet057ScientificIdentity",
    "ThresholdSelectionState",
    "assert_manifest_sha256",
    "load_adaptive_fusion_config",
    "masked_softmax_gate_weights",
    "select_mmimdb_epoch_threshold",
    "update_mmimdb_selection",
    "validate_resume_identity",
]
