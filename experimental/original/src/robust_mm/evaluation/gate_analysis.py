"""Validation-only mechanistic diagnostics for Packet 058.

The functions in this module analyse already-produced per-sample gate traces.
They do not load models, run inference, fit calibration, choose thresholds, or
inspect held-out test data.  Missing-value sentinels are filtered by the
Boolean availability fields rather than by their numeric values.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import re
from typing import Iterable, Literal, Sequence

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.nn import functional as F


Modality = Literal["image", "text"]
FEATURE_SCHEMA_FIELDS = (
    "r_image",
    "r_text",
    "predictive_disagreement",
    "m_image",
    "m_text",
)
STRATUM_FIELDS = ("dataset", "regime", "seed", "condition")
TRACE_REQUIRED_FIELDS = (
    "sample_id",
    "dataset",
    "split",
    "regime",
    "seed",
    "condition",
    "corruption_family",
    "severity",
    "severity_rank",
    "run_id",
    "checkpoint_sha256",
    "feature_schema_sha256",
    "producer_manifest_sha256",
    *FEATURE_SCHEMA_FIELDS,
    "alpha_image",
    "alpha_text",
    "image_loss",
    "text_loss",
)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_STALE_FEATURE_FIELDS = frozenset(
    {"cosine_agreement", "latent_agreement", "cosine_similarity"}
)


class CorrelationStatus(str, Enum):
    DEFINED = "defined"
    UNDEFINED_INSUFFICIENT_N = "undefined_insufficient_n"
    UNDEFINED_CONSTANT = "undefined_constant"
    UNDEFINED_NON_FINITE = "undefined_non_finite"


@dataclass(frozen=True, slots=True)
class CorrelationResult:
    status: CorrelationStatus
    n: int
    rho: float | None
    undefined_reason: str | None


@dataclass(frozen=True, slots=True)
class StratumCorrelation:
    dataset: str
    regime: str
    seed: int
    condition: str
    n: int
    rho: float | None
    status: CorrelationStatus
    undefined_reason: str | None
    relationship: str


@dataclass(frozen=True, slots=True)
class GateChoiceResult:
    both_available_count: int
    loss_tie_count: int
    denominator: int
    alpha_tie_count: int
    agree_count: int
    agreement: float | None


@dataclass(frozen=True, slots=True)
class SeverityMetadata:
    condition: str
    family: str
    level: str
    rank: int
    affected_modality: Modality


@dataclass(frozen=True, slots=True)
class SeverityRelationship:
    dataset: str
    regime: str
    seed: int
    family: str
    affected_modality: Modality
    level_means: tuple[float, float, float]
    n: int
    rho: float | None
    status: CorrelationStatus
    undefined_reason: str | None


_SEVERITY_FAMILIES: dict[str, tuple[Modality, tuple[str, str, str]]] = {
    "gaussian_noise": (
        "image",
        ("gaussian_noise_mild", "gaussian_noise_medium", "gaussian_noise_severe"),
    ),
    "gaussian_blur": (
        "image",
        ("gaussian_blur_mild", "gaussian_blur_medium", "gaussian_blur_severe"),
    ),
    "jpeg": ("image", ("jpeg_mild", "jpeg_medium", "jpeg_severe")),
    "token_deletion": (
        "text",
        ("token_deletion_mild", "token_deletion_medium", "token_deletion_severe"),
    ),
    "truncation": (
        "text",
        ("truncation_mild", "truncation_medium", "truncation_severe"),
    ),
}
_SEVERITY_BY_CONDITION = {
    condition: SeverityMetadata(
        condition=condition,
        family=family,
        level=("mild", "medium", "severe")[rank - 1],
        rank=rank,
        affected_modality=modality,
    )
    for family, (modality, conditions) in _SEVERITY_FAMILIES.items()
    for rank, condition in enumerate(conditions, start=1)
}


def _require_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("trace evidence must be a pandas.DataFrame")
    missing = [field for field in TRACE_REQUIRED_FIELDS if field not in frame.columns]
    if missing:
        raise ValueError(f"trace evidence lacks required fields: {missing}")
    stale = sorted(_STALE_FEATURE_FIELDS.intersection(frame.columns))
    if stale:
        raise ValueError(f"stale six-feature/cosine-labelled input is forbidden: {stale}")
    return frame


def validate_trace_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the complete Packet 058 per-sample trace contract."""

    checked = _require_frame(frame).copy()
    if checked.empty:
        return checked
    if set(checked["split"].astype(str)) != {"validation"}:
        raise ValueError("Packet 058 trace split must be validation only")
    duplicate_fields = ["dataset", "regime", "seed", "condition", "sample_id"]
    if checked.duplicated(duplicate_fields).any():
        raise ValueError("trace evidence contains duplicate context-condition samples")
    for field in ("m_image", "m_text"):
        if not checked[field].map(lambda value: isinstance(value, (bool, np.bool_))).all():
            raise TypeError(f"{field} must contain Boolean availability")
        checked[field] = checked[field].astype(bool)
    both_missing = ~checked["m_image"] & ~checked["m_text"]
    if both_missing.any():
        raise ValueError("both-missing rows are forbidden")

    numeric = [
        "r_image",
        "r_text",
        "predictive_disagreement",
        "alpha_image",
        "alpha_text",
        "image_loss",
        "text_loss",
    ]
    values = checked[numeric].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("trace evidence contains non-finite values")
    if ((checked["alpha_image"] < 0) | (checked["alpha_text"] < 0)).any():
        raise ValueError("gate weights must be non-negative")
    if not np.allclose(
        checked["alpha_image"].to_numpy(dtype=float)
        + checked["alpha_text"].to_numpy(dtype=float),
        1.0,
        rtol=0.0,
        atol=1e-7,
    ):
        raise ValueError("gate-weight normalization failed")

    image_missing = ~checked["m_image"]
    if (
        (checked.loc[image_missing, "alpha_image"] != 0.0).any()
        or (checked.loc[image_missing, "alpha_text"] != 1.0).any()
    ):
        raise ValueError("missing-image effective gate weights must be exactly [0, 1]")
    text_missing = ~checked["m_text"]
    if (
        (checked.loc[text_missing, "alpha_image"] != 1.0).any()
        or (checked.loc[text_missing, "alpha_text"] != 0.0).any()
    ):
        raise ValueError("missing-text effective gate weights must be exactly [1, 0]")
    if (checked.loc[image_missing, "r_image"] != 0.0).any():
        raise ValueError("missing-image reliability sentinel must be zero")
    if (checked.loc[text_missing, "r_text"] != 0.0).any():
        raise ValueError("missing-text reliability sentinel must be zero")
    missing_either = image_missing | text_missing
    if (checked.loc[missing_either, "predictive_disagreement"] != 0.0).any():
        raise ValueError("missing-modality disagreement sentinel must be zero")

    for field in ("checkpoint_sha256", "feature_schema_sha256", "producer_manifest_sha256"):
        if not checked[field].map(lambda value: isinstance(value, str) and _SHA256.fullmatch(value) is not None).all():
            raise ValueError(f"{field} must contain lowercase SHA-256 identities")
    if checked["run_id"].map(lambda value: not isinstance(value, str) or not value).any():
        raise ValueError("run_id must be preserved for every trace row")
    return checked


def reliability_population(frame: pd.DataFrame, modality: Modality) -> pd.DataFrame:
    if modality not in ("image", "text"):
        raise ValueError("modality must be image or text")
    _require_frame(frame)
    return frame.loc[frame[f"m_{modality}"].astype(bool)].copy()


def disagreement_population(frame: pd.DataFrame) -> pd.DataFrame:
    _require_frame(frame)
    return frame.loc[frame["m_image"].astype(bool) & frame["m_text"].astype(bool)].copy()


def spearman_result(x: Sequence[float], y: Sequence[float]) -> CorrelationResult:
    left = np.asarray(x, dtype=np.float64)
    right = np.asarray(y, dtype=np.float64)
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape:
        raise ValueError("Spearman inputs must be equal-length rank-1 sequences")
    n = int(left.size)
    if n < 2:
        return CorrelationResult(
            CorrelationStatus.UNDEFINED_INSUFFICIENT_N,
            n,
            None,
            "fewer_than_two_observations",
        )
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return CorrelationResult(
            CorrelationStatus.UNDEFINED_NON_FINITE,
            n,
            None,
            "non_finite_observation",
        )
    if np.unique(left).size < 2 or np.unique(right).size < 2:
        return CorrelationResult(
            CorrelationStatus.UNDEFINED_CONSTANT,
            n,
            None,
            "constant_vector",
        )
    left_ranks = pd.Series(left).rank(method="average").to_numpy(dtype=np.float64)
    right_ranks = pd.Series(right).rank(method="average").to_numpy(dtype=np.float64)
    rho = float(np.corrcoef(left_ranks, right_ranks)[0, 1])
    if not math.isfinite(rho):
        return CorrelationResult(
            CorrelationStatus.UNDEFINED_NON_FINITE,
            n,
            None,
            "non_finite_correlation",
        )
    return CorrelationResult(CorrelationStatus.DEFINED, n, rho, None)


def _stratum_correlations(
    frame: pd.DataFrame,
    *,
    x_field: str,
    y_field: str,
    relationship: str,
) -> list[StratumCorrelation]:
    records: list[StratumCorrelation] = []
    for key, group in frame.groupby(list(STRATUM_FIELDS), sort=True, dropna=False):
        dataset, regime, seed, condition = key
        result = spearman_result(group[x_field].tolist(), group[y_field].tolist())
        records.append(
            StratumCorrelation(
                dataset=str(dataset),
                regime=str(regime),
                seed=int(seed),
                condition=str(condition),
                n=result.n,
                rho=result.rho,
                status=result.status,
                undefined_reason=result.undefined_reason,
                relationship=relationship,
            )
        )
    return records


def reliability_weight_relationships(
    frame: pd.DataFrame, *, modality: Modality
) -> list[StratumCorrelation]:
    population = reliability_population(frame, modality)
    return _stratum_correlations(
        population,
        x_field=f"r_{modality}",
        y_field=f"alpha_{modality}",
        relationship=f"r_{modality}_vs_alpha_{modality}",
    )


def disagreement_asymmetry_relationships(frame: pd.DataFrame) -> list[StratumCorrelation]:
    population = disagreement_population(frame).copy()
    population["gate_asymmetry"] = (
        population["alpha_image"] - population["alpha_text"]
    ).abs()
    return _stratum_correlations(
        population,
        x_field="predictive_disagreement",
        y_field="gate_asymmetry",
        relationship="predictive_disagreement_vs_gate_asymmetry",
    )


def auxiliary_losses(
    task_kind: Literal["multiclass", "multilabel"],
    image_calibrated_logits: Tensor,
    text_calibrated_logits: Tensor,
    targets: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return task-appropriate per-sample losses from calibrated logits."""

    if image_calibrated_logits.shape != text_calibrated_logits.shape:
        raise ValueError("image/text calibrated logits must have identical shape")
    if image_calibrated_logits.ndim != 2:
        raise ValueError("calibrated logits must have shape [samples, classes]")
    if task_kind == "multiclass":
        if targets.ndim != 1 or targets.shape[0] != image_calibrated_logits.shape[0]:
            raise ValueError("multiclass targets must have shape [samples]")
        return (
            F.cross_entropy(image_calibrated_logits, targets.to(torch.long), reduction="none"),
            F.cross_entropy(text_calibrated_logits, targets.to(torch.long), reduction="none"),
        )
    if task_kind == "multilabel":
        if targets.shape != image_calibrated_logits.shape:
            raise ValueError("multilabel targets must match calibrated logits")
        target_values = targets.to(dtype=image_calibrated_logits.dtype)
        return (
            F.binary_cross_entropy_with_logits(
                image_calibrated_logits, target_values, reduction="none"
            ).mean(dim=1),
            F.binary_cross_entropy_with_logits(
                text_calibrated_logits, target_values, reduction="none"
            ).mean(dim=1),
        )
    raise ValueError("task_kind must be multiclass or multilabel")


def gate_choice_agreement(frame: pd.DataFrame, *, tie_atol: float = 0.0) -> GateChoiceResult:
    if tie_atol < 0:
        raise ValueError("tie_atol must be non-negative")
    population = disagreement_population(frame)
    image_loss = population["image_loss"].to_numpy(dtype=float)
    text_loss = population["text_loss"].to_numpy(dtype=float)
    loss_tie = np.isclose(image_loss, text_loss, rtol=0.0, atol=tie_atol)
    eligible = ~loss_tie
    lower_image = image_loss < text_loss
    alpha_image = population["alpha_image"].to_numpy(dtype=float)
    alpha_text = population["alpha_text"].to_numpy(dtype=float)
    alpha_tie = np.isclose(alpha_image, alpha_text, rtol=0.0, atol=tie_atol)
    choose_image = alpha_image > alpha_text
    agree = eligible & ~alpha_tie & (choose_image == lower_image)
    denominator = int(eligible.sum())
    agree_count = int(agree.sum())
    return GateChoiceResult(
        both_available_count=len(population),
        loss_tie_count=int(loss_tie.sum()),
        denominator=denominator,
        alpha_tie_count=int((eligible & alpha_tie).sum()),
        agree_count=agree_count,
        agreement=(agree_count / denominator if denominator else None),
    )


def severity_metadata(condition: str) -> SeverityMetadata | None:
    return _SEVERITY_BY_CONDITION.get(condition)


def severity_weight_relationships(frame: pd.DataFrame) -> list[SeverityRelationship]:
    _require_frame(frame)
    severity_rows = frame.loc[frame["condition"].isin(_SEVERITY_BY_CONDITION)].copy()
    if severity_rows.empty:
        return []
    severity_rows["_family"] = severity_rows["condition"].map(
        lambda condition: _SEVERITY_BY_CONDITION[str(condition)].family
    )
    records: list[SeverityRelationship] = []
    group_fields = ["dataset", "regime", "seed", "_family"]
    for key, group in severity_rows.groupby(group_fields, sort=True, dropna=False):
        dataset, regime, seed, family = key
        modality, conditions = _SEVERITY_FAMILIES[str(family)]
        memberships = [
            set(group.loc[group["condition"] == condition, "sample_id"].astype(str))
            for condition in conditions
        ]
        if any(not membership for membership in memberships) or not (
            memberships[0] == memberships[1] == memberships[2]
        ):
            result = CorrelationResult(
                CorrelationStatus.UNDEFINED_INSUFFICIENT_N,
                sum(bool(value) for value in memberships),
                None,
                "missing_level_or_membership_mismatch",
            )
            means = tuple(
                float(group.loc[group["condition"] == condition, f"alpha_{modality}"].mean())
                for condition in conditions
            )
        else:
            means = tuple(
                float(group.loc[group["condition"] == condition, f"alpha_{modality}"].mean())
                for condition in conditions
            )
            result = spearman_result((1.0, 2.0, 3.0), means)
        records.append(
            SeverityRelationship(
                dataset=str(dataset),
                regime=str(regime),
                seed=int(seed),
                family=str(family),
                affected_modality=modality,
                level_means=means,
                n=result.n,
                rho=result.rho,
                status=result.status,
                undefined_reason=result.undefined_reason,
            )
        )
    return records


def condition_mean_weights(frame: pd.DataFrame) -> pd.DataFrame:
    _require_frame(frame)
    group_fields = [
        "dataset",
        "regime",
        "seed",
        "condition",
        "corruption_family",
        "severity",
        "severity_rank",
    ]
    return (
        frame.groupby(group_fields, sort=True, dropna=False)
        .agg(
            sample_count=("sample_id", "size"),
            mean_alpha_image=("alpha_image", "mean"),
            mean_alpha_text=("alpha_text", "mean"),
        )
        .reset_index()
    )


__all__ = [
    "FEATURE_SCHEMA_FIELDS",
    "CorrelationResult",
    "CorrelationStatus",
    "GateChoiceResult",
    "SeverityMetadata",
    "SeverityRelationship",
    "StratumCorrelation",
    "auxiliary_losses",
    "condition_mean_weights",
    "disagreement_asymmetry_relationships",
    "disagreement_population",
    "gate_choice_agreement",
    "reliability_population",
    "reliability_weight_relationships",
    "severity_metadata",
    "severity_weight_relationships",
    "spearman_result",
    "validate_trace_frame",
]
