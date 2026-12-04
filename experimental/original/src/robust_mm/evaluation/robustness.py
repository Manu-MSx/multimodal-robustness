"""Frozen robustness summaries for the three thesis datasets.

This module evaluates already-computed task scores.  It neither constructs
corruptions nor performs statistical inference.  Condition identities and raw
severity values come from the Packet 031 frozen condition catalog.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from robust_mm.data.corruption_manifest import (
    ConditionDefinition,
    get_condition_definitions,
)


_DATASET_IDS = frozenset({"fashion", "mmimdb", "n24news"})
_FROZEN_CATALOG = get_condition_definitions("evaluation")
_CATALOG_BY_ID = {item.condition_id: item for item in _FROZEN_CATALOG}

FROZEN_EVALUATION_CONDITION_IDS = (
    "clean",
    "missing_image",
    "missing_text",
    "gaussian_noise_mild",
    "gaussian_noise_medium",
    "gaussian_noise_severe",
    "gaussian_blur_mild",
    "gaussian_blur_medium",
    "gaussian_blur_severe",
    "jpeg_mild",
    "jpeg_medium",
    "jpeg_severe",
    "token_deletion_mild",
    "token_deletion_medium",
    "token_deletion_severe",
    "truncation_mild",
    "truncation_medium",
    "truncation_severe",
    "wrong_image",
    "wrong_text",
    "combined_medium",
)

if tuple(item.condition_id for item in _FROZEN_CATALOG) != FROZEN_EVALUATION_CONDITION_IDS:
    raise RuntimeError("Packet 048 condition contract differs from the frozen catalog")

FROZEN_NON_CLEAN_CONDITION_IDS = FROZEN_EVALUATION_CONDITION_IDS[1:]
H1_ASYMMETRIC_CONDITION_IDS = (
    "missing_image",
    "missing_text",
    "gaussian_noise_mild",
    "gaussian_noise_medium",
    "gaussian_noise_severe",
    "gaussian_blur_mild",
    "gaussian_blur_medium",
    "gaussian_blur_severe",
    "jpeg_mild",
    "jpeg_medium",
    "jpeg_severe",
    "token_deletion_mild",
    "token_deletion_medium",
    "token_deletion_severe",
    "truncation_mild",
    "truncation_medium",
    "truncation_severe",
)

_ORDERED_FAMILIES = (
    "gaussian_noise",
    "gaussian_blur",
    "jpeg",
    "token_deletion",
    "truncation",
)
_FAMILY_CONDITION_IDS = {
    family: tuple(
        item.condition_id
        for item in _FROZEN_CATALOG
        if item.corruption_type == family
    )
    for family in _ORDERED_FAMILIES
}


def _require_nonempty(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_score(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite task score")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite task score")
    if result < 0.0 or result > 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return result


@dataclass(frozen=True, slots=True)
class ConditionMetric:
    """One task-metric value for one frozen evaluation condition."""

    dataset_id: str
    model_id: str
    training_regime: str
    seed: int
    condition_id: str
    task_score: float
    metric_name: str = "macro_f1_primary"

    def __post_init__(self) -> None:
        if self.dataset_id not in _DATASET_IDS:
            raise ValueError("dataset_id must be fashion, mmimdb, or n24news")
        _require_nonempty("model_id", self.model_id)
        _require_nonempty("training_regime", self.training_regime)
        _require_nonempty("metric_name", self.metric_name)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.condition_id not in _CATALOG_BY_ID:
            raise ValueError(f"unknown condition {self.condition_id!r}")
        object.__setattr__(self, "task_score", _require_score("task_score", self.task_score))


@dataclass(frozen=True, slots=True)
class RetentionRecord:
    dataset_id: str
    model_id: str
    training_regime: str
    seed: int
    metric_name: str
    condition_id: str
    family: str
    severity_rank: int | None
    raw_severity: int | float | None
    task_score: float
    clean_score: float
    retention: float


@dataclass(frozen=True, slots=True)
class DegradationPoint:
    condition_id: str
    severity_label: str
    severity_rank: int
    normalized_rank: float
    raw_severity: int | float | None
    task_score: float
    retention: float


@dataclass(frozen=True, slots=True)
class DegradationAUC:
    dataset_id: str
    model_id: str
    training_regime: str
    seed: int
    metric_name: str
    family: str
    points: tuple[DegradationPoint, ...]
    degradation_auc: float
    coordinate_contract: str = "severity_rank_normalized_with_clean_anchor"


@dataclass(frozen=True, slots=True)
class RobustnessSummary:
    dataset_id: str
    model_id: str
    training_regime: str
    seed: int
    metric_name: str
    condition_count: int
    condition_retentions: tuple[RetentionRecord, ...]
    mean_retention: float
    worst_retention: float
    worst_condition_ids: tuple[str, ...]
    family_degradation_aucs: tuple[DegradationAUC, ...]
    endpoint_hierarchy: tuple[str, str] = (
        "mean_retention_principal",
        "worst_retention_secondary",
    )


@dataclass(frozen=True, slots=True)
class EffectSummary:
    effect_name: str
    dataset_id: str
    model_id: str
    seed: int
    estimate: float
    practical_margin: float
    positive_point_estimate: bool
    reaches_practical_margin: bool
    condition_count: int
    condition_ids: tuple[str, ...]
    family_condition_counts: tuple[tuple[str, int], ...]
    affected_modality_condition_counts: tuple[tuple[str, int], ...]
    comparison_regimes: tuple[str, ...]
    inferential_claim: None = None


def compute_retention(condition_score: float, clean_score: float) -> float:
    """Return condition/clean for the same model, regime, seed and dataset."""

    condition = _require_score("condition_score", condition_score)
    if (
        isinstance(clean_score, bool)
        or not isinstance(clean_score, (int, float))
        or not math.isfinite(float(clean_score))
    ):
        raise ValueError("clean_score must be finite")
    clean = float(clean_score)
    if clean <= 0.0:
        raise ValueError("clean_score must be greater than zero")
    if clean > 1.0:
        raise ValueError("clean_score must be in [0, 1]")
    return condition / clean


def _context_key(row: ConditionMetric) -> tuple[str, str, str, int, str]:
    return (
        row.dataset_id,
        row.model_id,
        row.training_regime,
        row.seed,
        row.metric_name,
    )


def _validated_rows(rows: Iterable[ConditionMetric]) -> tuple[ConditionMetric, ...]:
    result = tuple(rows)
    if not result:
        raise ValueError("at least one condition metric is required")
    if any(not isinstance(row, ConditionMetric) for row in result):
        raise TypeError("rows must contain ConditionMetric instances")
    if any(_context_key(row) != _context_key(result[0]) for row in result[1:]):
        raise ValueError("all rows must share the same dataset/model/regime/seed/metric")
    condition_ids = tuple(row.condition_id for row in result)
    if len(set(condition_ids)) != len(condition_ids):
        raise ValueError("duplicate condition metric")
    return result


def _retention_record(
    row: ConditionMetric, clean: ConditionMetric
) -> RetentionRecord:
    condition = _CATALOG_BY_ID[row.condition_id]
    return RetentionRecord(
        dataset_id=row.dataset_id,
        model_id=row.model_id,
        training_regime=row.training_regime,
        seed=row.seed,
        metric_name=row.metric_name,
        condition_id=row.condition_id,
        family=condition.corruption_type,
        severity_rank=condition.severity_ordinal,
        raw_severity=condition.severity_value,
        task_score=row.task_score,
        clean_score=clean.task_score,
        retention=compute_retention(row.task_score, clean.task_score),
    )


def _trapezoid_auc(points: tuple[DegradationPoint, ...]) -> float:
    return sum(
        (right.normalized_rank - left.normalized_rank)
        * (left.retention + right.retention)
        / 2.0
        for left, right in zip(points, points[1:])
    )


def _ordered_counts(values: Iterable[str]) -> tuple[tuple[str, int], ...]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return tuple(counts.items())


def _condition_composition(
    condition_ids: tuple[str, ...],
) -> tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]]:
    definitions = tuple(_CATALOG_BY_ID[item] for item in condition_ids)
    return (
        _ordered_counts(item.corruption_type for item in definitions),
        _ordered_counts(item.affected_modality for item in definitions),
    )


def compute_degradation_auc(rows: Iterable[ConditionMetric]) -> DegradationAUC:
    """Compute one family-specific severity-rank-normalized Degradation AUC."""

    values = _validated_rows(rows)
    if values[0].condition_id != "clean":
        raise ValueError("Degradation AUC must begin with the clean anchor")
    corrupted = values[1:]
    if any(
        _CATALOG_BY_ID[row.condition_id].corruption_type not in _ORDERED_FAMILIES
        for row in corrupted
    ):
        raise ValueError("Degradation AUC requires one ordered graded family")
    families = {
        _CATALOG_BY_ID[row.condition_id].corruption_type for row in corrupted
    }
    if len(families) != 1:
        raise ValueError("Degradation AUC requires one corruption family")
    family = next(iter(families))
    expected = _FAMILY_CONDITION_IDS[family]
    supplied = tuple(row.condition_id for row in corrupted)
    if len(supplied) != 3 or set(supplied) != set(expected):
        raise ValueError("Degradation AUC requires complete mild/medium/severe input")
    if supplied != expected:
        raise ValueError("Degradation AUC requires canonical severity order")

    clean = values[0]
    points = [
        DegradationPoint(
            condition_id="clean",
            severity_label="clean",
            severity_rank=0,
            normalized_rank=0.0,
            raw_severity=None,
            task_score=clean.task_score,
            retention=compute_retention(clean.task_score, clean.task_score),
        )
    ]
    for row in corrupted:
        definition = _CATALOG_BY_ID[row.condition_id]
        if definition.severity_ordinal is None:
            raise RuntimeError("ordered condition lacks a frozen severity ordinal")
        points.append(
            DegradationPoint(
                condition_id=row.condition_id,
                severity_label=definition.severity,
                severity_rank=definition.severity_ordinal,
                normalized_rank=definition.severity_ordinal / 3.0,
                raw_severity=definition.severity_value,
                task_score=row.task_score,
                retention=compute_retention(row.task_score, clean.task_score),
            )
        )
    frozen_points = tuple(points)
    return DegradationAUC(
        dataset_id=clean.dataset_id,
        model_id=clean.model_id,
        training_regime=clean.training_regime,
        seed=clean.seed,
        metric_name=clean.metric_name,
        family=family,
        points=frozen_points,
        degradation_auc=_trapezoid_auc(frozen_points),
    )


def summarize_robustness(rows: Iterable[ConditionMetric]) -> RobustnessSummary:
    """Summarize the exact frozen 20-cell non-clean evaluation grid."""

    values = _validated_rows(rows)
    by_id = {row.condition_id: row for row in values}
    if len(values) != len(FROZEN_EVALUATION_CONDITION_IDS) or set(by_id) != set(
        FROZEN_EVALUATION_CONDITION_IDS
    ):
        raise ValueError("summary requires exactly the frozen 21-condition grid")
    clean = by_id["clean"]
    records = tuple(
        _retention_record(by_id[condition_id], clean)
        for condition_id in FROZEN_NON_CLEAN_CONDITION_IDS
    )
    mean_retention = sum(item.retention for item in records) / len(records)
    worst_retention = min(item.retention for item in records)
    worst_ids = tuple(
        item.condition_id
        for item in records
        if math.isclose(item.retention, worst_retention, rel_tol=0.0, abs_tol=1e-15)
    )
    aucs = tuple(
        compute_degradation_auc(
            (clean,) + tuple(by_id[item] for item in _FAMILY_CONDITION_IDS[family])
        )
        for family in _ORDERED_FAMILIES
    )
    return RobustnessSummary(
        dataset_id=clean.dataset_id,
        model_id=clean.model_id,
        training_regime=clean.training_regime,
        seed=clean.seed,
        metric_name=clean.metric_name,
        condition_count=len(records),
        condition_retentions=records,
        mean_retention=mean_retention,
        worst_retention=worst_retention,
        worst_condition_ids=worst_ids,
        family_degradation_aucs=aucs,
    )


def compute_h1_degradation_harm(
    rows: Iterable[ConditionMetric],
) -> EffectSummary:
    """Return H1 degradation harm D for the exact 17 asymmetric cells."""

    summary = summarize_robustness(rows)
    selected = tuple(
        item.retention
        for item in summary.condition_retentions
        if item.condition_id in H1_ASYMMETRIC_CONDITION_IDS
    )
    if len(selected) != 17:
        raise RuntimeError("H1 asymmetric cell contract is incomplete")
    estimate = 1.0 - sum(selected) / len(selected)
    margin = 0.05
    family_counts, modality_counts = _condition_composition(
        H1_ASYMMETRIC_CONDITION_IDS
    )
    return EffectSummary(
        effect_name="h1_degradation_harm",
        dataset_id=summary.dataset_id,
        model_id=summary.model_id,
        seed=summary.seed,
        estimate=estimate,
        practical_margin=margin,
        positive_point_estimate=estimate > 0.0,
        reaches_practical_margin=estimate >= margin,
        condition_count=len(selected),
        condition_ids=H1_ASYMMETRIC_CONDITION_IDS,
        family_condition_counts=family_counts,
        affected_modality_condition_counts=modality_counts,
        comparison_regimes=(summary.training_regime,),
    )


def compute_h1_mitigation(
    clean_trained_rows: Iterable[ConditionMetric],
    robust_mixed_rows: Iterable[ConditionMetric],
) -> EffectSummary:
    """Return the full-20-cell H1 robust-training mitigation point estimate."""

    clean = summarize_robustness(clean_trained_rows)
    robust = summarize_robustness(robust_mixed_rows)
    if clean.training_regime != "clean" or robust.training_regime != "robust_mixed_quality":
        raise ValueError("mitigation requires clean and robust_mixed_quality regimes")
    if (
        clean.dataset_id,
        clean.model_id,
        clean.seed,
        clean.metric_name,
    ) != (
        robust.dataset_id,
        robust.model_id,
        robust.seed,
        robust.metric_name,
    ):
        raise ValueError("mitigation rows must share the same dataset/model/seed/metric")
    estimate = robust.mean_retention - clean.mean_retention
    margin = 0.02
    family_counts, modality_counts = _condition_composition(
        FROZEN_NON_CLEAN_CONDITION_IDS
    )
    return EffectSummary(
        effect_name="h1_training_mitigation",
        dataset_id=clean.dataset_id,
        model_id=clean.model_id,
        seed=clean.seed,
        estimate=estimate,
        practical_margin=margin,
        positive_point_estimate=estimate > 0.0,
        reaches_practical_margin=estimate >= margin,
        condition_count=20,
        condition_ids=FROZEN_NON_CLEAN_CONDITION_IDS,
        family_condition_counts=family_counts,
        affected_modality_condition_counts=modality_counts,
        comparison_regimes=(clean.training_regime, robust.training_regime),
    )


__all__ = [
    "ConditionMetric",
    "DegradationAUC",
    "DegradationPoint",
    "EffectSummary",
    "FROZEN_EVALUATION_CONDITION_IDS",
    "FROZEN_NON_CLEAN_CONDITION_IDS",
    "H1_ASYMMETRIC_CONDITION_IDS",
    "RetentionRecord",
    "RobustnessSummary",
    "compute_degradation_auc",
    "compute_h1_degradation_harm",
    "compute_h1_mitigation",
    "compute_retention",
    "summarize_robustness",
]
