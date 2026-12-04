"""Frozen task-metric contracts for the three thesis datasets.

This module owns metric computation only.  It does not infer label spaces from
predictions, tune on held-out test data, or alter any dataset artifact.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score


SplitName = Literal["train", "validation", "test"]

FASHION_LABEL_SPACE_IDENTITY = (
    "c1b66a2e6fa14732213acc31c8dcccaaadd43cfd58d5896764c801ce3e4bdf0c"
)
FASHION_VALIDATION_PRIMARY_LABELS = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
    34,
    35,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    44,
    45,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
    55,
    56,
    57,
    58,
    59,
    60,
    62,
    63,
    64,
    65,
    66,
    67,
    68,
    69,
    70,
    71,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    80,
    81,
    82,
    83,
    84,
    85,
    86,
    87,
    88,
    89,
    90,
    91,
    92,
    94,
    95,
    96,
    97,
    98,
    99,
    100,
    101,
    102,
    103,
    104,
    105,
    107,
    108,
    109,
    110,
    111,
    112,
    113,
    114,
    115,
    116,
    117,
    118,
    119,
    120,
    121,
    122,
    124,
    125,
    126,
    127,
    128,
    129,
    130,
    131,
    132,
    133,
    134,
    135,
    136,
    137,
    138,
    139,
    140,
    141,
)
FASHION_TEST_PRIMARY_LABELS = (
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    9,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
    34,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    44,
    45,
    47,
    48,
    50,
    51,
    52,
    53,
    55,
    56,
    57,
    58,
    59,
    60,
    62,
    63,
    64,
    65,
    66,
    68,
    69,
    70,
    72,
    73,
    74,
    77,
    78,
    80,
    81,
    82,
    83,
    84,
    85,
    87,
    88,
    89,
    90,
    91,
    92,
    94,
    96,
    97,
    98,
    99,
    100,
    101,
    102,
    103,
    104,
    105,
    107,
    108,
    109,
    110,
    111,
    112,
    113,
    114,
    115,
    116,
    117,
    118,
    119,
    120,
    122,
    124,
    126,
    127,
    128,
    129,
    131,
    132,
    133,
    134,
    135,
    136,
    137,
    138,
    139,
    140,
    141,
)

MMIMDB_MODELING_LABELS = (
    "Drama",
    "Comedy",
    "Romance",
    "Thriller",
    "Crime",
    "Action",
    "Adventure",
    "Horror",
    "Documentary",
    "Mystery",
    "Sci-Fi",
    "Fantasy",
    "Family",
    "Biography",
    "War",
    "History",
    "Music",
    "Animation",
    "Musical",
    "Western",
    "Sport",
    "Short",
    "Film-Noir",
)
# Canonical-JSON SHA-256 over the Packet 024 historical projection contract:
# ordered labels/raw indices, raw mapping identity, source commit and n_classes.
MMIMDB_MODELING_LABEL_SPACE_IDENTITY = (
    "400c1215146944d412fd5999f9b259788318dcdef3a462afdf6cc0dbbae024ec"
)

N24NEWS_LABELS = (
    "Art & Design",
    "Automobiles",
    "Books",
    "Dance",
    "Economy",
    "Education",
    "Fashion & Style",
    "Food",
    "Global Business",
    "Health",
    "Media",
    "Movies",
    "Music",
    "Opinion",
    "Real Estate",
    "Science",
    "Sports",
    "Style",
    "Technology",
    "Television",
    "Theater",
    "Travel",
    "Well",
    "Your Money",
)
N24NEWS_LABEL_SPACE_IDENTITY = (
    "e86a42f8f2a371a3f629ccc15d1e00732ab59821ce2af55b583d2ec836401ea8"
)


@dataclass(frozen=True, slots=True)
class PerClassMetric:
    """One class/label metric row."""

    label_index: int
    label: int | str
    f1: float
    ground_truth_support: int
    prediction_support: int
    average_precision: float | None = None

    def to_row(self) -> dict[str, int | str | float | None]:
        return {
            "label_index": self.label_index,
            "label": self.label,
            "f1": self.f1,
            "ground_truth_support": self.ground_truth_support,
            "prediction_support": self.prediction_support,
            "average_precision": self.average_precision,
        }


@dataclass(frozen=True, slots=True)
class PerSamplePrediction:
    """One tabular-friendly prediction row without any model-selection state."""

    sample_id: str
    dataset_id: str
    task_kind: Literal["multiclass", "multilabel"]
    split: SplitName
    label_space_identity: str
    logits: tuple[float, ...]
    probabilities: tuple[float, ...]
    prediction: int | tuple[int, ...]
    target: int | tuple[int, ...]

    def to_row(self) -> dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "dataset_id": self.dataset_id,
            "task_kind": self.task_kind,
            "split": self.split,
            "label_space_identity": self.label_space_identity,
            "logits": list(self.logits),
            "probabilities": list(self.probabilities),
            "prediction": (
                list(self.prediction)
                if isinstance(self.prediction, tuple)
                else self.prediction
            ),
            "target": list(self.target) if isinstance(self.target, tuple) else self.target,
        }


@dataclass(frozen=True, slots=True)
class TaskMetricResult:
    """Immutable metric output with rows suitable for JSON/Parquet conversion."""

    dataset_id: str
    task_kind: Literal["multiclass", "multilabel"]
    split: SplitName
    label_space_identity: str
    label_order: tuple[int | str, ...]
    primary_metric_name: str
    primary_label_indices: tuple[int, ...]
    metrics: Mapping[str, float]
    per_class: tuple[PerClassMetric, ...]
    per_sample: tuple[PerSamplePrediction, ...]
    threshold: float | None = None

    def sample_rows(self) -> list[dict[str, object]]:
        return [row.to_row() for row in self.per_sample]

    def class_rows(self) -> list[dict[str, int | str | float | None]]:
        return [row.to_row() for row in self.per_class]


@dataclass(frozen=True, slots=True)
class ThresholdTraceRow:
    threshold: float
    macro_f1: float
    micro_f1: float


@dataclass(frozen=True, slots=True)
class MultilabelThresholdSelection:
    threshold: float
    validation_macro_f1: float
    label_space_identity: str
    label_order: tuple[str, ...]
    validation_trace: tuple[ThresholdTraceRow, ...]


def _as_numpy(value: object, *, name: str) -> np.ndarray:
    candidate = value
    if hasattr(candidate, "detach"):
        candidate = candidate.detach()
    if hasattr(candidate, "cpu"):
        candidate = candidate.cpu()
    if hasattr(candidate, "numpy"):
        candidate = candidate.numpy()
    try:
        array = np.asarray(candidate)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be an array-like numeric value") from error
    if array.dtype.kind not in "biuf":
        raise TypeError(f"{name} must contain numeric values")
    return array


def _validate_split(split: str) -> SplitName:
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be one of: train, validation, test")
    return split  # type: ignore[return-value]


def _validate_sample_ids(sample_ids: Sequence[str], sample_count: int) -> tuple[str, ...]:
    if isinstance(sample_ids, (str, bytes)):
        raise ValueError("sample_ids must be an ordered sequence of stable strings")
    ids = tuple(sample_ids)
    if len(ids) != sample_count:
        raise ValueError("sample_ids length must equal the number of prediction rows")
    if any(not isinstance(value, str) or not value for value in ids):
        raise ValueError("sample_ids must contain only non-empty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("sample_ids must be unique within one metric result")
    return ids


def _validate_logits(logits: object, *, width: int) -> np.ndarray:
    array = _as_numpy(logits, name="logits")
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(f"logits must have shape [N, {width}]")
    if array.shape[0] == 0:
        raise ValueError("logits must contain at least one sample")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("logits must contain only finite values")
    return array


def _validate_multiclass_targets(
    targets: object, *, sample_count: int, class_count: int
) -> np.ndarray:
    array = _as_numpy(targets, name="targets")
    if array.ndim != 1 or array.shape[0] != sample_count:
        raise ValueError("multiclass targets must have shape [N]")
    if array.dtype.kind == "b" or array.dtype.kind not in "iu":
        raise ValueError("multiclass targets must be non-Boolean integer class indices")
    array = array.astype(np.int64, copy=False)
    if np.any(array < 0) or np.any(array >= class_count):
        raise ValueError(
            f"multiclass targets must be integer class indices in [0, {class_count - 1}]"
        )
    return array


def _validate_multilabel_targets(
    targets: object, *, sample_count: int, width: int
) -> np.ndarray:
    array = _as_numpy(targets, name="targets")
    if array.ndim != 2 or array.shape != (sample_count, width):
        raise ValueError(f"multilabel targets must have shape [N, {width}]")
    if not np.isin(array, (0, 1)).all():
        raise ValueError("multilabel ground-truth values must be strictly binary 0/1")
    return array.astype(np.int8, copy=False)


def _validate_mmimdb_identity(label_space_identity: str) -> None:
    if label_space_identity != MMIMDB_MODELING_LABEL_SPACE_IDENTITY:
        raise ValueError(
            "MM-IMDb label-space identity/order must match the frozen 23-label "
            "historical modelling projection"
        )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / np.sum(exponentiated, axis=1, keepdims=True)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    result = np.empty_like(logits, dtype=np.float64)
    positive = logits >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exp_logits = np.exp(logits[~positive])
    result[~positive] = exp_logits / (1.0 + exp_logits)
    return result


def _multiclass_result(
    *,
    dataset_id: str,
    logits: object,
    targets: object,
    sample_ids: Sequence[str],
    split: str,
    class_count: int,
    label_space_identity: str,
    label_order: tuple[int | str, ...],
    primary_labels: tuple[int, ...],
) -> TaskMetricResult:
    split_name = _validate_split(split)
    logits_array = _validate_logits(logits, width=class_count)
    targets_array = _validate_multiclass_targets(
        targets, sample_count=logits_array.shape[0], class_count=class_count
    )
    ids = _validate_sample_ids(sample_ids, logits_array.shape[0])
    probabilities = _softmax(logits_array)
    predictions = np.argmax(logits_array, axis=1).astype(np.int64)
    all_labels = tuple(range(class_count))

    per_class_f1 = f1_score(
        targets_array,
        predictions,
        labels=list(all_labels),
        average=None,
        zero_division=0,
    )
    ground_truth_support = np.bincount(targets_array, minlength=class_count)
    prediction_support = np.bincount(predictions, minlength=class_count)
    per_class = tuple(
        PerClassMetric(
            label_index=index,
            label=label_order[index],
            f1=float(per_class_f1[index]),
            ground_truth_support=int(ground_truth_support[index]),
            prediction_support=int(prediction_support[index]),
        )
        for index in all_labels
    )
    per_sample = tuple(
        PerSamplePrediction(
            sample_id=ids[index],
            dataset_id=dataset_id,
            task_kind="multiclass",
            split=split_name,
            label_space_identity=label_space_identity,
            logits=tuple(float(value) for value in logits_array[index]),
            probabilities=tuple(float(value) for value in probabilities[index]),
            prediction=int(predictions[index]),
            target=int(targets_array[index]),
        )
        for index in range(logits_array.shape[0])
    )
    metrics = MappingProxyType(
        {
            "macro_f1_primary": float(
                f1_score(
                    targets_array,
                    predictions,
                    labels=list(primary_labels),
                    average="macro",
                    zero_division=0,
                )
            ),
            "accuracy": float(accuracy_score(targets_array, predictions)),
        }
    )
    return TaskMetricResult(
        dataset_id=dataset_id,
        task_kind="multiclass",
        split=split_name,
        label_space_identity=label_space_identity,
        label_order=label_order,
        primary_metric_name="macro_f1_primary",
        primary_label_indices=primary_labels,
        metrics=metrics,
        per_class=per_class,
        per_sample=per_sample,
    )


def evaluate_fashion(
    logits: object,
    targets: object,
    *,
    sample_ids: Sequence[str],
    split: str,
    threshold: float | None = None,
) -> TaskMetricResult:
    """Evaluate the immutable 142-output Fashion multiclass contract."""

    if threshold is not None:
        raise ValueError("Fashion is multiclass and rejects multilabel thresholding")
    split_name = _validate_split(split)
    if split_name == "validation":
        primary_labels = FASHION_VALIDATION_PRIMARY_LABELS
    elif split_name == "test":
        primary_labels = FASHION_TEST_PRIMARY_LABELS
    else:
        primary_labels = tuple(range(142))
    result = _multiclass_result(
        dataset_id="fashion",
        logits=logits,
        targets=targets,
        sample_ids=sample_ids,
        split=split_name,
        class_count=142,
        label_space_identity=FASHION_LABEL_SPACE_IDENTITY,
        label_order=tuple(range(142)),
        primary_labels=primary_labels,
    )
    metrics = dict(result.metrics)
    metrics["macro_f1_fixed_142"] = float(
        np.mean([row.f1 for row in result.per_class])
    )
    return TaskMetricResult(
        dataset_id=result.dataset_id,
        task_kind=result.task_kind,
        split=result.split,
        label_space_identity=result.label_space_identity,
        label_order=result.label_order,
        primary_metric_name=result.primary_metric_name,
        primary_label_indices=result.primary_label_indices,
        metrics=MappingProxyType(metrics),
        per_class=result.per_class,
        per_sample=result.per_sample,
    )


def evaluate_n24news(
    logits: object,
    targets: object,
    *,
    sample_ids: Sequence[str],
    split: str,
    threshold: float | None = None,
) -> TaskMetricResult:
    """Evaluate the D3-007 24-class N24News multiclass contract."""

    if threshold is not None:
        raise ValueError("N24News is multiclass and rejects multilabel thresholding")
    return _multiclass_result(
        dataset_id="n24news",
        logits=logits,
        targets=targets,
        sample_ids=sample_ids,
        split=split,
        class_count=24,
        label_space_identity=N24NEWS_LABEL_SPACE_IDENTITY,
        label_order=N24NEWS_LABELS,
        primary_labels=tuple(range(24)),
    )


def _validate_threshold(threshold: object, *, name: str) -> float:
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite numeric value in [0, 1]")
    value = float(threshold)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite numeric value in [0, 1]")
    return value


def select_global_multilabel_threshold(
    y_true_val: object,
    logits_val: object,
    grid: Sequence[float],
    *,
    split: str,
    label_space_identity: str,
) -> MultilabelThresholdSelection:
    """Select one MM-IMDb threshold from validation data only.

    The highest validation Macro-F1 wins. Exact ties retain the earliest value
    in the caller's predeclared grid, so this function never searches an
    additional tie-break criterion.
    """

    if split != "validation":
        raise ValueError("MM-IMDb threshold selection is validation-only")
    _validate_mmimdb_identity(label_space_identity)
    logits_array = _validate_logits(logits_val, width=23)
    targets_array = _validate_multilabel_targets(
        y_true_val, sample_count=logits_array.shape[0], width=23
    )
    if isinstance(grid, (str, bytes)):
        raise ValueError("threshold grid must be a non-empty numeric sequence")
    thresholds = tuple(
        _validate_threshold(value, name="threshold grid value") for value in grid
    )
    if not thresholds:
        raise ValueError("threshold grid must be non-empty")
    if len(set(thresholds)) != len(thresholds):
        raise ValueError("threshold grid values must be unique")

    probabilities = _sigmoid(logits_array)
    trace: list[ThresholdTraceRow] = []
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(np.int8)
        trace.append(
            ThresholdTraceRow(
                threshold=threshold,
                macro_f1=float(
                    f1_score(
                        targets_array,
                        predictions,
                        average="macro",
                        zero_division=0,
                    )
                ),
                micro_f1=float(
                    f1_score(
                        targets_array,
                        predictions,
                        average="micro",
                        zero_division=0,
                    )
                ),
            )
        )
    best_index = max(range(len(trace)), key=lambda index: trace[index].macro_f1)
    selected = trace[best_index]
    return MultilabelThresholdSelection(
        threshold=selected.threshold,
        validation_macro_f1=selected.macro_f1,
        label_space_identity=MMIMDB_MODELING_LABEL_SPACE_IDENTITY,
        label_order=MMIMDB_MODELING_LABELS,
        validation_trace=tuple(trace),
    )


def evaluate_mmimdb(
    logits: object,
    targets: object,
    *,
    sample_ids: Sequence[str],
    split: str,
    label_space_identity: str,
    threshold: float | None,
) -> TaskMetricResult:
    """Evaluate MM-IMDb only in its frozen 23-label modelling space."""

    _validate_mmimdb_identity(label_space_identity)
    if threshold is None:
        raise ValueError("MM-IMDb evaluation requires an explicit frozen threshold")
    threshold_value = _validate_threshold(threshold, name="threshold")
    split_name = _validate_split(split)
    logits_array = _validate_logits(logits, width=23)
    targets_array = _validate_multilabel_targets(
        targets, sample_count=logits_array.shape[0], width=23
    )
    ids = _validate_sample_ids(sample_ids, logits_array.shape[0])
    probabilities = _sigmoid(logits_array)
    predictions = (probabilities >= threshold_value).astype(np.int8)

    f1_values = f1_score(
        targets_array,
        predictions,
        average=None,
        zero_division=0,
    )
    ground_truth_support = np.sum(targets_array, axis=0)
    prediction_support = np.sum(predictions, axis=0)
    average_precision_values = np.array(
        [
            float(average_precision_score(targets_array[:, index], probabilities[:, index]))
            if ground_truth_support[index] > 0
            else 0.0
            for index in range(23)
        ],
        dtype=np.float64,
    )
    per_class = tuple(
        PerClassMetric(
            label_index=index,
            label=MMIMDB_MODELING_LABELS[index],
            f1=float(f1_values[index]),
            ground_truth_support=int(ground_truth_support[index]),
            prediction_support=int(prediction_support[index]),
            average_precision=float(average_precision_values[index]),
        )
        for index in range(23)
    )
    per_sample = tuple(
        PerSamplePrediction(
            sample_id=ids[index],
            dataset_id="mmimdb",
            task_kind="multilabel",
            split=split_name,
            label_space_identity=MMIMDB_MODELING_LABEL_SPACE_IDENTITY,
            logits=tuple(float(value) for value in logits_array[index]),
            probabilities=tuple(float(value) for value in probabilities[index]),
            prediction=tuple(int(value) for value in predictions[index]),
            target=tuple(int(value) for value in targets_array[index]),
        )
        for index in range(logits_array.shape[0])
    )
    metrics = MappingProxyType(
        {
            "macro_f1_primary": float(
                f1_score(
                    targets_array,
                    predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "micro_f1": float(
                f1_score(
                    targets_array,
                    predictions,
                    average="micro",
                    zero_division=0,
                )
            ),
            "map_auprc": float(np.mean(average_precision_values)),
        }
    )
    return TaskMetricResult(
        dataset_id="mmimdb",
        task_kind="multilabel",
        split=split_name,
        label_space_identity=MMIMDB_MODELING_LABEL_SPACE_IDENTITY,
        label_order=MMIMDB_MODELING_LABELS,
        primary_metric_name="macro_f1_primary",
        primary_label_indices=tuple(range(23)),
        metrics=metrics,
        per_class=per_class,
        per_sample=per_sample,
        threshold=threshold_value,
    )


__all__ = [
    "FASHION_LABEL_SPACE_IDENTITY",
    "FASHION_TEST_PRIMARY_LABELS",
    "FASHION_VALIDATION_PRIMARY_LABELS",
    "MMIMDB_MODELING_LABELS",
    "MMIMDB_MODELING_LABEL_SPACE_IDENTITY",
    "N24NEWS_LABELS",
    "N24NEWS_LABEL_SPACE_IDENTITY",
    "MultilabelThresholdSelection",
    "PerClassMetric",
    "PerSamplePrediction",
    "TaskMetricResult",
    "ThresholdTraceRow",
    "evaluate_fashion",
    "evaluate_mmimdb",
    "evaluate_n24news",
    "select_global_multilabel_threshold",
]
