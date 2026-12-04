"""Packet 055A evaluation-only bridge.

The pure contract helpers in this module deliberately have no Torch/Pandas
imports.  The Colab production entry point imports scientific dependencies
only after governance, identity, and cache gates have passed.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


DATASETS = ("fashion", "mmimdb", "n24news")
SEEDS = (17, 23, 42)
LAMBDAS = (0.0, 0.01, 0.1, 0.3, 1.0)
SPLITS = ("validation", "test")
ROBUSTNESS_CONDITIONS = (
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
UTILISATION_CONDITIONS = (
    "clean",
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
    "prefix_retention_mild",
    "prefix_retention_medium",
    "prefix_retention_severe",
)
H3_SEVERE_CONDITIONS = (
    "gaussian_noise_severe",
    "gaussian_blur_severe",
    "jpeg_severe",
    "token_deletion_severe",
    "prefix_retention_severe",
)
UTILISATION_EPSILON = 1e-8
EQUIVALENCE_ATOL = 1e-6
EQUIVALENCE_RTOL = 1e-6


@dataclass(frozen=True)
class AlignmentContext:
    dataset: str
    seed: int
    alignment_lambda: float
    run_id: str
    config_path: str
    config_sha256: str
    checkpoint_path: str
    checkpoint_sha256: str
    validation_predictions_path: str
    validation_predictions_sha256: str
    test_predictions_path: str
    test_predictions_sha256: str
    threshold: float | None
    raw: Mapping[str, Any]

    @property
    def identity(self) -> tuple[str, int, float]:
        return (self.dataset, self.seed, self.alignment_lambda)

    @property
    def identity_string(self) -> str:
        return f"{self.dataset}::seed-{self.seed}::lambda-{self.alignment_lambda:g}"


def _require_sha256(value: object, label: str) -> str:
    result = str(value or "")
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise ValueError(f"{label} lacks an exact SHA-256 identity")
    return result


def _context_from_record(record: Mapping[str, Any]) -> AlignmentContext:
    if record.get("architecture") != "early_fusion" or record.get("training_regime") != "clean":
        raise ValueError("Packet 055A accepts only Packet 054 clean Early Fusion contexts")
    artifacts = record.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise ValueError("Packet 054 context lacks artifacts")
    checkpoint = artifacts.get("checkpoint_best")
    validation = artifacts.get("predictions_validation")
    test = artifacts.get("predictions_test")
    if not all(isinstance(item, Mapping) for item in (checkpoint, validation, test)):
        raise ValueError("Packet 054 context lacks required frozen evaluation artifacts")
    dataset = str(record.get("dataset"))
    seed = int(record.get("seed"))
    alignment_lambda = float(record.get("alignment_lambda"))
    early_stop = record.get("early_stop_state") or {}
    threshold = early_stop.get("selected_threshold")
    if dataset == "mmimdb" and threshold is None:
        raise ValueError("MM-IMDb Packet 054 context lacks its frozen threshold")
    if dataset != "mmimdb" and threshold is not None:
        raise ValueError("single-label Packet 054 context unexpectedly has a threshold")
    return AlignmentContext(
        dataset=dataset,
        seed=seed,
        alignment_lambda=alignment_lambda,
        run_id=str(record.get("run_id") or ""),
        config_path=str(record.get("config_path") or ""),
        config_sha256=_require_sha256(record.get("config_sha256"), "config"),
        checkpoint_path=str(checkpoint.get("path") or ""),
        checkpoint_sha256=_require_sha256(checkpoint.get("sha256"), "checkpoint"),
        validation_predictions_path=str(validation.get("path") or ""),
        validation_predictions_sha256=_require_sha256(validation.get("sha256"), "validation predictions"),
        test_predictions_path=str(test.get("path") or ""),
        test_predictions_sha256=_require_sha256(test.get("sha256"), "test predictions"),
        threshold=float(threshold) if threshold is not None else None,
        raw=record,
    )


def validate_context_roster(records: Sequence[Mapping[str, Any]]) -> tuple[AlignmentContext, ...]:
    contexts = tuple(_context_from_record(record) for record in records)
    identities = [context.identity for context in contexts]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate Packet 054 model identity")
    expected = {
        (dataset, seed, alignment_lambda)
        for dataset in DATASETS
        for seed in SEEDS
        for alignment_lambda in LAMBDAS
    }
    if set(identities) != expected or len(contexts) != 45:
        raise ValueError("Packet 055A source is not the exact 45-model matrix")
    return tuple(sorted(contexts, key=lambda context: context.identity))


def _nested_list(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, tuple):
        return [_nested_list(item) for item in value]
    if isinstance(value, list):
        return [_nested_list(item) for item in value]
    return value


def _flatten_floats(value: Any) -> list[float]:
    value = _nested_list(value)
    if isinstance(value, list):
        result: list[float] = []
        for item in value:
            result.extend(_flatten_floats(item))
        return result
    return [float(value)]


def compare_clean_inference(
    frozen: Mapping[str, Any], reproduced: Mapping[str, Any]
) -> dict[str, Any]:
    reasons: list[str] = []
    exact_fields = (
        "sample_ids",
        "targets",
        "predictions",
        "threshold",
        "primary_metric_name",
        "primary_metric",
    )
    for field in exact_fields:
        if _nested_list(frozen.get(field)) != _nested_list(reproduced.get(field)):
            reasons.append(f"{field}_mismatch")
    frozen_logits = _flatten_floats(frozen.get("logits", []))
    observed_logits = _flatten_floats(reproduced.get("logits", []))
    frozen_probabilities = _flatten_floats(frozen.get("probabilities", []))
    observed_probabilities = _flatten_floats(reproduced.get("probabilities", []))
    if len(frozen_logits) != len(observed_logits):
        reasons.append("logit_shape_mismatch")
    if len(frozen_probabilities) != len(observed_probabilities):
        reasons.append("probability_shape_mismatch")
    logit_differences = [abs(left - right) for left, right in zip(frozen_logits, observed_logits)]
    probability_differences = [
        abs(left - right)
        for left, right in zip(frozen_probabilities, observed_probabilities)
    ]
    if len(frozen_logits) == len(observed_logits) and any(
        not math.isclose(left, right, abs_tol=EQUIVALENCE_ATOL, rel_tol=EQUIVALENCE_RTOL)
        for left, right in zip(frozen_logits, observed_logits)
    ):
        reasons.append("logits_outside_tolerance")
    if len(frozen_probabilities) == len(observed_probabilities) and any(
        not math.isclose(left, right, abs_tol=EQUIVALENCE_ATOL, rel_tol=EQUIVALENCE_RTOL)
        for left, right in zip(frozen_probabilities, observed_probabilities)
    ):
        reasons.append("probabilities_outside_tolerance")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "atol": EQUIVALENCE_ATOL,
        "rtol": EQUIVALENCE_RTOL,
        "bitwise_logits": bool(frozen_logits == observed_logits),
        "bitwise_probabilities": bool(frozen_probabilities == observed_probabilities),
        "max_abs_logit_difference": max(logit_differences, default=0.0),
        "max_abs_probability_difference": max(probability_differences, default=0.0),
    }


def signed_utilisation(
    *, full: float, without_image: float, without_text: float
) -> dict[str, float]:
    c_image = float(full) - float(without_image)
    c_text = float(full) - float(without_text)
    utilization = abs(c_image - c_text) / (abs(c_image) + abs(c_text) + UTILISATION_EPSILON)
    return {"c_image": c_image, "c_text": c_text, "utilization_u": utilization}


def compute_h3_utilisation(values: Mapping[str, float]) -> dict[str, float]:
    missing = set(UTILISATION_CONDITIONS) - set(values)
    extra = set(values) - set(UTILISATION_CONDITIONS)
    if missing or extra:
        raise ValueError(f"utilisation condition roster differs: missing={sorted(missing)} extra={sorted(extra)}")
    clean = float(values["clean"])
    asymmetric = sum(float(values[name]) for name in H3_SEVERE_CONDITIONS) / len(H3_SEVERE_CONDITIONS)
    return {"u_clean": clean, "u_asymmetric": asymmetric, "delta_u": asymmetric - clean}


def audit_cell_coverage(
    model_identities: Sequence[str],
    robustness_rows: Sequence[Mapping[str, Any]],
    utilisation_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    model_set = set(model_identities)
    if len(model_identities) != 45 or len(model_set) != 45:
        raise ValueError("coverage audit requires exactly 45 unique models")
    expected_robustness = {
        (model_id, split, condition)
        for model_id in model_set
        for split in SPLITS
        for condition in ROBUSTNESS_CONDITIONS
    }
    expected_utilisation = {
        (model_id, split, condition)
        for model_id in model_set
        for split in SPLITS
        for condition in UTILISATION_CONDITIONS
    }

    def observed(rows: Sequence[Mapping[str, Any]]) -> list[tuple[str, str, str]]:
        if any(row.get("state") != "complete" for row in rows):
            raise ValueError("coverage contains an incomplete cell")
        return [
            (str(row.get("model_identity")), str(row.get("split")), str(row.get("condition")))
            for row in rows
        ]

    robustness_keys = observed(robustness_rows)
    utilisation_keys = observed(utilisation_rows)
    if len(robustness_keys) != len(set(robustness_keys)) or set(robustness_keys) != expected_robustness:
        raise ValueError("robustness coverage differs from the 1,890-cell contract")
    if len(utilisation_keys) != len(set(utilisation_keys)) or set(utilisation_keys) != expected_utilisation:
        raise ValueError("utilisation coverage differs from the 1,440-cell contract")
    return {
        "passed": True,
        "model_contexts": 45,
        "robustness_cells": len(robustness_keys),
        "utilisation_cells": len(utilisation_keys),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_files(paths: Iterable[Path]) -> dict[str, str]:
    result: dict[str, str] = {}
    for source in paths:
        path = Path(source).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        result[str(path)] = sha256_file(path)
    return result


def verify_snapshot(snapshot: Mapping[str, str]) -> None:
    for raw_path, expected in snapshot.items():
        path = Path(raw_path)
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"frozen upstream artifact mutated: {path}")
