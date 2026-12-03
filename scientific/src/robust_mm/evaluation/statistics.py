"""Paired inference over five fitting seeds and within-family Holm adjustment."""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
from scipy import stats


def _finite_five(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (5,):
        raise ValueError("paired inference requires exactly five ordered differences")
    if not np.isfinite(array).all():
        raise ValueError("paired differences must be finite")
    return array


def paired_seed_inference(
    differences: Sequence[float], *, margin: float
) -> dict[str, object]:
    """Apply the frozen five-seed paired-t and exact-degeneracy rules."""

    values = _finite_five(differences)
    mean = float(np.mean(values, dtype=np.float64))
    sample_sd = float(np.std(values, ddof=1, dtype=np.float64))
    if sample_sd == 0.0:
        if mean > 0.0:
            t_statistic, raw_p = math.inf, 0.0
        elif mean < 0.0:
            t_statistic, raw_p = -math.inf, 1.0
        else:
            t_statistic, raw_p = 0.0, 1.0
        interval = [mean, mean]
        lower = mean
        degenerate = True
        status = "DEGENERATE"
    else:
        standard_error = sample_sd / math.sqrt(5.0)
        t_statistic = mean / standard_error
        two_sided_critical = float(stats.t.ppf(0.975, df=4))
        one_sided_critical = float(stats.t.ppf(0.95, df=4))
        interval = [
            float(mean - two_sided_critical * standard_error),
            float(mean + two_sided_critical * standard_error),
        ]
        lower = float(mean - one_sided_critical * standard_error)
        raw_p = float(stats.t.sf(t_statistic, df=4))
        degenerate = False
        status = "ORDINARY"
    return {
        "ordered_paired_differences": [float(value) for value in values],
        "mean_difference": mean,
        "sample_sd": sample_sd,
        "t_statistic": t_statistic,
        "two_sided_95_interval": interval,
        "one_sided_95_lower_bound": lower,
        "raw_one_sided_p": raw_p,
        "degenerate_zero_variance": degenerate,
        "ordinary_t_inference_status": status,
        "practical_margin": float(margin),
        "observed_effect_positive": mean > 0.0,
        "statistical_support_above_zero": lower > 0.0,
        "point_estimate_reaches_margin": mean >= float(margin),
        "evidence_beyond_margin": lower > float(margin),
    }


def holm_adjust(
    raw_p_values: Mapping[str, float], *, alpha: float = 0.05
) -> list[dict[str, object]]:
    """Return deterministic full-precision Holm step-down rows."""

    if not raw_p_values:
        raise ValueError("Holm family cannot be empty")
    checked: list[tuple[str, float]] = []
    for comparison_id, value in raw_p_values.items():
        p_value = float(value)
        if not math.isfinite(p_value) or not 0.0 <= p_value <= 1.0:
            raise ValueError(f"invalid raw p-value for {comparison_id}: {value}")
        checked.append((str(comparison_id), p_value))
    checked.sort(key=lambda item: (item[1], item[0]))
    family_size = len(checked)
    running = 0.0
    rows: list[dict[str, object]] = []
    still_rejecting = True
    for offset, (comparison_id, raw_p) in enumerate(checked):
        rank = offset + 1
        critical = float(alpha) / (family_size - offset)
        running = max(running, min(1.0, (family_size - offset) * raw_p))
        step_reject = still_rejecting and raw_p <= critical
        if not step_reject:
            still_rejecting = False
        rows.append(
            {
                "canonical_comparison_id": comparison_id,
                "rank": rank,
                "family_size": family_size,
                "raw_p": raw_p,
                "sorting_key": [raw_p, comparison_id],
                "critical_value": critical,
                "holm_adjusted_p": running,
                "reject_at_alpha_0_05": step_reject,
            }
        )
    return rows
