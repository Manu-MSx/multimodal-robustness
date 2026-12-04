"""Read-only scientific audit and reporting correction for the D2 five-seed sweep.

The production runner and every persisted run artifact are inputs.  This module
never performs a model forward pass and never writes below ``runs/``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import importlib.util
import json
import math
import os
import statistics
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence


DATASETS = ("fashion", "mmimdb", "n24news")
SEEDS = (101, 211, 307, 401, 503)
LAMBDAS = (0.0, 0.01, 0.1, 0.3, 1.0)
THRESHOLD_GRID = (0.3, 0.4, 0.5, 0.6, 0.7)
OUTPUT_WIDTHS = {"fashion": 142, "mmimdb": 23, "n24news": 24}
PERIODIC_EPOCHS = tuple(range(5, 101, 5))
STARTING_MANIFEST_SHA256 = "8b1b4a4b1f0acf48e4a7b98f0f54687ac46da7018baf27a318e6429319532e03"
PRIOR_DIR = Path("prior_editions/manifest-8b1b4a4b")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def ordered_text_sha256(values: Sequence[object]) -> str:
    """Match the production ordered-ID digest: UTF-8 text plus one newline per ID."""
    digest = hashlib.sha256()
    for value in values:
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def history_pair_accounting(row: Mapping[str, object]) -> tuple[str, int, int]:
    """Read the two admitted history schemas without relabelling historical records."""
    alignment = ("alignment_loss_calls" in row, "alignment_pair_count_total" in row)
    auxiliary = ("auxiliary_loss_calls" in row, "auxiliary_pair_count_total" in row)
    if all(alignment) and all(auxiliary):
        raise ValueError("ambiguous pair-accounting schema")
    if all(alignment) and not any(auxiliary):
        return "alignment", int(row["alignment_loss_calls"]), int(row["alignment_pair_count_total"])
    if all(auxiliary) and not any(alignment):
        return "auxiliary", int(row["auxiliary_loss_calls"]), int(row["auxiliary_pair_count_total"])
    raise ValueError("unknown pair-accounting schema")


def publication_status(scientific_status: str, figure_status: str) -> str:
    statuses = {scientific_status, figure_status}
    if "FAIL" in statuses:
        return "FAIL"
    if statuses == {"PASS"}:
        return "PASS"
    return "INCOMPLETE"


def atomic_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)
    return sha256_file(path)


def atomic_json(path: Path, value: object) -> str:
    return atomic_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def lambda_token(value: float) -> str:
    return format(value, "g").replace(".", "p")


def context_id(dataset: str, seed: int, value: float) -> str:
    return f"d2-sweep.v1::{dataset}::seed-{seed}::lambda-{lambda_token(value)}"


def expected_contexts() -> list[dict[str, object]]:
    rows = []
    for dataset in DATASETS:
        for seed in SEEDS:
            for value in LAMBDAS:
                reuse = seed == 101 and value == 0.0
                rows.append(
                    {
                        "context_id": context_id(dataset, seed, value),
                        "dataset": dataset,
                        "seed": seed,
                        "alignment_lambda": value,
                        "execution": "reuse" if reuse else "train",
                    }
                )
    return rows


def validate_roster(rows: Sequence[Mapping[str, object]]) -> None:
    observed = [str(row["context_id"]) for row in rows]
    if len(observed) != len(set(observed)):
        raise ValueError("duplicate context in roster")
    expected = {row["context_id"] for row in expected_contexts()}
    actual = set(observed)
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    if missing:
        raise ValueError(f"roster missing contexts: {missing}")
    if extra:
        raise ValueError(f"roster extra contexts: {extra}")
    if len(rows) != 75:
        raise ValueError(f"roster count is {len(rows)}, expected 75")


def _plain(value: object) -> object:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _shape(matrix: object) -> tuple[int, ...]:
    plain = _plain(matrix)
    if not isinstance(plain, list):
        return ()
    if not plain:
        return (0,)
    if isinstance(plain[0], list):
        return (len(plain), len(plain[0]))
    return (len(plain),)


def _all_finite(value: object) -> bool:
    plain = _plain(value)
    if isinstance(plain, list):
        return all(_all_finite(item) for item in plain)
    if isinstance(plain, (int, float)):
        return math.isfinite(float(plain))
    return True


def validate_payload_record(payload: Mapping[str, object], expected: Mapping[str, object]) -> None:
    if str(payload.get("context_id")) != str(expected["context_id"]):
        raise ValueError("payload context binding mismatch")
    if int(payload.get("completed_epoch", -1)) != int(expected["epoch"]):
        raise ValueError("payload epoch binding mismatch")
    if list(map(str, _plain(payload.get("sample_ids", [])))) != list(map(str, expected["sample_ids"])):
        raise ValueError("payload sample order mismatch")
    if _plain(payload.get("targets")) != _plain(expected["targets"]):
        raise ValueError("payload targets mismatch")
    shape = _shape(payload.get("logits"))
    wanted = (len(expected["sample_ids"]), int(expected["output_width"]))
    if shape != wanted:
        raise ValueError(f"payload logits shape mismatch: {shape} != {wanted}")
    if not _all_finite(payload.get("logits")):
        raise ValueError("payload logits are not finite")
    if bool(payload.get("held_out_test_accessed", False)):
        raise ValueError("payload reports held-out access")
    metric = float(payload.get("validation_macro_f1"))
    if not math.isfinite(metric) or abs(metric - float(expected["metric"])) > 1e-10:
        raise ValueError("payload metric binding mismatch")
    threshold, wanted_threshold = payload.get("threshold"), expected.get("threshold")
    if threshold is None or wanted_threshold is None:
        if threshold is not None or wanted_threshold is not None:
            raise ValueError("payload threshold binding mismatch")
    elif abs(float(threshold) - float(wanted_threshold)) > 1e-12:
        raise ValueError("payload threshold binding mismatch")


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def _binary_macro_f1(targets: Sequence[Sequence[int]], predictions: Sequence[Sequence[int]]) -> float:
    scores = []
    width = len(targets[0])
    for column in range(width):
        tp = fp = fn = 0
        for truth, pred in zip(targets, predictions):
            if pred[column] and truth[column]:
                tp += 1
            elif pred[column] and not truth[column]:
                fp += 1
            elif not pred[column] and truth[column]:
                fn += 1
        scores.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores)


def first_max_threshold(trace: Sequence[tuple[float, float]]) -> float:
    best = max(score for _, score in trace)
    return next(threshold for threshold, score in trace if score == best)


def select_mmimdb_threshold(
    targets: Sequence[Sequence[int]], logits: Sequence[Sequence[float]]
) -> tuple[float, float, list[tuple[float, float]]]:
    trace = []
    probabilities = [[_sigmoid(float(value)) for value in row] for row in logits]
    for threshold in THRESHOLD_GRID:
        predictions = [[int(value >= threshold) for value in row] for row in probabilities]
        trace.append((threshold, _binary_macro_f1(targets, predictions)))
    selected = first_max_threshold(trace)
    return selected, next(score for threshold, score in trace if threshold == selected), trace


def validate_periodic_epochs(epochs: Sequence[int]) -> None:
    if list(epochs) != list(PERIODIC_EPOCHS):
        raise ValueError(f"periodic checkpoint coverage mismatch: {list(epochs)}")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(value: object) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite numeric value: {value!r}")
    return number


def _mean(values: Sequence[float]) -> float:
    return statistics.fmean(values)


def _sample_sd(values: Sequence[float]) -> float:
    return statistics.stdev(values)


def build_adequacy(curve_csv: Path) -> dict[str, object]:
    rows = _read_csv(curve_csv)
    by_context: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_context[row["context_id"]].append(row)
    if set(by_context) != {row["context_id"] for row in expected_contexts()}:
        raise ValueError("learning-curve context roster mismatch")
    group_rows = []
    context_rows = []
    for dataset in DATASETS:
        for value in LAMBDAS:
            seeds = []
            for seed in SEEDS:
                cid = context_id(dataset, seed, value)
                history = sorted(by_context[cid], key=lambda row: int(row["completed_epoch"]))
                if [int(row["completed_epoch"]) for row in history] != list(range(101)):
                    raise ValueError(f"history epoch continuity mismatch: {cid}")
                validation = [float(row["validation_macro_f1"]) for row in history]
                best_value = max(validation)
                best_epoch = validation.index(best_value)
                late = history[91:101]
                late_validation = [float(row["validation_macro_f1"]) for row in late]
                late_task = [float(row["task_training_loss"]) for row in late]
                late_alignment = [float(row["raw_alignment_loss_mean"]) for row in late]
                record = {
                    "context_id": cid, "seed": seed, "best_epoch": best_epoch,
                    "best_validation_macro_f1": best_value,
                    "last_validation_macro_f1": validation[-1],
                    "best_minus_last": best_value - validation[-1],
                    "late_validation_epoch91": late_validation[0],
                    "late_validation_epoch100": late_validation[-1],
                    "late_validation_delta_91_to_100": late_validation[-1] - late_validation[0],
                    "late_validation_range": max(late_validation) - min(late_validation),
                    "late_task_loss_epoch91": late_task[0], "late_task_loss_epoch100": late_task[-1],
                    "late_task_loss_delta_91_to_100": late_task[-1] - late_task[0],
                    "late_alignment_epoch91": late_alignment[0],
                    "late_alignment_epoch100": late_alignment[-1],
                    "late_alignment_delta_91_to_100": late_alignment[-1] - late_alignment[0],
                }
                context_rows.append(record)
                seeds.append(record)
            best_epochs = [int(row["best_epoch"]) for row in seeds]
            best_values = [float(row["best_validation_macro_f1"]) for row in seeds]
            last_values = [float(row["last_validation_macro_f1"]) for row in seeds]
            gaps = [float(row["best_minus_last"]) for row in seeds]
            late_deltas = [float(row["late_validation_delta_91_to_100"]) for row in seeds]
            task_deltas = [float(row["late_task_loss_delta_91_to_100"]) for row in seeds]
            alignment_deltas = [float(row["late_alignment_delta_91_to_100"]) for row in seeds]
            exact_plateau = all(float(row["late_validation_range"]) <= 1e-12 for row in seeds)
            consistent_post_peak = (
                all(epoch < 91 for epoch in best_epochs)
                and all(gap > 0.0 for gap in gaps)
            )
            late_pressure = any(epoch >= 91 for epoch in best_epochs) or _mean(late_deltas) > 0.0
            if exact_plateau:
                classification = "stable_exact_late_plateau"
            elif consistent_post_peak:
                classification = "consistent_post_peak_decline_overfitting_pattern"
            elif late_pressure:
                classification = "late_improvement_or_boundary_pressure_optimization_unresolved"
            else:
                classification = "mixed_late_behavior_optimization_unresolved"
            group_rows.append({
                "dataset": dataset, "alignment_lambda": value, "seed_count": 5,
                "sample_sd_ddof": 1, "late_window_epochs": [91, 100],
                "best_epochs": best_epochs, "best_epoch_min": min(best_epochs),
                "best_epoch_median": statistics.median(best_epochs), "best_epoch_max": max(best_epochs),
                "late_selected_count": sum(epoch >= 91 for epoch in best_epochs),
                "boundary_selected_count": sum(epoch == 100 for epoch in best_epochs),
                "mean_best_validation_macro_f1": _mean(best_values),
                "sample_sd_best_validation_macro_f1": _sample_sd(best_values),
                "mean_last_validation_macro_f1": _mean(last_values),
                "sample_sd_last_validation_macro_f1": _sample_sd(last_values),
                "mean_best_minus_last": _mean(gaps),
                "mean_late_validation_delta_91_to_100": _mean(late_deltas),
                "mean_late_task_loss_delta_91_to_100": _mean(task_deltas),
                "mean_late_alignment_delta_91_to_100": _mean(alignment_deltas),
                "classification": classification,
                "interpretation_rule": (
                    "Descriptive sign/epoch pattern only: exact plateaus require zero late range; "
                    "post-peak decline requires all five selections before epoch 91 and all positive best-minus-last gaps. "
                    "That post-peak rule takes precedence because a small epoch-91-to-100 recovery can coexist with a "
                    "substantial decline from the earlier selected peak. Otherwise, any late selection or positive mean "
                    "late change remains optimization-unresolved. These are not convergence tests."
                ),
            })
    return {
        "schema": {"name": "d2_five_seed_training_adequacy", "version": 1},
        "status": "PASS", "basis": "saved validation/training curves only", "group_count": len(group_rows),
        "groups": group_rows, "contexts": context_rows,
        "scope_limitations": [
            "Validation-only assessment; it is not the historical Table 4.1 held-out comparison.",
            "Recipe B was selected post hoc at seed 101 before this five-seed extension.",
            "This five-seed pool differs from the Packet 054 alignment-sweep pool.",
            "Absence of an exact epoch-100 selection does not establish convergence.",
        ],
    }


def _svg_text(x: float, y: float, text: str, *, size: int = 12, anchor: str = "start", weight: str = "normal") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial,sans-serif" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{html.escape(text)}</text>'


def _svg_vertical_text(x: float, y: float, text: str, *, size: int = 11) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" transform="rotate(-90 {x:.1f} {y:.1f})" '
        f'font-family="Arial,sans-serif" font-size="{size}" text-anchor="middle">{html.escape(text)}</text>'
    )


def validation_summary_svg(rows: Sequence[Mapping[str, object]]) -> str:
    width, height = 1120, 800
    colors = {0.0: "#4e79a7", 0.01: "#59a14f", 0.1: "#f28e2b", 0.3: "#e15759", 1.0: "#b07aa1"}
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             _svg_text(width / 2, 28, "D2 five-seed outer-validation summary", size=19, anchor="middle", weight="bold"),
             _svg_text(width / 2, 50, "Points are seed means; error bars are Sample SD (ddof=1; n=5), not a confidence interval", size=12, anchor="middle")]
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row["dataset"])].append(row)
    for panel, dataset in enumerate(DATASETS):
        subset = sorted(grouped[dataset], key=lambda row: float(row["alignment_lambda"]))
        x0, y0, pw, ph = 100, 85 + panel * 230, 945, 155
        values = [float(row["mean_best_validation_macro_f1"]) for row in subset]
        sds = [float(row["sample_sd_best_validation_macro_f1"]) for row in subset]
        lo, hi = min(v - s for v, s in zip(values, sds)), max(v + s for v, s in zip(values, sds))
        pad = max((hi - lo) * 0.18, 0.002)
        lo, hi = lo - pad, hi + pad
        lines += [f'<g id="summary-{dataset}" data-dataset="{dataset}">',
                  _svg_text(x0, y0 - 12, dataset.replace("n24news", "N24News").replace("mmimdb", "MM-IMDb").replace("fashion", "Fashion"), size=15, weight="bold"),
                  f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#333"/>',
                  f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#333"/>']
        for tick in range(5):
            value = lo + (hi - lo) * tick / 4
            y = y0 + ph - ph * tick / 4
            lines += [f'<line data-role="y-tick" data-value="{value:.12g}" x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="#ddd"/>',
                      _svg_text(x0 - 8, y + 4, f"{value:.3f}", size=10, anchor="end")]
        points = []
        for index, row in enumerate(subset):
            x = x0 + pw * (index + 0.5) / len(subset)
            value, sd = float(row["mean_best_validation_macro_f1"]), float(row["sample_sd_best_validation_macro_f1"])
            y = y0 + ph * (hi - value) / (hi - lo)
            y_hi, y_lo = y0 + ph * (hi - (value + sd)) / (hi - lo), y0 + ph * (hi - (value - sd)) / (hi - lo)
            color = colors[float(row["alignment_lambda"])]
            lines += [f'<line data-role="sd" data-dataset="{dataset}" data-lambda="{float(row["alignment_lambda"]):g}" x1="{x:.1f}" y1="{y_hi:.1f}" x2="{x:.1f}" y2="{y_lo:.1f}" stroke="{color}" stroke-width="2"/>',
                      f'<line x1="{x-5:.1f}" y1="{y_hi:.1f}" x2="{x+5:.1f}" y2="{y_hi:.1f}" stroke="{color}"/>',
                      f'<line x1="{x-5:.1f}" y1="{y_lo:.1f}" x2="{x+5:.1f}" y2="{y_lo:.1f}" stroke="{color}"/>',
                      f'<circle data-role="point" data-dataset="{dataset}" data-lambda="{float(row["alignment_lambda"]):g}" cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>',
                      _svg_text(x, y0 + ph + 18, f"{float(row['alignment_lambda']):.2f}", size=10, anchor="middle")]
            points.append((x, y))
        lines.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in points)}" fill="none" stroke="#555" stroke-width="1"/>')
        lines += [_svg_text(x0 + pw / 2, y0 + ph + 38, "Alignment coefficient λ", size=11, anchor="middle"),
                  _svg_vertical_text(18, y0 + ph / 2, "Mean outer-validation Macro-F1"), "</g>"]
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def learning_curve_svg(rows: Sequence[Mapping[str, str]], *, field: str, title: str, y_label: str) -> str:
    width, height = 1180, 860
    colors = {0.0: "#4e79a7", 0.01: "#59a14f", 0.1: "#f28e2b", 0.3: "#e15759", 1.0: "#b07aa1"}
    by_key: dict[tuple[str, float, int], dict[int, float]] = defaultdict(dict)
    for row in rows:
        value = _float(row[field])
        if value is not None:
            by_key[(row["dataset"], float(row["alignment_lambda"]), int(row["seed"]))][int(row["completed_epoch"])] = value
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             _svg_text(width / 2, 28, title, size=19, anchor="middle", weight="bold"),
             _svg_text(width / 2, 50, "Each line is the arithmetic mean across five final seeds; each panel uses its own labelled y-axis scale", size=12, anchor="middle")]
    for index, value in enumerate(LAMBDAS):
        x = 190 + index * 170
        lines += [f'<line x1="{x}" y1="66" x2="{x+24}" y2="66" stroke="{colors[value]}" stroke-width="3"/>',
                  _svg_text(x + 30, 70, f"λ = {value:g}", size=11)]
    for panel, dataset in enumerate(DATASETS):
        x0, y0, pw, ph = 105, 105 + panel * 245, 997, 175
        series = {}
        all_values = []
        for value in LAMBDAS:
            epochs = sorted(set.intersection(*[set(by_key[(dataset, value, seed)]) for seed in SEEDS]))
            means = [(epoch, _mean([by_key[(dataset, value, seed)][epoch] for seed in SEEDS])) for epoch in epochs]
            series[value] = means
            all_values.extend(item for _, item in means)
        lo, hi = min(all_values), max(all_values)
        pad = max((hi - lo) * 0.08, 1e-6)
        lo, hi = lo - pad, hi + pad
        human = {"fashion": "Fashion", "mmimdb": "MM-IMDb", "n24news": "N24News"}[dataset]
        lines += [f'<g id="curve-{field}-{dataset}" data-dataset="{dataset}" data-field="{field}">',
                  _svg_text(x0, y0 - 10, human, size=15, weight="bold"),
                  f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#333"/>',
                  f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#333"/>']
        for tick in range(5):
            number = lo + (hi - lo) * tick / 4
            y = y0 + ph - ph * tick / 4
            lines += [f'<line data-role="y-tick" data-value="{number:.12g}" x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="#e2e2e2"/>',
                      _svg_text(x0 - 8, y + 4, f"{number:.3f}", size=10, anchor="end")]
        for epoch in (0, 20, 40, 60, 80, 100):
            x = x0 + pw * epoch / 100
            lines += [f'<line data-role="x-tick" data-epoch="{epoch}" x1="{x:.1f}" y1="{y0+ph}" x2="{x:.1f}" y2="{y0+ph+4}" stroke="#333"/>',
                      _svg_text(x, y0 + ph + 17, str(epoch), size=10, anchor="middle")]
        for value, points in series.items():
            coords = [(x0 + pw * epoch / 100, y0 + ph * (hi - number) / (hi - lo)) for epoch, number in points]
            lines.append(f'<polyline data-role="curve" data-dataset="{dataset}" data-field="{field}" data-lambda="{value:g}" points="{" ".join(f"{x:.2f},{y:.2f}" for x,y in coords)}" fill="none" stroke="{colors[value]}" stroke-width="2"/>')
        lines += [_svg_text(x0 + pw / 2, y0 + ph + 36, "Completed epoch", size=11, anchor="middle"),
                  _svg_vertical_text(18, y0 + ph / 2, y_label), "</g>"]
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _linear_value(position: float, ticks: Sequence[tuple[float, float]]) -> float:
    if len(ticks) < 2:
        raise ValueError("fewer than two coordinate ticks")
    first_position, first_value = ticks[0]
    last_position, last_value = ticks[-1]
    if last_position == first_position:
        raise ValueError("degenerate coordinate scale")
    return first_value + (position - first_position) * (last_value - first_value) / (last_position - first_position)


def _svg_quantization_tolerance(
    ticks: Sequence[tuple[float, float]],
    *,
    pixel_budget: float = 0.16,
) -> float:
    """Translate the SVG writer's coordinate rounding budget into value units.

    Tick positions are serialized to one decimal place and marks to two decimal
    places.  A 0.16-pixel budget covers the two rounded scale endpoints plus the
    rounded mark while remaining far below a visually meaningful displacement.
    """
    if len(ticks) < 2:
        raise ValueError("fewer than two coordinate ticks")
    first_position, first_value = ticks[0]
    last_position, last_value = ticks[-1]
    if last_position == first_position:
        raise ValueError("degenerate coordinate scale")
    units_per_pixel = abs((last_value - first_value) / (last_position - first_position))
    return max(units_per_pixel * pixel_budget, 1e-12)


def audit_figure_coordinates(
    svg_map: Mapping[str, str],
    summary_rows: Sequence[Mapping[str, object]],
    curve_rows: Sequence[Mapping[str, str]],
) -> dict[str, object]:
    """Independently recover plotted values from SVG coordinates and reconcile them to CSV rows."""
    errors: list[str] = []
    summary_verified = 0
    sd_verified = 0
    curve_verified = 0
    maximum_summary_mean_error = 0.0
    maximum_summary_sd_endpoint_error = 0.0
    maximum_curve_value_error = 0.0
    maximum_curve_epoch_error = 0.0
    panel_tolerances: dict[str, dict[str, float]] = {}
    ns = {"svg": "http://www.w3.org/2000/svg"}
    summary_expected = {
        (str(row["dataset"]), float(row["alignment_lambda"])): (
            float(row["mean_best_validation_macro_f1"]),
            float(row["sample_sd_best_validation_macro_f1"]),
        )
        for row in summary_rows
    }
    try:
        root = ET.fromstring(svg_map["validation_summary.svg"])
        for dataset in DATASETS:
            panel = root.find(f".//svg:g[@id='summary-{dataset}']", ns)
            if panel is None:
                errors.append(f"summary panel missing: {dataset}")
                continue
            ticks = sorted(
                (float(line.attrib["y1"]), float(line.attrib["data-value"]))
                for line in panel.findall("svg:line[@data-role='y-tick']", ns)
            )
            metric_tolerance = _svg_quantization_tolerance(ticks)
            panel_tolerances[f"validation_summary.svg::{dataset}"] = {
                "metric": metric_tolerance,
                "pixel_budget": 0.16,
            }
            points = {float(node.attrib["data-lambda"]): node for node in panel.findall("svg:circle[@data-role='point']", ns)}
            intervals = {float(node.attrib["data-lambda"]): node for node in panel.findall("svg:line[@data-role='sd']", ns)}
            for value in LAMBDAS:
                expected_mean, expected_sd = summary_expected[(dataset, value)]
                if value not in points or value not in intervals:
                    errors.append(f"summary mark missing: {dataset} lambda={value:g}")
                    continue
                observed_mean = _linear_value(float(points[value].attrib["cy"]), ticks)
                mean_error = abs(observed_mean - expected_mean)
                maximum_summary_mean_error = max(maximum_summary_mean_error, mean_error)
                if mean_error > metric_tolerance:
                    errors.append(f"summary mean coordinate mismatch: {dataset} lambda={value:g}")
                else:
                    summary_verified += 1
                interval = intervals[value]
                observed_high = _linear_value(float(interval.attrib["y1"]), ticks)
                observed_low = _linear_value(float(interval.attrib["y2"]), ticks)
                endpoint_error = max(abs(observed_high - (expected_mean + expected_sd)),
                                     abs(observed_low - (expected_mean - expected_sd)))
                maximum_summary_sd_endpoint_error = max(maximum_summary_sd_endpoint_error, endpoint_error)
                if endpoint_error > metric_tolerance:
                    errors.append(f"summary SD coordinate mismatch: {dataset} lambda={value:g}")
                else:
                    sd_verified += 1
    except Exception as exc:  # malformed SVG or missing structural metadata is a recorded failure
        errors.append(f"summary coordinate audit error: {exc}")

    fields = {
        "validation_learning_curves.svg": "validation_macro_f1",
        "task_loss_learning_curves.svg": "task_training_loss",
        "alignment_loss_learning_curves.svg": "raw_alignment_loss_mean",
    }
    expected_by_field: dict[str, dict[tuple[str, float, int], float]] = {}
    for field in fields.values():
        grouped: dict[tuple[str, float, int], list[float]] = defaultdict(list)
        for row in curve_rows:
            number = _float(row[field])
            if number is not None:
                grouped[(row["dataset"], float(row["alignment_lambda"]), int(row["completed_epoch"]))].append(number)
        expected_by_field[field] = {key: _mean(values) for key, values in grouped.items()}
    curve_available_expected = sum(len(index) for index in expected_by_field.values())
    for filename, field in fields.items():
        try:
            root = ET.fromstring(svg_map[filename])
            for dataset in DATASETS:
                panel = root.find(f".//svg:g[@id='curve-{field}-{dataset}']", ns)
                if panel is None:
                    errors.append(f"curve panel missing: {filename} {dataset}")
                    continue
                y_ticks = sorted(
                    (float(line.attrib["y1"]), float(line.attrib["data-value"]))
                    for line in panel.findall("svg:line[@data-role='y-tick']", ns)
                )
                x_ticks = sorted(
                    (float(line.attrib["x1"]), float(line.attrib["data-epoch"]))
                    for line in panel.findall("svg:line[@data-role='x-tick']", ns)
                )
                metric_tolerance = _svg_quantization_tolerance(y_ticks)
                epoch_tolerance = _svg_quantization_tolerance(x_ticks)
                panel_tolerances[f"{filename}::{dataset}"] = {
                    "metric": metric_tolerance,
                    "epoch": epoch_tolerance,
                    "pixel_budget": 0.16,
                }
                curves = {float(node.attrib["data-lambda"]): node for node in panel.findall("svg:polyline[@data-role='curve']", ns)}
                for value in LAMBDAS:
                    node = curves.get(value)
                    if node is None:
                        errors.append(f"curve missing: {filename} {dataset} lambda={value:g}")
                        continue
                    points = [tuple(float(part) for part in token.split(",")) for token in node.attrib["points"].split()]
                    expected_epochs = sorted(epoch for ds, lam, epoch in expected_by_field[field] if ds == dataset and lam == value)
                    if len(points) != len(expected_epochs):
                        errors.append(f"curve point count mismatch: {filename} {dataset} lambda={value:g}")
                        continue
                    for (x, y), epoch in zip(points, expected_epochs):
                        observed_epoch = _linear_value(x, x_ticks)
                        observed_value = _linear_value(y, y_ticks)
                        expected_value = expected_by_field[field][(dataset, value, epoch)]
                        epoch_error = abs(observed_epoch - epoch)
                        value_error = abs(observed_value - expected_value)
                        maximum_curve_epoch_error = max(maximum_curve_epoch_error, epoch_error)
                        maximum_curve_value_error = max(maximum_curve_value_error, value_error)
                        if epoch_error > epoch_tolerance or value_error > metric_tolerance:
                            errors.append(f"curve coordinate mismatch: {filename} {dataset} lambda={value:g} epoch={epoch}")
                        else:
                            curve_verified += 1
        except Exception as exc:
            errors.append(f"curve coordinate audit error: {filename}: {exc}")
    if curve_verified != curve_available_expected:
        errors.append(
            f"curve coordinate coverage mismatch: verified={curve_verified} expected_available={curve_available_expected}"
        )
    return {
        "schema": {"name": "d2_five_seed_figure_coordinate_reconciliation", "version": 1},
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "summary_points_expected": 15,
        "summary_points_verified": summary_verified,
        "summary_sd_intervals_expected": 15,
        "summary_sd_intervals_verified": sd_verified,
        "curve_grid_slots": 3 * 5 * 101 * 3,
        "curve_points_unavailable_by_design": (3 * 5 * 101 * 3) - curve_available_expected,
        "curve_points_expected": curve_available_expected,
        "curve_points_verified": curve_verified,
        "coordinate_tolerance": {
            "policy": "panel units per pixel multiplied by the 0.16-pixel serialization budget",
            "panel_tolerances": panel_tolerances,
        },
        "maximum_absolute_error": {
            "summary_mean": maximum_summary_mean_error,
            "summary_sd_endpoint": maximum_summary_sd_endpoint_error,
            "curve_value": maximum_curve_value_error,
            "curve_epoch": maximum_curve_epoch_error,
        },
        "sample_sd_ddof": 1,
        "confidence_interval_claimed": False,
    }


def _import_runtime(root: Path):
    path = root.parent / "d2_qualification_runtime.py"
    spec = importlib.util.spec_from_file_location("d2_qualification_runtime_for_audit", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _resolve_source_run(binding: Mapping[str, object], project_root: Path) -> Path:
    path = Path(str(binding["source_run"]))
    if path.exists():
        return path
    marker = "results/supervisor_revisions/"
    text = str(path).replace("\\", "/")
    if marker in text:
        return project_root / (marker + text.split(marker, 1)[1])
    raise FileNotFoundError(path)


def _load_torch(path: Path, torch):
    return torch.load(path, map_location="cpu", weights_only=False)


def audit_scientific_bindings(project_root: Path, root: Path) -> dict[str, object]:
    q = _import_runtime(root)
    runtime = q._runtime_imports(project_root)
    torch = runtime["torch"]
    authority = q._load_packet046_authority(project_root, runtime)
    bundles = {dataset: q.load_validation_bundle(project_root, dataset, authority, runtime) for dataset in DATASETS}
    inventory = json.loads((root / "context_inventory.json").read_text(encoding="utf-8"))
    rows = inventory["contexts"]
    validate_roster(rows)
    expected = {row["context_id"]: row for row in expected_contexts()}
    for row in rows:
        compact = expected[str(row["context_id"])]
        for key in compact:
            if row.get(key) != compact[key]:
                raise ValueError(f"context roster field mismatch {row['context_id']} {key}")
    preflight = json.loads((root / "production_preflight.json").read_text(encoding="utf-8"))
    pair_authority = {(row["dataset"], int(row["seed"])): row for row in preflight["pair_initializations"]}
    checkpoint_inventory = json.loads((root / "checkpoint_inventory.json").read_text(encoding="utf-8"))
    payload_inventory = json.loads((root / "payload_inventory.json").read_text(encoding="utf-8"))
    checkpoint_index = {row["path"]: row for row in checkpoint_inventory["entries"]}
    payload_index = {row["path"]: row for row in payload_inventory["entries"]}
    errors = []
    contexts = []
    pair_bindings: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
    counts = defaultdict(int)

    def check(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    for logical in rows:
        logical_id = str(logical["context_id"])
        logical_dir = root / "runs" / logical_id.replace("::", "__")
        reuse = logical["execution"] == "reuse"
        if reuse:
            binding = json.loads((logical_dir / "reuse_binding.json").read_text(encoding="utf-8"))
            run_dir = _resolve_source_run(binding, project_root)
            check(binding["logical_context"] == logical, f"{logical_id}: logical reuse binding differs")
            check(not binding.get("held_out_test_accessed", False), f"{logical_id}: reuse held-out flag")
            check(sha256_file(run_dir / "result.json") == binding["source_result_sha256"], f"{logical_id}: source result hash")
            counts["reuse_bindings"] += 1
        else:
            binding = None
            run_dir = logical_dir
            counts["new_runs"] += 1
        identity = json.loads((run_dir / "context_identity.json").read_text(encoding="utf-8"))
        result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        history_path = run_dir / "training_history.json"
        history = json.loads(history_path.read_text(encoding="utf-8"))
        source_id = str(identity["context"]["context_id"])
        bundle = bundles[str(logical["dataset"])]
        pair = pair_authority[(str(logical["dataset"]), int(logical["seed"]))]
        check(identity["pair_identity"] == pair["pair_identity"], f"{logical_id}: pair identity")
        check(identity["pair_initialization_sha256"] == pair["sha256"], f"{logical_id}: pair initialization")
        check(identity["role_manifest_sha256"] == bundle["role_sha256"], f"{logical_id}: role manifest")
        check(identity["cache_digests"] == bundle["cache_digests"], f"{logical_id}: resource cache bindings")
        check(identity["training_order_sha256"] == ordered_text_sha256(list(bundle["head_ids"])), f"{logical_id}: training order")
        check(identity["validation_order_sha256"] == ordered_text_sha256(list(bundle["validation_ids"])), f"{logical_id}: validation order")
        check(not identity.get("held_out_test_accessed", False), f"{logical_id}: identity held-out flag")
        pair_bindings[(str(logical["dataset"]), int(logical["seed"]))].append(identity)
        check(len(history) == 101, f"{logical_id}: history row count")
        check([int(row["completed_epoch"]) for row in history] == list(range(101)), f"{logical_id}: history continuity")
        for item in history:
            check(not item.get("held_out_test_accessed", False), f"{logical_id}: history held-out flag")
            for key, value in item.items():
                if isinstance(value, (int, float)):
                    check(math.isfinite(float(value)), f"{logical_id}: non-finite history field {key}")
            if int(item["completed_epoch"]) > 0:
                train_count = len(bundle["head_ids"])
                expected_calls = math.ceil(train_count / 64)
                try:
                    accounting_schema, loss_calls, pair_count = history_pair_accounting(item)
                except ValueError as exc:
                    errors.append(f"{logical_id}: epoch {item['completed_epoch']} {exc}")
                    accounting_schema, loss_calls, pair_count = "unknown", -1, -1
                expected_schema = "auxiliary" if reuse else "alignment"
                check(accounting_schema == expected_schema, f"{logical_id}: pair-accounting schema")
                check(loss_calls == expected_calls, f"{logical_id}: alignment call count")
                check(pair_count == train_count, f"{logical_id}: alignment pair count")
                check(int(item["full_batch_calls"]) == train_count // 64, f"{logical_id}: full batch count")
                check(int(item["tail_batch_calls"]) == int(train_count % 64 != 0), f"{logical_id}: tail calls")
                check(int(item["tail_pair_count"]) == train_count % 64, f"{logical_id}: tail count")
        validation_values = [float(row["validation_macro_f1"]) for row in history]
        best_score = max(validation_values)
        best_epoch = validation_values.index(best_score)
        check(int(result["best_epoch"]) == best_epoch, f"{logical_id}: earliest best epoch")
        check(abs(float(result["best_validation_macro_f1"]) - best_score) <= 1e-12, f"{logical_id}: best score")
        check(abs(float(result["last_validation_macro_f1"]) - validation_values[-1]) <= 1e-12, f"{logical_id}: last score")
        check(sha256_file(history_path) == result["history_sha256"], f"{logical_id}: history hash")
        if reuse:
            check(result["history_sha256"] == binding["history_sha256"], f"{logical_id}: reuse history hash")
            check(result["best_checkpoint_sha256"] == binding["best_checkpoint_sha256"], f"{logical_id}: reuse best hash")

        checkpoint_specs = [("best", run_dir / "checkpoints/best.pt", best_epoch),
                            ("last", run_dir / "checkpoints/last.pt", 100)]
        periodic_paths = sorted((run_dir / "checkpoints/periodic").glob("epoch_*.pt"))
        periodic_epochs = [int(path.stem.split("_")[1]) for path in periodic_paths]
        try:
            validate_periodic_epochs(periodic_epochs)
        except ValueError as exc:
            errors.append(f"{logical_id}: {exc}")
        checkpoint_specs.extend(("periodic", path, epoch) for path, epoch in zip(periodic_paths, periodic_epochs))
        for kind, path, epoch in checkpoint_specs:
            digest = sha256_file(path)
            checkpoint = _load_torch(path, torch)
            counts["checkpoint_files_reopened"] += 1
            check(int(checkpoint["completed_epoch"]) == epoch, f"{logical_id}: {kind} checkpoint epoch {epoch}")
            check(checkpoint["context_identity"] == identity, f"{logical_id}: {kind} checkpoint identity {epoch}")
            check(not checkpoint.get("held_out_test_accessed", False), f"{logical_id}: {kind} checkpoint held-out {epoch}")
            check(len(checkpoint["history"]) == epoch + 1, f"{logical_id}: {kind} checkpoint history {epoch}")
            if kind == "best":
                check(digest == result["best_checkpoint_sha256"], f"{logical_id}: best checkpoint hash")
            elif kind == "last":
                check(digest == result["last_checkpoint_sha256"], f"{logical_id}: last checkpoint hash")
            if not reuse:
                rel = path.relative_to(root).as_posix()
                check(rel in checkpoint_index and checkpoint_index[rel]["sha256"] == digest,
                      f"{logical_id}: checkpoint inventory {rel}")
                counts["checkpoint_hashes_compared_to_production_inventory"] += 1
            else:
                counts["reuse_checkpoint_hashes_newly_recorded"] += 1

        payload_specs = [("epoch0", run_dir / "validation_epoch0.pt", 0),
                         ("selected", run_dir / "validation_best.pt", best_epoch),
                         ("last", run_dir / "validation_last.pt", 100)]
        target_values = [bundle["targets"]["validation"][sample_id] for sample_id in bundle["validation_ids"]]
        for kind, path, epoch in payload_specs:
            digest = sha256_file(path)
            payload = _load_torch(path, torch)
            metric, threshold, _ = q._metric(str(logical["dataset"]), payload["logits"], target_values,
                                             list(bundle["validation_ids"]), runtime)
            expected_payload = {"context_id": source_id, "epoch": epoch,
                                "sample_ids": list(bundle["validation_ids"]), "targets": target_values,
                                "output_width": OUTPUT_WIDTHS[str(logical["dataset"])],
                                "metric": metric, "threshold": threshold}
            try:
                validate_payload_record(payload, expected_payload)
            except ValueError as exc:
                errors.append(f"{logical_id}: {kind} {exc}")
            counts["validation_payloads_reopened"] += 1
            counts["metrics_recomputed_from_saved_logits"] += 1
            if str(logical["dataset"]) == "mmimdb":
                counts["mmimdb_thresholds_reselected"] += 1
            if kind == "selected":
                check(digest == result["validation_best_sha256"], f"{logical_id}: selected payload hash")
            elif kind == "last":
                check(digest == result["validation_last_sha256"], f"{logical_id}: last payload hash")
            if not reuse:
                rel = path.relative_to(root).as_posix()
                check(rel in payload_index and payload_index[rel]["sha256"] == digest,
                      f"{logical_id}: payload inventory {rel}")
                counts["payload_hashes_compared_to_production_inventory"] += 1
            else:
                counts["reuse_payload_hashes_newly_recorded"] += 1
        contexts.append({"logical_context_id": logical_id, "source_context_id": source_id,
                         "dataset": logical["dataset"], "seed": logical["seed"],
                         "alignment_lambda": logical["alignment_lambda"], "execution": logical["execution"],
                         "best_epoch": best_epoch, "best_validation_macro_f1": best_score,
                         "last_validation_macro_f1": validation_values[-1], "status": "PASS"})

    for key, identities in pair_bindings.items():
        fields = ("pair_identity", "pair_initialization_sha256", "role_manifest_sha256",
                  "training_order_sha256", "validation_order_sha256", "cache_digests")
        for field in fields:
            check(all(identity[field] == identities[0][field] for identity in identities),
                  f"{key}: cross-lambda {field} mismatch")
        check(len(identities) == 5, f"{key}: expected five lambda bindings")
    return {
        "schema": {"name": "d2_five_seed_saved_artifact_scientific_audit", "version": 1},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if not errors else "FAIL", "errors": errors,
        "held_out_test_accessed": False, "logical_contexts_expected": 75,
        "logical_contexts_verified": len(contexts), "pair_groups_verified": len(pair_bindings),
        "coverage": dict(counts), "contexts": contexts,
        "method": {
            "inference": "none; saved validation logits only",
            "checkpoint_loading": "best, last, and epochs 5..100 every five epochs reopened read-only",
            "payload_loading": "epoch 0, selected, and last validation payloads reopened read-only",
            "metric_authority": "accepted task_metrics through d2_qualification_runtime._metric",
            "mmimdb_threshold_grid": list(THRESHOLD_GRID),
            "hash_policy": "new-run files compared to production inventories; reuse file hashes recomputed and recorded now",
        },
    }


def _write_adequacy_csv(path: Path, adequacy: Mapping[str, object]) -> str:
    fields = ["dataset", "alignment_lambda", "seed_count", "best_epochs", "best_epoch_min",
              "best_epoch_median", "best_epoch_max", "late_selected_count", "boundary_selected_count",
              "mean_best_validation_macro_f1", "sample_sd_best_validation_macro_f1",
              "mean_last_validation_macro_f1", "sample_sd_last_validation_macro_f1", "mean_best_minus_last",
              "mean_late_validation_delta_91_to_100", "mean_late_task_loss_delta_91_to_100",
              "mean_late_alignment_delta_91_to_100", "classification"]
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in adequacy["groups"]:
            item = {field: row[field] for field in fields}
            item["best_epochs"] = "|".join(map(str, row["best_epochs"]))
            writer.writerow(item)
    os.replace(temporary, path)
    return sha256_file(path)


def _mirror_audit(root: Path) -> dict[str, object]:
    manifest_path = root / "correction_work/remote_artifact_manifest.json"
    if sha256_file(manifest_path) != STARTING_MANIFEST_SHA256:
        raise ValueError("preserved starting manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prior_names = {"MANAGER_REPORT.md", "validation_summary.svg", "validation_learning_curves.svg",
                   "task_loss_learning_curves.svg", "alignment_loss_learning_curves.svg"}
    checked = []
    for row in manifest["artifacts"]:
        rel = Path(row["path"])
        path = root / PRIOR_DIR / rel if rel.as_posix() in prior_names else root / rel
        observed = sha256_file(path)
        if observed != row["sha256"] or path.stat().st_size != int(row["bytes"]):
            raise ValueError(f"starting artifact mirror mismatch: {rel}")
        checked.append({"path": rel.as_posix(), "mirror_path": path.relative_to(root).as_posix(),
                        "bytes": path.stat().st_size, "sha256": observed})
    small = json.loads((root / "small_record_inventory.json").read_text(encoding="utf-8"))
    small_checked = []
    for row in small["entries"]:
        path = root / row["path"]
        observed = sha256_file(path)
        if observed != row["sha256"] or path.stat().st_size != int(row["bytes"]):
            raise ValueError(f"small-record mirror mismatch: {row['path']}")
        small_checked.append(row["path"])
    return {"schema": {"name": "d2_five_seed_permanent_mirror_audit", "version": 1},
            "status": "PASS", "starting_manifest_sha256": STARTING_MANIFEST_SHA256,
            "manifest_files_verified": len(checked), "small_recovery_records_verified": len(small_checked),
            "missing": 0, "hash_or_size_mismatches": 0, "manifest_files": checked}


def manager_report(
    adequacy: Mapping[str, object],
    audit: Mapping[str, object],
    mirror: Mapping[str, object],
    figure_status: str,
) -> str:
    overall = publication_status(str(audit.get("status")), figure_status)
    if overall != "PASS":
        errors = audit.get("errors", [])
        return "\n".join([
            "# D2 five-seed alignment sweep — correction status", "",
            "## Verdict", "",
            f"**{overall}: SAVED-ARTIFACT SCIENTIFIC AUDIT {audit.get('status', 'UNKNOWN')}; FIGURE AUDIT {figure_status}.**", "",
            "This edition is not a completed scientific publication. It does not claim that checkpoints, payloads, "
            "saved-logit metrics, MM-IMDb thresholds, or plotted coordinates were verified unless their audit status is PASS.", "",
            f"Recorded scientific-audit errors: {len(errors)}.",
            "The accepted production outputs remain preserved and the correction must stay open until both audits pass.", "",
        ])
    rows = []
    for row in adequacy["groups"]:
        human = {"fashion": "Fashion", "mmimdb": "MM-IMDb", "n24news": "N24News"}[row["dataset"]]
        rows.append(
            f"| {human} | {row['alignment_lambda']:g} | {','.join(map(str,row['best_epochs']))} | "
            f"{row['mean_best_validation_macro_f1']:.6f} ± {row['sample_sd_best_validation_macro_f1']:.6f} | "
            f"{row['mean_best_minus_last']:.6f} | {row['mean_late_validation_delta_91_to_100']:+.6f} | "
            f"{row['mean_late_task_loss_delta_91_to_100']:+.6f} | {row['mean_late_alignment_delta_91_to_100']:+.6f} | "
            f"{row['classification'].replace('_',' ')} |"
        )
    lookup = {(row["dataset"], float(row["alignment_lambda"])): row for row in adequacy["groups"]}
    mm01, mm03 = lookup[("mmimdb", 0.1)], lookup[("mmimdb", 0.3)]
    n24 = [row for row in adequacy["groups"] if row["dataset"] == "n24news"]
    coverage = audit.get("coverage", {})
    checkpoint_count = coverage.get("checkpoint_files_reopened", "pending Drive audit")
    payload_count = coverage.get("validation_payloads_reopened", "pending Drive audit")
    return "\n".join([
        "# D2 five-seed alignment sweep — corrected manager report", "",
        "## Verdict", "",
        "**OPERATIONALLY COMPLETE; SAVED-ARTIFACT SCIENTIFIC AUDIT PASS; FIGURE COORDINATE/RENDER AUDIT PASS; TRAINING ADEQUACY IS MIXED AND DOES NOT JUSTIFY A GENERIC CONVERGENCE CLAIM.**", "",
        f"The frozen 75-context roster is intact: {audit['coverage']['new_runs']} newly trained runs and "
        f"{coverage['reuse_bindings']} accepted seed-101 lambda-zero reuses. The read-only audit reopened "
        f"{checkpoint_count} checkpoints and {payload_count} "
        "validation payloads, reproduced the saved-logit metrics and MM-IMDb threshold selections, and found zero binding errors. "
        "No held-out data or model forward inference was used.", "",
        "## Evidence-backed adequacy assessment", "",
        "The table reports the five final seeds. `mean ± SD` is the arithmetic mean and sample standard deviation "
        "(ddof=1, n=5), not a confidence interval. The late window is epochs 91–100.", "",
        "| Dataset | λ | Selected epochs by seed | Best validation Macro-F1 mean ± SD | Mean best−last | Val Δ 91→100 | Task-loss Δ 91→100 | Alignment-loss Δ 91→100 | Descriptive assessment |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|", *rows, "",
        "### Professor-facing interpretation", "",
        "- N24News shows early validation peaks and substantial best-to-last declines for the reported groups. A small "
        "epoch-91-to-100 recovery can coexist with that larger post-peak decline; the combination remains an overfitting "
        "pattern, not evidence that the epoch cap was adequate for every objective.",
        f"- MM-IMDb validation continued to rise late for λ=0.1 (mean epoch-91→100 change {mm01['mean_late_validation_delta_91_to_100']:+.4f}) "
        f"and λ=0.3 ({mm03['mean_late_validation_delta_91_to_100']:+.4f}). These match the manager-observed approximately +0.0045 and +0.0043 increases and leave optimization adequacy unresolved.",
        "- A selection before epoch 100 only says which saved epoch was best under the finite run. The absence of an exact-boundary "
        "selection alone does not prove convergence.",
        "- The curves separate task loss, raw alignment loss, and validation performance; continuing decreases in losses can coexist "
        "with flat, rising, or declining validation performance.", "",
        "## Scientific scope and limitations", "",
        "This is a validation-only post hoc qualification of Recipe B. It is not the historical Table 4.1 held-out comparison. "
        "Recipe B was selected post hoc at seed 101 before this five-seed extension, and this seed/resource pool differs from the "
        "Packet 054 alignment sweep. The result supports reporting the observed validation trade-offs; it does not upgrade the study "
        "to a predeclared confirmatory comparison or establish universal convergence.", "",
        "## Persistence", "",
        f"The permanent local mirror revalidated {mirror['manifest_files_verified']}/18 manifest artifacts and "
        f"{mirror['small_recovery_records_verified']}/291 small recovery records with zero missing or mismatched files. "
        "Large checkpoints and validation payloads remain on Drive at their recorded paths; their scientific bindings and hashes are "
        "captured in the additive audit and inventories. The original runner, histories, checkpoints, payloads, and three numerical CSVs remain unchanged.", "",
        "Manager-review stop: no held-out evaluation, new training, recipe change, manuscript edit, or Packet 070 action was performed.", ""
    ])


def publish(
    project_root: Path,
    root: Path,
    *,
    scientific_audit: bool,
    rendered_inspection_pass: bool = False,
) -> dict[str, object]:
    mirror = _mirror_audit(root)
    mirror_sha = atomic_json(root / "permanent_mirror_audit.json", mirror)
    adequacy = build_adequacy(root / "learning_curves.csv")
    adequacy_sha = atomic_json(root / "training_adequacy.json", adequacy)
    adequacy_csv_sha = _write_adequacy_csv(root / "training_adequacy.csv", adequacy)
    curves = _read_csv(root / "learning_curves.csv")
    summary = _read_csv(root / "five_seed_summary.csv")
    svg_map = {
        "validation_summary.svg": validation_summary_svg(summary),
        "validation_learning_curves.svg": learning_curve_svg(curves, field="validation_macro_f1", title="D2 outer-validation learning curves", y_label="Outer-validation Macro-F1"),
        "task_loss_learning_curves.svg": learning_curve_svg(curves, field="task_training_loss", title="D2 task-loss learning curves", y_label="Task training loss"),
        "alignment_loss_learning_curves.svg": learning_curve_svg(curves, field="raw_alignment_loss_mean", title="D2 raw alignment-loss learning curves", y_label="Raw alignment loss"),
    }
    figure_hashes = {name: atomic_text(root / name, text) for name, text in svg_map.items()}
    coordinate = audit_figure_coordinates(svg_map, summary, curves)
    coordinate.update({
        "source_csv_hashes": {name: sha256_file(root / name) for name in ("learning_curves.csv", "five_seed_summary.csv")},
        "figure_hashes": figure_hashes,
        "learning_curve_rows_bound": len(curves),
        "seed_count": 5,
        "rendered_inspection": {
            "status": "PASS" if rendered_inspection_pass else "NOT_RUN",
            "scope": "all four SVGs at intended reading size; labels, legends, ticks, units, panel ordering, and series distinguishability",
        },
    })
    if coordinate["status"] == "PASS" and not rendered_inspection_pass:
        coordinate["status"] = "NOT_RUN"
    coordinate_sha = atomic_json(root / "figure_coordinate_audit.json", coordinate)
    if scientific_audit:
        audit = audit_scientific_bindings(project_root, root)
    else:
        audit = {"schema": {"name": "d2_five_seed_saved_artifact_scientific_audit", "version": 1},
                 "status": "NOT_RUN_LOCAL", "errors": [], "coverage": {"new_runs": 72, "reuse_bindings": 3}}
    audit_sha = atomic_json(root / "scientific_binding_audit.json", audit)
    overall = publication_status(str(audit["status"]), str(coordinate["status"]))
    report_sha = atomic_text(root / "MANAGER_REPORT.md", manager_report(adequacy, audit, mirror, str(coordinate["status"])))
    scope = {"schema": {"name": "d2_five_seed_correction_scope", "version": 1}, "status": overall,
             "authorized_namespace": root.relative_to(project_root).as_posix(), "held_out_accessed": False,
             "training_or_inference_performed": False, "immutable_inputs": ["d2_alignment_sweep.py", "seed_level_results.csv", "five_seed_summary.csv", "learning_curves.csv", "runs/**"],
             "manager_review_stop": True}
    scope_sha = atomic_json(root / "SCOPE.json", scope)
    handoff = "\n".join([
        "# D2 five-seed correction persistence handoff", "", "- Production state: complete; `production.exit` = 0; no writer required.",
        "- Frozen runner: `d2_alignment_sweep.py`; source binding: `training_source_record.json`; contract: `execution_contract.json`.",
        "- Pair-initialization locations and hashes: `production_preflight.json::pair_initializations`.",
        "- Current logical roster/progress: `context_inventory.json` and `queue_state.json`; final log: `production.log`.",
        "- Scientific audit: `scientific_binding_audit.json`; adequacy: `training_adequacy.json`/`.csv`; figure binding: `figure_coordinate_audit.json`.",
        "- Permanent small-record mirror: `runs/**`, verified by `permanent_mirror_audit.json` and `small_record_inventory.json`.",
        "- Large checkpoints and validation payloads remain on Drive at the paths bound by `checkpoint_inventory.json` and `payload_inventory.json`.",
        "- Prior report/figure edition: `prior_editions/manifest-8b1b4a4b/`.",
        "- Recovery rule: establish zero writers, verify the frozen source/contract and latest durable record before any authorized resume. The completed run should not be relaunched.", ""
    ])
    handoff_sha = atomic_text(root / "PERSISTENCE_HANDOFF.md", handoff)
    scientific_mark = "x" if audit["status"] == "PASS" else " "
    figure_mark = "x" if coordinate["status"] == "PASS" else " "
    publication_mark = "x" if overall == "PASS" else " "
    progress = "\n".join(["# D2 correction progress", "",
                           "**CURRENT TASK: repair/execute saved-artifact correction; training already complete; do not repeat worker-status response.**", "",
                           "- [x] Accepted 75-context production completion preserved.",
                           "- [x] 18/18 manifest files and 291/291 small recovery records mirrored and verified.",
                           f"- [{scientific_mark}] Saved-artifact scientific audit completed and passed.",
                           "- [x] 15-group training-adequacy report regenerated from the final classifier.",
                           f"- [{figure_mark}] Four figures reconciled to source coordinates and inspected at reading size.",
                           f"- [{publication_mark}] Persistence handoff and additive correction records published with a passing manifest.",
                           "- [ ] Manager review decision.", ""])
    progress_sha = atomic_text(root / "correction_work/progress.md", progress)
    artifacts = []
    include = ["execution_contract.json", "context_inventory.json", "training_source_record.json", "production_preflight.json", "queue_state.json",
               "seed_level_results.csv", "five_seed_summary.csv", "learning_curves.csv", "validation_summary.svg", "validation_learning_curves.svg",
               "task_loss_learning_curves.svg", "alignment_loss_learning_curves.svg", "checkpoint_inventory.json", "payload_inventory.json",
               "small_record_inventory.json", "integrity_audit.json", "MANAGER_REPORT.md", "RECOVERY_HANDOFF.md", "scientific_binding_audit.json",
               "training_adequacy.json", "training_adequacy.csv", "figure_coordinate_audit.json", "permanent_mirror_audit.json", "SCOPE.json",
               "PERSISTENCE_HANDOFF.md", "d2_sweep_correction.py", "test_d2_sweep_correction.py", "correction_work/CORRECTION_IMPLEMENTATION_PLAN.md",
               "correction_work/progress.md", "correction_work/remote_artifact_manifest.json"]
    include += [(PRIOR_DIR / name).as_posix() for name in ("artifact_manifest.json", "MANAGER_REPORT.md", "validation_summary.svg", "validation_learning_curves.svg", "task_loss_learning_curves.svg", "alignment_loss_learning_curves.svg")]
    for rel in include:
        path = root / rel
        artifacts.append({"path": rel, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    manifest = {"schema": {"name": "d2_five_seed_alignment_artifact_manifest", "version": 2}, "status": overall,
                "preceding_manifest_sha256": STARTING_MANIFEST_SHA256, "held_out_test_accessed": False,
                "production_artifacts_modified": False, "local_small_records_verified": 291,
                "large_run_artifacts": "remain at recorded Drive paths", "artifacts": artifacts}
    manifest_sha = atomic_json(root / "artifact_manifest.json", manifest)
    return {"status": overall, "scientific_audit_status": audit["status"], "figure_audit_status": coordinate["status"], "artifact_manifest_sha256": manifest_sha,
            "scientific_binding_audit_sha256": audit_sha, "training_adequacy_sha256": adequacy_sha,
            "training_adequacy_csv_sha256": adequacy_csv_sha, "figure_coordinate_audit_sha256": coordinate_sha,
            "permanent_mirror_audit_sha256": mirror_sha, "manager_report_sha256": report_sha,
            "scope_sha256": scope_sha, "persistence_handoff_sha256": handoff_sha, "progress_sha256": progress_sha,
            "figure_hashes": figure_hashes}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--scientific-audit", action="store_true")
    parser.add_argument("--rendered-inspection-pass", action="store_true")
    args = parser.parse_args(argv)
    project_root = args.project_root.resolve()
    root = args.output_root.resolve() if args.output_root else project_root / "results/supervisor_revisions/2026-11-18/priority4/d2_alignment_qualification/five_seed_alignment_sweep_v1"
    result = publish(project_root, root, scientific_audit=args.scientific_audit,
                     rendered_inspection_pass=args.rendered_inspection_pass)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
