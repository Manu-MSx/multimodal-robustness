"""Replay the five-seed held-out Early Fusion alignment sweep from grouped measurements."""
import argparse
import contextlib
import csv
import hashlib
import itertools
import json
import math
import re
import runpy
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/heldout_alignment"
SEEDS = ("101", "211", "307", "401", "503")
WEIGHTS = ("0.0", "0.01", "0.1", "0.3", "1.0")
# Test pairs, output classes, primary Macro-F1 classes
BASES = {"fashion": (3555, 142, 120), "mmimdb": (7799, 23, 23), "n24news": (6096, 24, 24)}
FAMILIES = ("gaussian_noise", "gaussian_blur", "jpeg", "token_deletion", "truncation")
LEVELS = ("mild", "medium", "severe")
STRESS = ("missing_image", "missing_text", *(f+"_"+l for f in FAMILIES for l in LEVELS),
          "wrong_image", "wrong_text", "combined_medium")
RETRIEVAL = tuple(d+"_"+m for d in ("image_to_text", "text_to_image")
                  for m in ("recall_at_1", "recall_at_5", "recall_at_10", "mean_reciprocal_rank"))
GRID = tuple(itertools.product(BASES, SEEDS, WEIGHTS))
FIT_KEY = ("dataset", "seed", "alignment_lambda")
BINDING = "d3aad3e8eeee2827555a3d3436d4fd4a6a3aa1fb22bbf886e04bb1ebd11a7826"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(filename, fields, expected):
    with (DATA/filename).open(encoding="utf-8", newline="") as stream:
        index = {}
        for row in csv.DictReader(stream):
            key = tuple(row[field] for field in fields)
            require(key not in index, "Duplicate record in "+filename)
            index[key] = row
    require(set(index) == set(expected), "Wrong roster in "+filename)
    return index


def number(row, field, low=0, high=1):
    value = float(row[field])
    require(math.isfinite(value) and low <= value <= high, "Invalid "+field)
    return value


def compare(actual, target, label):
    require(math.isclose(actual, float(target), rel_tol=0, abs_tol=1e-12), "Mismatch in "+label)


def evaluate_measurements(row):
    measures = {c+"_macro_f1": number(row, c+"_macro_f1") for c in ("clean", *STRESS)}
    clean = measures["clean_macro_f1"]
    require(clean > 0, "Undefined own-clean retention")
    ratios = [measures[c+"_macro_f1"]/clean for c in STRESS]
    measures.update({c+"_retention": r for c, r in zip(STRESS, ratios)})
    measures["mean_retention"] = statistics.mean(ratios)
    measures["worst_retention"] = min(ratios)
    for family in FAMILIES:
        mild, medium, severe = (measures[f"{family}_{level}_retention"] for level in LEVELS)
        measures[family+"_degradation_auc"] = (1 + 2*mild + 2*medium + severe)/6
    for field in ("paired_cosine_mean", "shuffled_cosine_mean"):
        measures[field] = number(row, field, -1, 1)
    measures["cosine_gap"] = measures["paired_cosine_mean"] - measures["shuffled_cosine_mean"]
    for field in ("linear_cka", *RETRIEVAL):
        measures[field] = number(row, field)
    for direction in ("image_to_text", "text_to_image"):
        recalls = [measures[f"{direction}_recall_at_{cutoff}"] for cutoff in (1, 5, 10)]
        require(recalls == sorted(recalls), "Recall decreases with rank cutoff")
    return measures


def validate_fits(fits):
    for (dataset, _, _), row in fits.items():
        require(row["evaluation_split"] == "test" and row["schedule_epochs"] == "100",
                "Wrong checkpoint schedule or evaluation split")
        require(1 <= int(row["selected_epoch"]) <= 100, "Invalid selected epoch")
        number(row, "validation_macro_f1")
        require(re.fullmatch("[0-9a-f]{64}", row["checkpoint_sha256"]), "Invalid checkpoint binding")
        require(tuple(int(row[k]) for k in ("test_count", "output_width", "primary_classes")) == BASES[dataset],
                "Incorrect evaluation population or class basis")
        if dataset == "mmimdb":
            number(row, "selected_threshold")
            require(re.fullmatch("[0-9a-f]{64}", row["threshold_source_sha256"]), "Missing threshold source")
        else:
            require(row["selected_threshold"] == row["threshold_source_sha256"] == "", "Unexpected threshold")


def estimate(values):
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def replay():
    fits = table("selected_fits.csv", FIT_KEY, GRID)
    validate_fits(fits)
    measurements = table("measurements.csv", FIT_KEY, GRID)
    metrics = {k: evaluate_measurements(row) for k, row in measurements.items()}
    endpoints = tuple(metrics[GRID[0]])
    summary_keys = itertools.product(BASES, WEIGHTS, endpoints)
    targets = table("summary_targets.csv", ("dataset", "alignment_lambda", "endpoint"), summary_keys)
    pair_keys = itertools.product(BASES, WEIGHTS[1:], endpoints, SEEDS)
    pairs = table("pair_targets.csv", ("dataset", "alignment_lambda", "endpoint", "seed"), pair_keys)
    for (d, w, endpoint, s), row in pairs.items():
        value = metrics[d, s, w][endpoint]
        zero = metrics[d, s, "0.0"][endpoint]
        compare(value, row["lambda_value"], "coefficient operand "+endpoint)
        compare(zero, row["zero_value"], "matched zero operand "+endpoint)
        compare(value-zero, row["difference"], "paired difference "+endpoint)
    for values in metrics.values():
        values["mean_stressed_macro_f1"] = statistics.mean(values[c+"_macro_f1"] for c in STRESS)
    summaries, contrasts = {}, {}
    for d, w in itertools.product(BASES, WEIGHTS):
        group = d+"/"+w
        summaries[group] = {}
        if w != "0.0":
            contrasts[group] = {}
        for field in (*endpoints, "mean_stressed_macro_f1"):
            values = [metrics[d, s, w][field] for s in SEEDS]
            summary = estimate(values)
            summaries[group][field] = summary
            if field in endpoints:
                for stat, x in summary.items():
                    compare(x, targets[d, w, field][stat], "five-seed "+stat+" "+field)
            if w != "0.0":
                delta = [v-metrics[d, s, "0.0"][field] for s, v in zip(SEEDS, values)]
                contrasts[group][field] = dict(by_seed=delta, **estimate(delta))
    digest = hashlib.sha256()
    for path in sorted(DATA.glob("*.csv"), key=lambda p:p.name):
        digest.update((path.name+" "+hashlib.sha256(path.read_bytes()).hexdigest()+"\n").encode())
    require(digest.hexdigest() == BINDING, "Held-out aggregate source binding differs")
    return dict(seed_order=SEEDS, summaries=summaries, coefficient_minus_zero=contrasts,
                per_fit={"/".join(k): v for k, v in metrics.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit all fit values, five-seed summaries and paired contrasts")
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr if args.json else sys.stdout):
        runpy.run_path(str(ROOT/"replay.py"))["verify_files"]()
    results = replay()
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
    else:
        print("75 validation-selected fits; 1,575 held-out task scores and 75 clean alignment records.")
        print("900 five-seed summaries and 3,600 matched coefficient-minus-zero differences verified.")
        for dataset in BASES:
            change = results["coefficient_minus_zero"][dataset+"/1.0"]
            f1 = change["clean_macro_f1"]["mean"]
            i2t, t2i = (100*change[d+"_recall_at_1"]["mean"] for d in ("image_to_text","text_to_image"))
            print(f"{dataset}, coefficient 1 minus 0: clean Macro-F1 {f1:+.4f}; Recall@1 change "
                  f"{i2t:+.2f} pp image to text, {t2i:+.2f} pp text to image.")

