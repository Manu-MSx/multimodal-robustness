"""Reproduce the three-seed clean-test Macro-F1 reference panel."""
import csv
import hashlib
import itertools
import math
import runpy
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "references"
SEEDS = (17, 23, 42)
MODELS = ("unimodal_image", "unimodal_text", "early_fusion", "late_fusion",
          "gmu", "entropy_weighted_late_fusion")
# Number of clean test examples and labels in the primary Macro-F1 average.
BASES = {"fashion": (3555, 120), "mmimdb": (7799, 23), "n24news": (6096, 24)}
SCOPE = ("developmental", "test", "clean", "primary_macro_f1")
SCORE_DIGEST = "1a8371c940061a1a43cecc702f92aca158b96fa770d09f2649ff72747b81859f"
TOLERANCE = 1e-12


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if tuple(row[k] for k in ("cohort", "split", "condition", "metric")) != SCOPE:
                raise ValueError(f"Incorrect cohort, split, condition or metric in {path.name}")
            if row["dataset"] not in BASES or row["architecture"] not in MODELS:
                raise ValueError(f"Unregistered dataset or model in {path.name}")
            yield row


def valid_score(text):
    value = float(text)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Macro-F1 must be finite and in [0, 1]: {text}")
    return value


def reproduce():
    path = DATA / "development_seed_scores.csv"
    scores = {}
    for row in read_rows(path):
        dataset = row["dataset"]
        seed = int(row["seed"])
        key = (dataset, row["architecture"], seed)
        if seed not in SEEDS or key in scores:
            raise ValueError(f"Unexpected or duplicate developmental seed: {key}")
        if row["threshold"] != ("0.3" if dataset == "mmimdb" else ""):
            raise ValueError(f"Threshold binding differs for {key}")
        scores[key] = valid_score(row["macro_f1_primary"])
    if set(scores) != set(itertools.product(BASES, MODELS, SEEDS)):
        raise ValueError("Incomplete developmental seed roster")
    # Bind the accepted projection independently of the mutable local checksum list.
    if hashlib.sha256(path.read_bytes()).hexdigest() != SCORE_DIGEST:
        raise ValueError("Seed scores differ from the accepted aggregate projection")

    panel = {}
    for row in read_rows(DATA / "development_panel.csv"):
        key = (row["dataset"], row["architecture"])
        if key in panel:
            raise ValueError(f"Duplicate summary: {key}")
        if int(row["n"]) != len(SEEDS) or (int(row["test_examples"]), int(row["primary_labels"])) != BASES[key[0]]:
            raise ValueError(f"Incorrect seed count or scoring basis: {key}")
        values = [scores[(*key, seed)] for seed in SEEDS]
        mean, sd = statistics.mean(values), statistics.stdev(values)
        for actual, field in ((mean, "mean_clean_test_macro_f1"), (sd, "sample_sd_ddof1")):
            saved = float(row[field])
            if not math.isclose(actual, saved, rel_tol=0.0, abs_tol=TOLERANCE):
                raise ValueError(f"Recalculated {field} differs for {key}")
        panel[key] = (*values, mean, sd)
    if set(panel) != set(itertools.product(BASES, MODELS)):
        raise ValueError("Incomplete developmental summary roster")
    return panel


if __name__ == "__main__":
    runpy.run_path(str(ROOT / "replay.py"))["verify_files"]()
    panel = reproduce()
    print("Developmental clean-test primary Macro-F1 (sample SD, divisor 2)")
    print(f"{'Dataset':9} {'Model':28} {'Seed 17':>9} {'Seed 23':>9} {'Seed 42':>9} {'Mean':>9} {'Sample SD':>9}")
    for dataset, model in itertools.product(BASES, MODELS):
        numbers = " ".join(f"{value:9.6f}" for value in panel[dataset, model])
        print(f"{dataset:9} {model:28} {numbers}")
    print("Verified 54 developmental seed scores, 18 means and 18 sample SDs.")

