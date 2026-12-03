"""Replay original held-out H1 endpoints from stored absolute Macro-F1 scores."""
import argparse
import contextlib
import csv
import hashlib
import itertools
import json
import math
import runpy
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = "data/original_degradation/"
FASHION = "data/encoder_pair/arm_seed_conditions.csv"
MITIGATION = "data/original/h1_mitigation.csv"
SEEDS = (101, 211, 307, 401, 503)
BASIS = {"fashion": (3555, 120, 142), "mmimdb": (7799, 23, 23), "n24news": (6096, 24, 24)}
ARCH = ("early_fusion", "late_fusion")
REGIMES = ("clean", "robust_mixed_quality")
FAMILIES = ("gaussian_blur", "gaussian_noise", "jpeg", "token_deletion", "prefix_retention")
GRADED = tuple(f"{family}_{level}" for family in FAMILIES for level in ("mild", "medium", "severe"))
ASYMMETRIC = (*GRADED, "missing_image", "missing_text")
STRESS = (*ASYMMETRIC, "wrong_image", "wrong_text", "combined_medium")
CONDITIONS = ("clean", *STRESS)
SCHEMAS = {
    "nonfashion_scores.csv": "dataset architecture regime seed condition macro_f1",
    "harm_targets.csv": "dataset architecture mean_difference sample_sd one_sided_95_lower_bound point_estimate_reaches_margin evidence_beyond_margin",
    "group_targets.csv": "dataset architecture regime sample_count primary_classes output_width n_seeds mean_retention worst_condition worst_retention missing_image_retention missing_text_retention",
    "power_targets.csv": "dataset architecture sample_sd mde_nominal_distance_above_boundary mde_conservative_distance_above_boundary",
}
SOURCE_BINDING = "5b98c0bb3884c9e5b202ff984642933e37a3e74e2253508b155b064c5fbda092"
T95 = 2.131846786326649
T975 = 2.7764451051977987
mean = statistics.fmean


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(actual, target, label):
    require(math.isclose(actual, float(target), rel_tol=0, abs_tol=1e-12), f"Incorrect {label}")


def read(path, schema=None):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if schema:
            require(reader.fieldnames == schema.split(), "Wrong schema for " + path)
        return list(reader)


def indexed(records, fields, roster):
    result = {}
    for row in records:
        key = tuple(row[name] for name in fields.split())
        require(key not in result, "Duplicate record " + repr(key))
        result[key] = row
    require(set(result) == set(roster), "Wrong roster for " + fields)
    return result


def score(value):
    x = float(value)
    require(0 <= x <= 1, "Invalid absolute score")
    return x


def collect_scores():
    data = read(DATA + "nonfashion_scores.csv", SCHEMAS["nonfashion_scores.csv"])
    require(all(row["dataset"] in ("mmimdb", "n24news") for row in data), "Wrong added cohort")
    originals = {}
    arms = {a.split("_")[0] + suffix: (a, regime) for a in ARCH
            for suffix, regime in zip(("_clean", "_robust"), REGIMES)}
    for row in read(FASHION):
        if row["pair"] == "original" and row["arm"] in arms:
            arch, regime = arms[row["arm"]]
            condition = row["condition"].replace("truncation_", "prefix_retention_")
            key = ("fashion", arch, regime, row["seed"], condition)
            require(key not in originals, "Duplicate original Fashion score")
            originals[key] = row
            data.append(dict(dataset="fashion", architecture=arch, regime=regime, seed=row["seed"],
                             condition=condition, macro_f1=row["f1"]))
    fields = "dataset architecture regime seed condition"
    grid = itertools.product(BASIS, ARCH, REGIMES, map(str, SEEDS), CONDITIONS)
    scores = {k: score(r["macro_f1"]) for k, r in indexed(data, fields, grid).items()}
    ratios = {}
    for key, x in scores.items():
        anchor = scores[(*key[:-1], "clean")]
        require(anchor > 0, "Undefined own-clean retention")
        if key[-1] != "clean":
            ratios[key] = x / anchor
        if key in originals:
            check(anchor, originals[key]["clean"], "Fashion clean anchor")
            check(x / anchor, originals[key]["retention"], "Fashion retention")
    return scores, ratios


def across_seed_minimum(by_condition):
    return min(by_condition, key=lambda c: (by_condition[c], c))


def replay():
    scores, ratios = collect_scores()
    pairs = list(itertools.product(BASIS, ARCH))
    groups = list(itertools.product(BASIS, ARCH, REGIMES))
    def targets(name, fields, keys):
        return indexed(read(DATA + name, SCHEMAS[name]), fields, keys)
    harm = targets("harm_targets.csv", "dataset architecture", pairs)
    group = targets("group_targets.csv", "dataset architecture regime", groups)
    power = targets("power_targets.csv", "dataset architecture", pairs)
    mitigation = indexed(read(MITIGATION), "dataset architecture", pairs)
    arm_results, effects = [], []
    for d, a, g in groups:
        r = group[d, a, g]
        require(tuple(int(r[f]) for f in ("sample_count", "primary_classes", "output_width")) == BASIS[d]
                and r["n_seeds"] == "5", "Wrong test basis")
        condition_means = {c: mean(ratios[d, a, g, str(s), c] for s in SEEDS) for c in STRESS}
        worst = across_seed_minimum(condition_means)
        require(worst == r["worst_condition"], "Wrong worst condition")
        checks = {"mean_retention": mean(condition_means.values()), "worst_retention": condition_means[worst],
                  "missing_image_retention": condition_means["missing_image"],
                  "missing_text_retention": condition_means["missing_text"]}
        for field, value in checks.items():
            check(value, r[field], field)
        arm_results.append(dict(dataset=d, architecture=a, regime=g, **checks, worst_condition=worst,
                                clean_mean=mean(scores[d, a, g, str(s), "clean"] for s in SEEDS),
                                condition_mean_retention=condition_means))
    for d, a in pairs:
        harms, gains = [], []
        for seed in map(str, SEEDS):
            def average(regime, conditions):
                return mean(ratios[d, a, regime, seed, c] for c in conditions)
            harms.append(1 - average("clean", ASYMMETRIC))
            gains.append(average("robust_mixed_quality", STRESS) - average("clean", STRESS))
        h, m, p = harm[d, a], mitigation[d, a], power[d, a]
        gain, sd = mean(gains), statistics.stdev(gains)
        damage, harm_sd = mean(harms), statistics.stdev(harms)
        lower = damage - T95 * harm_sd / math.sqrt(5)
        for value, field in ((damage, "mean_difference"), (harm_sd, "sample_sd"), (lower, "one_sided_95_lower_bound")):
            check(value, h[field], "harm " + field)
        for flag, field in ((damage >= .05, "point_estimate_reaches_margin"), (lower > .05, "evidence_beyond_margin")):
            require(h[field] == str(flag), "Incorrect harm margin flag")
        require(m["comparison_id"] == f"h1_mitigation::{d}::{a}" and float(m["practical_margin"]) == .02,
                "Wrong mitigation comparison")
        for value, target in zip(gains, json.loads(m["paired_seed_differences"]), strict=True):
            check(value, target, "paired mitigation")
        check(gain, m["mean_difference"], "mitigation mean")
        check(sd, m["sample_sd"], "mitigation SD")
        check(sd, p["sample_sd"], "power-table paired SD")
        interval = [gain + sign * T975 * sd / math.sqrt(5) for sign in (-1, 1)]
        for value, target in zip(interval, json.loads(m["two_sided_95_interval"]), strict=True):
            check(value, target, "mitigation pointwise interval")
        check(gain - T95 * sd / math.sqrt(5), m["one_sided_95_lower_bound"], "mitigation lower bound")
        effects.append(dict(dataset=d, architecture=a, harm_by_seed=harms, harm_mean=damage,
                            harm_sd=harm_sd, harm_lower=lower, point_reaches_harm_margin=damage >= .05,
                            lower_exceeds_harm_margin=lower > .05, mitigation_by_seed=gains,
                            mitigation_mean=gain, mitigation_sd=sd, pointwise_interval=interval,
                            recorded_holm_p=float(m["holm_adjusted_p"]), recorded_holm_reject=m["holm_reject"] == "true",
                            archived_power_distances=[float(p["mde_" + setting + "_distance_above_boundary"])
                                                      for setting in ("nominal", "conservative")]))
    paths = sorted([FASHION, MITIGATION, *(DATA + n for n in SCHEMAS)])
    binding = "".join(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() + "  " + path + "\n" for path in paths)
    require(hashlib.sha256(binding.encode()).hexdigest() == SOURCE_BINDING, "Scientific source binding differs")
    cells = [dict(dataset=d, architecture=a, regime=g, seed=int(s), condition=c, macro_f1=x,
                  stress_retention=ratios.get((d, a, g, s, c))) for (d, a, g, s, c), x in sorted(scores.items())]
    return dict(seed_order=SEEDS, scores=cells, groups=arm_results, comparisons=effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print scores, ratios, curves and paired endpoints")
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr if args.json else sys.stdout):
        runpy.run_path(str(ROOT / "replay.py"))["verify_files"]()
    results = replay()
    if args.json:
        print(json.dumps(results, allow_nan=False))
        return
    print("1260 absolute scores; 1200 own-clean stress ratios; 180 graded severity coordinates.")
    print("Dataset  Architecture  Harm (17 conditions)  Mitigation (20 conditions)")
    for r in results["comparisons"]:
        print(f"{r['dataset']:8} {r['architecture']:12} {r['harm_mean']:+.4f} {r['mitigation_mean']:+.4f}")
    effects = results["comparisons"]
    above = sum(r["harm_mean"] > .05 for r in effects)
    rejects = sum(r["recorded_holm_reject"] for r in effects)
    print(f"{above}/6 harm means exceed 0.05; {rejects}/6 original mitigation tests reject the zero null after Holm adjustment.")


if __name__ == "__main__":
    main()
