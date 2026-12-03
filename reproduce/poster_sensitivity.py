"""Replay the MM-IMDb exact-poster sensitivity from stored paired seed effects."""
import argparse
import csv
import hashlib
import json
import math
import runpy
import statistics
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/poster_sensitivity"
SEEDS = (101, 211, 307, 401, 503)
POPULATIONS = ("original", "retained")
SPECS = {
    "h1_harm": (("early_fusion", "late_fusion"), .05, None),
    "h1_mitigation": (("early_fusion", "late_fusion"), .02, "H1"),
    "h3_delta_u": (("early_fusion", "gmu"), .10, "H3"),
    "h4_retention": (("",), .02, "H4"),
    "h4_clean_guardrail": (("",), -.01, None),
}
ENDPOINTS = {kind + "::mmimdb" + ("::" + model if model else ""): (margin, family)
             for kind, (models, margin, family) in SPECS.items() for model in models}
SOURCE_BINDING = "7401aa9ffa35cf26c6c8c2252a948754fb3de8dba2bb6cc54a34a7492504370a"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y, label):
    require(math.isclose(x, float(y), abs_tol=1e-12, rel_tol=0), "Incorrect " + label)


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, columns, expected):
    indexed = {}
    for row in rows:
        key = tuple(row[c] for c in columns)
        require(key not in indexed, "Duplicate record " + repr(key))
        indexed[key] = row
    require(set(indexed) == expected, "Wrong comparison or seed roster")
    return indexed


def summary(values):
    return {"by_seed": values, "mean": statistics.fmean(values), "sample_sd": statistics.stdev(values)}


def population():
    records = read("test_population.csv")
    require(len(records) == 1, "Wrong number of test populations")
    r = records[0]
    require((r["dataset"], r["split"]) == ("mmimdb", "test"), "Wrong test cohort")
    n, excluded, training, validation, retained = (int(r[k]) for k in (
        "original", "excluded", "matched_training", "matched_retained_validation", "retained"))
    require((n, retained) == (7799, 7758) and n - excluded == retained
            and excluded == training + validation and min(training, validation) >= 0, "Wrong test denominator")
    return dict(original=n, retained=retained, excluded=excluded, matched_training=training,
                matched_retained_validation=validation, excluded_percent=100 * excluded / n)


def arithmetic():
    pop = population()
    names = ("paired_effects.csv", "recorded_targets.csv", "test_population.csv")
    pairs = index(read(names[0]), ("comparison_id", "seed"), {(k, str(s)) for k in ENDPOINTS for s in SEEDS})
    targets = index(read(names[1]), ("comparison_id",), {(k,) for k in ENDPOINTS})
    results = {}
    for key, (margin, family) in ENDPOINTS.items():
        target = targets[key,]
        close(margin, target["practical_margin"], "practical margin")
        effect = {}
        for pop_name in POPULATIONS:
            values = [float(pairs[key, str(s)][pop_name]) for s in SEEDS]
            require(all(map(math.isfinite, values)), "Nonfinite seed effect")
            effect[pop_name] = summary(values)
            close(effect[pop_name]["mean"], target[pop_name + "_mean"], pop_name + " mean")
        original, retained = (effect[p] for p in POPULATIONS)
        change = summary([b - a for a, b in zip(original["by_seed"], retained["by_seed"], strict=True)])
        change["sign_by_seed"] = [(x > 0) - (x < 0) for x in change["by_seed"]]
        change["max_absolute_seed_shift"] = max(map(abs, change["by_seed"]))
        close(change["mean"], target["retained_minus_original"], "retained minus original")
        direction_changed = (original["mean"] > 0) != (retained["mean"] > 0)
        margin_changed = (original["mean"] >= margin) != (retained["mean"] >= margin)
        require(str(direction_changed) == target["direction_changed"] and
                str(margin_changed) == target["point_margin_interpretation_changed"], "Wrong direction or margin flag")
        results[key] = dict(**effect, change=change, direction_changed=direction_changed,
                            point_margin_changed=margin_changed, practical_margin=margin,
                            family=family, recorded_checks=target)
    binding = "".join(hashlib.sha256((DATA / n).read_bytes()).hexdigest() + "  " + n + "\n" for n in names)
    require(hashlib.sha256(binding.encode()).hexdigest() == SOURCE_BINDING, "Scientific source binding differs")
    largest = max(results, key=lambda k: abs(results[k]["change"]["mean"]))
    return dict(population=pop, seeds=SEEDS, comparisons=results, largest_absolute_mean_shift=largest)


def statistical_replay(results):
    from robust_mm.evaluation.statistics import holm_adjust, paired_seed_inference

    original = runpy.run_path(str(ROOT / "reproduce/original_inference.py"))["reproduce"]()
    all_families = {}
    changed = []
    for family, members in original["families"].items():
        raw = {k: v["raw_one_sided_p"] for k, v in members.items()}
        for key, row in results["comparisons"].items():
            if row["family"] != family:
                continue
            for cohort in POPULATIONS:
                computed = paired_seed_inference(row[cohort]["by_seed"], margin=row["practical_margin"])
                target = row["recorded_checks"]
                close(computed["raw_one_sided_p"], target[cohort + "_zero_null_raw_p"], "one-sided zero-null p")
                close(computed["one_sided_95_lower_bound"], target[cohort + "_one_sided_lower"], "lower bound")
                if cohort == "original":
                    close(computed["raw_one_sided_p"], raw[key], "original family input")
                    close(members[key]["holm_adjusted_p"], target["original_holm_adjusted_p"], "original adjusted p")
                    require(str(members[key]["holm_reject"]) == target["original_holm_reject"], "Wrong original decision")
                else:
                    raw[key] = computed["raw_one_sided_p"]
        family_rows = []
        for adj in holm_adjust(raw, alpha=.05):
            key = adj["canonical_comparison_id"]
            p, reject = adj["holm_adjusted_p"], adj["reject_at_alpha_0_05"]
            if key in results["comparisons"]:
                target = results["comparisons"][key]["recorded_checks"]
                close(p, target["retained_holm_adjusted_p"], "retained adjusted p")
                require(str(reject) == target["retained_holm_reject"], "Wrong retained decision")
            if reject != members[key]["holm_reject"]:
                changed.append(key)
            family_rows.append(dict(comparison_id=key, original_raw=members[key]["raw_one_sided_p"],
                                    retained_analysis_raw=raw[key], original_adjusted=members[key]["holm_adjusted_p"],
                                    retained_analysis_adjusted=p, original_reject=members[key]["holm_reject"],
                                    retained_analysis_reject=reject))
        all_families[family] = family_rows
    guard = results["comparisons"]["h4_clean_guardrail::mmimdb"]
    bounds = {}
    for cohort in POPULATIONS:
        bound = paired_seed_inference(guard[cohort]["by_seed"], margin=-.01)["one_sided_95_lower_bound"]
        close(bound, guard["recorded_checks"][cohort + "_one_sided_lower"], "clean guardrail lower bound")
        require(str(bound > -.01) == guard["recorded_checks"][cohort + "_noninferiority_supported"],
                "Wrong clean guardrail decision")
        bounds[cohort] = dict(lower=bound, passes=bool(bound > -.01))
    return dict(families=all_families, changed_holm_decisions=changed, clean_guardrail=bounds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="return full-precision values for each seed and endpoint")
    parser.add_argument("--statistics", action="store_true", help="recompute statistical checks using the installed scientific package")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr if args.json else sys.stdout):
        runpy.run_path(str(ROOT / "replay.py"))["verify_files"]()
    result = arithmetic()
    if args.statistics:
        result["recomputed_statistics"] = statistical_replay(result)
    if args.json:
        print(json.dumps(result, allow_nan=False))
        return
    pop = result["population"]
    print(f"MM-IMDb: {pop['excluded']}/{pop['original']} films excluded ({pop['excluded_percent']:.2f}%); {pop['retained']} retained.")
    print("Comparison                             Original    Retained      Change")
    for key, row in result["comparisons"].items():
        print(f"{key:37} {row['original']['mean']:+.6f}  {row['retained']['mean']:+.6f}  {row['change']['mean']:+.6f}")
    print("Largest absolute mean shift:", result["largest_absolute_mean_shift"])
    if args.statistics:
        print("Changed sensitivity Holm decisions:", ", ".join(result["recomputed_statistics"]["changed_holm_decisions"]))


if __name__ == "__main__":
    main()
