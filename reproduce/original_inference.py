"""Reproduce the original paired-seed tests and clean-performance guardrails."""
import argparse
import csv
import hashlib
import json
import math
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

from robust_mm.evaluation.statistics import holm_adjust, paired_seed_inference
from robust_mm.training.roster import validate_final_seed_order

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("fashion", "mmimdb", "n24news")
TOLERANCE = 1e-12
FAMILIES = {
    "H1": ("h1_mitigation", ("early_fusion", "late_fusion"), 0.02),
    "H3": ("h3_imbalance", ("early_fusion", "gmu"), 0.10),
    "H4": ("h4_retention", ("adaptive_fusion_full",), 0.02),
}
# Digest of sorted (comparison ID, literal ordered vector) pairs from each source.
VECTOR_DIGESTS = {
    "h1_mitigation": "c2d103358b77480d6d8b1d3c536105a9127c526a9a1af063b3077a20e4cd5fd5",
    "h3_imbalance": "585b01c13540a731f6858d352269fb9e7e19ea68140ad02b161346aaf9e1af27",
    "h4_retention": "c223dd88f06b717296bd8a7b12876607909e493980d61963f3aace1f2d559e91",
    "h4_clean_guardrails": "5866e11643cad0f7cf26be01630604ad1ab8e8f666d8c2c4dae61d3b18d7ea49",
}


def table(name, key="comparison_id"):
    with (ROOT / "data" / "original" / (name + ".csv")).open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        return index_rows(csv.DictReader(stream), key)


def index_rows(rows, key):
    indexed = {}
    for row in rows:
        identity = row[key]
        if identity in indexed:
            raise ValueError(f"Duplicate {key}: {identity}")
        indexed[identity] = row
    return indexed


def verify_vectors(name, rows, column):
    pairs = sorted((key, row[column]) for key, row in rows.items())
    data = json.dumps(pairs, separators=(",", ":")).encode()
    if hashlib.sha256(data).hexdigest() != VECTOR_DIGESTS[name]:
        raise ValueError(f"Ordered vector binding differs for {name}")


def roster(family, architectures):
    prefix = {"H1": "h1_mitigation", "H3": "h3_delta_u", "H4": "h4_retention"}[family]
    expected = {}
    for dataset in DATASETS:
        for architecture in architectures:
            key = f"{prefix}::{dataset}"
            if family != "H4":
                key += f"::{architecture}"
            expected[key] = (dataset, architecture)
    return expected


def require_keys(rows, expected, label):
    if set(rows) != set(expected):
        raise ValueError(f"Comparison roster differs for {label}")


def equal_number(actual, expected, label):
    if not math.isclose(actual, float(expected), abs_tol=TOLERANCE, rel_tol=0.0):
        raise ValueError(f"Numerical mismatch in {label}: {actual} vs {expected}")


def equal_flag(actual, literal, label):
    if literal.lower() != str(bool(actual)).lower():
        raise ValueError(f"Decision mismatch in {label}")


def compare_effect(result, row):
    key = row["comparison_id"]
    for field in ("mean_difference", "sample_sd", "one_sided_95_lower_bound", "raw_one_sided_p"):
        equal_number(result[field], row[field], f"{key} {field}")
    for value, expected in zip(result["two_sided_95_interval"], json.loads(row["two_sided_95_interval"]), strict=True):
        equal_number(value, expected, f"{key} pointwise interval")
    for field, column in (
        ("observed_effect_positive", "observed_effect"),
        ("statistical_support_above_zero", "support_above_zero"),
        ("point_estimate_reaches_margin", "point_estimate_reaches_margin"),
        ("evidence_beyond_margin", "evidence_beyond_margin"),
    ):
        equal_flag(result[field], row[column], f"{key} {column}")


def recover_family(family, saved, decisions):
    name, architectures, margin = FAMILIES[family]
    expected = roster(family, architectures)
    require_keys(saved, expected, family)
    require_keys(decisions, expected, family + " Holm")
    verify_vectors(name, saved, "paired_seed_differences")
    estimates = {}
    for key, (dataset, architecture) in expected.items():
        row = saved[key]
        if (row["dataset"], row["architecture"]) != (dataset, architecture):
            raise ValueError(f"Dataset or architecture mismatch for {key}")
        if float(row["practical_margin"]) != margin or row["inference"] != "primary five-seed paired":
            raise ValueError(f"Endpoint specification differs for {key}")
        result = paired_seed_inference(json.loads(row["paired_seed_differences"]), margin=margin)
        compare_effect(result, row)
        estimates[key] = result

    computed_p = {key: result["raw_one_sided_p"] for key, result in estimates.items()}
    for adjusted in holm_adjust(computed_p, alpha=0.05):
        key = adjusted["canonical_comparison_id"]
        target = decisions[key]
        if target["family"] != family or int(target["family_size"]) != len(expected):
            raise ValueError(f"Incorrect Holm family binding for {key}")
        equal_number(adjusted["raw_p"], target["raw_p"], f"{key} family raw p")
        for record, flag in ((target, "reject_at_alpha_0_05"), (saved[key], "holm_reject")):
            equal_number(adjusted["holm_adjusted_p"], record["holm_adjusted_p"], f"{key} Holm p")
            equal_flag(adjusted["reject_at_alpha_0_05"], record[flag], key)
        estimates[key]["holm_adjusted_p"] = adjusted["holm_adjusted_p"]
        estimates[key]["holm_reject"] = adjusted["reject_at_alpha_0_05"]
    return estimates


def clean_guardrails(clean, retention):
    require_keys(clean, roster("H4", FAMILIES["H4"][1]), "H4 clean")
    verify_vectors("h4_clean_guardrails", clean, "clean_difference_by_seed_json")
    output = {}
    for key, row in clean.items():
        dataset = key.split("::")[1]
        if row["dataset"] != dataset or retention[key]["dataset"] != dataset:
            raise ValueError(f"Clean comparison identity differs for {key}")
        validate_final_seed_order(json.loads(row["final_seed_order_json"]))
        if any(float(v) != -0.01 for v in (row["noninferiority_margin"], retention[key]["clean_noninferiority_margin"])):
            raise ValueError(f"Incorrect clean margin for {key}")
        result = paired_seed_inference(json.loads(row["clean_difference_by_seed_json"]), margin=-0.01)
        lower = result["one_sided_95_lower_bound"]
        passed = lower > -0.01
        checks = (
            (result["mean_difference"], row["clean_mean_difference"]),
            (result["mean_difference"], retention[key]["clean_difference"]),
            (result["sample_sd"], row["clean_sample_sd"]),
            (result["two_sided_95_interval"][0], row["clean_two_sided_95_ci_low"]),
            (result["two_sided_95_interval"][1], row["clean_two_sided_95_ci_high"]),
            (lower, row["clean_one_sided_95_lower_bound"]),
        )
        for actual, expected in checks:
            equal_number(actual, expected, key + " clean performance")
        equal_flag(passed, row["noninferiority_supported"], key + " clean")
        equal_flag(passed, retention[key]["clean_noninferiority_supported"], key + " clean")
        output[dataset] = dict(mean=result["mean_difference"], sample_sd=result["sample_sd"],
                               interval=result["two_sided_95_interval"], lower=lower, passed=passed)
    return output


def reproduce():
    decisions = table("holm_families")
    families = {}
    saved = {family: table(spec[0]) for family, spec in FAMILIES.items()}
    all_ids = set().union(*(roster(f, spec[1]) for f, spec in FAMILIES.items()))
    require_keys(decisions, all_ids, "original Holm decisions")
    for family in FAMILIES:
        targets = {k: row for k, row in decisions.items() if row["family"] == family}
        families[family] = recover_family(family, saved[family], targets)
    clean = clean_guardrails(table("h4_clean_guardrails", "canonical_comparison_id"), saved["H4"])
    return {"families": families, "clean_guardrails": clean}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print full-precision results as JSON")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        runpy.run_path(str(ROOT / "replay.py"))["verify_files"]()
    results = reproduce()
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
        return
    for family, rows in results["families"].items():
        count = sum(row["holm_reject"] for row in rows.values())
        print(f"{family}: {count}/{len(rows)} paired tests rejected after Holm correction.")
    for dataset, row in results["clean_guardrails"].items():
        verdict = "pass" if row["passed"] else "fail"
        print(f"{dataset} clean guardrail: {row['lower']:.6f} versus -0.010000 ({verdict}).")
    coincident = sum(
        row["passed"] and results["families"]["H4"]["h4_retention::" + dataset]["holm_reject"]
        for dataset, row in results["clean_guardrails"].items()
    )
    print(f"H4 retention rejection and clean guardrail pass coincided in {coincident}/3 datasets.")


if __name__ == "__main__":
    main()

