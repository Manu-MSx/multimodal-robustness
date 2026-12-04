"""Summarize the fixed Fashion roster from metric exports. Run with the thesis runtime."""
import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PREFLIGHT = HERE.parents[1] / "d1_c4_preflight"
sys.path.insert(0, str(ROOT / "src"))
from robust_mm.evaluation.robustness import (
    ConditionMetric, FROZEN_EVALUATION_CONDITION_IDS, summarize_robustness,
)

SEEDS = (17, 23, 42)
NAMES = {
    "image_unimodal": "Image only", "text_unimodal": "Text only",
    "early_fusion": "Early Fusion", "adaptive_fusion": "Adaptive Fusion",
}
FUSION = ("early_fusion", "adaptive_fusion")
METRICS = ("macro_f1_primary", "macro_f1_fixed_142", "accuracy")
MANIFEST_SHA = "8a88dafb6ba9c2f2782ecf97313c8b93c4193f3ee5eb43863f83da9f608a7da5"


def read_bound(path, expected):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Input digest differs from accepted identity: {path}")
    return content


def keyed(rows):
    result = {}
    for row in rows:
        key = row["family"], int(row["seed"]), row["condition"]
        if key in result:
            raise ValueError(f"Duplicate cell: {key}")
        result[key] = row
    return result


def score(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid score: {value}")
    return value


def read_authority():
    manifest = json.loads(read_bound(PREFLIGHT / "artifact_manifest.json", MANIFEST_SHA))
    files = {r["path"]: r["sha256"] for r in manifest["entries"]}
    def read_json(name):
        return json.loads(read_bound(PREFLIGHT / name, files[name]))

    roster = read_json("evaluation_roster.json")
    inventory = read_json("comparator_inventory.json")
    checkpoints = read_json("checkpoint_inventory.json")
    if tuple(roster["conditions"]) != FROZEN_EVALUATION_CONDITION_IDS:
        raise ValueError("Preflight conditions differ from the thesis contract")
    expected = keyed(roster["roster"])
    old = keyed(inventory["historical_dev_test"])
    unsupported = keyed(inventory["unavailable_independent_test"])
    if (len(expected), len(old), len(unsupported)) != (132, 128, 4):
        raise ValueError("Unexpected preflight cell counts")
    if set(old) != {k for k, r in expected.items() if r["historic_seed_condition_comparator"]}:
        raise ValueError("Historical keys differ from roster")
    if set(unsupported) != set(expected) - set(old):
        raise ValueError("Unmatched keys differ from roster")

    historic = {k: {"macro_f1_primary": score(r["score"])} for k, r in old.items()}
    by_name = {Path(r["path"]).name: r for r in inventory["sources"]}
    sources = {"early_fusion": "b2_packet049_secondary_metrics.csv",
               "adaptive_fusion": "b2_secondary_metrics.csv"}
    for family, basename in sources.items():
        src = by_name[basename]
        data = read_bound(ROOT / src["path"], src["sha256"])
        joined = set()
        for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
            if row["regime"] != "clean" or row["dataset"] != "fashion":
                continue
            if family == "early_fusion" and row["model"] != family:
                continue
            if family == "adaptive_fusion" and row["feature_mask"] != "full":
                continue
            key = family, int(row["seed"]), row["condition"]
            if key not in old or key in joined:
                raise ValueError(f"Unexpected or duplicate historical row: {key}")
            ref = old[key]
            if (row["checkpoint_sha256"] != ref["checkpoint_sha256"] or
                row["cell_identity"] != ref["cell_identity"] or int(row["sample_count"]) != 3555 or
                not math.isclose(score(row[METRICS[0]]), ref["score"], rel_tol=0, abs_tol=1e-12)):
                raise ValueError(f"Historical cell differs from preflight: {key}")
            historic[key].update({m: score(row[m]) for m in METRICS[1:]})
            joined.add(key)
        if joined != {k for k in old if k[0] == family}:
            raise ValueError(f"Incomplete historical secondary metrics for {family}")
    return expected, historic, checkpoints, inventory


def evaluate(rows, expected, historical):
    selected = keyed(rows)
    if selected.keys() != expected.keys():
        raise ValueError("Cell keys differ from roster")
    for key, row in selected.items():
        if "checkpoint_sha256" in row and row["checkpoint_sha256"] != expected[key]["checkpoint_sha256"]:
            raise ValueError(f"Selected checkpoint differs from roster: {key}")
    selected = {key: {m: score(row[m]) for m in METRICS} for key, row in selected.items()}
    cell_rows = []
    endpoints = []
    points = defaultdict(dict)
    for key in expected:
        family, seed, condition = key
        new = selected[key]
        old = historical.get(key, {})
        row = dict(family=family, seed=seed, condition=condition,
                   historical_status="matched" if old else "new_only")
        for metric in METRICS:
            row["selected_" + metric] = new[metric]
            row["historical_" + metric] = old.get(metric)
            row["change_" + metric] = new[metric] - old[metric] if metric in old else None
        for version, series in (("selected", selected), ("historical", historical)):
            clean = series.get((family, seed, "clean"), {}).get(METRICS[0])
            row[version + "_clean_macro_f1_primary"] = clean
            row[version + "_retention"] = None
            if family in FUSION:
                if clean is None or clean <= 0:
                    raise ValueError(f"Invalid clean denominator: {key}, {version}")
                row[version + "_retention"] = series[key][METRICS[0]] / clean
        row["change_retention"] = None
        if family in FUSION:
            row["change_retention"] = row["selected_retention"] - row["historical_retention"]
        for metric in (*METRICS, "retention"):
            for version in ("selected", "historical", "change"):
                value = row[version + "_" + metric]
                if value is not None:
                    points[family, condition, metric, version][seed] = value
        cell_rows.append(row)

    for family in FUSION:
        for seed in SEEDS:
            versions = {}
            for version, series in (("selected", selected), ("historical", historical)):
                result = summarize_robustness(
                    ConditionMetric("fashion", family, "clean", seed, c, series[family, seed, c][METRICS[0]])
                    for c in FROZEN_EVALUATION_CONDITION_IDS
                )
                versions[version] = {"mean_retention": result.mean_retention,
                    "worst_retention": result.worst_retention,
                    **{"auc_" + a.family: a.degradation_auc for a in result.family_degradation_aucs}}
                versions[version + "_worst_ids"] = "|".join(result.worst_condition_ids)
            for metric, new in versions["selected"].items():
                old = versions["historical"][metric]
                row = dict(family=family, seed=seed, metric=metric, selected=new,
                    historical=old, change=new-old,
                    selected_worst_conditions=versions["selected_worst_ids"] if metric=="worst_retention" else "",
                    historical_worst_conditions=versions["historical_worst_ids"] if metric=="worst_retention" else "")
                endpoints.append(row)
                for version in ("selected", "historical", "change"):
                    points[family, "stress_grid", metric, version][seed] = row[version]
    spreads = []
    for (family, condition, metric, version), values in points.items():
        spreads.append(dict(family=family, condition=condition, metric=metric, series=version,
            n=len(values), **{f"seed_{s}": values.get(s) for s in SEEDS},
            mean=statistics.mean(values.values()),
            sample_sd=statistics.stdev(values.values()) if len(values)>1 else None))
    return cell_rows, endpoints, spreads


def display(value):
    return "—" if value is None else f"{value:.4f}"


def signed(value):
    return f"{value:+.4f}"


def render(spreads, endpoints, checkpoints, inventory):
    lookup = {(r["family"], r["condition"], r["metric"], r["series"]):r for r in spreads}
    def metric(f, condition="clean", metric=METRICS[0], series="selected"):
        return lookup[f, condition, metric, series]
    stext = metric("text_unimodal")
    htext = metric("text_unimodal", series="historical")
    checkpoint = next(r for r in checkpoints["selected"] if r["family"]=="text_unimodal" and r["seed"]==17)
    vtext = next(r["score"] for r in inventory["historical_validation"] if r["family"]=="text_unimodal" and r["seed"]==17)
    lines = [
        "# D1 Fashion held-out training-recipe sensitivity",
        "",
        "The validation-selected checkpoints were evaluated on the same 3,555 Fashion test examples. "
        "The primary score is Macro-F1 over the 120 represented target classes. Accuracy and Macro-F1 "
        "over all 142 outputs accompany each selected score. All changes below are selected minus historical, "
        "on the same split, development seed and condition. Seed spreads use sample SD (denominator n − 1).",
        "", "## Clean test performance", "",
        "| Family | Seed 17 | Seed 23 | Seed 42 | Mean ± SD | Matched historical n | Mean historical | Mean matched change |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for f in NAMES:
        new, old, delta = (metric(f, series=v) for v in ("selected", "historical", "change"))
        lines.append(f"| {NAMES[f]} | " + " | ".join(display(new[f"seed_{s}"]) for s in SEEDS)
            + f" | {display(new['mean'])} ± {display(new['sample_sd'])} | {old['n']} | "
              f"{display(old['mean'])} | {signed(delta['mean'])} |")
    order = sorted(NAMES, key=lambda f: metric(f)["mean"], reverse=True)
    seed17_orders = {}
    for version in ("historical", "selected"):
        seed17_orders[version] = sorted(
            NAMES, key=lambda f: metric(f, series=version)["seed_17"], reverse=True)
    clean_gaps = [metric("early_fusion")[f"seed_{s}"] - stext[f"seed_{s}"] for s in SEEDS]
    lines += ["", "By mean selected clean Macro-F1 the observed ordering was " +
              ", ".join(NAMES[f] for f in order) + ". The image-only and text-only historical "
              "comparisons each have one observation at seed 17. The four selected unimodal scores at "
              "seeds 23 and 42 have no registered historical reference. An SD for a historical unimodal "
              "score or its change is undefined.",
              "", f"The selected text-only and Early Fusion means differed by "
              f"{abs(statistics.mean(clean_gaps)):.4f}. The Early-minus-text differences at seeds "
              "17, 23 and 42 were " + ", ".join(signed(value) for value in clean_gaps) +
              ". The leading family thus depended on the seed.",
              "", "At seed 17, where all four historical references exist, the historical clean ordering "
              "from highest to lowest was " + ", ".join(NAMES[f] for f in seed17_orders["historical"]) +
              ". The selected ordering at that same seed was " +
              ", ".join(NAMES[f] for f in seed17_orders["selected"]) + ".",
              "", f"At seed 17, historical and selected text-only Macro-F1 were {display(vtext)} and "
              f"{display(checkpoint['validation_macro_f1'])} on validation (132 represented classes), and "
              f"{display(htext['seed_17'])} and {display(stext['seed_17'])} on test. "
              "The original text recipe used learning rate 0.0001 and a 20-epoch cap. The validation "
              "screen selected learning rate 0.001 and a 50-epoch cap. Text was available in every clean test "
              "forward pass. Its frozen 768-dimensional embedding passes through two affine maps, "
              "768→256→142, whose composition is affine. These results measure how the existing linear "
              "head responds to the changed recipe. Its best validation epochs were 50, 49 and 50. "
              "Two runs reached the cap, so convergence remains unresolved.",
              "", "## Fusion under stress", "",
              "Each retention divides a condition’s primary Macro-F1 by the same checkpoint’s own clean "
              "Macro-F1. Mean retention weights all 20 conditions equally. Worst retention is the minimum "
              "within a seed and is averaged across seeds only after taking that minimum. Degradation AUC "
              "integrates retention over the clean, mild, medium and severe ranks (0, ⅓, ⅔, 1) with the "
              "trapezoidal rule. Higher AUC means greater retention. Retention can exceed one.",
              "", "| Endpoint | Early selected mean ± SD | Early matched change | Adaptive selected mean ± SD | Adaptive matched change |",
              "|---|---:|---:|---:|---:|"]
    for measure in dict.fromkeys(row["metric"] for row in endpoints):
        parts = []
        for family in FUSION:
            new = metric(family, "stress_grid", measure)
            delta = metric(family, "stress_grid", measure, "change")
            parts.extend([f"{display(new['mean'])} ± {display(new['sample_sd'])}", signed(delta['mean'])])
        label = measure.replace("auc_", "AUC ").replace("_", " ").capitalize().replace("Auc", "AUC")
        lines.append("| " + " | ".join([label, *parts]) + " |")
    lines.append("")
    positive = sum(metric(f, c, series="change")[f"seed_{s}"] > 0
                   for f in FUSION for c in FROZEN_EVALUATION_CONDITION_IDS[1:] for s in SEEDS)
    auc_metrics = [r["metric"] for r in endpoints if r["family"]==FUSION[0] and
                   r["seed"]==SEEDS[0] and r["metric"].startswith("auc_")]
    declines = sum(metric(f, "stress_grid", m, "change")["mean"] < 0 for m in auc_metrics for f in FUSION)
    lines += [f"Absolute primary Macro-F1 increased in {positive} of 120 matched stress cells. "
              f"Of the ten mean graded-family AUC comparisons, {declines} decreased. "
              "For Early Fusion and Adaptive Fusion, respectively, historical mean retention was " +
              " and ".join(display(metric(f, "stress_grid", "mean_retention", "historical")["mean"])
                           for f in FUSION) + ", and selected mean retention was " +
              " and ".join(display(metric(f, "stress_grid", "mean_retention")["mean"])
                           for f in FUSION) + ". Absolute score gains therefore coexisted with a lower "
              "average proportion of clean performance retained.", ""]
    for f in FUSION:
        worst = [r for r in endpoints if r["family"]==f and r["metric"]=="worst_retention"]
        rows = [metric(f, c, METRICS[0], "change") for c in FROZEN_EVALUATION_CONDITION_IDS[1:]]
        low, high = min(rows, key=lambda r:r["mean"]), max(rows, key=lambda r:r["mean"])
        lines += [f"For {NAMES[f]}, the mean change in absolute stress Macro-F1 ranged from "
                  f"{signed(low['mean'])} ({low['condition'].replace('_',' ')}) to {signed(high['mean'])} "
                  f"({high['condition'].replace('_',' ')}). The selected worst retention occurred at " +
                  ", ".join(f"{r['selected_worst_conditions'].replace('_',' ').replace('|',' / ')} "
                            f"(seed {r['seed']})" for r in worst) + ".", ""]
    ef, af = FUSION
    for version in ("historical", "selected"):
        gaps = [metric(ef, c, series=version)["mean"] - metric(af, c, series=version)["mean"]
                for c in FROZEN_EVALUATION_CONDITION_IDS[1:]]
        clean = metric(ef, series=version)["mean"] - metric(af, series=version)["mean"]
        lines += [f"For the {version} recipes, Early minus Adaptive averaged {signed(clean)} on clean and "
                  f"{signed(statistics.mean(gaps))} across the 20 stressed absolute scores. Early had higher "
                  f"mean Macro-F1 on {sum(g > 0 for g in gaps)} of 20 stress conditions "
                  f"({sum(g == 0 for g in gaps)} ties).", ""]
    lines += ["### Scores by stress condition", "",
              "Values are three-seed means. Each change was first calculated within seed. Each retention "
              "uses the clean score for that same seed and recipe.",
              "", "| Condition | Early Macro-F1 | Early change | Early retention | Adaptive Macro-F1 | Adaptive change | Adaptive retention |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for c in FROZEN_EVALUATION_CONDITION_IDS[1:]:
        fields = [c.replace("_", " ")]
        for f in FUSION:
            fields.extend([display(metric(f, c)["mean"]),
                           signed(metric(f, c, series="change")["mean"]),
                           display(metric(f, c, "retention")["mean"])])
        lines.append("| " + " | ".join(fields) + " |")
    lines += ["", "## Interpretation limits", ""]
    lines += ["The two independent heads and Early Fusion fitted on 22,398 head-fit examples. Adaptive "
              "fitted its gate and fusion components on 6,399 gate-fit examples with frozen, calibrated "
              "producers. Cross-family gaps therefore describe these complete protocols with unequal "
              "fitting exposure. Historical Adaptive permuted gate-fit membership each epoch and D1 "
              "reused a fixed order. Its historical-to-selected changes combine recipe and ordering effects.",
              "", "These are descriptive comparisons across three development seeds. The 128 historical "
              "matches use accepted aggregate scores. Sample-level pairing, per-example changes and "
              "population-level significance cannot be established from these aggregates. The final-seed "
              "confirmatory results concern a separate protocol.",
              "", "The per-cell table includes all 132 selected results, the 128 historical primary "
              "scores and the 126 historical fusion results with secondary scores. The endpoint and "
              "seed-summary files retain full precision. Blank fields denote unavailable comparisons or "
              "undefined SDs. [Cell comparisons](cell_comparisons.csv) · [Robustness by seed]"
              "(robustness_by_seed.csv) · [Individual seeds, means and sample SDs](seed_summary.csv)", ""]
    return "\n".join(lines)


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell_metrics", type=Path)
    args = parser.parse_args()
    expected, historical, checkpoints, inventory = read_authority()
    data = args.cell_metrics.read_bytes()
    rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    cells, endpoints, spreads = evaluate(rows, expected, historical)
    input_sha = hashlib.sha256(data).hexdigest()
    report = render(spreads, endpoints, checkpoints, inventory) + (
        "\nThe selected metric CSV has SHA-256 `" + input_sha + "`. The comparison roster and "
        "validation-selected checkpoint identities are bound by the accepted preflight manifest "
        "with SHA-256 `" + MANIFEST_SHA + "`. [Accepted preflight](../../d1_c4_preflight/artifact_manifest.json) · "
        "[Validation results](../../../2026-11-18/priority4/d1_validation_training/d1_manager_report.md) · "
        "[Thesis robustness implementation](../../../../../src/robust_mm/evaluation/robustness.py)\n")
    for name, values in (("cell_comparisons", cells), ("robustness_by_seed", endpoints), ("seed_summary", spreads)):
        write_table(HERE / f"{name}.csv", values)
    (HERE / "D1_RESULTS.md").write_text(report, encoding="utf-8", newline="\n")
    print(f"{len(cells)} selected cells, {len(historical)} matched, {len(endpoints)} robustness endpoints; "
          f"input sha256 {input_sha}")


if __name__ == "__main__":
    main()
