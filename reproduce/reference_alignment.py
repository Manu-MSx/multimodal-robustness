"""Offline calculations on aggregate exports. No additional Python packages."""
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
SEEDS = {101, 211, 307, 401, 503}

def read(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def require(ok, message):
    if not ok:
        raise ValueError(message)

def equal(actual, saved, label):
    require(math.isclose(actual, float(saved), abs_tol=1e-12, rel_tol=0), label)

def reference_panel():
    folder = DATA / "references"
    scores = defaultdict(dict)
    for row in read(folder, "combined_seed_scores.csv"):
        key = (row["dataset"], row["architecture"])
        seed = int(row["seed"])
        require(seed not in scores[key], "Duplicate panel seed")
        scores[key][seed] = float(row["macro_f1_primary"])
    summaries = read(folder, "combined_panel.csv")
    require(len(summaries) == len(scores) == 18, "Expected 18 summary groups")
    for row in summaries:
        key = (row["dataset"], row["architecture"])
        values = scores.pop(key)
        require(set(values) == SEEDS and int(row["n"]) == 5, "Unexpected seed cohort")
        for seed, value in values.items():
            equal(value, row[f"seed_{seed}"], "Panel seed score")
        equal(statistics.mean(values.values()), row["mean_clean_test_macro_f1"], "Panel mean")
        equal(statistics.stdev(values.values()), row["sample_sd_ddof1"], "Panel sample SD")
    print("PASS: 90 final clean scores, 18 five-seed means and 18 sample SDs (ddof=1).")

def schedule_comparisons():
    folder = DATA / "alignment"
    ends = {}
    for row in read(folder, "endpoints.csv"):
        key = (row["dataset"], row["seed"], float(row["coefficient"]), row["policy"], int(row["cap"]))
        require(key not in ends, "Duplicate endpoint")
        ends[key] = row
    require(len(ends) == 250, "Expected 250 saved endpoints")
    transitions = {"equal": (("archived", 100), ("candidate", 100)),
                   "combined": (("archived", 100), ("candidate", 125)),
                   "additional": (("candidate", 100), ("candidate", 125)),
                   "late_115_to_125": (("candidate", 115), ("candidate", 125))}
    def endpoints(dataset, seed, coefficient, comparison, metric):
        return tuple(float(ends[(dataset, seed, coefficient, policy, cap)][metric + "_f1"])
                     for policy, cap in transitions[comparison])
    groups = defaultdict(dict)
    signs = defaultdict(list)
    for row in read(folder, "paired_contrasts.csv"):
        ds, seed, cf, comp, ep = (row["dataset"], row["seed"], float(row["coefficient"]),
                                   row["comparison"], row["endpoint"])
        a, b = endpoints(ds, seed, cf, comp, ep)
        x, y = endpoints(ds, seed, 0, comp, ep)
        before, after = a - x, b - y
        for name, value in (("from_contrast", before), ("to_contrast", after), ("shift", after-before)):
            equal(value, row[name], "Paired " + name)
        if ep == "selected" and comp in {"equal", "combined"}:
            signs[(ds, seed, cf)].append(before * after > 0)
        values = groups[(ds, cf, comp, ep)]
        require(seed not in values, "Duplicate contrast")
        values[seed] = (before, after, after-before)
    summaries = read(folder, "group_summary.csv")
    require(len(summaries) == len(groups) == 48, "Unexpected number of contrast groups")
    for row in summaries:
        values = groups.pop((row["dataset"], float(row["coefficient"]), row["comparison"], row["endpoint"]))
        require({int(s) for s in values} == SEEDS, "Unexpected contrast cohort")
        for label, vals in zip(("from_contrast", "to_contrast", "shift"), zip(*values.values())):
            equal(statistics.mean(vals), row[label+"_mean"], "Contrast group mean")
            equal(statistics.stdev(vals), row[label+"_sample_sd"], "Contrast group sample SD")
    require(len(signs) == 40 and all(v == [True, True] for v in signs.values()), "Matched contrast directions")
    gates = read(folder, "gates.csv")
    require(len(gates) == 320, "Unexpected gate count")
    seen = set()
    breaches = 0
    cases = set()
    for row in gates:
        ds, seed, cf, comp = row["dataset"], row["seed"], float(row["coefficient"]), row["comparison"]
        key = (row["scope"], ds, seed, cf, comp)
        require(key not in seen and row["scope"] in {"arm", "pair"}, "Duplicate or unknown gate")
        seen.add(key)
        a,b = endpoints(ds, seed, cf, comp, "selected")
        delta = b-a
        if row["scope"] == "pair":
            x,y = endpoints(ds, seed, 0, comp, "selected")
            delta = (b-y)-(a-x)
        equal(delta, row["shift"], "Gate shift")
        for cutoff, field in [(0.0025,"breach_0p0025"),(0.005,"breach_0p005"),(0.010,"breach_0p010")]:
            require(str(abs(delta) > cutoff) == row[field], "Gate threshold")
        breaches += abs(delta) > .005
        if abs(delta) > .005:
            cases.add((ds, seed, cf))
    require(breaches == 8 and len(cases) == 3, "Unexpected primary gate count")
    print("PASS: 240 paired validation contrasts, 48 five-seed summaries and 320 checks; 8 exceed 0.005 across 3 cases. All 40 contrast directions persisted.")

if __name__ == "__main__":
    reference_panel()
    schedule_comparisons()
