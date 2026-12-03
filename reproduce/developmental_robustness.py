"""Reproduce developmental robustness summaries and one Fashion class-error analysis."""
import csv
import hashlib
import itertools
import json
import math
import runpy
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/developmental_robustness"
SEEDS = (17, 23, 42)
MODELS = ("early_fusion", "late_fusion", "gmu", "entropy_weighted_late_fusion")
REGIMES = ("clean", "modality_dropout", "robust_mixed_quality")
# Sample count, output dimension, represented test basis, available secondary metrics.
TASKS = {
    "fashion": (3555, 142, 120, ("accuracy", "macro_f1_fixed_142")),
    "mmimdb": (7799, 23, 23, ("micro_f1", "map_auprc")),
    "n24news": (6096, 24, 24, ("accuracy",)),
}
GRADES = {
    "gaussian_blur": (1., 2., 4.),
    "gaussian_noise": (.05, .1, .2),
    "jpeg": (75., 50., 25.),
    "token_deletion": (.15, .3, .5),
    "truncation": (.75, .5, .25),
}
LEVELS = ("mild", "medium", "severe")
CONDITIONS = {"missing_image": ("missing_modality", None, None),
              "missing_text": ("missing_modality", None, None),
              "wrong_image": ("semantic_conflict", None, None),
              "wrong_text": ("semantic_conflict", None, None),
              "combined_medium": ("combined_raw_degradation", 2, None)}
for family, values in GRADES.items():
    for rank, (level, raw) in enumerate(zip(LEVELS, values), 1):
        CONDITIONS[f"{family}_{level}"] = (family, rank, raw)
ALL = ("clean", *CONDITIONS)
TOL = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y, name):
    require(math.isclose(x, float(y), abs_tol=TOL, rel_tol=0), f"Incorrect {name}")


def score(value):
    v = float(value)
    require(0 <= v <= 1, "Invalid absolute score")
    return v


def count(value):
    require(value.isascii() and value.isdecimal(), "Invalid nonnegative integer count")
    return int(value)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def index(name, fields, roster):
    result = {}
    for row in read(DATA/name):
        key = tuple(row[k] for k in fields.split())
        require(key not in result, f"Duplicate key in {name}")
        result[key] = row
    require(result.keys() == roster, f"Incorrect roster in {name}")
    return result


def compare(values, row, stem=""):
    require((row["n"], row["seeds"]) == ("3", "17;23;42"), "Incorrect developmental cohort")
    close(statistics.mean(values), row[stem+"mean"], stem+"mean")
    close(statistics.stdev(values), row[stem+"sample_sd_ddof1"], stem+"sample SD")


def developmental():
    groups = set(itertools.product(TASKS, MODELS, REGIMES))
    contexts = {g+(str(s),) for g in groups for s in SEEDS}
    prefix = "dataset model regime"
    scores = index("scores.csv", prefix+" seed condition", {k+(c,) for k in contexts for c in ALL})
    configs = index("configurations.csv", prefix, groups)
    summaries = index("conditions.csv", prefix+" condition", {g+(c,) for g in groups for c in CONDITIONS})
    area_rows = index("areas.csv", prefix+" family", {g+(f,) for g in groups for f in GRADES})
    missing = index("missing_inputs.csv", "dataset metric", set(itertools.product(TASKS, ("clean_score","missing_image","missing_text"))))
    secondary = {"accuracy", "macro_f1_fixed_142", "micro_f1", "map_auprc"}
    results = {}
    for g in sorted(groups):
        ds = g[0]
        n, width, _, available = TASKS[ds]
        # Each metric maps to three seed values in registered order.
        vectors = {}
        def add(key, value):
            vectors.setdefault(key, []).append(value)
        worst_ids = []
        for seed in SEEDS:
            series = {c:scores[g+(str(seed),c)] for c in ALL}
            for r in series.values():
                require((count(r["sample_count"]), count(r["output_dimension"]), r["primary_metric_name"])
                        == (n, width, "macro_f1_primary"), "Incorrect test metric or population")
                require(r["frozen_threshold"] == ("0.3" if ds=="mmimdb" else ""), "Incorrect threshold role or value")
                require(all(not r[m] for m in secondary.difference(available)), "Unexpected secondary metric")
            anchor = score(series["clean"]["macro_f1_primary"])
            require(anchor > 0, "Undefined own-clean retention")
            add("clean", anchor)
            ratios = {}
            for c in CONDITIONS:
                absolute = score(series[c]["macro_f1_primary"])
                ratios[c] = absolute / anchor
                add("absolute/"+c, absolute)
                add("retention/"+c, ratios[c])
            worst = min(ratios.values())
            worst_ids.append({"seed":seed, "condition_ids":sorted(c for c,v in ratios.items() if abs(v-worst)<=1e-15)})
            add("mean_retention_20", statistics.mean(ratios.values()))
            add("worst_retention", worst)
            for family in GRADES:
                points = [1.] + [ratios[family+"_"+level] for level in LEVELS]
                add("area/"+family, sum(left+right for left,right in itertools.pairwise(points)) / 6)
            for metric in available:
                add(metric+"/clean", score(series["clean"][metric]))
                add(metric+"/stressed", statistics.mean(score(series[c][metric]) for c in CONDITIONS))
        for k, stem in (("clean","clean_score_"),("mean_retention_20","mean_retention_20_"),("worst_retention","worst_retention_")):
            compare(vectors[k], configs[g], stem)
        require(worst_ids == json.loads(configs[g]["worst_condition_ids_by_seed_json"]), "Incorrect worst-condition identities")
        for c, specification in CONDITIONS.items():
            r = summaries[g+(c,)]
            metadata = tuple(float(r[k]) if r[k] else None for k in ("severity_rank","raw_severity"))
            require((r["family"], *metadata)==specification, "Incorrect condition or severity ordering")
            require(r["metric_name"]=="macro_f1_primary", "Incorrect condition metric")
            compare(vectors["absolute/"+c], r, "task_score_")
            compare(vectors["retention/"+c], r, "retention_")
        for f in GRADES:
            r = area_rows[g+(f,)]
            require(r["coordinate_contract"]=="severity_rank_normalized_with_clean_anchor", "Incorrect severity coordinates")
            compare(vectors["area/"+f], r)
        if g[1:] == ("early_fusion","clean"):
            for name in ("clean_score","missing_image","missing_text"):
                r = missing[ds,name]
                require(r["row_scope"]=="early_fusion_clean", "Incorrect missing-input model")
                compare(vectors["clean" if name=="clean_score" else "absolute/"+name], r)
        results[g] = vectors
    return results


def error_case():
    scope = json.loads((DATA/"case_totals.json").read_text(encoding="utf8"))
    require(scope["selected_scope"]==dict(dataset="fashion", model="adaptive_full", regime="modality_dropout", seed=101, condition="wrong_image"), "Incorrect error-analysis cohort")
    by_condition = index("case_selection.csv","condition",{(c,) for c in ALL})
    for r in by_condition.values():
        require(tuple(r[k] for k in ("dataset","arm","regime","final_seed","primary_metric_name","sample_count"))==
                ("fashion","adaptive_full","modality_dropout","101","macro_f1_primary","3555"), "Incorrect error-selection context")
        score(r["macro_f1_primary"])
        score(r["accuracy"])
    chosen = min(CONDITIONS, key=lambda c:(score(by_condition[c,]["macro_f1_primary"]),c))
    require(chosen==scope["selected_scope"]["condition"], "Incorrect selected failure condition")
    # The published class codebook and aggregate supports refer to the same test population.
    ref = ROOT/"data/fashion_sensitivity"
    labels = json.loads((ref/"lexical_rule.json").read_text(encoding="utf8"))["canonical_labels_in_index_order"]
    supports = {r["target_index"]:count(r["support"]) for r in read(ref/"class_matches.csv")
                if r["split"]=="test" and r["dictionary"]=="canonical" and r["visibility"]=="full"}
    require(len(labels)==len(supports)==142, "Incorrect Fashion class basis")
    classes = index("class_errors.csv","class_id",{(i,) for i,n in supports.items() if n})
    require(len(classes)==scope["supported_class_count"]==120, "Incorrect represented-class count")
    totals = Counter()
    table = []
    for (i,), r in classes.items():
        require(labels[int(i)]==r["class_label"], "Incorrect class-label binding")
        n,a,b,lost,gained,flips = [count(r[k]) for k in ("support","clean_correct","wrong_image_correct","clean_correct_lost","stress_correct_gained","prediction_flip_count")]
        require(0<n==supports[i] and a<=n and b<=n, "Incorrect class support or correct count")
        both, neither = a-lost, n-a-gained
        require(both>=0 and neither>=0 and b==both+gained, "Inconsistent paired correctness counts")
        other = flips-lost-gained
        require(0<=other<=neither, "Inconsistent label flips")
        rates = ((n-a)/n, (n-b)/n, (lost-gained)/n)
        for rate,key in zip(rates,("clean_error_rate","wrong_image_error_rate","error_rate_increase")):
            close(rate,r[key],key)
        table.append(dict(id=int(i),label=r["class_label"],support=n,clean=a,wrong=b,lost=lost,gained=gained,flips=flips,
                          recall_clean=a/n,recall_wrong=b/n,clean_error=rates[0],wrong_error=rates[1],increase_pp=100*rates[2]))
        totals.update(dict(support=n,clean=a,wrong=b,lost=lost,gained=gained,flips=flips,both=both,neither=neither,wrong_to_other_wrong=other))
    require(totals["support"]==scope["sample_count"]==3555, "Incorrect total support")
    for k, ref_key in (("lost","overall_clean_correct_lost"),("gained","overall_stress_correct_gained"),("flips","overall_prediction_flip_count")):
        require(totals[k]==scope[ref_key], "Incorrect total "+k)
    for k,c,ref_key in (("clean","clean","clean_accuracy_recomputed"),("wrong",chosen,"wrong_image_accuracy_recomputed")):
        accuracy=totals[k]/totals["support"]
        close(accuracy,scope[ref_key],"overall accuracy")
        close(accuracy,by_condition[c,]["accuracy"],"selected condition accuracy")
    return totals, sorted(table,key=lambda r:(-r["lost"],r["id"]))


def main():
    runpy.run_path(str(ROOT/"replay.py"))["verify_files"]()
    results = developmental()
    totals, classes = error_case()
    binding = hashlib.sha256()
    for path in sorted(DATA.iterdir(),key=lambda p:p.name):
        binding.update((path.name+" "+hashlib.sha256(path.read_bytes()).hexdigest()+"\n").encode())
    require(binding.hexdigest()=="013c68d8185fd7702866ece843d40fcb2f869db294af92d90ddc3958d6acb365", "Developmental robustness source binding differs")
    print("Developmental test results. Seed means (17, 23, 42); minima taken within seed.")
    print("Dataset  Model                         Regime                Clean F1  Mean retention  Worst retention")
    for (ds,model,regime),v in results.items():
        print(f"{ds:8} {model:29} {regime:21} {statistics.mean(v['clean']):.6f}  {statistics.mean(v['mean_retention_20']):.6f}        {statistics.mean(v['worst_retention']):.6f}")
    print("36 configurations, 2,268 absolute cell scores, 720 condition summaries and 180 graded areas.")
    print(f"Fashion seed 101, original Adaptive modality dropout: {totals['lost']} lost, {totals['gained']} gained; {totals['flips']} label changes including {totals['wrong_to_other_wrong']} between incorrect labels.")
    print(f"Accuracy: {100*totals['clean']/3555:.2f}% clean; {100*totals['wrong']/3555:.2f}% wrong image.")
    print("Five largest clean-correct loss counts (error-rate changes in percentage points):")
    for r in classes[:5]:
        print(f"  {r['label']}: {r['lost']} lost, {r['gained']} gained, {r['support']} products, {r['increase_pp']:+.1f} pp")


if __name__=="__main__":
    main()

