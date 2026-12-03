"""Replay the Fashion fitting-sensitivity and description evidence with standard Python."""
import csv
import hashlib
import itertools
import json
import math
import runpy
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/fashion_sensitivity"
FAMILIES = ("image_unimodal", "text_unimodal", "early_fusion", "adaptive_fusion")
FUSIONS = FAMILIES[2:]
SEEDS = (17, 23, 42)
GRADED = ("gaussian_noise", "gaussian_blur", "jpeg", "token_deletion", "truncation")
LEVELS = ("mild", "medium", "severe")
STRESS = ("missing_image", "missing_text", "wrong_image", "wrong_text", "combined_medium") + tuple(
    f"{family}_{level}" for family, level in itertools.product(GRADED, LEVELS)
)
TOLERANCE = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(actual, expected, what):
    require(math.isclose(actual, float(expected), rel_tol=0, abs_tol=TOLERANCE), what)


def score(value):
    x = float(value)
    require(0 <= x <= 1, "Invalid Macro-F1 score")
    return x


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        require(k not in result, "Duplicate aggregate key")
        result[k] = row
    return result


def select_recipe(keys, runs):
    scores = {k: score(runs[k]["best_validation_macro_f1"]) for k in keys}
    highest = max(scores.values())
    eligible = [k for k, value in scores.items() if highest - value <= .0001]
    # Each context within a family has a unique (cap, rate), so no ID tiebreak is needed.
    return min(eligible, key=lambda k: (k[4], k[3]))


def search():
    def key(r):
        return r["phase"], r["family"], int(r["seed"]), float(r["learning_rate"]), int(r["epoch_cap"])
    runs = indexed(read("search_runs.csv"), key)
    histories = defaultdict(dict)
    for r in read("search_epochs.csv"):
        k, ep = key(r), int(r["completed_epoch"])
        require(ep not in histories[k], "Duplicate validation epoch")
        histories[k][ep] = score(r["validation_macro_f1"])
    require(histories.keys() == runs.keys(), "Search history roster")
    for k, epochs in histories.items():
        require(set(epochs) == set(range(1, k[-1] + 1)), "Incomplete validation horizon")
        best = max(sorted(epochs), key=epochs.get)
        require(best == int(runs[k]["best_epoch"]), "Incorrect first best epoch")
        close(epochs[best], runs[k]["best_validation_macro_f1"], "Incorrect best validation score")
    grid = set(itertools.product(("screen",), FAMILIES, (17,), (.0001, .0003, .001), (20, 50)))
    require({k for k in runs if k[0] == "screen"} == grid, "Incorrect validation screening cohort")
    accepted = indexed(read("selected_validation.csv"), lambda r: r["family"])
    require(set(accepted) == set(FAMILIES), "Recipe summary roster")
    expected = grid.copy()
    result = {}
    for family in FAMILIES:
        winner = select_recipe((k for k in grid if k[1] == family), runs)
        rate, cap = winner[3:]
        ref = accepted[family]
        require((rate, cap) == (float(ref["selected_learning_rate"]), int(ref["selected_epoch_cap"])), "Incorrect selected recipe")
        keys = [winner] + [("confirmation", family, seed, rate, cap) for seed in SEEDS[1:]]
        expected.update(keys)
        require(all(k in runs for k in keys), "Missing selected-recipe confirmation")
        scores = [score(runs[k]["best_validation_macro_f1"]) for k in keys]
        peaks = [int(runs[k]["best_epoch"]) for k in keys]
        require(peaks == list(map(int, ref["best_epochs"].split("|"))), "Incorrect selected peak epochs")
        for seed, value in zip(SEEDS, scores):
            close(value, ref[f"seed{seed}_best_validation_macro_f1"], "Incorrect validation seed binding")
        mean, sd = statistics.mean(scores), statistics.stdev(scores)
        close(mean, ref["mean_validation_macro_f1"], "Incorrect validation mean")
        close(sd, ref["sample_sd_ddof1"], "Incorrect validation sample SD")
        result[family] = dict(rate=rate, cap=cap, peaks=peaks, mean=mean, sd=sd)
    require(expected == runs.keys(), "Unexpected validation cohort")
    return result


def sensitivity():
    cells = indexed(read("test_cells.csv"), lambda r: (r["family"], int(r["seed"]), r["condition"]))
    clean = set(itertools.product(FAMILIES, SEEDS, ("clean",)))
    stressed = set(itertools.product(FUSIONS, SEEDS, STRESS))
    require(cells.keys() == clean | stressed, "Incorrect test cell roster")
    groups = defaultdict(dict)
    positive = 0
    for (family, seed, condition), r in cells.items():
        historical = family in FUSIONS or seed == 17
        require(r["historical_status"] == ("matched" if historical else "new_only"), "Historical counterpart binding")
        reference = cells[family, seed, "clean"]
        values, ratios = {}, {}
        for series in ("selected", "historical"):
            field = series + "_macro_f1_primary"
            clean_field = series + "_clean_macro_f1_primary"
            if series == "historical" and not historical:
                require(all(not r[f] for f in (field, clean_field, "change_macro_f1_primary")), "Unregistered historical score")
                continue
            value, own = score(r[field]), score(reference[field])
            close(own, r[clean_field], "Wrong own-clean denominator")
            values[series] = value
            if family in FUSIONS:
                require(own > 0, "Undefined retention denominator")
                ratios[series] = value / own
        if historical:
            values["change"] = values["selected"] - values["historical"]
            close(values["change"], r["change_macro_f1_primary"], "Mismatched paired absolute change")
            positive += int(condition != "clean" and values["change"] > 0)
        if ratios:
            ratios["change"] = ratios["selected"] - ratios["historical"]
            for series, value in ratios.items():
                close(value, r[series+"_retention"] if series != "change" else r["change_retention"], "Mismatched paired retention")
        else:
            require(all(not r[s+"_retention"] for s in ("selected","historical","change")), "Unexpected unimodal retention")
        for metric, series_values in (("macro_f1_primary", values), ("retention", ratios)):
            for series, value in series_values.items():
                groups[family, condition, metric, series][seed] = value
    for family, seed in itertools.product(FUSIONS, SEEDS):
        measures = {}
        for series in ("historical", "selected"):
            retained = {c:groups[family, c, "retention", series][seed] for c in STRESS}
            metrics = {"mean_retention":statistics.mean(retained.values()), "worst_retention":min(retained.values())}
            for damage in GRADED:
                points = [1.] + [retained[damage+"_"+level] for level in LEVELS]
                metrics["auc_"+damage] = sum(a+b for a,b in itertools.pairwise(points)) / 6
            measures[series] = metrics
        measures["change"] = {m:v - measures["historical"][m] for m,v in measures["selected"].items()}
        for s, metrics in measures.items():
            for m, value in metrics.items():
                groups[family, "stress_grid", m, s][seed] = value
    summaries = indexed(read("test_summaries.csv"), lambda r: tuple(r[k] for k in ("family","condition","metric","series")))
    require(summaries.keys() == groups.keys(), "Test summary roster")
    for k, values in groups.items():
        ref = summaries[k]
        require(int(ref["n"]) == len(values), "Incorrect matched seed denominator")
        for seed in SEEDS:
            expected = ref[f"seed_{seed}"]
            if seed in values:
                close(values[seed], expected, "Incorrect paired seed summary")
            else:
                require(expected == "", "Unavailable seed substituted")
        close(statistics.mean(values.values()), ref["mean"], "Incorrect test summary mean")
        if len(values) > 1:
            close(statistics.stdev(values.values()), ref["sample_sd"], "Incorrect test sample SD")
        else:
            require(ref["sample_sd"] == "", "Undefined SD for one observation")
    return groups, positive


def budget():
    runs = defaultdict(dict)
    for r in read("text_budget_epochs.csv"):
        epoch = int(r["epoch"])
        require(int(r["seed"]) == 17 and int(r["cumulative_updates"]) == epoch*350, "Text diagnostic seed/update binding")
        require(epoch not in runs[r["run"]], "Duplicate text diagnostic epoch")
        runs[r["run"]][epoch] = score(r["validation_macro_f1"])
    require(set(runs) == {"archived_cosine_50","fresh_cosine_75"}, "Text diagnostic cohort")
    targets = json.loads((DATA/"text_budget_targets.json").read_text(encoding="utf-8"))
    results = {}
    for name, horizons in (("archived_cosine_50",(50,)),("fresh_cosine_75",(50,65,75))):
        scores = runs[name]
        require(set(scores) == set(range(1,max(horizons)+1)), "Unobserved or missing text diagnostic epoch")
        for h in horizons:
            ep = max(range(1,h+1),key=scores.get)
            k = name.split("_")[0]+"_"+str(h)
            require(ep == targets[k]["completed_epoch"], "Incorrect budget diagnostic selection")
            close(scores[ep], targets[k]["validation_macro_f1"], "Incorrect budget diagnostic best")
            results[k] = dict(through=h, updates=h*350, peak_epoch=ep, peak_updates=350*ep, best=scores[ep], last=scores[h])
    fresh, archived = runs["fresh_cosine_75"], results["archived_50"]["best"]
    require(min(e for e,v in fresh.items() if v>archived) == targets["first_epoch_above_archived_peak"], "First archived-peak crossing")
    for key,v in (("equal_17500_updates_endpoint_delta", fresh[50]-runs["archived_cosine_50"][50]),
                  ("equal_17500_updates_selected_delta",results["fresh_50"]["best"]-archived),
                  ("gain_after_50",results["fresh_75"]["best"]-results["fresh_50"]["best"]),
                  ("gain_after_65",results["fresh_75"]["best"]-results["fresh_65"]["best"])):
        close(v, targets[key], "Incorrect schedule or budget contrast")
    return results


def lexical():
    rule = json.loads((DATA/"lexical_rule.json").read_text(encoding="utf-8"))
    labels = rule["canonical_labels_in_index_order"]
    require(len(labels) == len(set(labels)) == 142, "Incorrect category dictionary")
    counts = indexed(read("description_counts.csv"), lambda r:(r["dictionary"],r["visibility"]))
    classes = indexed(read("class_matches.csv"), lambda r:(r["dictionary"],r["visibility"],int(r["target_index"])))
    dictionaries = ("canonical","canonical_plus_aliases")
    views = ("full","visible")
    require(set(classes) == set(itertools.product(dictionaries,views,range(142))), "Class coverage roster")
    require(set(counts) == set(itertools.product((*dictionaries,"alias_only"),views)), "Lexical count roster")
    totals = {}
    for view in views:
        for d in dictionaries:
            den = hits = represented = 0
            for i in range(142):
                r = classes[d,view,i]
                n, value = int(r["support"]), int(r["own_hits"])
                require(r["split"]=="test" and n==int(classes["canonical","full",i]["support"]), "Wrong lexical cohort or class denominator")
                require(0 <= value <= n and value <= int(classes[d,"full",i]["own_hits"])
                        and value <= int(classes["canonical_plus_aliases",view,i]["own_hits"]), "Inconsistent class match subset")
                den += n
                hits += value
                represented += n > 0
            require(den==3555 and represented==120, "Incorrect description denominator or class basis")
            totals[d,view] = hits
        totals["alias_only",view] = totals["canonical_plus_aliases",view] - totals["canonical",view]
    for k, hits in totals.items():
        r = counts[k]
        require(r["split"]=="test" and r["flag"]=="own" and int(r["all_records"])==3555, "Incorrect description denominator or flag")
        require(hits == int(r["count"]), "Lexical sum differs from class counts")
        close(hits/3555, r["fraction_all"], "Incorrect lexical fraction")
    # Invented phrase with a canonical match and several alias matches for one target.
    fn = runpy.run_path(str(ROOT/"reproduce/fashion_words.py"))
    vocab = fn["dictionary"](labels,rule["supplementary_aliases_by_canonical_label"])
    hits = fn["occurrences"](fn["words"]("TSHIRTS, t-shirt and T shirts"), vocab)
    own = [h for h in hits if h.target == labels.index("Tshirts")]
    require({h.kind for h in own}=={"alias","canonical"} and fn["flags"](own,labels.index("Tshirts"))["own"], "Synthetic dictionary union")
    require(all(not fn["visible"](h,0,h.end-1) for h in own), "Synthetic partial-token visibility")
    return totals


def main():
    runpy.run_path(str(ROOT/"replay.py"))["verify_files"]()
    recipes = search()
    groups, positive = sensitivity()
    selected_epochs = budget()
    counts = lexical()
    # Bind the projected data to the reviewed edition even if a local checksum list is regenerated.
    digest = hashlib.sha256()
    for path in sorted(DATA.iterdir(),key=lambda p:p.name):
        digest.update((path.name+" "+hashlib.sha256(path.read_bytes()).hexdigest()+"\n").encode())
    require(digest.hexdigest()=="4360abaf42b4000b5c0f44ba4975ce8399a5ea95bcd7662b688749593ae85ee2", "Fashion aggregate source binding differs")
    for family, r in recipes.items():
        print(f"{family}: validation LR {r['rate']}, cap {r['cap']}, peaks {r['peaks']}, mean {r['mean']:.6f}, sample SD {r['sd']:.6f}")
        for s in ("historical","selected","change"):
            vals = groups[family,"clean","macro_f1_primary",s]
            print(f"  clean test {s}: mean {statistics.mean(vals.values()):.6f} (n={len(vals)})")
        if family in FUSIONS:
            for s in ("historical","selected","change"):
                absolute = statistics.mean(groups[family,c,"macro_f1_primary",s][seed] for c,seed in itertools.product(STRESS,SEEDS))
                retention = statistics.mean(groups[family,"stress_grid","mean_retention",s].values())
                print(f"  stress {s}: mean absolute Macro-F1 {absolute:.6f}; mean own-clean retention {retention:.6f}")
    print(f"32 validation runs; 132 test scores, 128 historical matches; {positive}/120 positive paired stress-score changes.")
    for name,r in selected_epochs.items():
        print(f"Seed 17 validation {name}: best {r['best']:.6f} at epoch {r['peak_epoch']}, endpoint {r['last']:.6f} after {r['updates']} updates.")
    for view in ("full","visible"):
        for d in ("canonical","alias_only","canonical_plus_aliases"):
            v=counts[d,view]
            print(f"Own-category match ({view}, {d}): {v}/3555 ({100*v/3555:.4f}%).")


if __name__ == "__main__":
    main()

