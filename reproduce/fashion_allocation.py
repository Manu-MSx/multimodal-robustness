"""Replay the single-seed Fashion fusion-fitting allocation from aggregate measurements."""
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
DATA = ROOT / "data/fashion_allocation"
ARMS = ("small", "large", "late")
HORIZONS = {"producer": 20, "small_lr_0001": 20, "small_lr_001": 20, "small": 40, "large": 40}
MASKS = ("both_present", "image_only", "text_only")
GRADED = tuple(f+"_"+s for f in ("gaussian_noise", "gaussian_blur", "jpeg", "token_deletion", "truncation")
               for s in ("mild", "medium", "severe"))
STRESS = ("missing_image", "missing_text", *GRADED, "wrong_image", "wrong_text", "combined_medium")
CONDITIONS = ("clean", *STRESS)
COMPARISONS = (("large", "small"), ("small", "late"), ("large", "late"))
BINDING = "6d0aa7245dbab5ba376c92522cb33e172108354700332ade617ab2b86ccb7ce1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(name, keys, expected):
    with (DATA/(name+".csv")).open(encoding="utf-8", newline="") as stream:
        index = {}
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in keys)
            require(key not in index, "Duplicate "+name)
            index[key] = row
    require(set(index) == set(expected), "Wrong roster in "+name)
    return index


def number(row, field, upper=1):
    v = float(row[field])
    require(math.isfinite(v) and 0 <= v <= upper, "Invalid "+field)
    return v


def equal(x, y, field):
    require(math.isclose(x, float(y), abs_tol=1e-12, rel_tol=0), "Mismatch in "+field)


def validation():
    grid = ((arm, str(b)) for arm, cap in HORIZONS.items() for b in range(cap+1))
    records = table("validation", ("series", "block"), grid)
    summaries = {}
    for series, cap in HORIZONS.items():
        scores = []
        steps = 300 if series == "producer" else 150
        for b in range(cap+1):
            row = records[series, str(b)]
            require(row["split"] == "validation" and int(row["updates"]) == b*steps, "Wrong validation clock")
            count = "" if series.startswith("small_lr_") else "8889"
            require(row["validation_sample_count"] == count, "Wrong validation population")
            scores.append(number(row, "validation_macro_f1"))
            number(row, "validation_loss", math.inf)
            if b:
                number(row, "training_loss", math.inf)
                number(row, "training_macro_f1")
            else:
                require(row["training_loss"] == row["training_macro_f1"] == "", "Unexpected initialization training metric")
            for field in ("learning_rate_before_epoch", "learning_rate_after_epoch"):
                number(row, field)
        cutoffs = (15, 20) if cap == 20 else (20, 30, 35, 40)
        through = {}
        for cutoff in cutoffs:
            best = max(range(1, cutoff+1), key=scores.__getitem__)
            through[str(cutoff)] = dict(block=best, updates=best*steps, best=scores[best], fixed=scores[cutoff])
        peak = through[str(cap)]
        late_gain = peak["best"]-through[str(cap-5)]["best"]
        summaries[series] = dict(initial=scores[0], selected_block=peak["block"], selected_updates=peak["updates"],
                                 selected=peak["best"], last=scores[-1], through=through, first_peak_at_cap=peak["block"]==cap,
                                 late_gain=late_gain, late_gain_at_least_002=late_gain>=0.002, best_minus_last=peak["best"]-scores[-1])
    small, large = (summaries[a] for a in ARMS[:2])
    ref, challenger = (summaries[x]["selected"] for x in ("small_lr_0001","small_lr_001"))
    return dict(series=summaries, lr_challenger_minus_reference=challenger-ref,
                schedule_equal_3000_updates=small["through"]["20"]["best"]-challenger,
                additional_budget_under_cosine40=small["selected"]-small["through"]["20"]["best"],
                combined_schedule_and_budget=small["selected"]-challenger,
                selected_large_minus_small=large["selected"]-small["selected"], fixed_6000_large_minus_small=large["last"]-small["last"])


def exposure():
    roles = table("allocation_roles", ("role",), ((r,) for r in ("producer","calibration","fusion_small","fusion_increment")))
    counts = {k[0]: int(row["members"]) for k,row in roles.items()}
    require(sum(counts.values())==31997 and all(v>0 for v in counts.values()), "Wrong allocation total")
    members = {"small": counts["fusion_small"], "large": counts["fusion_small"]+counts["fusion_increment"]}
    classes = table("class_exposure", ("arm","class_index"), itertools.product(ARMS[:2], map(str,range(142))))
    hist = table("repetitions", ("arm","repetitions"), (("small","60"),("small","61"),("large","40")))
    result, support = {}, {}
    for arm in ARMS[:2]:
        totals = dict.fromkeys(("unique_members","total_presentations",*MASKS),0)
        support[arm] = set()
        for i in range(142):
            row = classes[arm,str(i)]
            vals = {k:int(row[k]) for k in totals}
            require(min(vals.values())>=0 and sum(vals[k] for k in MASKS)==vals["total_presentations"], "Invalid class exposure counts")
            n=vals["unique_members"]
            if arm=="large":
                require(n>=int(classes["small",str(i)]["unique_members"]) and vals["total_presentations"]==40*n, "Invalid nested large exposure")
            else:
                require(60*n<=vals["total_presentations"]<=61*n,"Invalid small repetition count")
            if n:
                support[arm].add(i)
            for k,v in vals.items():
                totals[k]+=v
        h = {r:int(row["members"]) for (a,r),row in hist.items() if a==arm}
        require(all(v>=0 for v in h.values()) and sum(h.values())==members[arm]==totals["unique_members"],"Wrong member denominator")
        require(sum(int(r)*v for r,v in h.items())==totals["total_presentations"]==383960, "Wrong presentation budget")
        result[arm] = dict(**totals, supported_classes=len(support[arm]), repetitions_per_member=h)
    return dict(roles=counts, arms=result, gained_classes=sorted(support["large"]-support["small"]))


def evaluate(selected):
    cells = table("test_cells", ("arm","condition"), itertools.product(ARMS,CONDITIONS))
    targets = table("test_targets", ("arm",), ((a,) for a in ARMS))
    values, summaries = {}, {}
    for arm in ARMS:
        scores = {}
        checkpoint = selected["producer" if arm=="late" else arm]["selected_block"]
        for condition in CONDITIONS:
            row = cells[arm,condition]
            require((row["dataset"],row["seed"],row["split"])==("fashion","101","test"), "Wrong evaluation cohort")
            require((row["sample_count"],row["class_basis"],row["output_width"])==("3555","120","142"), "Wrong test denominator or basis")
            require(int(row["selected_block"])==checkpoint, "Wrong validation-selected model")
            scores[condition] = number(row,"macro_f1")
        clean = scores["clean"]
        require(clean>0, "Undefined own-clean retention")
        values[arm] = {c:{"macro_f1":s,"retention":s/clean} for c,s in scores.items()}
        ratios = [values[arm][c]["retention"] for c in STRESS]
        summary = dict(clean_macro_f1=clean, mean_stressed_macro_f1=statistics.mean(scores[c] for c in STRESS),
                       mean_retention=statistics.mean(ratios), worst_retention=min(ratios))
        for name in ("clean_macro_f1","mean_stressed_macro_f1","mean_retention"):
            equal(summary[name],targets[arm,][name],"arm summary "+name)
        summary["worst_conditions"] = [c for c in STRESS if values[arm][c]["retention"]==min(ratios)]
        summaries[arm] = summary
    contrasts = {}
    for first,second in COMPARISONS:
        by_condition = {c:{k:values[first][c][k]-values[second][c][k] for k in ("macro_f1","retention")} for c in CONDITIONS}
        delta = {k:summaries[first][k]-summaries[second][k] for k in ("clean_macro_f1","mean_stressed_macro_f1","mean_retention","worst_retention")}
        contrasts[first+"_minus_"+second] = dict(**delta, conditions=by_condition,
            improved_stressed=sum(by_condition[c]["macro_f1"]>0 for c in STRESS),
            decreased_stressed=[c for c in STRESS if by_condition[c]["macro_f1"]<0])
    return dict(cells=values, arms=summaries, contrasts=contrasts)


def replay():
    valid = validation()
    result = dict(validation=valid, exposure=exposure(), test=evaluate(valid["series"]))
    digest = hashlib.sha256()
    for path in sorted(DATA.glob("*.csv"),key=lambda p:p.name):
        digest.update((path.name+" "+hashlib.sha256(path.read_bytes()).hexdigest()+"\n").encode())
    require(digest.hexdigest()==BINDING,"Fashion allocation source binding differs")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true",help="emit all condition results, fitting exposures and validation cutoff summaries")
    args=parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr if args.json else sys.stdout):
        runpy.run_path(str(ROOT/"replay.py"))["verify_files"]()
    result=replay()
    if args.json:
        print(json.dumps(result,indent=2,allow_nan=False))
    else:
        v=result["validation"]
        t=result["test"]["contrasts"]["large_minus_small"]
        print("Fashion, seed 101. Large minus small fusion-fitting allocation.")
        print(f"Validation Macro-F1: {v['selected_large_minus_small']:+.6f} at separately selected blocks; {v['fixed_6000_large_minus_small']:+.6f} at 6,000 updates.")
        print(f"63 frozen test cells. Clean Macro-F1 {t['clean_macro_f1']:+.6f}; mean stressed Macro-F1 {t['mean_stressed_macro_f1']:+.6f}; mean own-clean retention {t['mean_retention']:+.6f}.")
        print(f"Absolute Macro-F1 improved in {t['improved_stressed']}/20 stress conditions; wrong text {t['conditions']['wrong_text']['macro_f1']:+.6f}.")

