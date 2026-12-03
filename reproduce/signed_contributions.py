"""Replay signed removal costs and decision-change summaries from aggregate records."""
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
DATA = ROOT / "data/signed_removal"
SEEDS = (101, 211, 307, 401, 503)
DEV_SEEDS = (17, 23, 42)
COEFFICIENTS = ("0.0", "0.01", "0.1", "0.3", "1.0")
POPULATIONS = {"fashion":3555, "mmimdb":7799, "n24news":6096}
GROUPS = tuple(itertools.product(POPULATIONS, ("early_fusion", "gmu")))
FAMILIES = {"image_side":("gaussian_noise", "gaussian_blur", "jpeg"),
            "text_side":("token_deletion", "prefix_retention")}
def scopes(levels):
    return {"clean":("clean",), **{side:tuple(f"{f}_{v}" for f in families for v in levels)
                                  for side,families in FAMILIES.items()}}
SEVERE = scopes(("severe",))
GRADED = scopes(("mild","medium","severe"))
RATES = ("image_prediction_change", "text_prediction_change")
LOSSES = ("image_loss_contribution_mean", "text_loss_contribution_mean")
TOL = 1e-12
# Student t, 0.975 quantile for df 1 through 4 (two to five eligible seeds).
T975 = (None, 12.706204736432095, 4.302652729696142, 3.182446305284263, 2.7764451051977987)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(value, name):
    v = float(value)
    require(math.isfinite(v), "Nonfinite "+name)
    return v


def unit(value):
    v = checked(value, "score or rate")
    require(0 <= v <= 1, "Score or rate outside [0,1]")
    return v


def close(actual, expected, name):
    if actual is None:
        require(expected == "", "Undefined "+name+" must be empty")
    else:
        require(expected != "" and math.isclose(actual, float(expected), abs_tol=TOL, rel_tol=0), "Incorrect "+name)


def index(path, columns, roster):
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            k = tuple(r[c] for c in columns.split())
            require(k not in result, "Duplicate record in "+path.name)
            result[k] = r
    require(result.keys()==roster, "Incorrect cohort or condition roster in "+path.name)
    return result


def estimate(values):
    n = len(values)
    avg = statistics.mean(values) if n else None
    sd = statistics.stdev(values) if n>=2 else None
    half = sd*T975[n-1]/math.sqrt(n) if n>=2 else None
    return dict(n=n, mean=avg, sample_sd=sd, ci_low=avg-half if n>=2 else None, ci_high=avg+half if n>=2 else None)


def directional_share(image, text):
    if image>0 and text>0:
        return text/(image+text), "eligible"
    if image<=0 and text<=0:
        return None, "both_nonpositive"
    return None, "c_image_nonpositive" if image<=0 else "c_text_nonpositive"


def signed():
    keys = "dataset architecture final_seed condition"
    roster = {g+(str(s),c) for g in GROUPS for s in SEEDS for conds in SEVERE.values() for c in conds}
    raw = index(DATA/"condition_scores.csv", keys, roster)
    targets = index(DATA/"side_summaries.csv", "dataset architecture scope", {g+(side,) for g in GROUPS for side in SEVERE})
    original = index(ROOT/"data/original/h3_imbalance.csv", "dataset architecture", set(GROUPS))
    sensitivity = index(DATA/"h3_sensitivity.csv", "dataset architecture", set(GROUPS))
    records, per_seed, summaries, endpoints = {}, {}, {}, {}
    for g in GROUPS:
        identifier = "h3_delta_u::"+"::".join(g)
        pooled = []
        for s in SEEDS:
            context = g+(str(s),)
            for side, conditions in SEVERE.items():
                observations = []
                for c in conditions:
                    r = raw[context+(c,)]
                    require((r["condition_side"], r["canonical_comparison_id"], int(r["sample_count"]))==
                            (side,identifier,POPULATIONS[g[0]]), "Incorrect modality side or context")
                    full = unit(r["macro_f1_full"])
                    i, t = (full-unit(r["macro_f1_without_"+m]) for m in ("image","text"))
                    u = abs(i-t)/(abs(i)+abs(t)+1e-8)
                    share, reason = directional_share(i,t)
                    values = dict(c_image=i,c_text=t,u=u,directional_share=share)
                    for key,source in (("c_image","c_image"),("c_text","c_text"),("u","utilization_u"),("directional_share","directional_text_share")):
                        close(values[key],r[source],key)
                    require((r["directional_share_eligible"],r["directional_share_reason"])==(str(share is not None),reason),"Incorrect share eligibility")
                    anchor = values if c=="clean" else records[context+("clean",)]
                    for field in ("c_image","c_text","u","directional_share"):
                        diff = values[field]-anchor[field] if values[field] is not None and anchor[field] is not None else None
                        key = "directional_share_delta_from_clean" if field=="directional_share" else "delta_"+field+"_from_clean"
                        values[key] = diff
                        close(diff,r[key],key)
                    values["reason"] = reason
                    records[context+(c,)] = values
                    observations.append(values)
                by_seed = {}
                for field in observations[0]:
                    if field != "reason":
                        eligible = [o[field] for o in observations if o[field] is not None]
                        by_seed[field] = statistics.mean(eligible) if eligible else None
                by_seed["reasons"] = dict(Counter(o["reason"] for o in observations))
                per_seed[context+(side,)] = by_seed
            sided = [per_seed[context+(side,)]["delta_u_from_clean"] for side in FAMILIES]
            weighted = (3*sided[0]+2*sided[1])/5
            changes = [records[context+(c,)]["delta_u_from_clean"] for side in FAMILIES for c in SEVERE[side]]
            close(weighted, statistics.mean(changes),"five-condition weighting")
            pooled.append(weighted)
        for side,conditions in SEVERE.items():
            ref = targets[g+(side,)]
            require(json.loads(ref["seed_order_json"])==list(SEEDS) and ref["seed_first_aggregation"]=="True","Incorrect seed order or aggregation")
            members = [per_seed[g+(str(s),side)] for s in SEEDS]
            reasons = {str(s):a["reasons"] for s,a in zip(SEEDS,members)}
            counts = {s:v.get("eligible",0) for s,v in reasons.items()}
            require(counts==json.loads(ref["directional_share_eligible_counts_by_seed_json"])
                    and reasons==json.loads(ref["directional_share_reasons_by_seed_json"]), "Incorrect seed-level eligibility counts")
            require((int(ref["condition_family_size"]),int(ref["directional_share_eligible_conditions"]),int(ref["directional_share_expected_conditions"]))
                    == (len(conditions),sum(counts.values()),len(SEEDS)*len(conditions)), "Incorrect condition denominator or weighting")
            estimates = {}
            for field in members[0]:
                if field=="reasons":
                    continue
                est = estimate([m[field] for m in members if m[field] is not None])
                for k,v in est.items():
                    close(v,ref[field+"_"+k],field+" "+k)
                estimates[field] = est
            summaries[g+(side,)] = dict(estimates=estimates, counts=counts, reasons=reasons, possible=len(conditions)*len(SEEDS))
        o, b = original[g], sensitivity[g]
        require(o["comparison_id"]==b["canonical_comparison_id"]==identifier and b["family"]=="H3"
                and json.loads(b["final_seed_order_json"])==list(SEEDS),"Incorrect original comparison binding")
        vector = json.loads(o["paired_seed_differences"])
        require(len(vector)==5,"Incorrect endpoint count")
        for value,saved in zip(pooled,vector):
            close(value,saved,"original paired endpoint")
        est = estimate(pooled)
        lo,hi = json.loads(o["two_sided_95_interval"])
        for k,old,new in (("mean",o["mean_difference"],b["mean_difference"]),("sample_sd",o["sample_sd"],b["sample_sd"]),
                          ("ci_low",lo,b["two_sided_95_ci_low"]),("ci_high",hi,b["two_sided_95_ci_high"])):
            close(est[k],old,"original "+k)
            close(est[k],new,"published "+k)
        require(float(o["practical_margin"])==float(b["practical_margin"])==.10 and b["holm_family_size"]=="6"
                and o["holm_reject"]=="false" and b["holm_reject"]=="False", "Incorrect original family or decision")
        close(float(o["holm_adjusted_p"]),b["holm_adjusted_p"],"original adjusted probability")
        endpoints[g] = dict(values=pooled, estimate=est, original_p=float(o["holm_adjusted_p"]))
    return records,per_seed,summaries,endpoints


def change_panels():
    conditions = sum(GRADED.values(),())
    dev = index(DATA/"developmental_loss_changes.csv", "alignment_lambda seed condition",
                set(itertools.product(COEFFICIENTS,map(str,DEV_SEEDS),conditions)))
    final = index(DATA/"final_decision_changes.csv","dataset architecture final_seed condition",
                  {g+(str(s),c) for g in GROUPS for s in SEEDS for c in conditions})
    for r in dev.values():
        require(r["split"]=="test" and r["sample_count"]=="7799","Incorrect developmental test population")
        for k in LOSSES:
            checked(r[k],"mean BCE change")
        for k in RATES:
            unit(r[k])
    for (ds,_,_,_),r in final.items():
        n = POPULATIONS[ds]
        metric = "mean_normalized_hamming_change" if ds=="mmimdb" else "prediction_flip_rate"
        require(r["prediction_change_metric"]==metric and int(r["sample_count"])==n
                and r["loss_change_status"]=="not_recoverable_hard_decisions_only","Incorrect final decision unit or loss coverage")
        for m in ("image","text"):
            rate = unit(r[m+"_prediction_change"])
            raw_count = r[m+"_changed_sample_count"]
            if ds=="mmimdb":
                require(raw_count=="not_applicable_multilabel","Unexpected count of films for a genre-decision rate")
            else:
                require(raw_count.isascii() and raw_count.isdecimal() and int(raw_count)<=n,"Invalid changed-example count")
                close(int(raw_count)/n,rate,"single-label change rate")
    def grouped(data,contexts,seeds,fields):
        result = {}
        for ctx in contexts:
            for side,conds in GRADED.items():
                values = {}
                for k in fields:
                    by_seed = [statistics.mean(float(data[ctx+(str(s),c)][k]) for c in conds) for s in seeds]
                    values[k] = statistics.mean(by_seed)
                result[ctx+(side,)] = values
        return result
    return grouped(dev,[(v,) for v in COEFFICIENTS],DEV_SEEDS,LOSSES+RATES), grouped(final,GROUPS,SEEDS,RATES)


def main():
    runpy.run_path(str(ROOT/"replay.py"))["verify_files"]()
    records,_,summaries,endpoints = signed()
    dev,final = change_panels()
    fingerprint = hashlib.sha256()
    for path in sorted(DATA.iterdir(),key=lambda p:p.name):
        fingerprint.update((path.name+" "+hashlib.sha256(path.read_bytes()).hexdigest()+"\n").encode())
    require(fingerprint.hexdigest()=="bd16f84b6c6e893030627c6d2d84663a34570c37cf01bbd93fa72336facc310c","Signed removal source binding differs")
    require(hashlib.sha256((ROOT/"data/original/h3_imbalance.csv").read_bytes()).hexdigest()=="b3e4589f0f1215d97ee7e7141e577059af5dfcfdd6f12629b5cf31710e9ac9f9","Original H3 vector source differs")
    for g in GROUPS:
        print(f"{g[0]} {g[1]}: pooled high-severity minus clean U {endpoints[g]['estimate']['mean']:+.6f}")
        for side in SEVERE:
            row=summaries[g+(side,)]; v=row["estimates"]
            share = v["directional_share"]["mean"]
            shown = "undefined" if share is None else f"{share:.6f}"
            print(f"  {side}: delta U {v['delta_u_from_clean']['mean']:+.6f}; text share {shown}; eligible {sum(row['counts'].values())}/{row['possible']} cells, {v['directional_share']['n']}/5 seeds, {v['directional_share_delta_from_clean']['n']}/5 paired seeds")
    print("Share eligibility across 180 rows:",dict(Counter(v["reason"] for v in records.values())))
    print("30 paired endpoints reconciled across six original H3 comparisons (0/6 Holm rejections).")
    print(f"Developmental MM-IMDb: 240 loss and decision-change rows, {len(dev)} seed-first summaries.")
    print("Coefficient / damage scope: mean BCE increase (remove image, remove text); changed genre decisions (same order)")
    for (coefficient,side), row in dev.items():
        print(f"  {coefficient} / {side}: " + " ".join(f"{row[k]:.6f}" for k in LOSSES+RATES))
    print(f"Final H3: 480 hard-decision change rows, {len(final)} seed-first summaries; final loss unavailable.")
    print("Dataset / model / damage scope: changed decisions (remove image, remove text)")
    for key, row in final.items():
        print("  " + " / ".join(key) + ": " + " ".join(f"{row[k]:.6f}" for k in RATES))


if __name__=="__main__":
    main()

