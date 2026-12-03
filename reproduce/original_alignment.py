"""Replay the exploratory Early Fusion alignment sweep from grouped measurements."""
import argparse
import contextlib
import csv
import hashlib
import itertools
import json
import math
import runpy
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/original_alignment"
POP = {"fashion": {"validation": 8889, "test": 3555}, "mmimdb": {"validation": 2608, "test": 7799}, "n24news": {"validation": 6092, "test": 6096}}
SEEDS = ("17", "23", "42")
COEFS = ("0.0", "0.01", "0.1", "0.3", "1.0")
SPLITS = ("validation", "test")
FAMILIES = ("gaussian_noise", "gaussian_blur", "jpeg", "token_deletion", "truncation")
LEVELS = ("mild", "medium", "severe")
GRADED = tuple(f+"_"+l for f in FAMILIES for l in LEVELS)
STRESS = (*GRADED, "missing_image", "missing_text", "wrong_image", "wrong_text", "combined_medium")
OUTCOMES = ("task_primary", "mean_retention", "worst_retention", "u_clean", "u_asymmetric", "delta_u", *("degradation_auc_"+f for f in FAMILIES))
PREDICTORS = ("alignment_lambda", "cosine_gap", "linear_cka", "bidirectional_recall_at_1")
PRODUCT = itertools.product
FIT = tuple(PRODUCT(POP, SEEDS, COEFS))
KEYS = tuple(PRODUCT(POP, SEEDS, COEFS, SPLITS))
KEY = "dataset seed alignment_lambda split"

def require(ok, message):
    if not ok:
        raise ValueError(message)

def near(a, b, field):
    require(math.isclose(float(a), float(b), abs_tol=1e-12, rel_tol=0), "Incorrect "+field)

def num(row, name, low=0, high=1):
    x = float(row[name])
    require(math.isfinite(x) and low <= x <= high, "Invalid "+name)
    return x

def read(name, fields, keys):
    with (DATA/(name+".csv")).open(encoding="utf-8", newline="") as stream:
        result = {}
        for r in csv.DictReader(stream):
            k = tuple(r[t] for t in fields.split())
            require(k not in result, "Duplicate "+name)
            result[k] = r
    require(result.keys() == set(keys), "Wrong roster "+name)
    return result

def estimate(values):
    return {"mean": st.mean(values), "sample_sd": st.stdev(values)}

def ranks(values):
    return [1+sum(y<x for y in values)+(values.count(x)-1)/2 for x in values]

def contexts():
    clean = read("clean_scores", KEY, KEYS)
    fits = read("selected_fits", "dataset seed alignment_lambda", FIT)
    stress = read("stress_scores", KEY+" condition", (k+(c,) for k in KEYS for c in STRESS))
    removals = ("clean", *(c.replace("truncation","prefix_retention") for c in GRADED))
    removal = read("removal_scores", KEY+" condition", (k+(c,) for k in KEYS for c in removals))
    metrics = {}
    for key,r in clean.items():
        d,s,l,split = key
        fit = fits[d,s,l]
        require((fit["architecture"],fit["role"],fit["training_regime"])==("early_fusion","head_fit","clean"), "Incorrect fit identity")
        best, last = int(fit["best_completed_epoch"]), int(fit["epochs_completed"])
        require(1 <= best <= last <= 20 and last==min(best+5,20), "Invalid selected epoch or stopping rule")
        n = POP[d][split]
        require(int(r["sample_count"])==n and r["primary_metric_name"]=="macro_f1_primary","Incorrect evaluation population")
        require(r["threshold"]==fit["selected_threshold"]==("0.3" if d=="mmimdb" else ""), "Incorrect frozen threshold")
        anchor = num(r,"task_primary")
        require(anchor>0, "Undefined clean denominator")
        if split=="validation":
            near(anchor,fit["best_validation_score"],"selected validation score")
        v = {"alignment_lambda": float(l), "task_primary": anchor, "linear_cka": num(r,"linear_cka")}
        v["cosine_gap"] = num(r,"paired_cosine_mean",-1,1)-num(r,"shuffled_cosine_mean",-1,1)
        near(v["cosine_gap"],r["cosine_gap"],"paired-minus-shuffled gap")
        for direction in ("image_to_text", "text_to_image"):
            recalls = []
            for name in ("recall_at_1","recall_at_5","recall_at_10","mrr"):
                k = direction+"_"+name
                v[k]=num(r,k)
                if name!="mrr":
                    near(v[k],round(n*v[k])/n,"retrieval query denominator")
                    recalls.append(v[k])
            require(recalls==sorted(recalls) and v[direction+"_mrr"]>=recalls[0]-1e-12, "Invalid retrieval ranks")
        for name in ("recall_at_1","recall_at_5","recall_at_10","mrr"):
            k="bidirectional_"+name
            v[k]=(v["image_to_text_"+name]+v["text_to_image_"+name])/2
            near(v[k],r[k],"mean of retrieval directions")
        ratios={}
        absolute={"clean":anchor}
        for c in STRESS:
            z=stress[key+(c,)]
            near(z["clean_score"],anchor,"own-fit clean denominator")
            absolute[c]=num(z,"task_score")
            ratios[c]=absolute[c]/anchor
            near(ratios[c],z["retention"],"condition retention")
        v["mean_stressed_f1"]=st.mean(absolute[c] for c in STRESS)
        v["mean_retention"]=st.mean(ratios.values())
        v["worst_retention"]=min(ratios.values())
        for f in FAMILIES:
            mild,medium,severe=(ratios[f+"_"+level] for level in LEVELS)
            v["degradation_auc_"+f]=(1+2*mild+2*medium+severe)/6
        u={}
        for c in removals:
            z=removal[key+(c,)]
            full=num(z,"full_metric")
            near(full,absolute[c.replace("prefix_retention","truncation")],"same-condition task anchor")
            image=full-num(z,"without_image_metric")
            text=full-num(z,"without_text_metric")
            near(image,z["c_image"],"image removal contribution")
            near(text,z["c_text"],"text removal contribution")
            u[c]=abs(image-text)/(abs(image)+abs(text)+1e-8)
            near(u[c],z["utilization_u"],"unsigned imbalance")
        v["u_clean"]=u["clean"]
        v["u_asymmetric"]=st.mean(x for c,x in u.items() if c.endswith("_severe"))
        v["delta_u"]=v["u_asymmetric"]-v["u_clean"]
        metrics[key]=v
    return fits,metrics

def summaries(metrics):
    targets=read("summary_targets","dataset alignment_lambda split",PRODUCT(POP,COEFS,SPLITS))
    result={};differences={}
    for (d,l,split),target in targets.items():
        require(target["seed_count"]=="3","Wrong summary denominator")
        g=[metrics[d,s,l,split] for s in SEEDS]
        estimates={k:estimate([v[k] for v in g]) for k in g[0] if k!="alignment_lambda"}
        name="/".join((d,split,l))
        result[name]=estimates
        for k in ("cosine_gap","linear_cka","bidirectional_recall_at_1",*OUTCOMES):
            near(estimates[k]["mean"],target[k+"_mean"],"summary mean "+k)
            near(estimates[k]["sample_sd"],target[k+"_std"],"summary sample SD "+k)
        if l!=COEFS[0]:
            diff={}
            for k in ("task_primary","mean_stressed_f1","mean_retention","worst_retention","cosine_gap","linear_cka","image_to_text_recall_at_1","text_to_image_recall_at_1"):
                values=[metrics[d,s,l,split][k]-metrics[d,s,"0.0",split][k] for s in SEEDS]
                diff[k]={"seed_differences":values,**estimate(values)}
            differences[name]=diff
    return result,differences

def relationships(metrics):
    fields="dataset split predictor outcome seed"
    targets=read("rank_targets",fields,PRODUCT(POP,SPLITS,PREDICTORS,OUTCOMES,SEEDS))
    report={}
    for d,split,x,y in PRODUCT(POP,SPLITS,PREDICTORS,OUTCOMES):
        values=[]
        for s in SEEDS:
            group=[metrics[d,s,l,split] for l in COEFS]
            a,b=(ranks([v[k] for v in group]) for k in (x,y))
            z=targets[d,split,x,y,s]
            require(z["n"]=="5" and z["status"]=="defined" and len(set(a))>1 and len(set(b))>1,"Undefined or incorrectly pooled rank association")
            rho=st.correlation(a,b)
            near(rho,z["rho"],"within-seed Spearman")
            values.append(rho)
        report["/".join((d,split,x,y))]={"seed_rhos":values,"median":st.median(values),"min":min(values),"max":max(values)}
    return report

def historical_controls(fits,metrics):
    groups=PRODUCT(("fashion","mmimdb"),SEEDS,("ordinary_early","alignment_zero"))
    records=read("zero_histories","dataset seed protocol epoch",(g+(str(e),) for g in groups for e in range(1,21)))
    with (ROOT/"data/references/development_seed_scores.csv").open(encoding="utf-8-sig",newline="") as stream:
        ordinary={(r["dataset"],r["seed"]):num(r,"macro_f1_primary") for r in csv.DictReader(stream) if r["architecture"]=="early_fusion" and r["cohort"]=="developmental" and r["split"]=="test" and r["condition"]=="clean"}
    report={}
    for d in ("fashion","mmimdb"):
        runs=[]
        for s in SEEDS:
            histories={}
            for protocol,batch in (("ordinary_early",64),("alignment_zero",256)):
                group=[records[d,s,protocol,str(e)] for e in range(1,21)]
                scores=[num(z,"validation_macro_f1") for z in group]
                require(all(z["selected_checkpoint"] in ("True","False") and int(z["batch_size"])==batch and int(z["head_fit_samples"])=={"fashion":22398,"mmimdb":10887}[d] for z in group),"Incorrect historical protocol")
                marked=[i for i,z in enumerate(group,1) if z["selected_checkpoint"]=="True"]
                best=scores.index(max(scores))+1
                require(marked==[best],"Incorrect historical selection")
                if protocol=="alignment_zero":
                    require(int(fits[d,s,"0.0"]["best_completed_epoch"])==best,"Wrong zero-control checkpoint")
                    near(scores[best-1],metrics[d,s,"0.0","validation"]["task_primary"],"zero validation peak")
                head_fit=int(group[0]["head_fit_samples"])
                floor=20*(head_fit//batch)
                upper=floor if protocol=="alignment_zero" else 20*math.ceil(head_fit/batch)
                histories[protocol]=dict(selected_epoch=best,validation=scores,update_bounds=[floor,upper])
            zero=metrics[d,s,"0.0","test"]["task_primary"]
            runs.append(dict(seed=s,ordinary_test=ordinary[d,s],sweep_zero_test=zero,zero_minus_ordinary=zero-ordinary[d,s],histories=histories))
        report[d]=runs
    history=read("high_weight_history","seed alignment_lambda completed_epoch",PRODUCT(SEEDS,("1.0",),map(str,range(1,7))))
    curves=[]
    cards=read("genre_cardinality","seed alignment_lambda split",PRODUCT(SEEDS,("1.0",),("test",)))
    cardinality=[]
    for s in SEEDS:
        fit=fits["mmimdb",s,"1.0"]
        scores=[num(history[s,"1.0",str(e)],"validation_macro_f1") for e in range(1,7)]
        require((fit["best_completed_epoch"],fit["epochs_completed"])==("1","6") and scores.index(max(scores))==0,"Incorrect high-coefficient selection")
        near(scores[0],fit["best_validation_score"],"high-coefficient peak")
        curves.append(scores)
        r=cards[s,"1.0","test"]
        require(r["sample_count"]=="7799" and r["label_count"]=="23","Incorrect multilabel denominator")
        cardinality.append([num(r,k,0,23) for k in ("mean_prediction_cardinality","mean_target_cardinality")])
    report["mmimdb_high_weight"]=dict(validation_epoch_means=list(map(st.mean,zip(*curves))),per_seed_predicted_and_true_cardinality=cardinality)
    return report

def calculate():
    fits,metrics=contexts()
    means,deltas=summaries(metrics)
    result=dict(seed_order=SEEDS,means=means,within_seed_vs_sweep_zero=deltas,relationships=relationships(metrics),controls=historical_controls(fits,metrics))
    fingerprint=hashlib.sha256()
    for path in sorted(DATA.glob("*.csv"),key=lambda p:p.name):
        fingerprint.update((path.name+" "+hashlib.sha256(path.read_bytes()).hexdigest()+"\n").encode())
    require(fingerprint.hexdigest()=="b6afd2c253f22a2661c5ffaea55b1f8101795f104c54bbb8f1570f712bdb9856","Historical alignment source binding differs")
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="write all summaries, contrasts and descriptive rank associations to stdout")
    args=parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr if args.json else sys.stdout):
        runpy.run_path(str(ROOT/"replay.py"))["verify_files"]()
    result=calculate()
    if args.json:
        print(json.dumps(result,indent=2,allow_nan=False))
    else:
        print("45 validation-selected fits; 90 clean evaluations, 1,800 stress scores, 1,440 removal-score triples.")
        for d in POP:
            a,b=(result["means"][d+"/test/"+k] for k in ("0.0","1.0"))
            print(f"{d} (zero to one): cosine gap {a['cosine_gap']['mean']:z.4f} to {b['cosine_gap']['mean']:z.4f}; clean Macro-F1 {a['task_primary']['mean']:.4f} to {b['task_primary']['mean']:.4f}.")
        rho=result["relationships"]["n24news/test/cosine_gap/delta_u"]["seed_rhos"]
        print("792 descriptive within-seed rank associations. N24News test gap vs change in imbalance: "+", ".join(f"{r:+.2f}" for r in rho)+".")

