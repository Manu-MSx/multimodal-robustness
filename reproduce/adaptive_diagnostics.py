"""Replay the original Adaptive Fusion diagnostics from aggregate records."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import runpy
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/adaptive_diagnostics"
POP = {"fashion": 3555, "mmimdb": 7799, "n24news": 6096}
CONTROL = {"fashion": "matched_late", "mmimdb": "matched_early", "n24news": "matched_gmu"}
REGIMES = ("clean", "modality_dropout", "robust_mixed_quality")
MASKS = ("availability_only", "availability_reliability", "full")
FINAL = ("101", "211", "307", "401", "503")
DEV = ("17", "23", "42")
FAMILIES = ("gaussian_noise", "gaussian_blur", "jpeg", "token_deletion", "truncation")
LEVELS = ("mild", "medium", "severe")
GRADED = tuple(f+"_"+s for f in FAMILIES for s in LEVELS)
REMOVALS = ("missing_image", "missing_text")
ALL = ("clean", *GRADED, *REMOVALS, "wrong_image", "wrong_text", "combined_medium")
GROUPS = ("away_from_affected", "toward_affected", "weight_tie")
SECONDARY = {"fashion": ("accuracy", "macro_f1_fixed_142"), "mmimdb": ("micro_f1", "map_auprc"), "n24news": ("accuracy",)}
PRODUCT = itertools.product

def require(test, message):
    if not test:
        raise ValueError(message)

def near(a, b, field, tolerance=1e-12):
    require(math.isclose(float(a), float(b), rel_tol=0, abs_tol=tolerance), "Inconsistent "+field)

def number(r, k, lo=-math.inf, hi=math.inf):
    v = float(r[k])
    require(math.isfinite(v) and lo <= v <= hi, "Invalid "+k)
    return v

def count(r, k):
    v = int(r[k])
    require(v >= 0, "Negative "+k)
    return v

def table(name, keys, roster):
    with (DATA/name).open(encoding="utf-8-sig", newline="") as stream:
        result = {}
        for r in csv.DictReader(stream):
            k = tuple(r[c] for c in keys.split())
            require(k not in result, "Duplicate "+name)
            result[k] = r
    require(result.keys() == set(roster), "Incorrect roster "+name)
    return result

def regime(d):
    return REGIMES[2 if d=="n24news" else 1]

def stats(xs):
    return {"mean": st.mean(xs), "sample_sd": st.stdev(xs)}

def movement():
    weights = table("gate_weights.csv","dataset seed condition",PRODUCT(POP, FINAL, ("clean", *REMOVALS, "wrong_image","wrong_text","gaussian_noise_severe","token_deletion_severe")))
    weight_groups = defaultdict(list)
    for (d,s,c), r in weights.items():
        require(count(r,"sample_count")==POP[d], "Wrong gate population")
        im, tx = (number(r,"alpha_"+m,0,1) for m in ("image","text"))
        near(im+tx,1,"weight sum",2e-6)
        for m,v in (("image",im),("text",tx)):
            near(r[m+"_availability"],int(c!="missing_"+m),"availability mask")
            if c=="missing_"+m:
                near(v,0,"absent branch weight")
            weight_groups[d+"/"+c+"/"+m].append(v)
    cells=table("movement.csv","dataset final_seed condition",PRODUCT(POP,FINAL,(*GRADED,*REMOVALS)))
    groups=defaultdict(list)
    figure=defaultdict(list)
    matrices={}
    for (d,s,c),r in cells.items():
        m = "image" if c in ("missing_image",) or c.startswith(FAMILIES[:3]) else "text"
        require(r["affected_modality"]==m and r["comparator"]==CONTROL[d] and r["adaptive_training_regime"]==regime(d),"Wrong movement arm or direction")
        require(count(r,"sample_count")==POP[d],"Wrong movement denominator")
        delta = number(r,"mean_signed_delta_alpha_image",-1,1)
        near(r["mean_movement_toward_unaffected_modality"],delta*(-1 if m=="image" else 1),"movement orientation")
        if (d,s,c) in weights:
            near(delta,float(weights[d,s,c]["alpha_image"])-float(weights[d,s,"clean"]["alpha_image"]),"clean-stress weight change",2e-6)
        matrix=[]
        for i,(prefix,frac) in enumerate(zip(("expected_move","opposite_move","weight_tie"),("fraction_expected_direction","fraction_opposite_direction","fraction_exact_weight_tie"))):
            values=tuple(count(r,prefix+"_"+suffix) for suffix in ("improve_count","worsen_count","outcome_tie_count" if i==2 else "tie_count"))
            n=sum(values)
            near(r[frac],n/POP[d],"movement fraction",6e-8)
            matrix.append(values)
            if c in GRADED:
                groups[d,GROUPS[i]].append(values)
                if i==0:
                    # Preserve the plotted FP32 fractions after checking the integer counts.
                    figure[d+"/"+c].append(float(r[frac]))
        require(sum(map(sum,matrix))==POP[d],"Movement denominator")
        for j,k in enumerate(("improve_vs_matched_count","worsen_vs_matched_count","tie_vs_matched_count")):
            require(sum(v[j] for v in matrix)==count(r,k),"Movement outcome marginal")
        matrices[d,s,c]=matrix
    targets=table("movement_summaries.csv","dataset movement_group",PRODUCT(POP,GROUPS))
    lower={}
    for (d,g),r in targets.items():
        counts=groups[d,g]
        rates=[(w-l)/(w+l+t) for w,l,t in counts if w+l+t]
        w,l,t=map(sum,zip(*counts))
        require([len(counts),len(rates),w+l+t,w,l,t]==[count(r,k) for k in ("seed_condition_rows","rows_with_observations","observations","adaptive_wins","adaptive_losses","outcome_ties")],"Conditional denominator or marginal")
        for k,v in (("primary_equal_weight_mean_within_seed_condition_rate",st.mean(rates)),("primary_equal_weight_sample_sd",st.stdev(rates)),("secondary_observation_weighted_pooled_rate",(w-l)/(w+l+t))):
            near(r[k],v,k)
        lower[d+"/"+g]=dict(**stats(rates),nonempty=len(rates),wins=w,losses=l,ties=t,pooled=(w-l)/(w+l+t))
    return dict(weights={k:stats(v) for k,v in weight_groups.items()},upper={k:stats(v) for k,v in figure.items()},lower=lower), matrices

def restricted(matrices):
    cells=table("branch_failures.csv","final_seed condition",PRODUCT(FINAL,GRADED))
    totals=[[0]*3 for _ in range(3)]
    byseed=defaultdict(lambda:[0,0])
    for (s,c),r in cells.items():
        near(r["top_two_probability_gap_cutoff"],1e-5,"branch ambiguity cutoff")
        require(r["affected_modality"]==("image" if c.startswith(FAMILIES[:3]) else "text") and count(r,"sample_count")==POP["fashion"],"Restricted cohort")
        n=count(r,"eligible_count")
        require(n==count(r,"branch_failure_candidate_before_ambiguity_count")-count(r,"eligible_ambiguity_excluded_count"),"Branch eligibility denominator")
        require(n==sum(count(r,k) for k in ("correct_branch_larger_count","correct_branch_smaller_count","equal_weight_count")),"Stressed weight relation")
        matrix=[]
        for i,p in enumerate(("toward_correct","away_from_correct","movement_tie")):
            v=[count(r,p+"_"+k) for k in ("adaptive_wins","adaptive_losses","outcome_ties")]
            require(sum(v)==count(r,p+"_count"),"Restricted movement marginal")
            require(all(x<=y for x,y in zip(v,matrices["fashion",s,c][i])),"Restricted subgroup exceeds its parent")
            matrix.append(v)
            totals[i]=[x+y for x,y in zip(totals[i],v)]
        require(sum(map(sum,matrix))==n,"Restricted denominator")
        require(list(map(sum,zip(*matrix)))==[count(r,k) for k in ("adaptive_beat_matched_count","adaptive_lost_to_matched_count","adaptive_tied_matched_count")],"Restricted outcome marginal")
        byseed[s][0]+=sum(matrix[0])
        byseed[s][1]+=n
    return dict(toward_away_tie_by_win_loss_tie=totals,eligible=sum(map(sum,totals)),by_seed_toward_and_eligible=dict(byseed))

def associations():
    sev=table("severity.csv","dataset final_seed corruption_family",PRODUCT(POP,FINAL,FAMILIES))
    rel=table("reliability.csv","dataset final_seed condition",PRODUCT(POP,FINAL,GRADED))
    calib=table("temperatures.csv","dataset seed modality",PRODUCT(POP,FINAL,("image","text")))
    results={}
    for d in POP:
        rs=[]; ss=[]
        for s,f in PRODUCT(FINAL,FAMILIES):
            m="image" if f in FAMILIES[:3] else "text"
            z=sev[d,s,f]
            require(z["affected_modality"]==m and z["severity_order"]==";".join(LEVELS) and count(z,"pair_count")==3 and count(z,"sample_count_per_condition")==POP[d],"Incorrect severity basis")
            mus=json.loads(z["condition_mean_weights_json"])
            require(set(mus)==set(LEVELS),"Incorrect severity levels")
            vals=[number(mus,k,0,1) for k in LEVELS]
            require(z["status"]=="defined" and len(set(vals))>1,"Undefined severity rank")
            # Average ranks for any ties. A constant vector has no coefficient.
            ranks=[1+sum(y<x for y in vals)+(vals.count(x)-1)/2 for x in vals]
            rho=st.correlation((1,2,3),ranks)
            near(z["spearman_rho"],rho,"severity rank")
            ss.append(rho)
            for level in LEVELS:
                r=rel[d,s,f+"_"+level]
                require((r["affected_modality"],r["severity"],r["corruption_family"])==(m,level,f) and r["status"]=="defined" and count(r,"pair_count")==POP[d] and int(r["feature_index"])==int(r["weight_index"])==int(m=="text"),"Incorrect reliability binding")
                rs.append(number(r,"spearman_rho",-1,1))
        branches={}
        for m in ("image","text"):
            values=defaultdict(list)
            for s in FINAL:
                r=calib[d,s,m]
                require(r["fit_role"]=="temperature_fit" and count(r,"sample_count")=={"fashion":3200,"mmimdb":1555,"n24news":4905}[d],"Incorrect temperature fitting role or count")
                require(number(r,"temperature")>0,"Invalid fitted temperature")
                reduction=number(r,"nll_before",0)-number(r,"nll_after",0)
                near(reduction,r["nll_reduction_before_minus_after"],"NLL reduction")
                for k in ("temperature","nll_before","nll_after","nll_reduction_before_minus_after"):
                    values[k].append(float(r[k]))
            branches[m]={k:stats(v) for k,v in values.items()}
        results[d]=dict(reliability_mean=st.mean(rs),positive=sum(x>0 for x in rs),severity_mean=st.mean(ss),negative=sum(x<0 for x in ss),calibration=branches)
    return results

def performance():
    summaries={}
    comparisons={}
    dev={}
    for final in (False,True):
        fits=[(d,r,a,s) for d in POP for r in ((regime(d),) if final else REGIMES) for a in (("adaptive_full",CONTROL[d]) if final else MASKS) for s in (FINAL if final else DEV)]
        file,cols=("matched_cells.csv","dataset regime arm final_seed condition") if final else ("developmental_cells.csv","dataset regime feature_mask seed condition")
        records=table(file,cols,(fit+(c,) for fit in fits for c in ALL))
        grouped=defaultdict(lambda:defaultdict(list))
        for d,r,a,s in fits:
            cells={c:records[d,r,a,s,c] for c in ALL}
            for z in cells.values():
                require(count(z,"sample_count")==POP[d],"Incorrect test population")
                for k in set().union(*SECONDARY.values())-set(SECONDARY[d]):
                    require(z[k]=="","Undefined secondary metric filled")
            measures={}
            for metric in ("macro_f1_primary",*SECONDARY[d]):
                clean=number(cells["clean"],metric,0,1)
                stressed=[number(cells[c],metric,0,1) for c in ALL if c!="clean"]
                measures[metric+"_clean"]=clean
                measures[metric+"_stress"]=st.mean(stressed)
                if metric=="macro_f1_primary":
                    require(clean>0,"Undefined own-clean retention")
                    ratios=[v/clean for v in stressed]
                    measures["retention"]=st.mean(ratios)
                    measures["worst"]=min(ratios)
            for k,v in measures.items():
                grouped[d,r,a][k].append(v)
            if final:
                comparisons[d,s,"adaptive" if a=="adaptive_full" else a]=measures
            else:
                dev[d,r,a,s]=measures
        for key,measures in grouped.items():
            summaries["/".join(key)]={k:stats(v) for k,v in measures.items()}
    keys=[]
    details={}
    for d in POP:
        for stage,seeds in (("developmental",DEV),("final",FINAL)):
            ar={"adaptive":("adaptive_fusion",regime(d))}
            if stage=="final":
                ar[CONTROL[d]]=(CONTROL[d],regime(d))
            architectures=("early_fusion","late_fusion","gmu","entropy_weighted_late_fusion") if stage=="developmental" else ("early_fusion","late_fusion")
            for arch in architectures:
                for r in (("clean",) if stage=="developmental" else ("clean","robust_mixed_quality")):
                    ar["ordinary_"+arch+"_"+r]=(arch,r)
            for a,(arch,r) in ar.items():
                details[stage,d,a]=arch,r
                keys.extend((stage,d,a,s) for s in seeds)
    records=table("comparator_scores.csv","evidence_stage dataset arm seed",keys)
    panels=defaultdict(lambda:defaultdict(list))
    for (stage,d,a,s),z in records.items():
        expected_pair="unpaired_historical_panel" if stage=="developmental" else ("recorded_exact_within_H1_pair" if a.startswith("ordinary") else "recorded_exact_within_H4_pair")
        require((z["architecture"],z["training_regime"])==details[stage,d,a] and z["pairability"]==expected_pair and count(z,"condition_count")==20,"Incorrect comparator pairing or regime")
        clean=number(z,"clean_macro_f1",0,1)
        require(clean>0,"Undefined comparator retention")
        near(number(z,"mean_stressed_macro_f1_20",0,1)/clean,z["mean_retention_20"],"comparator denominator")
        metrics=comparisons.get((d,s,a)) if stage=="final" else (dev[d,regime(d),"full",s] if a=="adaptive" else None)
        for field,k in (("clean_macro_f1","macro_f1_primary_clean"),("mean_stressed_macro_f1_20","macro_f1_primary_stress"),("mean_retention_20","retention"),("worst_retention","worst")):
            if field=="worst_retention" and stage=="final" and a.startswith("ordinary_"):
                require(z[field]=="","Unsupported ordinary final worst retention")
                continue
            v=number(z,field,0)
            if metrics:
                near(v,metrics[k],"matched "+k)
            panels["/".join((stage,d,a))][k].append(v)
    h4={}
    for d in POP:
        with (ROOT/"data/original/h4_retention.csv").open(encoding="utf-8-sig") as stream:
            target,=[z for z in csv.DictReader(stream) if z["dataset"]==d]
        with (ROOT/"data/original/h4_clean_guardrails.csv").open(encoding="utf-8-sig") as stream:
            clean,=[z for z in csv.DictReader(stream) if z["dataset"]==d]
        require(tuple(map(str,json.loads(clean["final_seed_order_json"])))==FINAL,"Incorrect paired seed order")
        for metric,ref in (("retention",target["paired_seed_differences"]),("macro_f1_primary_clean",clean["clean_difference_by_seed_json"])):
            vals=[comparisons[d,s,"adaptive"][metric]-comparisons[d,s,CONTROL[d]][metric] for s in FINAL]
            expected=json.loads(ref)
            require(len(expected)==5,"Missing H4 seed")
            for v,w in zip(vals,expected):
                near(v,w,"paired "+metric)
            if metric=="retention":
                near(st.mean(vals),target["mean_difference"],"H4 mean")
                gain=st.mean(vals)
            else:
                lower=st.mean(vals)-2.13184678632665*st.stdev(vals)/math.sqrt(5)
                near(lower,clean["clean_one_sided_95_lower_bound"],"clean guardrail")
        require((lower>-.01)==(str(clean["noninferiority_supported"]).lower()=="true") and (target["holm_reject"]=="true")==(d=="mmimdb"),"H4 decision")
        h4[d]=dict(retention_gain=gain,clean_lower=lower,clean_pass=lower>-.01,holm_reject=target["holm_reject"]=="true",joint=bool(target["holm_reject"]=="true" and gain>=.02 and lower>-.01))
    increments=[]
    for first,second in zip(MASKS,MASKS[1:]):
        increments.append(st.mean(dev[d,r,second,s]["retention"]-dev[d,r,first,s]["retention"] for d,r,s in PRODUCT(POP,REGIMES,DEV)))
    return dict(cell_summaries=summaries,comparators={k:{m:stats(v) for m,v in measures.items()} for k,measures in panels.items()},ablation_increments=increments,h4=h4)

def calculate():
    move,matrices=movement()
    result=dict(movement=move,restricted_fashion=restricted(matrices),associations=associations(),performance=performance())
    h=hashlib.sha256()
    for path in sorted(DATA.glob("*.csv"),key=lambda p:p.name):
        h.update((path.name+" "+hashlib.sha256(path.read_bytes()).hexdigest()+"\n").encode())
    require(h.hexdigest()=="59b9f9d45d80a18b3d2b3ae0254ccaf6a7a7f99b4ff8beecc6e5fd96ca4a5be5","Adaptive diagnostic source binding differs")
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json",action="store_true",help="emit full numerical summaries after the inventory check")
    args=parser.parse_args()
    runpy.run_path(str(ROOT/"replay.py"))["verify_files"]()
    result=calculate()
    if args.json:
        print(json.dumps(result,indent=2,allow_nan=False))
    else:
        for d in POP:
            rates=[100*result["movement"]["lower"][d+"/"+g]["mean"] for g in GROUPS[:2]]
            h4=result["performance"]["h4"][d]
            print(f"{d}: away/toward net wins {rates[0]:+.2f}/{rates[1]:+.2f} pp; H4 mean retention gain {h4['retention_gain']:+.4f}, clean lower bound {h4['clean_lower']:+.4f}, joint support {h4['joint']}")
        f=result["restricted_fashion"]
        w,l,t=f["toward_away_tie_by_win_loss_tie"][0]
        print(f"Fashion restricted subgroup: {w+l+t}/{f['eligible']} movements toward the correct branch; {w} wins, {l} losses, {t} ties.")
        print("Reconciled 30 temperature records, 225 reliability and 75 severity coefficients, 1,701 developmental and 630 final cells.")

