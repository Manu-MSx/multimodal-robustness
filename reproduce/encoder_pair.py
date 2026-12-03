"""Independently replay the published D8 aggregates from the saved arm by seed panel."""
import csv
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
S = ROOT.parent/'data/encoder_pair'
SEEDS = (101,211,307,401,503)
CONTRASTS = {'early_robust':'early_clean', 'late_robust':'late_clean','adaptive_dropout':'matched_late'}
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
def check(observed,expected):
    if not math.isclose(float(observed),float(expected),rel_tol=1e-9,abs_tol=1e-10):
        raise ValueError(f'Aggregate mismatch: {observed!r} versus {expected!r}')
def require(value,description):
    if not value: raise ValueError(description)
def main():
    panel={}
    for r in rows(S/'arm_seed_conditions.csv'):
        key=(r['pair'],int(r['seed']),r['arm'],r['condition'])
        require(key not in panel,'Duplicate cell')
        panel[key]=float(r['f1'])
    require(len(panel)==1260,'Unexpected panel size')
    arm_end={}
    paired={}
    effects={}
    conditions={k[3] for k in panel}-{'clean'}
    require(len(conditions)==20,'Unexpected condition count')
    for pair in ['original','D8']:
        for seed in SEEDS:
            for arm in set(CONTRASTS)|set(CONTRASTS.values()):
                clean=panel[pair,seed,arm,'clean']
                scores=[panel[pair,seed,arm,c] for c in sorted(conditions)]
                ratios=[x/clean for x in scores]
                arm_end[pair,seed,arm]=dict(clean=clean,stressed=stats.mean(scores),retention=stats.mean(ratios),worst=min(ratios))
            for arm,comp in CONTRASTS.items():
                a=arm_end[pair,seed,arm];b=arm_end[pair,seed,comp]
                harm=1-stats.mean(panel[pair,seed,comp,c]/b['clean'] for c in conditions-{'wrong_image','wrong_text','combined_medium'})
                paired[pair,seed,arm]=dict(gain=a['retention']-b['retention'],clean_delta=a['clean']-b['clean'],abs_delta=a['stressed']-b['stressed'],harm_reference=harm)
        for arm in CONTRASTS:
            v=[paired[pair,seed,arm]['gain'] for seed in SEEDS]
            m=stats.mean(v);sd=stats.stdev(v);delta=2.7764451052*sd/math.sqrt(5)
            effects[pair,arm]=[m,m-delta,m+delta]
    for r in rows(S/'paired_seed_endpoints.csv'):
        for k,v in paired[r['pair'],int(r['seed']),r['contrast']].items():check(v,r[k])
    for r in rows(S/'arm_summary.csv'):
        for k in ['clean','stressed','retention','worst']:
            v=[arm_end[r['pair'],s,r['arm']][k] for s in SEEDS];check(stats.mean(v),r[k+'_mean']);check(stats.stdev(v),r[k+'_std'])
    for r in rows(S/'retention_intervals.csv'):
        for v,k in zip(effects[r['pair'],r['contrast']],['mean','lower','upper']):check(v,r[k])
    frozen=json.loads((S/'paired_endpoints.json').read_bytes())
    for arm,label in zip(CONTRASTS,['mitigation_early','mitigation_late','adaptive_retention_gain']):
        for actual,want in zip([paired['D8',s,arm]['gain'] for s in SEEDS],frozen[label]['seed_values']):check(actual,want)
    ordered=sorted((frozen[k]['p'],k) for k in ['mitigation_early','mitigation_late','adaptive_retention_gain'])
    last=0.
    for i,(p,k) in enumerate(ordered):
        last=max(last,min(1.,p*(3-i)));check(last,frozen[k]['holm_p'])
    for i,s in enumerate(SEEDS):check(paired['D8',s,'adaptive_dropout']['clean_delta'],frozen['adaptive_clean_difference']['seed_values'][i])
    clean_deltas = [paired['D8', seed, 'adaptive_dropout']['clean_delta'] for seed in SEEDS]
    lower = stats.mean(clean_deltas) - 2.1318467863 * stats.stdev(clean_deltas) / math.sqrt(5)
    check(lower, frozen['adaptive_clean_difference']['lower95'])
    require(lower < -0.01, 'Clean guardrail')
    support=rows(S/'support_summary.csv');clean=[r for r in support if r['condition']=='clean' and r['contrast']=='adaptive_dropout']
    net=defaultdict(int)
    for r in clean:net[r['gate_stratum']]+=int(r['wins'])-int(r['losses'])
    require(dict(net)=={'1-9':-89,'10-49':-161,'50-199':531,'200+':-61},'Support-band reconciliation')
    require(sum(int(r['support']) for r in clean)==17775 and sum(net.values())==220,'Repeated recipient/seed total')
    rare=sorted((int(r['seed']),int(r['classes'])-int(r['zero_recall_a']),int(r['classes'])-int(r['zero_recall_b'])) for r in clean if r['gate_stratum']=='1-9')
    require([r[1] for r in rare]==[0,0,0,1,0] and [r[2] for r in rare]==[13,12,11,12,11],'Rare test coverage')
    wrong=[r for r in support if r['condition']=='wrong_image' and r['contrast']=='adaptive_dropout']
    require([sum(int(r[k]) for r in wrong) for k in ['wins','losses','both','neither']]==[52,4030,211,13482],'Wrong-image pairing')
    for r in rows(S/'late_path_check.csv'):
        require(int(r['decision_disagreements'])==0 and int(r['unequal_values'])>0,'Ordinary/matched Late distinction')
    flags=rows(S/'learning_flags.csv')
    require(len(flags)==25 and sum(r['selected_first_max_at_epoch20']=='True' for r in flags)==14,'Cap flags')
    require(sum(r['gain_after15_gt_005']=='True' for r in flags)==15, 'Five-seed late gain flags')
    require(all(r['gain_after15_gt_005']=='True' for r in flags if r['arm'].startswith('early_')),'Early gain flags')
    require(all(r['weak_prediction_class_coverage']=='True' for r in flags if r['arm']=='adaptive_dropout'),'Adaptive validation coverage')
    coords=rows(S/'validation_curves.csv'); marks=rows(S/'selected_epochs.csv')
    require(len(coords)==185 and len(marks)==6,'Six validation trajectories')
    for r in marks:
        curve=[v for v in coords if (v['arm'],v['schedule'])==(r['arm'],r['schedule'])]
        trained=sorted((v for v in curve if int(v['epoch'])>0),key=lambda v:int(v['epoch']))
        best=max(trained,key=lambda v:float(v['validation_macro_f1']));check(best['epoch'],r['epoch']);check(best['validation_macro_f1'],r['validation_macro_f1']);check(trained[-1]['epoch'],r['last_epoch'])
    a=json.loads((S/'adaptive_validation.json').read_bytes());require(a['epochs']==39 and a['best40'] is None and a['fixed40'] is None,'Adaptive unobserved endpoints')
    print('PASS: 1,260 absolute scores, 12 arm summaries, 30 seed contrasts, six intervals/figure points, recorded exploratory Holm adjustment, clean guardrail, support bands, rare class coverage, five-seed diagnostics and six validation selections.')
if __name__=='__main__':main()

