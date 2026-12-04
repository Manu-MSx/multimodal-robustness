"""CPU-only independent reconstruction from mirrored paired decision arrays."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import time
from pathlib import Path
import numpy as np
from math import hypot


def t4_upper(x):
    # Integrate the df=4 density using s=x/sqrt(4+x^2). Factor the
    # survival polynomial and rationalize 1-s to retain small tails.
    if x<0:
        return 1.0-t4_upper(-x)
    h=hypot(2.0,x)
    one_minus_s=(4.0/h)/(h+x)
    return one_minus_s**2*(2.0+x/h)/4.0


T975=2.7764451051977987
T95=2.1318467863266504

from bound import array,checked,contract,need,population,put,read,record,sha

HARM=['harm_early','harm_late']
GAINS=['mitigation_early','mitigation_late','adaptive_retention_gain']
NAMES=HARM+GAINS+['adaptive_clean_difference','adaptive_worst','matched_worst','worst_difference']


def endpoints(scores):
    # [seed, arm, condition]; arm order comes from the frozen contract.
    with np.errstate(invalid='ignore',divide='ignore'):
        ratios=scores[:,:,1:]/np.where(scores[:,:,:1]>0,scores[:,:,:1],np.nan)
    mean=ratios.mean(2)
    worst=ratios.min(2)
    return np.stack([1-ratios[:,0,:17].mean(1),1-ratios[:,2,:17].mean(1),mean[:,1]-mean[:,0],mean[:,3]-mean[:,2],mean[:,4]-mean[:,5],scores[:,4,0]-scores[:,5,0],worst[:,4],worst[:,5],worst[:,4]-worst[:,5]],axis=1)


def summaries(x):
    mean=x.mean(axis=0)
    sd=x.std(axis=0,ddof=1)
    return mean,sd


def count_scores(y,p,w,basis):
    true=np.bincount(y,weights=w,minlength=142)
    pred=np.bincount(p,weights=w,minlength=142)
    correct=p==y
    tp=np.bincount(y[correct],weights=w[correct],minlength=142)
    f=np.divide(2*tp,true+pred,out=np.zeros(142),where=(true+pred)>0)
    return f[basis].mean(),f.mean(),tp.sum()/w.sum(),true,pred,tp


def run(base):
    begin=time.monotonic()
    conf,v,_,roster=contract(base/'contract')
    out=base/'analysis'
    out.mkdir(exist_ok=False)
    p=read(base/'data/population.json')
    population(p['ids'],p['targets'],p['basis'],p['label_order'],v['population'])
    n=len(p['ids'])
    y=np.array(p['targets'])
    basis=np.array(p['basis'])
    w=np.ones(n)
    support=read(base/'gate_support.json')
    need(len(support)==142 and sum(support)==6399,'gate-fit class support')
    def stratum(k):
        return '0' if k==0 else ('1-9' if k<10 else ('10-49' if k<50 else ('50-199' if k<200 else '200+')))
    primary=[];classes=[];paired=[];counts=[]
    predict=np.empty((len(roster),n),dtype=np.int16)
    actual=np.empty((len(roster),3))
    forward=read(base/'forward_replay.json')
    need(forward['cells']==630 and [r['cell'] for r in forward['deltas']]==[r['cell_id'] for r in roster] and all(r['exact_argmax'] for r in forward['deltas']),'independent replay missing')
    for i,r in enumerate(roster):
        folder=base/'outputs'/r['cell_id']
        receipt=read(folder/'receipt.json')
        need(receipt['binding']==r and receipt['source']['population']==sha(base/'data/population.json'),'cell identity')
        a=np.load(checked(folder/'output.npy',receipt['output']),allow_pickle=False)
        array(a,n,142)
        pred=np.load(checked(folder/'decisions.npy',receipt['decisions']),allow_pickle=False)
        need(pred.dtype==np.int32 and np.array_equal(pred,a.argmax(1)),'decision replay')
        predict[i]=pred
        f,f142,accuracy,s,g,tp=count_scores(y,pred,w,basis)
        actual[i]=f,f142,accuracy
        primary.append(dict(cell=r['cell_id'],primary=f,fixed142=f142,accuracy=accuracy,predicted_basis=int((g[basis]>0).sum()),correct_basis=int((tp[basis]>0).sum())))
        for k in basis:
            classes.append([r['cell_id'],int(k),int(s[k]),int(g[k]),int(tp[k]),float(tp[k]/s[k]),support[k],stratum(support[k])])
    import csv
    with (out/'class_recall.csv').open('x',newline='') as dest:
        writer=csv.writer(dest);writer.writerow(['cell','class','test_support','predicted','true_positive','recall','gate_support','stratum']);writer.writerows(classes)
    grouped={}
    for cell,k,ns,npred,ntp,rec,ng,st in classes:
        acc=grouped.setdefault((cell,st),[0,0,0,0,0,0.0]);acc[0]+=1;acc[1]+=ns;acc[2]+=ntp;acc[3]+=int(npred>0);acc[4]+=int(ntp>0);acc[5]+=rec
    put(out/'coverage_by_stratum.json',[dict(cell=c,stratum=s,classes=a[0],samples=a[1],correct=a[2],predicted_classes=a[3],correct_classes=a[4],mean_class_recall=a[5]/a[0]) for (c,s),a in grouped.items()])
    reshaped=actual.reshape(5,6,21,3)
    need((reshaped[:,:,0,0]>0).all(),'undefined primary clean denominator')
    ratios=reshaped[:,:,:,0]/reshaped[:,:,0:1,0]
    for i,r in enumerate(primary):
        r['retention']=float(ratios.flat[i])
    put(out/'cells.json',primary)
    for a,name in enumerate(conf['arms']):
        for j,cond in enumerate(conf['conditions']):
            vals=reshaped[:,a,j,:]
            mu,sd=summaries(vals)
            counts.append(dict(arm=name,condition=cond,metrics=['primary','fixed142','accuracy'],mean=list(mu),sample_sd=list(sd),retention_mean=ratios[:,a,j].mean(),retention_sd=ratios[:,a,j].std(ddof=1)))
    put(out/'across_seeds.json',counts)
    pr=predict.reshape(5,6,21,n)
    for i,s in enumerate(conf['seeds']):
        for j,cond in enumerate(conf['conditions']):
            for a,b in [(1,0),(3,2),(4,5)]:
                x=pr[i,a,j]==y;z=pr[i,b,j]==y
                paired.append(dict(seed=s,condition=cond,arm=conf['arms'][a],against=conf['arms'][b],wins=int((x&~z).sum()),losses=int((z&~x).sum()),both=int((x&z).sum()),neither=int((~x&~z).sum())))
    put(out/'paired_products.json',paired)
    ep=endpoints(reshaped[:,:,:,0])
    info={}
    raw=[]
    for i,name in enumerate(NAMES):
        x=ep[:,i];mu,sd=summaries(x)
        se=sd/np.sqrt(5)
        info[name]=dict(seed_values=list(x),mean=mu,sample_sd=sd,interval95=list(mu+np.array([-1,1])*T975*se),lower95=mu-T95*se)
        if name in GAINS:
            prob=float(t4_upper(mu/se)) if se>0 else (0. if mu>0 else 1.)
            raw.append(prob);info[name]['p']=prob
    ranking=np.argsort(raw);adj=np.minimum(1,np.maximum.accumulate((3-np.arange(3))*np.array(raw)[ranking]))
    for i,j in enumerate(ranking):info[GAINS[j]]['holm_p']=adj[i]
    put(out/'paired_endpoints.json',info)
    bootstrap(predict,y,basis,out,begin)


def bootstrap(pred,y,basis,out,begin):
    rng=np.random.Generator(np.random.PCG64(20261123));saved=[]
    ok=(pred==y)
    n=len(y)
    for r in range(2000):
        if time.monotonic()-begin>=7100:
            put(out/'bootstrap_partial.json',dict(completed=r,replicates=saved));return
        w=np.bincount(rng.integers(0,n,size=n,dtype=np.int64),minlength=n)
        true=np.bincount(y,weights=w,minlength=142)
        f=np.empty(len(pred))
        for j,(p,hit) in enumerate(zip(pred,ok)):
            g=np.bincount(p,weights=w,minlength=142)
            tp=np.bincount(y[hit],weights=w[hit],minlength=142)
            denom=(true+g)[basis]
            f[j]=np.divide(2*tp[basis],denom,out=np.zeros(len(basis)),where=denom>0).mean()
        values=endpoints(f.reshape(5,6,21)).mean(0)
        saved.append([float(x) if np.isfinite(x) else None for x in values])
    put(out/'bootstrap_replicates.json',saved)
    results={}
    for j,name in enumerate(NAMES):
        x=[r[j] for r in saved];missing=x.count(None)
        results[name]=dict(undefined=missing,interval95=None if missing else list(np.quantile(x,[.025,.975],method='linear')))
    put(out/'bootstrap_summary.json',results)


if __name__=='__main__':
    run(Path.cwd())

