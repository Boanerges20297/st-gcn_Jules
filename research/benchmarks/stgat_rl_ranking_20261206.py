"""ST-GAT frozen backbone plus delayed slate-policy gradient; ranking only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path.cwd();sys.path.insert(0,str(ROOT))
from src.core.adaptive_hybrid_121 import WORK,metrics
z=np.load(WORK/'sweep2026_predictions.npz'); t=np.load(WORK/'tensor.npz')
d=z['days']; assert np.array_equal(d,t['dates'][t['dates']>='2026-01-01'])
X=t['X'][t['dates']>='2026-01-01']; A=t['adj'].astype(float);A=A/A.sum(1,keepdims=True)
out=ROOT/'research/benchmarks/stgat_rl_ranking_20261206';out.mkdir(exist_ok=True)
def standard(x):
    return np.clip((x-x.mean(0))/np.maximum(x.std(0),1e-5),-4,4)
def rankpercent(q):
    return pd.Series(q).rank(pct=True,method='average').to_numpy()
def features(n,y,h):
    err=np.zeros(121); rerr=np.zeros(121); features=[]
    for i in range(len(n)):
        if i>=h:
            j=i-h
            err=.9*err+.1*(y[j]-n[j])
            rerr=.9*rerr+.1*(y[j]>0)*(1-rankpercent(n[j]))
        recent=X[i,0].sum(1)
        long=X[i,4,:,-1]
        prev=n[max(0,i-7):i]
        momentum=np.log(np.maximum(n[i],1e-8))-np.log(np.maximum(prev.mean(0),1e-8)) if len(prev) else np.zeros(121)
        F=np.stack([err,rerr,A@err,A@rerr,recent-long,momentum],1)
        features.append(standard(F))
    return np.stack(features)
def capture_score(q,y):
    order=np.argsort(-q,axis=1,kind='stable'); hit=np.take_along_axis(y,order,axis=1)
    count=y.sum()
    return dict(windows=len(y),events=int(count),captured10=int(hit[:,:10].sum()),captured20=int(hit[:,:20].sum()),capture10=float(hit[:,:10].sum()/count),capture20=float(hit[:,:20].sum()/count),objective=float((hit[:,:10].sum()+hit[:,:20].sum())/(2*count)))
def policy(n,y,F,h,lr,temp,decay,seed,ns=12):
    rng=np.random.default_rng(seed); theta=np.zeros(F.shape[-1]); pending=[]; scores=[]; trace=[]
    for i in range(len(y)):
        if i>=h:
            j=i-h; slate,g=pending[j]
            hits=y[j][slate]
            reward=(hits[:,:10].sum(1)+hits.sum(1))/(2*max(y[j].sum(),1))
            grad=((reward-reward.mean())[:,None]*g).mean(0)
            theta=decay*theta+lr*np.clip(grad,-2,2)
            theta=np.clip(theta,-.7,.7)
        f=F[i]; base=np.log(np.maximum(n[i],1e-8))
        logits=base+f@theta
        scores.append(logits); trace.append(theta.copy())
        # Plackett-Luce sampling of a slate at emission, rewards only after maturity.
        logit=logits/temp
        noise=rng.gumbel(size=(ns,len(base)))
        slate=np.argsort(-(logit[None,:]+noise),axis=1)[:,:20]
        masks=np.ones((ns,len(base)),bool); grad=np.zeros((ns,len(theta)))
        for step in range(20):
            p=np.where(masks,logit[None,:],-1e10)
            p=np.exp(p-p.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
            chosen=slate[:,step]; grad+=(f[chosen]-p@f)/temp
            masks[np.arange(ns),chosen]=False
        pending.append((slate,grad))
    return np.array(scores),np.array(trace)
report={'method':'frozen ST-GAT; direct rank score log(rate) + linear correction over causal error, under-ranking, graph residual and temporal features; stochastic Plackett-Luce slate policy gradient; delayed rewards; tuning Jan-Aug; reused exploratory Sep-Nov','horizons':{}}
traces=[]
for h in (1,2):
    n=z['stgat'][:,:,:h].sum(2); y=z['actual'][:,:,:h].sum(2)
    F=features(n,y,h)
    tune=d<('2026-09-01' if h==1 else '2026-08-31');hold=d>='2026-09-01'
    candidates=[]
    for lr in (.002,.01,.04):
        for temp in (.25,.6):
            for decay in (.98,.995):
                vals=[]
                for seed in (2026,2027,2028):
                    q,w=policy(n,y,F,h,lr,temp,decay,seed)
                    vals.append(q)
                avg=np.mean(vals,axis=0); m=capture_score(avg[tune],y[tune])
                candidates.append((m['captured10']+m['captured20'],-lr,lr,temp,decay))
    _,_,lr,temp,decay=max(candidates)
    vals=[]; seeds=[]
    for seed in (2026,2027,2028):
        q,w=policy(n,y,F,h,lr,temp,decay,seed)
        vals.append(q);seeds.append(capture_score(q[hold],y[hold]))
        for date,v in zip(d,w):traces.append(dict(date=date,horizon=h,seed=seed,**{f'coef_{j}':float(a) for j,a in enumerate(v)}))
    avg=np.mean(vals,axis=0)
    # No count NLL for uncalibrated ranking logits.
    models={'stgat':n,'stgat_rl_rank':avg}
    masks={'tune':tune,'holdout':hold,'nonoverlap':hold&(np.arange(len(d))%h==0)}
    res=dict(config=dict(lr=lr,temp=temp,decay=decay,seeds=3,candidates=len(candidates)),seeds_holdout=seeds,**{k:{name:capture_score(q[m],y[m]) for name,q in models.items()} for k,m in masks.items()})
    report['horizons'][str(h)]=res
    print('H',h,json.dumps(res),flush=True)
(out/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
pd.DataFrame(traces).to_csv(out/'policy_coefficients.csv',index=False)
print('STGAT_RANK_RL_OK',flush=True)

