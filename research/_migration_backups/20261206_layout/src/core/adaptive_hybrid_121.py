"""Causal adaptive hybrid: discounted full-information expert rewards."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/'data/runtime/research/official_geography_audit_20261206/hybrid_121_w14_h2'
ACTIVE=ROOT/'models/active/experiments/adaptive_121_w14_h2'
GRID=np.linspace(0,1,101)

def expert_predictions(p,n):
    return GRID[:,None]*p[None,:]+(1-GRID[:,None])*n[None,:]

def reward(p,n,y):
    q=expert_predictions(p,n)
    order=np.argsort(-q,axis=1,kind='stable')
    hit=np.take_along_axis(np.broadcast_to(y,q.shape),order,axis=1)
    # Capture reward, with false-positive penalty via unused slots.
    r=(hit[:,:10].sum(1)+hit[:,:20].sum(1))/(2*max(1,y.sum()))
    fp=(30-(hit[:,:10]>0).sum(1)-(hit[:,:20]>0).sum(1))/30
    loss=(q-y*np.log(np.maximum(q,1e-8))).mean(1)
    return r-.10*fp-.25*loss

def run(p,n,y,h,decay,eta,prior):
    scores=-((GRID-prior)/.35)**2/2
    rows=[]
    for i in range(len(y)):
        if i>=h:
            j=i-h
            scores=decay*scores+eta*reward(p[j],n[j],y[j])
        prob=np.exp(scores-scores.max()); prob/=prob.sum()
        w=float(prob@GRID)
        q=w*p[i]+(1-w)*n[i]
        rows.append((w,q))
    return np.array([r[0] for r in rows]),np.stack([r[1] for r in rows]),scores

def metrics(q,y):
    order=np.argsort(-q,axis=1,kind='stable')
    selected=np.take_along_axis(y,order,axis=1)
    total=float(y.sum())
    c10=int(selected[:,:10].sum()); c20=int(selected[:,:20].sum())
    return dict(windows=len(y),events=int(total),capture10=c10/max(total,1),capture20=c20/max(total,1),
        captured10=c10,captured20=c20,objective=(c10+c20)/(2*max(total,1)),
        fp10=int(10*len(y)-(selected[:,:10]>0).sum()),fp20=int(20*len(y)-(selected[:,:20]>0).sum()),
        nll=float((q-y*np.log(np.maximum(q,1e-8))).mean()),mae=float(np.abs(q-y).mean()))

def train():
    z=np.load(WORK/'sweep2026_predictions.npz'); d=z['days']; Y=z['actual']; P=z['poisson']; N=z['stgat']
    summary={}; rows=[]
    for h in (1,2):
        p=P[:,:,:h].sum(2); n=N[:,:,:h].sum(2); y=Y[:,:,:h].sum(2)
        tune=d<('2026-09-01' if h==1 else '2026-08-31'); hold=d>='2026-09-01'
        candidates=[]
        for decay in (.90,.95,.98,.99,1.):
            for eta in (.25,1.,3.,8.):
                for prior in (0.,.5,1.):
                    w,q,state=run(p,n,y,h,decay,eta,prior)
                    m=metrics(q[tune],y[tune])
                    candidates.append((m['captured10']+m['captured20'],-m['nll'],decay,eta,prior,m))
        best=max(candidates,key=lambda x:x[:2]); _,_,decay,eta,prior,m=best
        w,q,state=run(p,n,y,h,decay,eta,prior)
        baselines={}
        for split,mask in [('tune',tune),('holdout',hold)]:
            baselines[split]={str(a):metrics((a*p+(1-a)*n)[mask],y[mask]) for a in (0.,.1,.5,.8,.88,1.)}
            baselines[split]['adaptive']=metrics(q[mask],y[mask])
        # Nonoverlapping verification for 48h as a second view.
        non=hold & (np.arange(len(d))%h==0)
        summary[str(h)]=dict(decay=decay,eta=eta,prior=prior,candidates=len(candidates),validation=baselines,
            nonoverlap=metrics(q[non],y[non]),last_weight=float(w[-1]),mean_holdout_weight=float(w[hold].mean()))
        for day,weight in zip(d,w):
            rows.append(dict(date=day,horizon=h,poisson_weight=weight,stgat_weight=1-weight))
        print('HORIZON',h,json.dumps(summary[str(h)]),flush=True)
    pd.DataFrame(rows).to_csv(WORK/'adaptive_controller_weights.csv',index=False)
    (WORK/'adaptive_controller_report.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('ADAPTIVE_TRAIN_OK',flush=True)
if __name__=='__main__': train()

