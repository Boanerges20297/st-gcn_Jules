"""Delayed RL reranking, per exact lead, matched grid. No Poisson."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
ROOT=Path.cwd();OUT=ROOT/'research/benchmarks/stgat_window_horizon_20261206'
def capture(q,y):
    order=np.argsort(-q,axis=1,kind='stable');hit=np.take_along_axis(y,order,axis=1)
    n=int(y.sum());a=int(hit[:,:10].sum());b=int(hit[:,:20].sum())
    return dict(windows=len(y),events=n,k10=a/max(n,1),k20=b/max(n,1),objective=(a+b)/(2*max(n,1)),captured10=a,captured20=b)
def features(n,y,X,A,h):
    err=np.zeros(n.shape[1]); miss=err.copy(); features=[]
    for i in range(len(y)):
        if i>=h:
            j=i-h
            r=pd.Series(n[j]).rank(pct=True).to_numpy()
            err=.9*err+.1*(y[j]-n[j]);miss=.9*miss+.1*(y[j]>0)*(1-r)
        c=X[i,0];cut=max(1,c.shape[1]//2)
        recent=c[:,-cut:].mean(1)-c[:,:cut].mean(1)
        prev=n[max(0,i-7):i]
        mom=np.log(np.maximum(n[i],1e-8))-np.log(np.maximum(prev.mean(0),1e-8)) if len(prev) else np.zeros(n.shape[1])
        f=np.stack([err,miss,A@err,A@miss,recent,mom],1)
        features.append(np.clip((f-f.mean(0))/np.maximum(f.std(0),1e-5),-4,4))
    return np.stack(features)
def policy(n,y,F,h,lr,decay,seed,temp=.6,ns=12):
    rng=np.random.default_rng(seed);theta=np.zeros(F.shape[-1]);pending=[];scores=[]
    for i in range(len(y)):
        if i>=h:
            j=i-h; slate,grad=pending[j];hits=y[j][slate]
            rew=(hits[:,:10].sum(1)+hits.sum(1))/(2*max(y[j].sum(),1))
            theta=np.clip(decay*theta+lr*np.clip(((rew-rew.mean())[:,None]*grad).mean(0),-2,2),-.7,.7)
        f=F[i];s=np.log(np.maximum(n[i],1e-8))+f@theta;scores.append(s)
        logit=s/temp;p=np.exp(logit-logit.max());weighted=p[:,None]*f
        slate=np.argsort(-(logit[None,:]+rng.gumbel(size=(ns,len(p)))),axis=1)[:,:20]
        selected=p[slate];sf=weighted[slate]
        removed=np.cumsum(selected,1)-selected
        removedf=np.cumsum(sf,1)-sf
        expect=(weighted.sum(0)[None,None,:]-removedf)/np.maximum(p.sum()-removed,1e-12)[:,:,None]
        grad=(f[slate]-expect).sum(1)/temp
        pending.append((slate,grad))
    return np.asarray(scores)
def main():
    path=OUT/'rl_grid.json'
    report=json.loads(path.read_text()) if path.exists() else {'method':'exact daily lead; causal per-lead feedback; 3 seeds; 2 transferred learning rates and 2 decay constants; selected Jan-Aug per cell; no Poisson; scores uncalibrated','windows':{}}
    for w in (3,7,10,14,21,28):
        f=OUT/f'w{w}_predictions.npz'
        if str(w) in report['windows'] or not f.exists():continue
        z=np.load(f);d=z['days'];X=z['features'];A=z['adj'].astype(float);A/=A.sum(1,keepdims=True)
        results={}
        for h in range(1,8):
            n=z['pred'][:,:,h-1];y=z['actual'][:,:,h-1];F=features(n,y,X,A,h)
            tune=(pd.to_datetime(d.astype(str))+pd.Timedelta(days=h-1)<pd.Timestamp('2026-09-01'));hold=d>='2026-09-01'
            trials=[]
            for lr in (.002,.04):
                for decay in (.98,.995):
                    q=np.mean([policy(n,y,F,h,lr,decay,seed) for seed in (2026,2027,2028)],axis=0)
                    m=capture(q[tune],y[tune]);trials.append((m['captured10']+m['captured20'],-lr,lr,decay,q))
            _,_,lr,decay,q=max(trials,key=lambda r:r[:4])
            results[str(h)]=dict(lr=lr,decay=decay,tune={'base':capture(n[tune],y[tune]),'rl':capture(q[tune],y[tune])},holdout={'base':capture(n[hold],y[hold]),'rl':capture(q[hold],y[hold])})
        report['windows'][str(w)]=results;path.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('RL_WINDOW_OK',w,json.dumps({h:[round(r['tune']['rl']['objective'],4),round(r['holdout']['rl']['objective'],4)] for h,r in results.items()}),flush=True)
    print('RL_GRID_AVAILABLE',list(report['windows']),flush=True)
if __name__=='__main__':main()

