import json
from pathlib import Path
import numpy as np
import pandas as pd
out=Path('data/runtime/research/official_geography_audit_20261206/hybrid_121_w14_h2')
z=np.load(out/'sweep2026_predictions.npz')
pp,nn,Y,days=[z[k] for k in ('poisson','stgat','actual','days')]
def evaluate(pct,h,mask):
    w=pct/100
    pred=(w*pp[mask]+(1-w)*nn[mask])[:,:,:h].sum(2)
    actual=Y[mask,:,:h].sum(2)
    rank=np.argsort(-pred,axis=1,kind='stable')
    r=dict(p=pct,h=h,windows=len(pred),events=int(actual.sum()),nll=float((pred-actual*np.log(np.maximum(pred,1e-8))).mean()),mae=float(np.abs(pred-actual).mean()))
    for k in (10,20):
        hit=np.take_along_axis(actual,rank[:,:k],axis=1)
        r[f'capture{k}']=float(hit.sum()/actual.sum())
        r[f'captured{k}']=int(hit.sum())
        r[f'fp{k}']=int(len(pred)*k-(hit>0).sum())
    r['objective']=(r['capture10']+r['capture20'])/2
    return r
allrows=[]; summary=[]
for h in (1,2):
    tune=days<('2026-09-01' if h==1 else '2026-08-31')
    hold=days>='2026-09-01'
    tuning=[evaluate(p,h,tune) for p in range(101)]
    winner=max(tuning,key=lambda r:(r['captured10']+r['captured20'],-r['nll']))
    p=winner['p']
    # Fixed selection: holdout never used to choose p.
    holdout=[evaluate(q,h,hold) for q in range(101)]
    allrows += [dict(split='tune',**r) for r in tuning]+[dict(split='holdout',**r) for r in holdout]
    ref=[dict(split=s,**r) for s,rs in [('tune',tuning),('holdout',holdout)] for r in rs if r['p'] in {0,10,50,80,100,p}]
    row=dict(horizon=h,selected=winner,holdout=holdout[p],best_strict_hybrid=max(tuning[1:100],key=lambda r:(r['captured10']+r['captured20'],-r['nll'])),reference=ref,holdout_exploratory_best=max(holdout,key=lambda r:(r['captured10']+r['captured20'],-r['nll'])))
    summary.append(row)
    print(json.dumps(row),flush=True)
pd.DataFrame(allrows).to_csv(out/'hybrid_sweep_2026_full101.csv',index=False)
(out/'hybrid_sweep_2026_full101.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('FULL101_OK',flush=True)


