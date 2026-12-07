"""Aligned exact target dates and reranking. Resumable, no future outcome leakage."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/'research/benchmarks'))
from stgat_window_horizon_rl_20261206 import features,policy,capture
OUT=ROOT/'research/benchmarks/stgat_window_horizon_20261206'
path=OUT/'aligned_grid.json'
r=json.loads(path.read_text()) if path.exists() else {'method':'Same exact target dates for every lead: Jan7-Aug31 and Sep7-Nov24. Causal delayed rewards. 4 RL configurations, 3 seeds. Selected on aligned tuning, evaluated on reused exploratory period. Strict backbone window; RL has additional memory.', 'windows':{}}
for w in (1,2,3,4,5,7,10,14,21,28,35,45,60,90):
    p=OUT/f'w{w}_predictions.npz'
    if str(w) in r['windows'] or not p.exists():continue
    z=np.load(p);d=pd.to_datetime(z['days'].astype(str));X=z['features'];A=z['adj'].astype(float);A/=A.sum(1,keepdims=True)
    res={}
    for h in range(1,8):
        y=z['actual'][:,:,h-1];n=z['pred'][:,:,h-1];F=features(n,y,X,A,h)
        target=d+pd.Timedelta(days=h-1)
        tune=(target>=pd.Timestamp('2026-01-07'))&(target<pd.Timestamp('2026-09-01'))
        hold=(target>=pd.Timestamp('2026-09-07'))&(target<=pd.Timestamp('2026-11-24'))
        trials=[]
        for lr in (.002,.04):
            for decay in (.98,.995):
                q=np.mean([policy(n,y,F,h,lr,decay,seed) for seed in (2026,2027,2028)],axis=0)
                m=capture(q[tune],y[tune]);trials.append((m['captured10']+m['captured20'],-lr,lr,decay,q))
        _,_,lr,decay,q=max(trials,key=lambda a:a[:4])
        res[str(h)]=dict(lr=lr,decay=decay,tune=dict(base=capture(n[tune],y[tune]),rl=capture(q[tune],y[tune])),holdout=dict(base=capture(n[hold],y[hold]),rl=capture(q[hold],y[hold])))
    r['windows'][str(w)]=res;path.write_text(json.dumps(r,indent=2),encoding='utf-8')
    print('ALIGNED_OK',w,[(h,round(v['holdout']['base']['objective'],4),round(v['holdout']['rl']['objective'],4)) for h,v in res.items()],flush=True)
print('ALIGNED_AVAILABLE',list(r['windows']),flush=True)

