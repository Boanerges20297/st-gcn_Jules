"""Capacity-controlled refinement: causal ranking RL per backbone seed."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
ROOT=Path.cwd();sys.path.insert(0,str(ROOT/'research/benchmarks'))
from stgat_window_horizon_rl_20261206 import features,policy,capture
OUT=ROOT/'research/benchmarks/stgat_temporal_refinement_20261206'
path=OUT/'rl_grid.json'
r=json.loads(path.read_text()) if path.exists() else {'method':'Frozen fixed-capacity ST-GAT; separate three backbone seeds, causal delayed RL, four configs selected on Jan-Aug aligned targets; three policy seeds averaged per config; same exact target dates Sep7-Nov24.','windows':{}}
for w in (45,60,90,50,55,65,70,75,80,85):
    fp=OUT/f'w{w}_features.npz'
    if not fp.exists():continue
    zf=np.load(fp);X=zf['features'];A=zf['adj'].astype(float);A/=A.sum(1,keepdims=True)
    for seed in (2026,2027,2028):
        if str(seed) in r['windows'].get(str(w),{}):continue
        f=OUT/f'w{w}_s{seed}.npz'
        if not f.exists():continue
        z=np.load(f);d=pd.to_datetime(z['days'].astype(str))
        res={}
        for h in range(1,8):
            n=z['pred'][:,:,h-1];y=z['actual'][:,:,h-1];F=features(n,y,X,A,h)
            target=d+pd.Timedelta(days=h-1)
            tune=(target>=pd.Timestamp('2026-01-07'))&(target<pd.Timestamp('2026-09-01'))
            hold=(target>=pd.Timestamp('2026-09-07'))&(target<=pd.Timestamp('2026-11-24'))
            trials=[]
            for lr in (.002,.04):
                for decay in (.98,.995):
                    q=np.mean([policy(n,y,F,h,lr,decay,s) for s in (2026,2027,2028)],axis=0)
                    m=capture(q[tune],y[tune]);trials.append((m['captured10']+m['captured20'],-lr,lr,decay,q))
            _,_,lr,decay,q=max(trials,key=lambda t:t[:4])
            res[str(h)]=dict(lr=lr,decay=decay,tune=dict(base=capture(n[tune],y[tune]),rl=capture(q[tune],y[tune])),holdout=dict(base=capture(n[hold],y[hold]),rl=capture(q[hold],y[hold])))
        r['windows'].setdefault(str(w),{})[str(seed)]=res
        path.write_text(json.dumps(r,indent=2),encoding='utf-8')
        print('RL_SEED_OK',w,seed,round(np.mean([v['tune']['rl']['objective'] for v in res.values()]),5),round(np.mean([v['holdout']['rl']['objective'] for v in res.values()]),5),flush=True)
print('RL_AVAILABLE',[(w,len(v)) for w,v in r['windows'].items()],flush=True)

