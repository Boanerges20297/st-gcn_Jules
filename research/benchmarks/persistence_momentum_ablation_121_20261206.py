"""Matched ablation of historical persistence versus recent temporal signal."""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import sys,json,copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.linear_model import PoissonRegressor
from scipy.stats import spearmanr
ROOT=Path.cwd();sys.path.insert(0,str(ROOT))
from src.core.adaptive_hybrid_121 import WORK,metrics
sys.path.insert(0,str(WORK.parent))
from hybrid_121_w14_h2 import CompactSTGAT
torch.set_num_threads(4)
z=np.load(WORK/'tensor.npz'); pred=np.load(WORK/'sweep2026_predictions.npz')
X,Y,dates=z['X'],z['Y'],z['dates']; a=torch.from_numpy(z['adj'])
tr=np.where(dates<'2025-10-01')[0][:-1]; va=np.where((dates>='2025-10-01')&(dates<'2026-01-01'))[0][:-1]; te=np.where(dates>='2026-01-01')[0]
assert np.array_equal(dates[te],pred['days'])
def nll(q,y):return float((q-y*np.log(np.maximum(q,1e-8))).mean())
def pfeatures(x):return np.concatenate([x[:,:,:,-1].transpose(0,2,1),x[:,0,:,:]],axis=-1)
def train_p(x):
    px=pfeatures(x)
    train=px[tr].reshape(-1,px.shape[-1]); test=px[te].reshape(-1,px.shape[-1])
    out=[]
    for h in range(2):
        p=PoissonRegressor(alpha=.01,max_iter=100)
        p.fit(train,Y[tr,:,h].reshape(-1))
        out.append(p.predict(test).reshape(len(te),121))
    return np.stack(out,axis=-1)
def train_n(x,seed):
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    xt=torch.from_numpy(x); yt=torch.from_numpy(Y)
    model=CompactSTGAT(); opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
    best=float('inf'); state=None; history=[]
    for e in range(6):
        model.train()
        for ix in np.array_split(rng.permutation(tr),max(1,len(tr)//24)):
            opt.zero_grad(); loss=F.poisson_nll_loss(model(xt[ix],a),yt[ix],log_input=True)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),2.); opt.step()
        model.eval()
        with torch.no_grad(): q=torch.cat([model(xt[ix],a).exp() for ix in np.array_split(va,8)]).numpy()
        loss=nll(q,Y[va]); history.append(loss)
        if loss<best: best=loss; state=copy.deepcopy(model.state_dict())
    model.load_state_dict(state); model.eval()
    with torch.no_grad(): q=torch.cat([model(xt[ix],a).exp() for ix in np.array_split(te,16)]).numpy()
    return q,history
# Keep calendar in all variants. Remove feature groups by zeroing channels,
# preserving architecture, optimizer, random seed, and input dimensions.
# The recent variant recomputes rolling channels within the 14-day window.
modes={}
modes['full']=X.copy()
short=X.copy();short[:,3:5]=0
c=short[:,0].copy()
for t in range(14):
    for ch,w in ((1,7),(2,14)):
        short[:,ch,:,t]=c[:,:,max(0,t-w+1):t+1].mean(2)*14
modes['recent_only']=short
long=X.copy();long[:,[0,1,2,7]]=0
# Long-window channels still include recent days; construct lagged historical
# context excluding current 14 days to isolate persistence.
counts=z['counts']; all_dates=pd.date_range('2022-01-01','2026-11-30')
for i,date in enumerate(dates):
    t=int((pd.Timestamp(str(date))-all_dates[0]).days)
    for ch,w in ((3,30),(4,90)):
        past=counts[max(0,t-14-w):t-14]
        long[i,ch]=past.mean(0)[:,None]*14 if len(past) else 0
modes['lagged_history_only']=long
models={}; logs={}
for label,x in modes.items():
    models['poisson_'+label]=train_p(x)
    q,history=train_n(x,2026)
    models['stgat_'+label]=q;logs[label]=history
    print('TRAINED',label,history,flush=True)
# Direct simple baselines (not fitted; rank only).
prior=long[te,4,:,-1]; recent=X[te,0].sum(2)
momentum=recent-prior
models['poisson_original']=pred['poisson'];models['stgat_original']=pred['stgat']
def rankstats(q,reference):
    cor=[]
    for s,r in zip(q,reference):
        if np.std(s)>0 and np.std(r)>0:cor.append(float(spearmanr(s,r).statistic))
    return float(np.mean(cor)) if cor else None
def turnover(q,k):
    r=np.argsort(-q,axis=1,kind='stable')[:,:k]
    return float(np.mean([1-len(set(u)&set(v))/k for u,v in zip(r[:-1],r[1:])]))
report={'training':logs,'horizons':{}}
d=dates[te]
for h in (1,2):
    y=Y[te,:,:h].sum(2); hold=d>='2026-09-01'; tune=d<('2026-09-01' if h==1 else '2026-08-31')
    rows={}
    for label,q in models.items():
        q=q[:,:,:h].sum(2)
        rows[label]={'tune':metrics(q[tune],y[tune]),'holdout':metrics(q[hold],y[hold]),'rank_corr_lag90':rankstats(q[hold],prior[hold]),'rank_corr_recent14':rankstats(q[hold],recent[hold]),'rank_corr_momentum':rankstats(q[hold],momentum[hold]),'turnover10':turnover(q[hold],10),'turnover20':turnover(q[hold],20)}
    for label,q in [('baseline_lag90',prior),('baseline_recent14',recent),('baseline_momentum',momentum)]:
        # These scores need not be calibrated means; report rank metrics only.
        r=np.argsort(-q[hold],axis=1,kind='stable')
        hit=np.take_along_axis(y[hold],r,axis=1)
        rows[label]={'holdout':{'capture10':float(hit[:,:10].sum()/y[hold].sum()),'capture20':float(hit[:,:20].sum()/y[hold].sum())},'turnover10':turnover(q[hold],10),'turnover20':turnover(q[hold],20)}
    report['horizons'][str(h)]=rows
    print('H',h,json.dumps({k:[round(v['holdout']['capture10'],4),round(v['holdout']['capture20'],4),v.get('rank_corr_lag90'),v.get('rank_corr_recent14'),round(v['turnover20'],4)] for k,v in rows.items()}),flush=True)
(WORK/'persistence_momentum_ablation_2026.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('PERSISTENCE_ABLATION_OK',flush=True)


