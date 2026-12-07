"""Matched ST-GAT input-window vs exact forecast lead grid, local research."""
import os
os.environ['OMP_NUM_THREADS']='4'
os.environ['MKL_NUM_THREADS']='4'
import sys,json,copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path.cwd();sys.path.insert(0,str(ROOT))
from src.core.adaptive_hybrid_121 import WORK,metrics
from src.core.architectures import VectGATLayer
OUT=ROOT/'research/benchmarks/stgat_window_horizon_20261206';OUT.mkdir(exist_ok=True)
z=np.load(WORK/'tensor.npz');counts=z['counts']; a=torch.from_numpy(z['adj'])
dates=pd.date_range('2022-01-01','2026-11-30'); assert len(dates)==len(counts)
cuts=np.arange(90,len(dates)-6); day=dates[cuts].strftime('%Y-%m-%d').to_numpy(dtype='U10')
Y=np.stack([counts[t:t+7].T for t in cuts]).astype(np.float32)
tr=np.flatnonzero(day<'2025-10-01')[:-6];va=np.flatnonzero((day>='2025-10-01')&(day<'2026-01-01'))[:-6];te=np.flatnonzero(day>='2026-01-01')
assert dates[cuts[tr[-1]]+6]<pd.Timestamp('2025-10-01')
assert dates[cuts[va[-1]]+6]<pd.Timestamp('2026-01-01')
torch.set_num_threads(4)
class Model(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.temporal=nn.Sequential(nn.Conv2d(8,16,(1,3),padding=(0,1)),nn.PReLU(),nn.Conv2d(16,16,(1,w)),nn.PReLU())
        self.gat=VectGATLayer(16,16,num_graphs=1,dropout=.1)
        self.head=nn.Linear(16,7);nn.init.constant_(self.head.bias,-4.)
    def forward(self,x,a):
        h=self.temporal(x).squeeze(-1).transpose(1,2)
        return self.head(h+self.gat(h,a.unsqueeze(0)))
def tensor(w):
    # Strict observation window: rolling statistics recomputed inside each window.
    X=np.empty((len(cuts),8,121,w),np.float32)
    for i,t in enumerate(cuts):
        c=counts[t-w:t]
        X[i,0]=c.T
        for j,span in enumerate((7,14,30,90),1):
            for u in range(w):
                X[i,j,:,u]=c[max(0,u-span+1):u+1].mean(0)*14
        wd=dates[t-w:t].dayofweek.to_numpy()
        X[i,5]=np.sin(2*np.pi*wd/7)[None,:]
        X[i,6]=np.cos(2*np.pi*wd/7)[None,:]
        X[i,7]=c.sum(1)[None,:]/10
    return X
def nll(p,y):return float((p-y*np.log(np.maximum(p,1e-8))).mean())
def capture(q,y):
    order=np.argsort(-q,axis=1,kind='stable');hit=np.take_along_axis(y,order,axis=1)
    total=int(y.sum());c10=int(hit[:,:10].sum());c20=int(hit[:,:20].sum())
    return dict(n=len(y),events=total,k10=c10/max(1,total),k20=c20/max(1,total),objective=(c10+c20)/(2*max(1,total)),captured10=c10,captured20=c20)
report={'method':'strict window; rolling features limited to observed input; exact lead and cumulative metrics; common dates and target embargo; one seed first-pass; ST-GAT alone','train':len(tr),'validation':len(va),'test':len(te),'windows':{}}
if (OUT/'benchmark.json').exists():report=json.loads((OUT/'benchmark.json').read_text(encoding='utf-8'))
yt=torch.from_numpy(Y)
for w in (1,2,4,5,35,45,60,90):
    if str(w) in report['windows'] and (OUT/f'w{w}_predictions.npz').exists():continue
    X=tensor(w);xt=torch.from_numpy(X)
    torch.manual_seed(2026);rng=np.random.default_rng(2026)
    m=Model(w);opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.001)
    best=float('inf');state=None;history=[]
    for e in range(6):
        m.train()
        for ix in np.array_split(rng.permutation(tr),max(1,len(tr)//24)):
            opt.zero_grad();loss=F.poisson_nll_loss(m(xt[ix],a),yt[ix],log_input=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
        m.eval()
        with torch.no_grad():p=torch.cat([m(xt[ix],a).exp() for ix in np.array_split(va,8)]).numpy()
        v=nll(p,Y[va]);history.append(v)
        if v<best:best=v;state=copy.deepcopy(m.state_dict())
        print('WINDOW',w,'EPOCH',e+1,'NLL',v,flush=True)
    m.load_state_dict(state);m.eval()
    with torch.no_grad():p=torch.cat([m(xt[ix],a).exp() for ix in np.array_split(te,16)]).numpy()
    y=Y[te];d=day[te]
    np.savez_compressed(OUT/f'w{w}_predictions.npz',pred=p,actual=y,days=d,features=X[te],adj=z['adj'])
    torch.save(dict(model_state_dict=state,window=w,horizon=7,architecture='strict-window compact STGAT'),OUT/f'w{w}.pth')
    res={}
    for h in range(1,8):
        tune=(d<'2026-09-01')&(pd.to_datetime(d.astype(str))+pd.Timedelta(days=h-1)<pd.Timestamp('2026-09-01'))
        hold=d>='2026-09-01'
        res[str(h)]={}
        for split,mask in [('tune',tune),('holdout',hold)]:
            res[str(h)][split]=dict(exact=capture(p[mask,:,h-1],y[mask,:,h-1]),cumulative=capture(p[mask,:,:h].sum(2),y[mask,:,:h].sum(2)),nll_exact=nll(p[mask,:,h-1],y[mask,:,h-1]))
    report['windows'][str(w)]={'history':history,'leads':res}
    (OUT/'benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('WINDOW_OK',w,json.dumps({h:[round(res[str(h)]['tune']['exact']['objective'],4),round(res[str(h)]['holdout']['exact']['objective'],4)] for h in range(1,8)}),flush=True)
print('GRID_OK',flush=True)


