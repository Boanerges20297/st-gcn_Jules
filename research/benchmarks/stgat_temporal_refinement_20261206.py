"""Capacity-controlled temporal sensitivity; aggregate historical benchmark."""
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
from src.core.adaptive_hybrid_121 import WORK
from src.core.architectures import VectGATLayer
OUT=ROOT/'research/benchmarks/stgat_temporal_refinement_20261206';OUT.mkdir(exist_ok=True)
z=np.load(WORK/'tensor.npz');counts=z['counts'];a=torch.from_numpy(z['adj'])
dates=pd.date_range('2022-01-01','2026-11-30');assert len(dates)==len(counts)
cuts=np.arange(90,len(dates)-6);day=dates[cuts].strftime('%Y-%m-%d').to_numpy(dtype='U10')
Y=np.stack([counts[t:t+7].T for t in cuts]).astype(np.float32)
tr=np.flatnonzero(day<'2025-10-01')[:-6];va=np.flatnonzero((day>='2025-10-01')&(day<'2026-01-01'))[:-6];te=np.flatnonzero(day>='2026-01-01')
assert dates[cuts[tr[-1]]+6]<pd.Timestamp('2025-10-01')
assert dates[cuts[va[-1]]+6]<pd.Timestamp('2026-01-01')
torch.set_num_threads(4)
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal=nn.Sequential(nn.Conv2d(8,16,(1,3),padding=(0,1)),nn.PReLU(),nn.AdaptiveAvgPool2d((121,14)),nn.Conv2d(16,16,(1,14)),nn.PReLU())
        self.gat=VectGATLayer(16,16,num_graphs=1,dropout=.1)
        self.head=nn.Linear(16,7);nn.init.constant_(self.head.bias,-4.)
    def forward(self,x,a):
        h=self.temporal(x).squeeze(-1).transpose(1,2)
        return self.head(h+self.gat(h,a.unsqueeze(0)))
def tensor(w):
    X=np.empty((len(cuts),8,121,w),np.float32)
    for i,t in enumerate(cuts):
        c=counts[t-w:t]
        X[i,0]=c.T
        cs=np.concatenate([np.zeros((1,121)),np.cumsum(c,axis=0)],axis=0)
        u=np.arange(1,w+1)
        for j,span in enumerate((7,14,30,90),1):
            lo=np.maximum(0,u-span)
            X[i,j]=((cs[u]-cs[lo])/(u-lo)[:,None]*14).T
        wd=dates[t-w:t].dayofweek.to_numpy()
        X[i,5]=np.sin(2*np.pi*wd/7)[None,:];X[i,6]=np.cos(2*np.pi*wd/7)[None,:];X[i,7]=c.sum(1)[None,:]/10
    return X
def nll(p,y):return float((p-y*np.log(np.maximum(p,1e-8))).mean())
def capture(q,y):
    order=np.argsort(-q,axis=1,kind='stable');hit=np.take_along_axis(y,order,axis=1)
    total=int(y.sum());c10=int(hit[:,:10].sum());c20=int(hit[:,:20].sum())
    return dict(n=len(y),events=total,k10=c10/max(1,total),k20=c20/max(1,total),objective=(c10+c20)/(2*max(1,total)),captured10=c10,captured20=c20)
def main():
    path=OUT/'benchmark.json'
    report=json.loads(path.read_text()) if path.exists() else {'method':'Fixed temporal capacity: convolution then adaptive average pooling into 14 bins and fixed temporal convolution; strict window; 3 backbone seeds; equal target dates; exploratory reused 2026; six epochs','params':sum(p.numel() for p in Model().parameters()),'windows':{}}
    yt=torch.from_numpy(Y)
    # Prioritize key anchors before filling intermediate windows.
    for w in (45,60,90,50,55,65,70,75,80,85):
        if len(report['windows'].get(str(w),{}))==3:continue
        X=tensor(w);xt=torch.from_numpy(X);d=day[te];y=Y[te]
        for seed in (2026,2027,2028):
            if str(seed) in report['windows'].get(str(w),{}):continue
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.001);best=float('inf');state=None;history=[]
            for e in range(6):
                m.train()
                for ix in np.array_split(rng.permutation(tr),max(1,len(tr)//24)):
                    opt.zero_grad();loss=F.poisson_nll_loss(m(xt[ix],a),yt[ix],log_input=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
                m.eval()
                with torch.no_grad():p=torch.cat([m(xt[ix],a).exp() for ix in np.array_split(va,8)]).numpy()
                v=nll(p,Y[va]);history.append(v)
                if v<best:best=v;state=copy.deepcopy(m.state_dict())
                print('EPOCH',w,seed,e+1,round(v,6),flush=True)
            m.load_state_dict(state);m.eval()
            with torch.no_grad():p=torch.cat([m(xt[ix],a).exp() for ix in np.array_split(te,16)]).numpy()
            np.savez_compressed(OUT/f'w{w}_s{seed}.npz',pred=p,actual=y,days=d)
            torch.save(dict(model_state_dict=state,window=w,seed=seed,horizon=7,params=report['params']),OUT/f'w{w}_s{seed}.pth')
            res={}
            for h in range(1,8):
                target=pd.to_datetime(d.astype(str))+pd.Timedelta(days=h-1)
                tune=(target>=pd.Timestamp('2026-01-07'))&(target<pd.Timestamp('2026-09-01'))
                hold=(target>=pd.Timestamp('2026-09-07'))&(target<=pd.Timestamp('2026-11-24'))
                res[str(h)]={k:capture(p[mask,:,h-1],y[mask,:,h-1]) for k,mask in [('tune',tune),('holdout',hold)]}
            report['windows'].setdefault(str(w),{})[str(seed)]={'history':history,'leads':res}
            path.write_text(json.dumps(report,indent=2),encoding='utf-8')
            print('SEED_OK',w,seed,round(np.mean([v['tune']['objective'] for v in res.values()]),5),round(np.mean([v['holdout']['objective'] for v in res.values()]),5),flush=True)
        np.savez_compressed(OUT/f'w{w}_features.npz',features=X[te],adj=z['adj'])
        print('WINDOW_OK',w,flush=True)
    print('REFINEMENT_OK',flush=True)
if __name__=='__main__':main()

