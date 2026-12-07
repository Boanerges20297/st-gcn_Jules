"""ST-GAT 85x7: local research, exact daily leads and causal feedback."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import torch
from torch import nn
from src.core.architectures import VectGATLayer
from research.benchmarks.stgat_window_horizon_rl_20261206 import features,policy,capture

ROOT=Path(__file__).resolve().parents[2]
ACTIVE=ROOT/'models/active/experiments/stgat_121_w85_h7_rl'
WINDOW=85
HORIZON=7
SEEDS=(2026,2027,2028)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal=nn.Sequential(nn.Conv2d(8,16,(1,3),padding=(0,1)),nn.PReLU(),nn.AdaptiveAvgPool2d((121,14)),nn.Conv2d(16,16,(1,14)),nn.PReLU())
        self.gat=VectGATLayer(16,16,num_graphs=1,dropout=.1)
        self.head=nn.Linear(16,HORIZON)
        nn.init.constant_(self.head.bias,-4.)
    def forward(self,x,a):
        h=self.temporal(x).squeeze(-1).transpose(1,2)
        return self.head(h+self.gat(h,a.unsqueeze(0)))

def make_tensor(counts,dates,cuts):
    X=np.empty((len(cuts),8,121,WINDOW),np.float32)
    for i,t in enumerate(cuts):
        c=counts[t-WINDOW:t]
        X[i,0]=c.T
        cs=np.concatenate([np.zeros((1,121)),np.cumsum(c,axis=0)],axis=0)
        u=np.arange(1,WINDOW+1)
        for j,span in enumerate((7,14,30,90),1):
            lo=np.maximum(0,u-span)
            X[i,j]=((cs[u]-cs[lo])/(u-lo)[:,None]*14).T
        wd=dates[t-WINDOW:t].dayofweek.to_numpy()
        X[i,5]=np.sin(2*np.pi*wd/7)[None,:]
        X[i,6]=np.cos(2*np.pi*wd/7)[None,:]
        X[i,7]=c.sum(1)[None,:]/10
    return X

def manifest(directory=ACTIVE):
    directory=Path(directory)
    cfg=json.loads((directory/'manifest.json').read_text(encoding='utf-8-sig'))
    assert cfg['window_days']==WINDOW and cfg['horizon_days']==HORIZON and cfg['nodes']==121
    for name,digest in cfg['artifacts'].items():
        if sha(directory/name)!=digest:raise ValueError('Artifact mismatch: '+name)
    if sha(ROOT/cfg['source'])!=cfg['source_sha256']:
        raise ValueError('Source snapshot changed; certify before inference.')
    return cfg

def replay(as_of=None,directory=ACTIVE):
    directory=Path(directory);cfg=manifest(directory)
    end=pd.Timestamp(as_of or cfg['observed_through']).normalize()
    if not pd.Timestamp('2026-01-01')<=end<=pd.Timestamp(cfg['observed_through']):
        raise ValueError('Data outside certified research snapshot.')
    with np.load(directory/'observed.npz') as z:
        counts=z['counts'];adj=z['adj'];names=z['names'].tolist()
    dates=pd.date_range('2022-01-01',cfg['observed_through'])
    assert counts.shape==(len(dates),121) and adj.shape==(121,121) and len(set(names))==121
    nobs=int((end-dates[0]).days)+1
    counts=counts[:nobs];dates=dates[:nobs]
    cuts=np.arange(int((pd.Timestamp('2026-01-01')-dates[0]).days),nobs+1)
    X=make_tensor(counts,dates,cuts)
    padded=np.pad(counts,((0,HORIZON),(0,0)))
    Y=np.stack([padded[t:t+HORIZON].T for t in cuts])
    A=adj.astype(float);A/=A.sum(1,keepdims=True)
    assert np.isfinite(A).all()
    a=torch.from_numpy(adj)
    torch.set_num_threads(4)
    predictions=[];scores=[]
    for seed in SEEDS:
        ck=torch.load(directory/f'stg_at_{seed}.pth',map_location='cpu',weights_only=True)
        assert ck['window']==WINDOW and ck['horizon']==HORIZON
        model=Model();model.load_state_dict(ck['model_state_dict'],strict=True);model.eval()
        with torch.inference_mode():
            n=torch.cat([model(torch.from_numpy(x),a).exp() for x in np.array_split(X,max(1,(len(X)+23)//24))]).numpy()
        q=np.empty_like(n,dtype=float)
        for h in range(1,HORIZON+1):
            conf=cfg['controller'][str(seed)][str(h)]
            f=features(n[:,:,h-1],Y[:,:,h-1],X,A,h)
            q[:,:,h-1]=np.mean([policy(n[:,:,h-1],Y[:,:,h-1],f,h,conf['lr'],conf['decay'],s) for s in SEEDS],axis=0)
        predictions.append(n);scores.append(q)
    return dict(cfg=cfg,names=names,end=end,days=(dates[0]+pd.to_timedelta(cuts,unit='D')),actual=Y,pred=np.asarray(predictions),scores=np.asarray(scores))

def predict(as_of=None,directory=ACTIVE):
    r=replay(as_of,directory)
    n=r['pred'].mean(0)[-1];q=r['scores'].mean(0)[-1]
    horizons=[]
    for h in range(1,HORIZON+1):
        horizons.append(dict(lead_days=h,target_date=str((r['end']+pd.Timedelta(days=h)).date()),city_expected_cvli=float(n[:,h-1].sum()),feedback_updates=max(0,len(r['days'])-h)))
    return dict(model='stgat_121_w85_h7_rl',scope='historical local research',observed_through=str(r['end'].date()),certified_through=r['cfg']['observed_through'],window_days=WINDOW,horizon_days=HORIZON,nodes=121,horizons=horizons,score_semantics='RL ranking score is not probability or expected count',warning='Historical snapshot only; not independently validated or operationally calibrated.')


