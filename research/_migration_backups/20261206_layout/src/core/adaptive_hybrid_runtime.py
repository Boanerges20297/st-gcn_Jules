"""Local research inference; replay mature outcomes, no silent horizon conversion."""
import json, hashlib, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.core.adaptive_hybrid_121 import ROOT, ACTIVE, run
from src.core.fortaleza_bairros import canonicalize_fortaleza_bairro

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def predict(as_of=None, directory=ACTIVE):
    directory=Path(directory)
    cfg=json.loads((directory/'manifest.json').read_text(encoding='utf-8-sig'))
    for file,digest in cfg['artifacts'].items():
        if sha(directory/file)!=digest: raise ValueError('Artifact hash mismatch: '+file)
    source=ROOT/cfg['source']
    if sha(source)!=cfg['source_sha256']: raise ValueError('Source changed: audit and explicitly certify observed-through date before inference.')
    end=pd.Timestamp(as_of or cfg['observed_through']).normalize()
    if not pd.Timestamp('2026-01-01')<=end<=pd.Timestamp(cfg['observed_through']):
        raise ValueError('Date outside certified research snapshot.')
    z=np.load(directory/'tensor.npz'); names=z['names'].tolist(); a=torch.from_numpy(z['adj'])
    raw=pd.read_csv(source,low_memory=False)
    raw=raw[(raw.tipo.str.lower()=='cvli')&(raw.cidade.str.upper()=='FORTALEZA')].copy()
    raw['day']=pd.to_datetime(raw.data,errors='raise').dt.normalize()
    raw=raw[raw.day<=end].copy()
    raw['node']=raw.bairro.map(lambda n:canonicalize_fortaleza_bairro(n,set(names)))
    if raw.node.isna().any(): raise ValueError('Unmapped Fortaleza CVLI.')
    dates=pd.date_range('2022-01-01',end,freq='D')
    counts=raw.groupby(['day','node']).size().unstack(fill_value=0).reindex(index=dates,columns=names,fill_value=0).to_numpy(np.float32)
    assert len(names)==121 and int(counts.sum())==len(raw)
    c=pd.DataFrame(counts); roll=lambda n:c.rolling(n,min_periods=1).mean().to_numpy(np.float32)*14
    weekday=dates.dayofweek.to_numpy(); broadcast=lambda v:np.broadcast_to(v[:,None],counts.shape)
    feat=np.stack([counts,roll(7),roll(14),roll(30),roll(90),broadcast(np.sin(2*np.pi*weekday/7)),broadcast(np.cos(2*np.pi*weekday/7)),broadcast(counts.sum(1)/10)],axis=-1).astype(np.float32)
    cuts=np.arange(int((pd.Timestamp('2026-01-01')-dates[0]).days),len(dates)+1)
    X=np.stack([feat[t-14:t].transpose(2,1,0) for t in cuts])
    padded=np.pad(counts,((0,2),(0,0)))
    Y=np.stack([padded[t:t+2].T for t in cuts])
    # Only fully observed windows are fed back by run(), not padded targets.
    sys.path.insert(0,str(ROOT/'data/runtime/research/official_geography_audit_20261206'))
    from hybrid_121_w14_h2 import CompactSTGAT
    torch.set_num_threads(4)
    model=CompactSTGAT(); model.load_state_dict(torch.load(directory/'stgat.pth',map_location='cpu')['model_state_dict'],strict=True); model.eval()
    with torch.no_grad():
        N=np.concatenate([model(torch.from_numpy(x),a).exp().numpy() for x in np.array_split(X,max(1,len(X)//24))])
    px=np.concatenate([X[:,:,:,-1].transpose(0,2,1),X[:,0,:,:]],axis=-1)
    pm=pickle.loads((directory/'poisson.pkl').read_bytes())
    P=np.stack([p.predict(px.reshape(-1,px.shape[-1])).reshape(len(X),121) for p in pm],axis=-1)
    horizons={}; result={}
    for h in (1,2):
        conf=cfg['controller'][str(h)]
        w,q,_=run(P[:,:,:h].sum(2),N[:,:,:h].sum(2),Y[:,:,:h].sum(2),h,conf['decay'],conf['eta'],conf['prior'])
        horizons[str(h)]={'poisson_weight':float(w[-1]),'stgat_weight':1-float(w[-1]),'feedback_updates':max(0,len(X)-h)}
        ranks=np.argsort(-q[-1],kind='stable'); result[str(h)]=[dict(bairro=names[i],rank=j+1,expected_cvli=float(q[-1,i])) for j,i in enumerate(ranks)]
    return dict(model='adaptive_121_w14_h2',scope='local research',observed_through=str(end.date()),forecast_start=str((end+pd.Timedelta(days=1)).date()),nodes=len(names),window_days=14,horizons=horizons,rankings=result,source_snapshot=cfg['source'],warning='Retrospective research snapshot; not a live feed or operational recommendation.')

if __name__=='__main__':
    print(json.dumps(predict(),ensure_ascii=True))

