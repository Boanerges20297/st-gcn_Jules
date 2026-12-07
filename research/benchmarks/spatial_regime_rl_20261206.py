"""Spatial redistribution: causal full-information contextual policy ablation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
ROOT=Path.cwd();sys.path.insert(0,str(ROOT))
from src.core.adaptive_hybrid_121 import WORK,metrics,run
from src.core.fortaleza_bairros import load_official_fortaleza_bairros
T=np.load(WORK/'tensor.npz'); Z=np.load(WORK/'sweep2026_predictions.npz')
dates=Z['days']; C=T['counts'].astype(float); names=T['names'].tolist()
g=load_official_fortaleza_bairros().set_index('name').loc[names]
xy=np.column_stack([(g.long-g.long.mean())*111.32*np.cos(np.deg2rad(g.lat.mean())),(g.lat-g.lat.mean())*110.57])
assert xy.shape==(121,2) and np.isfinite(xy).all()
cuts=(pd.to_datetime(dates.astype(str))-pd.Timestamp('2022-01-01')).days.to_numpy()
grid=np.linspace(0,1,21)
def dist(v):
    return v/v.sum() if v.sum()>0 else np.full(len(v),1/len(v))
def geometry(v):
    p=dist(v); c=p@xy
    spread=np.sqrt(p@((xy-c)**2).sum(1))
    return c,spread
base=[]; spatial=[]; anchor=[]; valid_anchor=[]
for t in cuts:
    a=C[t-14:t].sum(0); b=C[t-28:t-14].sum(0); recent=C[t-14:t]
    ca,ra=geometry(a); cb,rb=geometry(b); delta=ca-cb
    known=(a.sum()>0 and b.sum()>0)
    if not known: delta=np.zeros(2)
    anchor.append(ca);valid_anchor.append(a.sum()>0)
    base.append([np.log1p(a.sum()),np.log1p(recent.var()/max(recent.mean(),1e-8)),(a>0).mean(),(dist(a)**2).sum(),C[t-7:t].sum()/max(a.sum(),1)])
    spatial.append([delta[0],delta[1],np.linalg.norm(delta),ra-rb,float(jensenshannon(dist(a),dist(b))) if known else 0.,float(known)])
base=np.asarray(base); spatial=np.asarray(spatial); anchor=np.asarray(anchor); valid_anchor=np.asarray(valid_anchor)
def causal_scale(S):
    # At emission i, normalize from previously seen feature vectors, no future rows.
    result=[]
    for i,x in enumerate(S):
        prev=S[:i]
        mu=prev.mean(0) if i else np.zeros_like(x)
        sd=np.maximum(prev.std(0),.05) if i>1 else np.ones_like(x)
        result.append(np.r_[1.,np.clip((x-mu)/sd,-4,4)])
    return np.asarray(result)
def rewards(Q,y):
    order=np.argsort(-Q,axis=2,kind='stable')
    hit=np.take_along_axis(np.broadcast_to(y[:,None,:],Q.shape),order,axis=2)
    cap=(hit[:,:,:10].sum(2)+hit[:,:,:20].sum(2))/(2*np.maximum(y.sum(1)[:,None],1))
    fp=(30-(hit[:,:,:10]>0).sum(2)-(hit[:,:,:20]>0).sum(2))/30
    nll=(Q-y[:,None,:]*np.log(np.maximum(Q,1e-8))).mean(2)
    r=cap-.10*fp-.25*nll
    qdist=Q/np.maximum(Q.sum(2,keepdims=True),1e-12)
    qcenter=qdist@xy
    center=y@xy/np.maximum(y.sum(1)[:,None],1)
    valid=(y.sum(1)>0)&valid_anchor
    error=np.linalg.norm(qcenter-center[:,None,:],axis=2)
    # Auxiliary spatial reward in units of 10 km, only for mature nonempty windows.
    rgeo=-np.minimum(error/10,2)*valid[:,None]
    return r,rgeo
def policy(Q,R,S,h,decay,reg,temp):
    eye=np.eye(S.shape[1]); A=eye*reg; B=np.zeros((S.shape[1],Q.shape[1])); out=[]; w=[]
    for i,x in enumerate(S):
        if i>=h:
            j=i-h; v=S[j]
            A=decay*A+(1-decay)*reg*eye+np.outer(v,v)
            B=decay*B+np.outer(v,R[j])
        score=x@np.linalg.solve(A,B)
        pi=np.exp((score-score.max())/temp); pi/=pi.sum()
        out.append(pi@Q[i]);w.append(pi@grid)
    return np.asarray(out),np.asarray(w)
def geo_metrics(q,y,mask):
    obs=y.sum(1)>0; keep=mask&obs&valid_anchor
    qc=(q/np.maximum(q.sum(1)[:,None],1e-12))@xy
    yc=y@xy/np.maximum(y.sum(1)[:,None],1)
    va=qc-anchor; vb=yc-anchor
    na=np.linalg.norm(va,axis=1);nb=np.linalg.norm(vb,axis=1)
    good=keep&(na>=.1)&(nb>=.1)
    cosine=(va*vb).sum(1)/np.maximum(na*nb,1e-9)
    return dict(windows=int(keep.sum()),centroid_error_km=float(np.linalg.norm(qc[keep]-yc[keep],axis=1).mean()),direction_cosine=float(cosine[good].mean()),direction_n=int(good.sum()),direction_agreement=float((cosine[good]>0).mean()))
def compare(q,y,mask):
    return dict(**metrics(q[mask],y[mask]),**{'geo':geo_metrics(q,y,mask)})
report={'method':'previous 14 vs preceding 14 days; local projected km; smoothed policy weights; causal scaling; mature full-information feedback; fixed tuning and exploratory reused verification', 'horizons':{}}
rows=[]
for h in (1,2):
    y=Z['actual'][:,:,:h].sum(2); p=Z['poisson'][:,:,:h].sum(2); n=Z['stgat'][:,:,:h].sum(2)
    tune=dates<('2026-09-01' if h==1 else '2026-08-31');hold=dates>='2026-09-01'
    q=p[:,None,:]*grid[None,:,None]+n[:,None,:]*(1-grid[None,:,None])
    R,G=rewards(q,y)
    common=np.column_stack([base,np.abs(p-n).mean(1),p.sum(1),n.sum(1)])
    models={'poisson':p,'stgat':n,'fixed50':.5*p+.5*n}
    cfg=json.loads((WORK/'adaptive_controller_report.json').read_text())[str(h)]
    _,adapt,_=run(p,n,y,h,**{k:cfg[k] for k in ('decay','eta','prior')})
    models['adaptive']=adapt
    configs={}
    for label,S,lam in [('rl_temporal',common,0.),('rl_spatial',np.column_stack([common,spatial]),0.),('rl_spatial_geo_reward',np.column_stack([common,spatial]),.5)]:
        S=causal_scale(S); candidates=[]
        for decay in (.90,.97,1.):
            for reg in (1.,10.):
                for temp in (.03,.1,.3):
                    pred,w=policy(q,R+lam*G,S,h,decay,reg,temp)
                    m=compare(pred,y,tune)
                    # fixed common selection target for all variants; geographic reward ablation.
                    candidates.append((m['captured10']+m['captured20'],-m['geo']['centroid_error_km'],-m['nll'],decay,reg,temp))
        _,_,_,decay,reg,temp=max(candidates)
        pred,w=policy(q,R+lam*G,S,h,decay,reg,temp)
        models[label]=pred
        configs[label]=dict(decay=decay,reg=reg,temp=temp,lambda_geo=lam,mean_poisson_weight=float(w[hold].mean()))
        for day,v in zip(dates,w):rows.append(dict(date=day,horizon=h,model=label,poisson_weight=float(v)))
    threshold=float(np.median(spatial[tune,2]))
    low=hold&(spatial[:,2]<=threshold);high=hold&(spatial[:,2]>threshold)
    data=dict(configs=configs,threshold_km=threshold,tune={k:compare(v,y,tune) for k,v in models.items()},holdout={k:compare(v,y,hold) for k,v in models.items()},low_shift={k:compare(v,y,low) for k,v in models.items()},high_shift={k:compare(v,y,high) for k,v in models.items()},nonoverlap={k:compare(v,y,hold&(np.arange(len(dates))%h==0)) for k,v in models.items()})
    report['horizons'][str(h)]=data
    print('H',h,'THRESHOLD',threshold,'RESULT',json.dumps({k:[round(v['capture10'],4),round(v['capture20'],4),round(v['geo']['centroid_error_km'],3),round(v['geo']['direction_cosine'],3),round(v['geo']['direction_agreement'],3)] for k,v in data['holdout'].items()}),flush=True)
    print('STRATA',h,json.dumps({s:{k:[v['events'],round(v['objective'],4),round(v['geo']['centroid_error_km'],3)] for k,v in data[s].items()} for s in ('low_shift','high_shift','nonoverlap')}),flush=True)
out=ROOT/'research/benchmarks/spatial_regime_rl_20261206';out.mkdir(exist_ok=True)
(out/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
pd.DataFrame(rows).to_csv(out/'weights.csv',index=False)
pd.DataFrame(dict(date=dates,shift_km=spatial[:,2],spread_change_km=spatial[:,3],js=spatial[:,4],valid=spatial[:,5])).to_csv(out/'spatial_state.csv',index=False)
print('SPATIAL_RL_OK',flush=True)

