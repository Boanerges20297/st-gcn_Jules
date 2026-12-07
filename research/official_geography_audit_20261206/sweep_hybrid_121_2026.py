import sys, json, pickle, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_121_w14_h2 import CompactSTGAT, OUT
torch.set_num_threads(4)
z=np.load(OUT/'tensor.npz')
X,Y,days=z['X'],z['Y'],z['dates']
assert X.shape[2:]==(121,14) and Y.shape[1:]==(121,2)
idx=np.where(days>='2026-01-01')[0]
X,Y,days=X[idx],Y[idx],days[idx]
a=torch.from_numpy(z['adj'])
m=CompactSTGAT()
ck=torch.load(OUT/'stgat.pth',map_location='cpu')
m.load_state_dict(ck['model_state_dict'],strict=True); m.eval()
with torch.no_grad():
    nn=np.concatenate([m(torch.from_numpy(x),a).exp().numpy() for x in np.array_split(X,16)])
px=np.concatenate([X[:,:,:,-1].transpose(0,2,1),X[:,0,:,:]],axis=-1)
pm=pickle.loads((OUT/'poisson.pkl').read_bytes())
pp=np.stack([p.predict(px.reshape(-1,px.shape[-1])).reshape(len(X),121) for p in pm],axis=-1)
assert np.isfinite(nn).all() and np.isfinite(pp).all()
np.savez_compressed(OUT/'sweep2026_predictions.npz',poisson=pp,stgat=nn,actual=Y,days=days)
def evaluate(w,h,mask):
    pred=(w*pp[mask]+(1-w)*nn[mask])[:,:,:h].sum(2)
    actual=Y[mask,:,:h].sum(2)
    positives=(actual>0)
    assert actual.sum()>0
    rank=np.argsort(-pred,axis=1,kind='stable')
    row=dict(poisson_pct=round(w*100),stgat_pct=round((1-w)*100),horizon=h,windows=len(pred),events=int(actual.sum()),mae=float(np.abs(pred-actual).mean()),nll=float((pred-actual*np.log(np.maximum(pred,1e-8))).mean()),brier=float(((1-np.exp(-pred))-positives).__pow__(2).mean()))
    for k in (10,20):
        chosen=rank[:,:k]
        captured=np.take_along_axis(actual,chosen,axis=1)
        hits=int((captured>0).sum())
        row.update({f'capture{k}':float(captured.sum()/actual.sum()),f'recall{k}':hits/int(positives.sum()),f'precision{k}':hits/(len(pred)*k),f'fp{k}':len(pred)*k-hits,f'captured{k}':int(captured.sum())})
    row['objective']=(row['capture10']+row['capture20'])/2
    return row
rows=[]; chosen=[]
for h in (1,2):
    tune=(days<'2026-09-01') & ((days<'2026-08-31') if h==2 else True)
    hold=days>='2026-09-01'
    coarse=[evaluate(w/100,h,tune) for w in range(0,101,5)]
    best=max(coarse,key=lambda r:(r['objective'],-r['nll']))
    center=best['poisson_pct']
    fine=[evaluate(w/100,h,tune) for w in range(max(0,center-5),min(100,center+5)+1)]
    # Rank-based objective has discrete plateaus: prefer lower NLL on ties.
    winner=max(coarse+fine,key=lambda r:(r['objective'],-r['nll']))
    weights=sorted({r['poisson_pct'] for r in coarse+fine})
    for split,mask in [('tune',tune),('holdout',hold)]:
        rows.extend(dict(split=split,**evaluate(w/100,h,mask)) for w in weights)
    chosen.append(dict(horizon=h,selected=winner,holdout=evaluate(winner['poisson_pct']/100,h,hold),coarse_best=best['poisson_pct'],fine_weights=weights))
    print('HORIZON',h,'TUNE',str(days[tune][0]),str(days[tune][-1]),'HOLD',str(days[hold][0]),str(days[hold][-1]),'WINNER',winner['poisson_pct'],flush=True)
f=pd.DataFrame(rows)
f.to_csv(OUT/'hybrid_sweep_2026.csv',index=False)
summary=dict(method='mean of pooled event capture K10 and K20; tie-break Poisson NLL; tune Jan-Aug, verify Sep-Nov; fixed trained models; no online updates',results=chosen,reference={str(h):f[(f.horizon==h)&f.poisson_pct.isin([0,10,50,80,100])].to_dict('records') for h in (1,2)},tensor_sha256=hashlib.sha256((OUT/'tensor.npz').read_bytes()).hexdigest())
(OUT/'hybrid_sweep_2026.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('SWEEP_OK',flush=True)
print(f[['horizon','split','poisson_pct','capture10','capture20','objective','nll']].to_string(index=False),flush=True)

