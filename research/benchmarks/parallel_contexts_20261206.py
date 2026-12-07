"""Historical spatial context separation; strictly chronological, descriptive conditional paths."""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
ROOT=Path.cwd()
OUT=ROOT/'research/benchmarks/parallel_contexts_20261206'; OUT.mkdir(exist_ok=True)
raw=pd.read_csv(ROOT/'research/all_official_training/occurrences_full_coverage.csv',low_memory=False)
raw=raw[(raw.tipo.str.lower()=='cvli')&(raw.cidade.str.upper()=='FORTALEZA')].copy()
raw['ts']=pd.to_datetime(raw.data.astype(str)+' '+raw.hora.astype(str),errors='raise')
raw=raw[raw.ts<pd.Timestamp('2026-12-01')]
d=raw.groupby(['ts','id_evento'],as_index=False)[['latitude','longitude']].mean().sort_values('ts').reset_index(drop=True)
xy=np.column_stack([(d.longitude+38.5)*111.32*np.cos(np.deg2rad(d.latitude[d.ts.dt.year<2026].mean())),(d.latitude+3.8)*110.57])
train=d.ts.dt.year.to_numpy()<2026
assert train.sum()>0
fits=[]
for k in range(1,11):
    g=GaussianMixture(n_components=k,covariance_type='full',reg_covar=.05,n_init=8,random_state=2026).fit(xy[train])
    fits.append((g.bic(xy[train]),k,g))
best=min(fits,key=lambda a:a[0]); print('BIC',[(k,round(b,1)) for b,k,g in fits],'SELECTED',best[1],flush=True)
def summarize(v,y,base,alpha):
    if len(y)==0:return None
    length=np.linalg.norm(y,axis=1);lv=np.linalg.norm(v,axis=1)
    good=(length>.1)&(lv>.1)
    cos=(v*y).sum(1)/np.maximum(length*lv,1e-9)
    return dict(n=len(y),static=float(length.mean()),linear=float(np.linalg.norm(y-v,axis=1).mean()),shrink=float(np.linalg.norm(y-alpha*v,axis=1).mean()),history90=float(np.linalg.norm(y-base,axis=1).mean()),positive_direction=float((cos[good]>0).mean()) if good.any() else None,cosine=float(cos[good].mean()) if good.any() else None,alpha=float(alpha))
def arrays(rows):
    return tuple(np.stack([r[j] for r in rows]) for j in (1,2,3)) if rows else (np.zeros((0,2)),)*3
def score(rows,alpha):
    return summarize(*arrays(rows),alpha)
def tune(rows):
    if not rows:return 0.
    v,y,b=arrays(rows)
    return float(min(np.linspace(-1,1,41),key=lambda a:(np.linalg.norm(y-a*v,axis=1).mean(),abs(a))))
def collect(g,k):
    labels=g.predict(xy)
    e=pd.DataFrame({'ts':d.ts,'ctx':labels,'x':xy[:,0],'y':xy[:,1]})
    # global timestamps with simultaneous contexts are explicit barriers, not fabricated order.
    inst=e.groupby('ts').agg(x=('x','mean'),y=('y','mean'),ctx=('ctx','first'),nc=('ctx','nunique')).reset_index()
    local=e.groupby(['ts','ctx'],as_index=False)[['x','y']].mean()
    ref=inst[['x','y']].to_numpy(); time=inst.ts.to_numpy(); context=inst.ctx.to_numpy(); nctx=inst.nc.to_numpy()
    years=inst.ts.dt.year.to_numpy()
    global_rows={'all':[],'same_context':[],'cross_context':[]}
    for i in range(2,len(inst)):
        if years[i-2]!=years[i] or max(nctx[i-2:i+1])>1:continue
        v=ref[i-1]-ref[i-2]; y=ref[i]-ref[i-1]
        hist=(time<=time[i-1])&(time>time[i-1]-np.timedelta64(90,'D'))
        base=ref[hist].mean(0)-ref[i-1]
        row=(years[i],v,y,base)
        global_rows['all'].append(row)
        global_rows['same_context' if context[i-2]==context[i-1]==context[i] else 'cross_context'].append(row)
    local_rows=[]
    for c,group in local.groupby('ctx'):
        q=group.sort_values('ts'); pos=q[['x','y']].to_numpy(); t=q.ts.to_numpy(); yy=q.ts.dt.year.to_numpy()
        for i in range(2,len(q)):
            if yy[i-2]!=yy[i]:continue
            past=(t<=t[i-1])&(t>t[i-1]-np.timedelta64(90,'D'))
            local_rows.append((yy[i],pos[i-1]-pos[i-2],pos[i]-pos[i-1],pos[past].mean(0)-pos[i-1]))
    # Descriptive transition statistics on unique unambiguous consecutive timestamps.
    valid=(years[1:]==years[:-1])&(nctx[1:]==1)&(nctx[:-1]==1)&(years[1:]==2026)
    i=np.flatnonzero(valid)+1
    delta=np.linalg.norm(ref[i]-ref[i-1],axis=1)
    same=context[i]==context[i-1]
    expected=[]
    for j in i:
        # prior 90-day context proportions before current timestamp, using past data only.
        m=(e.ts<inst.ts.iloc[j])&(e.ts>=inst.ts.iloc[j]-pd.Timedelta(days=90))
        cnt=e.loc[m,'ctx']
        expected.append(float((cnt==context[j-1]).mean()) if len(cnt) else 0.)
    def evalrows(rows):
        tr=[r for r in rows if r[0]<2026]; te=[r for r in rows if r[0]==2026]
        return {'train_n':len(tr),'test':score(te,tune(tr))}
    res={'k':k,'bic':float(g.bic(xy[train])),'counts_train':np.bincount(labels[train],minlength=k).tolist(),'counts_2026':np.bincount(labels[~train],minlength=k).tolist(),'transitions':dict(n=len(i),same_rate=float(same.mean()),expected_same_prior90=float(np.mean(expected)),within_mean_km=float(delta[same].mean()) if same.any() else None,cross_mean_km=float(delta[~same].mean()) if (~same).any() else None,long_jump_share=float((delta>10).mean()),cross_share_long_jumps=float((~same[delta>10]).mean()) if (delta>10).any() else None),'global':{name:evalrows(rows) for name,rows in global_rows.items()},'local_conditional':evalrows(local_rows)}
    return res
results=[]
for _,k,g in fits:
    if k in {2,3,4,5,6,best[1]}:
        res=collect(g,k); results.append(res)
        print('CONTEXT',json.dumps(res),flush=True)
report={'source_rows':len(raw),'faction_known':int(raw.area_faccao.notna().sum()),'selected_k':best[1],'bic_grid':[{'k':k,'bic':float(b)} for b,k,g in fits],'variants':results,'method':'GMM fit historical 2022-25 only; test 2026 to Nov30; no faction labels; conditional local next event context known retrospectively; no prospective geographic assignment; simultaneous cross-context timestamps break global triplets; all local chronology retained; no permuting.'}
(OUT/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('CONTEXT_OK',flush=True)

