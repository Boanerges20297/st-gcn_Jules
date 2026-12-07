"""Does previous context improve chronological categorical prediction over changing marginals?"""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
ROOT=Path.cwd(); OUT=ROOT/'research/benchmarks/parallel_contexts_20261206'
d=pd.read_csv(ROOT/'research/all_official_training/occurrences_full_coverage.csv',low_memory=False)
d=d[(d.tipo.str.lower()=='cvli')&(d.cidade.str.upper()=='FORTALEZA')].copy()
d['ts']=pd.to_datetime(d.data.astype(str)+' '+d.hora.astype(str));d=d[d.ts<pd.Timestamp('2026-12-01')]
d=d.groupby(['ts','id_evento'],as_index=False)[['latitude','longitude']].mean().sort_values('ts')
train=d.ts.dt.year.to_numpy()<2026
xy=np.column_stack([(d.longitude+38.5)*111.32*np.cos(np.deg2rad(d.latitude[train].mean())),(d.latitude+3.8)*110.57])
out=[]
for k in (2,4,6,10):
    g=GaussianMixture(n_components=k,covariance_type='full',reg_covar=.05,n_init=8,random_state=2026).fit(xy[train])
    d['ctx']=g.predict(xy)
    q=d.groupby('ts').ctx.agg(['first','nunique']).reset_index()
    t=q.ts.to_numpy(); c=q['first'].to_numpy(); good=q['nunique'].to_numpy()==1
    y=q.ts.dt.year.to_numpy(); valid=good[1:]&good[:-1]&(y[1:]==y[:-1])
    rows=[]
    for i in range(1,len(t)):
        if not valid[i-1] or y[i]<2025:continue
        for days in (90,365):
            lo=int(np.searchsorted(t,t[i]-np.timedelta64(days,'D')))
            prior=c[lo:i][good[lo:i]]
            marginal=(np.bincount(prior,minlength=k)+1)/(len(prior)+k)
            j=np.arange(max(1,lo+1),i)
            j=j[valid[j-1]&(c[j-1]==c[i-1])]
            trans=np.bincount(c[j],minlength=k)
            for strength in (5,20,50):
                cond=(trans+strength*marginal)/(trans.sum()+strength)
                rows.append((y[i],days,strength,-np.log(marginal[c[i]]),-np.log(cond[c[i]]),float(np.argmax(marginal)==c[i]),float(np.argmax(cond)==c[i])))
    a=np.array(rows)
    # Select window and shrinkage from 2025 only. For fairness marginal baseline uses same window.
    cand=[]
    for days in (90,365):
        for strength in (5,20,50):
            v=a[(a[:,0]==2025)&(a[:,1]==days)&(a[:,2]==strength)]
            cand.append((v[:,4].mean(),days,strength))
    _,days,strength=min(cand)
    b=a[(a[:,0]==2026)&(a[:,1]==days)&(a[:,2]==strength)]
    r=dict(k=k,window=days,strength=strength,n=len(b),marginal_nll=float(b[:,3].mean()),transition_nll=float(b[:,4].mean()),marginal_accuracy=float(b[:,5].mean()),transition_accuracy=float(b[:,6].mean()))
    out.append(r);print(json.dumps(r),flush=True)
(OUT/'context_dependency.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print('DEPENDENCY_OK',flush=True)

