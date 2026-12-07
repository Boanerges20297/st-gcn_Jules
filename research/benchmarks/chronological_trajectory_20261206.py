"""Historical chronological group trajectory study; no reordered events."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path.cwd()
SRC=ROOT/'research/all_official_training/occurrences_full_coverage.csv'
OUT=ROOT/'research/benchmarks/chronological_trajectory_20261206'
OUT.mkdir(exist_ok=True)
raw=pd.read_csv(SRC,low_memory=False)
raw=raw[(raw.tipo.str.lower()=='cvli')&(raw.cidade.str.upper()=='FORTALEZA')].copy()
raw['ts']=pd.to_datetime(raw.data.astype(str)+' '+raw.hora.astype(str),errors='raise')
raw=raw[raw.ts<pd.Timestamp('2026-12-01')]
# Same event and simultaneous events do not receive artificial ordering.
events=raw.groupby(['ts','id_evento'],as_index=False)[['latitude','longitude']].mean()
d=events.groupby('ts',as_index=False)[['latitude','longitude']].mean().sort_values('ts').reset_index(drop=True)
lat=float(d.latitude.mean())
xy=np.column_stack([(d.longitude+38.5)*111.32*np.cos(np.deg2rad(lat)),(d.latitude+3.8)*110.57])
ts=d.ts.to_numpy(dtype='datetime64[ns]')
def group(k,offset,r):
    out=[]
    # reset partition each calendar year, without selecting phases on future outcomes
    for yr in range(2022,2027):
        ids=np.flatnonzero(d.ts.dt.year.to_numpy()==yr)
        ids=ids[offset:]
        for i in range(0,len(ids)-k+1,k):
            ix=ids[i:i+k]; v=xy[ix]; c=v.mean(0)
            out.append(dict(start=ts[ix[0]],end=ts[ix[-1]],center=c,ok=float(np.linalg.norm(v-c,axis=1).max())<=r,year=yr))
    return out
def records(groups):
    rr=[]
    for i in range(2,len(groups)):
        a,b,c=groups[i-2:i+1]
        if len({a['year'],b['year'],c['year']})!=1 or not (a['ok'] and b['ok'] and c['ok']):continue
        gap=(c['end']-b['end'])/np.timedelta64(1,'h')
        oldgap=(b['end']-a['end'])/np.timedelta64(1,'h')
        v=b['center']-a['center']; y=c['center']-b['center']
        # Predict next-group displacement without its future time; only past interval available.
        history=(ts<=b['end'])&(ts>b['end']-np.timedelta64(90,'D'))
        city=xy[history].mean(0)-b['center']
        rr.append(dict(year=c['year'],start=b['end'],end=c['end'],gap=float(gap),v=v,y=y,city=city,oldgap=float(oldgap)))
    return rr
def score(rows,alpha):
    if not rows:return None
    v=np.stack([r['v'] for r in rows]); y=np.stack([r['y'] for r in rows]); city=np.stack([r['city'] for r in rows])
    norm=np.linalg.norm(y,axis=1); prev=np.linalg.norm(v,axis=1)
    good=(norm>.1)&(prev>.1)
    cos=np.sum(v*y,axis=1)/np.maximum(norm*prev,1e-12)
    return dict(n=len(rows),static_km=float(norm.mean()),linear_km=float(np.linalg.norm(y-v,axis=1).mean()),shrink_km=float(np.linalg.norm(y-alpha*v,axis=1).mean()),history90_km=float(np.linalg.norm(y-city,axis=1).mean()),positive_direction=float((cos[good]>0).mean()) if good.any() else None,cosine=float(cos[good].mean()) if good.any() else None,direction_n=int(good.sum()),median_gap_hours=float(np.median([r['gap'] for r in rows])))
def select(rows):
    if not rows:return 0.
    # grid selection on historical 2022-25 only; include zero (stationary baseline)
    return min(np.linspace(-1,1,41),key=lambda a:(score(rows,a)['shrink_km'],abs(a)))
report={'source_rows':len(raw),'distinct_event_time_pairs':len(events),'distinct_instants':len(d),'method':'nonoverlapping consecutive blocks of distinct instants; maximum radius from block centroid; three adjacent qualifying groups; no skipping or reordering; year reset; historical selection 2022-25; 2026 evaluation; phase offsets sensitivity; event-driven next group not a fixed-day forecast','runs':[]}
for k in (2,3):
    for r in (4.,4.5,5.):
        for offset in range(k):
            groups=group(k,offset,r); rec=records(groups)
            past=[x for x in rec if x['year']<=2025]
            test=[x for x in rec if x['year']==2026]
            alpha=float(select(past))
            row=dict(k=k,radius=r,offset=offset,groups_2026=sum(g['year']==2026 for g in groups),eligible_groups_2026=sum(g['year']==2026 and g['ok'] for g in groups),train_n=len(past),alpha=alpha,all2026=score(test,alpha),within24=score([x for x in test if x['gap']<=24],alpha),within48=score([x for x in test if x['gap']<=48],alpha),sep_nov=score([x for x in test if x['start']>=np.datetime64('2026-09-01')],alpha))
            report['runs'].append(row)
            if offset==0: print('RESULT',json.dumps(row),flush=True)
(OUT/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
flat=[]
for row in report['runs']:
    for split in ('all2026','within24','within48','sep_nov'):
        if row[split]:flat.append({**{k:row[k] for k in ('k','radius','offset','groups_2026','eligible_groups_2026','train_n','alpha')},'split':split,**row[split]})
pd.DataFrame(flat).to_csv(OUT/'metrics.csv',index=False)
print('TRAJECTORY_OK',json.dumps({k:report[k] for k in ('source_rows','distinct_event_time_pairs','distinct_instants')}),flush=True)

