"""Historical research maintenance: audit local sources and record mature aggregate feedback."""
import json,sys,os
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.core.stgat_85d7_runtime import ACTIVE,manifest,replay,sha
from src.core.fortaleza_bairros import canonicalize_fortaleza_bairro
OUT=ROOT/'research/benchmarks/stgat_temporal_refinement_20261206'
RAW=ROOT/'data/raw/dados_status_ocorrencias_gerais_ENRIQUECIDO.csv'

def atomic(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temp,path)

def audit():
    cfg=manifest()
    with np.load(ACTIVE/cfg.get('observations_file','observed.npz')) as z:
        names=z['names'].tolist();reference=z['counts']
    dates=pd.date_range('2022-01-01',cfg['observed_through'])
    digest=sha(RAW)
    data=pd.read_csv(RAW,usecols=['id','data','cidade','tipo','bairro'],dtype={'id':str},low_memory=False)
    assert digest==sha(RAW),'Source changed during read'
    latest_all=pd.to_datetime(data.data,errors='coerce').max()
    data=data[(data.cidade.str.upper().str.strip()=='FORTALEZA')&(data.tipo.str.lower().str.strip()=='cvli')].copy()
    data['day']=pd.to_datetime(data.data,errors='coerce').dt.normalize()
    data['node']=data.bairro.map(lambda v:canonicalize_fortaleza_bairro(v,set(names)))
    valid=data.day.notna()&data.node.notna()
    prior=data[valid&(data.day<=dates[-1])]
    counts=prior.groupby(['day','node']).size().unstack(fill_value=0).reindex(index=dates,columns=names,fill_value=0).to_numpy()
    same=np.array_equal(counts,reference)
    future=data[valid&(data.day>dates[-1])]
    bad_dates=int(data.day.isna().sum());bad_nodes=int(data.node.isna().sum());duplicates=int(data.id.duplicated().sum());missing_ids=int(data.id.isna().sum())
    integrity=same and not any((bad_dates,bad_nodes,duplicates,missing_ids))
    result=dict(version=cfg['version'],checked_at=datetime.now(timezone.utc).isoformat(),certified_through=cfg['observed_through'],source=str(RAW.relative_to(ROOT)),source_sha256=digest,source_latest_date=str(latest_all.date()) if pd.notna(latest_all) else None,latest_cvli_date=str(data.day.max().date()) if data.day.notna().any() else None,coverage_basis=cfg.get('observation_source',{}).get('coverage_basis','frozen_benchmark'),coverage_independently_verified=False,source_records=len(data),certified_records=int(reference.sum()),certified_counts_match=bool(same),invalid_dates=bad_dates,unmapped=bad_nodes,duplicate_ids=duplicates,missing_ids=missing_ids,new_records=len(future),new_observed_days=[dict(date=str(k.date()),records=int(v)) for k,v in future.groupby('day').size().items()],status='awaiting_source_completeness' if integrity and len(future) else 'no_new_records' if integrity else 'reconciliation_required',updated_active_snapshot=bool(cfg.get('observations_file')))
    atomic(OUT/'source_audit.json',result)
    print('SOURCE_AUDIT_OK',result['status'],result['source_records'],result['new_records'],flush=True)
    return result

def feedback():
    cfg=manifest();r=replay();days=r['days'];end=r['end']
    p=r['pred'].mean(0);q=r['scores'].mean(0);y=r['actual']
    rows=[]
    for h in range(1,8):
        target=days+pd.Timedelta(days=h-1);m=target<=end
        actual=y[m,:,h-1];base=p[m,:,h-1];score=q[m,:,h-1]
        assert len(actual)==int(m.sum()) and np.isfinite(base).all()
        months=[]
        for month in sorted(set(target[m].strftime('%Y-%m'))):
            ix=target[m].strftime('%Y-%m')==month
            a=actual[ix].sum(1);v=base[ix].sum(1)
            months.append(dict(month=month,observed=int(a.sum()),expected_total=float(v.sum()),mean_absolute_error=float(np.abs(v-a).mean()),mature_issuances=int(ix.sum())))
        def metric(scores):
            order=np.argsort(-scores,axis=1,kind='stable')
            hit=np.take_along_axis(actual,order,axis=1)
            n=int(actual.sum());c10=int(hit[:,:10].sum());c20=int(hit[:,:20].sum())
            return dict(events=n,k10=c10/max(n,1),k20=c20/max(n,1),objective=(c10+c20)/(2*max(n,1)))
        rows.append(dict(lead=h,mature_issuances=int(m.sum()),unmatured_issuances=int((~m).sum()),last_mature_target=str(target[m][-1].date()),base=metric(base),rl=metric(score),months=months))
    result=dict(version=cfg['version'],observed_through=str(end.date()),created_at=datetime.now(timezone.utc).isoformat(),scope='historical replay, not prospectively issued forecasts',manifest_sha256=sha(ACTIVE/'manifest.json'),rows=rows)
    atomic(OUT/'feedback_history.json',result)
    print('FEEDBACK_HISTORY_OK',[(v['lead'],v['mature_issuances'],v['unmatured_issuances']) for v in rows],flush=True)
    return result
if __name__=='__main__':
    audit()
    if '--audit-only' not in sys.argv:feedback()

