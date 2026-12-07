"""Rebuild research tensors from the current consolidated source, retaining frozen benchmark parity."""
import hashlib,json,os
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from src.core.fortaleza_bairros import canonicalize_fortaleza_bairro,load_official_fortaleza_bairros
from src.core.occurrence_integrity import split_mysql_ids
from src.core.stgat_tensor_builder import START,WINDOW,HORIZON,CHANNELS,make_tensor,targets,historical_splits

ROOT=Path(__file__).resolve().parents[2]
ACTIVE=ROOT/'models/active/stgat_121_w85_h7_rl'
OUT=ROOT/'research/benchmarks/stgat_temporal_refinement_20261206/tensors'
RAW=ROOT/'data/raw/dados_status_ocorrencias_gerais_ENRIQUECIDO.csv'
BENCH_END=pd.Timestamp('2026-11-30')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)

def process_stgat_data(occurrences_file=None,processed_dir=None,observed_through=None,live_only=False):
    cfg=json.loads((ACTIVE/'manifest.json').read_text(encoding='utf-8-sig'))
    source=Path(occurrences_file or RAW).resolve()
    activate=source==RAW.resolve() and processed_dir is None
    out=Path(processed_dir or OUT)
    # Frozen benchmark grid is retained separately, irrespective of new observations.
    with np.load(ACTIVE/'observed.npz') as z:
        names=z['names'];adj=z['adj'];reference=z['counts']
    assert digest(ACTIVE/'observed.npz')==cfg['artifacts']['observed.npz']
    assert list(names)==load_official_fortaleza_bairros().name.tolist()
    h=digest(source)
    data=pd.read_csv(source,usecols=['id','data','tipo','cidade','bairro'],dtype={'id':str},low_memory=False)
    if digest(source)!=h:raise ValueError('Source changed during read')
    data['day']=pd.to_datetime(data.data,errors='raise').dt.normalize()
    latest=data.day.max()
    if pd.isna(latest):raise ValueError('No observed source dates')
    end=pd.Timestamp(observed_through).normalize() if observed_through else latest
    if end>latest or end<BENCH_END:raise ValueError('Cutoff outside source coverage or before benchmark')
    if activate and end<pd.Timestamp(cfg['observed_through']):raise ValueError('Active coverage cannot move backwards')
    dates=pd.date_range(START,end)
    d=data[(data.tipo.str.lower().str.strip()=='cvli')&(data.cidade.str.upper().str.strip()=='FORTALEZA')&(data.day>=START)&(data.day<=end)].copy()
    d['node']=d.bairro.map(lambda v:canonicalize_fortaleza_bairro(v,set(names)))
    ids=[split_mysql_ids(v) for v in d.id]
    flat=[i for group in ids for i in group]
    if d.node.isna().any() or any(not x for x in ids) or len(flat)!=len(set(flat)):
        raise ValueError('Unmapped node or invalid/overlapping row identities')
    counts=d.groupby(['day','node']).size().unstack(fill_value=0).reindex(index=dates,columns=names,fill_value=0).to_numpy(np.float32)
    if not np.array_equal(counts[:len(reference)],reference):raise ValueError('Frozen benchmark history differs; reconcile first.')
    if live_only:
        if not activate:
            raise ValueError('Live rebuild requires the canonical source and active directory')
        X=make_tensor(counts,dates,[len(dates)])
        report=dict(status='live_observation_parity_passed',window_days=WINDOW,horizon_days=HORIZON,channels=list(CHANNELS),nodes=len(names),source=str(source),source_sha256=h,source_latest_date=str(latest.date()),observed_through=str(end.date()),coverage_basis='explicit_cutoff' if observed_through else 'latest_date_all_categories',coverage_independently_verified=False,records=int(counts.sum()),latest_cvli_date=str(d.day.max().date()),active_snapshot_updated=activate)
        report.update(X_shape=list(X.shape),inference_windows=1,historical_replay=False)
    else:
        cuts,day,tr,va,te=historical_splits(dates)
        X=make_tensor(counts,dates,cuts)
        Y,mature=targets(counts,cuts)
        assert mature.all()
        frozen=te[day[te]+pd.Timedelta(days=HORIZON-1)<=BENCH_END]
        with np.load(OUT.parent/'w85_features.npz') as z:
            np.testing.assert_array_equal(X[frozen],z['features'])
            np.testing.assert_array_equal(adj,z['adj'])
        with np.load(OUT.parent/'w85_s2026.npz') as z:
            np.testing.assert_array_equal(Y[frozen],z['actual'])
            np.testing.assert_array_equal(day[frozen].strftime('%Y-%m-%d').to_numpy(dtype='U10'),z['days'])
        out.mkdir(parents=True,exist_ok=True)
        dest=out/'tensor_121_w85_h7.npz';tmp=out/'tensor_121_w85_h7.tmp.npz'
        np.savez_compressed(tmp,X=X,Y=Y,counts=counts,dates=dates.strftime('%Y-%m-%d').to_numpy(dtype='U10'),days=day.strftime('%Y-%m-%d').to_numpy(dtype='U10'),names=names,adj=adj,train=tr,val=va,test=te,channels=np.array(CHANNELS))
        os.replace(tmp,dest)
        report=dict(status='benchmark_parity_passed',window_days=WINDOW,horizon_days=HORIZON,channels=list(CHANNELS),nodes=len(names),source=str(source),source_sha256=h,source_latest_date=str(latest.date()),observed_through=str(end.date()),coverage_basis='explicit_cutoff' if observed_through else 'latest_date_all_categories',coverage_independently_verified=False,records=int(counts.sum()),latest_cvli_date=str(d.day.max().date()),X_shape=list(X.shape),Y_shape=list(Y.shape),train=len(tr),validation=len(va),test=len(te),artifact=str(dest),artifact_sha256=digest(dest),active_snapshot_updated=activate)
    if activate:
        # Publish immutable observation grid first, then switch manifest atomically.
        key=hashlib.sha256(counts.tobytes()+adj.tobytes()+str(end.date()).encode()).hexdigest()
        filename='observed_'+key[:16]+'.npz'
        target=ACTIVE/filename
        if not target.exists():
            temp=ACTIVE/(filename+'.tmp.npz')
            np.savez_compressed(temp,counts=counts,adj=adj,names=names)
            os.replace(temp,target)
        with np.load(target) as z:
            np.testing.assert_array_equal(z['counts'],counts)
            np.testing.assert_array_equal(z['adj'],adj)
            np.testing.assert_array_equal(z['names'],names)
        new=dict(cfg)
        new['artifacts']=dict(cfg['artifacts'])
        previous=cfg.get('observations_file','observed.npz')
        if previous!='observed.npz':new['artifacts'].pop(previous,None)
        new['artifacts'][filename]=digest(target)
        new.update(observations_file=filename,observed_through=str(end.date()),benchmark_observed_through=str(BENCH_END.date()),observation_source=dict(path=str(source.relative_to(ROOT)),sha256=h,latest_date=str(latest.date()),latest_cvli_date=report['latest_cvli_date'],coverage_basis=report['coverage_basis'],coverage_independently_verified=False))
        if new!=cfg:write_json(ACTIVE/'manifest.json',new)
    if not live_only:
        write_json(out/'processing_report.json',report)
    print('TENSOR_BUILD_OK',json.dumps(report),flush=True)
    return report

def ensure_current_observations():
    """Refresh the active observation grid only when the canonical CSV changed."""
    cfg=json.loads((ACTIVE/'manifest.json').read_text(encoding='utf-8-sig'))
    source=cfg.get('observation_source',{})
    if source.get('path') and (ROOT/source['path']).resolve()==RAW.resolve() and source.get('sha256')==digest(RAW):
        return {'status':'unchanged','observed_through':cfg['observed_through'],'inference_windows':0}
    return process_stgat_data(live_only=True)
