"""Descriptive research views: certified historical counts and official coverage."""
import numpy as np
import pandas as pd
from src.core.stgat_85d7_runtime import ACTIVE,manifest
from src.core.fortaleza_bairros import load_official_fortaleza_bairros

def history_data(year=None):
    cfg=manifest()
    with np.load(ACTIVE/cfg.get('observations_file','observed.npz')) as z:
        counts=z['counts'];names=z['names'].tolist()
    dates=pd.date_range('2022-01-01',cfg['observed_through'])
    assert len(dates)==len(counts)
    year=int(year) if year is not None else int(dates[-1].year)
    if year not in set(dates.year):raise ValueError('Year outside observed snapshot.')
    mask=dates.year==year
    observed=pd.Series(counts[mask].sum(1),index=dates[mask])
    monthly=[dict(month=str(k),observed=int(v.sum())) for k,v in observed.groupby(observed.index.to_period('M'))]
    return dict(year=year,start=str(dates[mask][0].date()),end=str(dates[mask][-1].date()),complete_year=year<int(dates[-1].year) or dates[-1].strftime('%m-%d')=='12-31',events=int(observed.sum()),months=monthly,nodes=len(names),semantics='observed historical counts')

def coverage_data():
    cfg=manifest()
    with np.load(ACTIVE/cfg.get('observations_file','observed.npz')) as z:
        names=z['names'].tolist();a=z['adj']
    frame=load_official_fortaleza_bairros()
    assert set(frame.name)==set(names)
    features=[dict(type='Feature',geometry=dict(type='Point',coordinates=[float(r.long),float(r.lat)]),properties=dict(name=r.name)) for r in frame.itertuples()]
    return dict(type='FeatureCollection',features=features,nodes=len(names),geometry_semantics='official reference points, not polygons',graph_shape=list(a.shape),source='data/static/bairros_2025.geojson')

def explanation_data():
    cfg=manifest()
    return dict(window_days=85,exact_leads=list(range(1,8)),nodes=121,backbones=3,parameters_per_backbone=4442,inputs=['daily counts','7-day rolling mean','14-day rolling mean','30-day rolling mean','90-day rolling mean truncated to input window','weekday sine','weekday cosine','city daily total'],network=['temporal convolution','adaptive temporal pooling','graph attention','seven-output head'],feedback=dict(method='causal contextual bandit',maturation='exact target date observed',scope='historical replay',score_is_probability=False),limits=['not independent validation','no calibrated criticality threshold','no live source refresh','model structure explanation, not causal attribution'])

