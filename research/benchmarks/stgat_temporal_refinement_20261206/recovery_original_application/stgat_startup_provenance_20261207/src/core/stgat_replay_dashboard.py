"""Historical ST-GAT replay adapter for the existing Report Preview contract.
This is an explicitly opt-in, completed-horizon research replay. It does not
promote the model into the live risk or scenario simulation pipeline.
"""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .stgat_85d7_runtime import ACTIVE, manifest, replay, sha
from .fortaleza_bairros import canonicalize_fortaleza_bairro
from .orchestrator import normalize_name
ROOT=Path(__file__).resolve().parents[2]
LABEL='ST-GAT + RL (replay historico)'
BANDS={'critical_min':75.,'high_min':50.,'moderate_min':25.,
       'low_max':24.9,'moderate_max':49.9,'high_max':74.9}
def _aliases(names):
    aliases={n:[] for n in names}
    p=ROOT/'data/static/nodes_polygons.geojson'
    for f in json.loads(p.read_text(encoding='utf-8-sig'))['features']:
        pr=f['properties']
        if str(pr.get('region_type','')).lower() not in ('capital','fortaleza'):
            continue
        for raw in (pr.get('Name'),pr.get('name'),pr.get('bairro'),pr.get('NOME')):
            alias=normalize_name(str(raw or ''))
            canonical=canonicalize_fortaleza_bairro(alias,set(names))
            if canonical and alias not in aliases[canonical]:
                aliases[canonical].append(alias)
    return aliases
@lru_cache(maxsize=2)
def _payload(as_of,stamp):
    cfg=manifest()
    end=pd.Timestamp(as_of).normalize()
    if end+pd.Timedelta(days=7)>pd.Timestamp(cfg['observed_through']):
        raise ValueError('Replay exige sete dias de resultados historicos ja observados')
    r=replay(str(end.date()))
    names=list(r['names'])
    pred=r['pred'].mean(0)[-1]
    q=r['scores'].mean(0)[-1]
    if len(set(names))!=121 or q.shape!=(121,7) or pred.shape!=(121,7):
        raise ValueError('Contrato ST-GAT invalido')
    if not np.isfinite(q).all() or not np.isfinite(pred).all():
        raise ValueError('Saida nao finita')
    # Display-only aggregation. Each exact-day RL ranking remains distinct;
    # this 7-day mean rank is descriptive and has not been independently validated.
    points=pd.DataFrame(q).rank(axis=0,pct=True,method='average').mean(axis=1).to_numpy()*100
    expected=pred.sum(axis=1)
    aliases=_aliases(names)
    with np.load(ACTIVE/cfg['observations_file']) as z:
        counts=z['counts']
    stop=(end-pd.Timestamp('2022-01-01')).days+1
    prior=counts[max(0,stop-7):stop].sum(axis=0)
    rows=[]
    band_counts={'cr\u00edtico':0,'alto':0,'moderado':0,'baixo':0}
    for i,name in enumerate(names):
        v=round(float(points[i]),1)
        if v>=75: key,tag,color='cr\u00edtico','Faixa 75-100','#8B0000'
        elif v>=50: key,tag,color='alto','Faixa 50-75','#E63946'
        elif v>=25: key,tag,color='moderado','Faixa 25-50','#F4A261'
        else: key,tag,color='baixo','Faixa 0-25','#A8DADC'
        band_counts[key]+=1
        rows.append(dict(name=name,clean_name=name,lookup_aliases=aliases[name],
                         region_type='fortaleza',cidade='Fortaleza',node_id=None,
                         risk_score=v,risk_score_cvli=v,tension_score=v,
                         status_label=tag,risk_text='Indice relativo de replay',
                         color=color,trend='stable',expected_cvli=float(expected[i]),
                         prediction_horizon_days=7,metrics={'cvli_7d':int(prior[i])},
                         model_family='ST-GAT + RL',score_semantics='mean_daily_rank_percentile'))
    top=sorted(rows,key=lambda x:-x['risk_score'])[:10]
    validation=json.loads((ACTIVE/'validation.json').read_text(encoding='utf-8-sig'))
    if sha(ACTIVE/'validation.json')!=cfg['validation_sha256']:
        raise ValueError('Relatorio de validacao invalido')
    k20=float(np.mean([validation['ensemble'][str(h)]['holdout']['rl']['k20'] for h in range(1,8)]))
    meta=dict(model_architecture=LABEL,selected_model_label=LABEL,
              selected_model_mode='stgat_replay',selected_model_kind='historical_research',
              selected_model_description='Percentil medio dos sete rankings diarios RL; nao e risco absoluto. Fortaleza, replay encerrado.',
              selected_model_validation_text='Validacao tecnica historica; agregacao de sete dias exploratoria',
              model_window_cvli=85,window_cvli=85,prediction_horizon_days=7,
              start_cvli=str((end-pd.Timedelta(days=84)).date()),last_date_base=end.strftime('%d/%m/%Y'),
              data_limit=str(end.date()),prediction_window=f'{(end+pd.Timedelta(days=1)).date()} a {(end+pd.Timedelta(days=7)).date()}',
              intelligence_label='Replay historico encerrado (Fortaleza)',
              counts=band_counts,counts_by_region={'fortaleza':band_counts},
              risk_thresholds=BANDS,top10=top,top10_by_region={'fortaleza':top},
              research_replay=True,score_semantics='mean_daily_rank_percentile_not_calibrated_risk',
              nodes=121,polygon_matches=sum(bool(v) for v in aliases.values()),
              historical_daily_holdout_k20=k20,independent_validation=False,
              city_expected_cvli=float(expected.sum()),manager_view=None)
    return {'meta':meta,'data':rows}
def payload(as_of,region='global'):
    # Reject a changed manifest instead of serving a stale cached replay.
    stamp=sha(ACTIVE/'manifest.json')
    data=_payload(str(as_of),stamp)
    if region in ('global','all','fortaleza','capital'):
        return data
    return {'meta':{**data['meta'],'counts':{},'top10':[],
                    'selected_model_description':'Regiao fora do replay ST-GAT de Fortaleza'},
            'data':[]}
