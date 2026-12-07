"""Canonical local research dashboard; no legacy risk-score translation."""
from functools import lru_cache
import json
from flask import Blueprint,jsonify,render_template,request
from src.core.stgat_85d7_runtime import ACTIVE,manifest,predict,sha

blueprint=Blueprint('stgat_85d7',__name__)
def local_request():
    return request.remote_addr in ('127.0.0.1','::1')
def status():
    cfg=manifest()
    v=json.loads((ACTIVE/'validation.json').read_text())
    if v['status']!='technical_replay_parity':
        raise RuntimeError('Technical validation incomplete.')
    if sha(ACTIVE/'validation.json')!=cfg['validation_sha256']:
        raise ValueError('Validation report hash mismatch.')
    rows=[dict(lead=h,**v['ensemble'][str(h)]['holdout']) for h in range(1,8)]
    return dict(model='ST-GAT + RL',window_days=85,horizon_days=7,nodes=121,
                observed_through=cfg['observed_through'],version=cfg['version'],observation_source=cfg.get('observation_source',{}),benchmark_observed_through=cfg.get('benchmark_observed_through','2026-11-30'),
                status='local_research',independent_validation=False,
                rows=rows,base=sum(x['base']['objective'] for x in rows)/7,
                rl=sum(x['rl']['objective'] for x in rows)/7)
@lru_cache(maxsize=4)
def cached(as_of,stamp):
    return predict(as_of)
@blueprint.get('/api/research/stgat-85d7')
def api():
    if not local_request():return jsonify(error='Pesquisa somente local'),403
    try:return jsonify(status())
    except Exception as e:return jsonify(error=str(e)),503
@blueprint.get('/api/research/stgat-85d7/replay')
def replay_api():
    if not local_request():return jsonify(error='Pesquisa somente local'),403
    try:
        st=status()
        return jsonify(cached(request.args.get('as_of') or st['observed_through'],sha(ACTIVE/'manifest.json')))
    except Exception as e:return jsonify(error=str(e)),422
@blueprint.get('/research/stgat-85d7')
def page():
    if not local_request():return 'Pesquisa somente local',403
    try:return render_template('stgat_85d7_research.html',data=status())
    except Exception as e:return render_template('stgat_85d7_research.html',error=str(e)),503

