"""Versioned research contract and route lifecycle metadata."""
import json
from pathlib import Path
from flask import Blueprint,current_app,jsonify,request
from src.core.stgat_85d7_web import status,cached,local_request
from src.core.stgat_85d7_runtime import ACTIVE,sha
from src.core.stgat_85d7_runtime import ROOT
from src.core.research_views import history_data,coverage_data,explanation_data

blueprint=Blueprint('research_contract',__name__,url_prefix='/api/research/v1')
PUBLIC_ENDPOINTS={'index','project_memory','static','stgat_85d7.page','stgat_85d7.api','stgat_85d7.replay_api','research_contract.catalog','research_contract.model','research_contract.metrics','research_contract.replay','research_contract.health','research_contract.snapshot','research_contract.history','research_contract.coverage','research_contract.explanation','research_contract.source_audit','research_contract.feedback'}

def catalog_data():
    rows=[]
    for rule in sorted(current_app.url_map.iter_rules(),key=lambda r:(r.rule,r.endpoint)):
        active=rule.endpoint in PUBLIC_ENDPOINTS
        rows.append(dict(path=rule.rule,endpoint=rule.endpoint,methods=sorted(rule.methods-{'HEAD','OPTIONS'}),status='active' if active else 'retired',expected_local_status=None if active else 410))
    return dict(schema_version='1.0',scope='local historical research',routes=rows,counts=dict(total=len(rows),active=sum(r['status']=='active' for r in rows),retired=sum(r['status']=='retired' for r in rows)))
def envelope(data):
    return dict(schema_version='1.0',scope='local historical research',data=data)
def error(code,message):
    return jsonify(schema_version='1.0',error=dict(code=code,message=message)),code
@blueprint.get('/catalog')
def catalog():
    return jsonify(envelope(catalog_data()))
@blueprint.get('/model')
def model():
    try:
        d=status()
        return jsonify(envelope({k:v for k,v in d.items() if k not in ('rows','base','rl')} | dict(lead_semantics='exact_daily',update_mode='historical_replay',live_ingestion=False)))
    except Exception as e:return error(503,str(e))
@blueprint.get('/metrics')
def metrics():
    try:
        d=status()
        return jsonify(envelope(dict(period_start='2026-09-07',period_end='2026-11-24',observed_events=47,metric='mean_k10_k20_capture',base=d['base'],rl=d['rl'],rows=d['rows'],independent_validation=False)))
    except Exception as e:return error(503,str(e))
@blueprint.get('/replay')
def replay():
    try:
        st=status()
        d=cached(request.args.get('as_of') or st['observed_through'],sha(ACTIVE/'manifest.json'))
        return jsonify(envelope(d))
    except ValueError as e:return error(422,str(e))
    except Exception as e:return error(503,str(e))
@blueprint.get('/health')
def health():
    try:
        st=status()
        return jsonify(envelope(dict(state='ready',model=st['model'],version=st['version'],artifacts_verified=True,observed_through=st['observed_through'],live_ingestion=False,independent_validation=False,legacy_orchestrator=False)))
    except Exception as e:return error(503,str(e))
@blueprint.get('/snapshot')
def snapshot():
    try:
        d=status()
        return jsonify(envelope(dict(model={k:v for k,v in d.items() if k not in ('rows','base','rl')},historical_metrics=dict(base=d['base'],rl=d['rl'],rows=d['rows'],observed_events=47,period_start='2026-09-07',period_end='2026-11-24'),artifact_manifest_sha256=sha(ACTIVE/'manifest.json'),publication='none')))
    except Exception as e:return error(503,str(e))


@blueprint.get('/history')
def history():
    try:return jsonify(envelope(history_data(request.args.get('year'))))
    except ValueError as e:return error(422,str(e))
    except Exception as e:return error(503,str(e))
@blueprint.get('/coverage')
def coverage():
    try:return jsonify(envelope(coverage_data()))
    except Exception as e:return error(503,str(e))
@blueprint.get('/explanation')
def explanation():
    try:return jsonify(envelope(explanation_data()))
    except Exception as e:return error(503,str(e))

@blueprint.get('/source-audit')
def source_audit():
    try:
        cfg=status()
        path=ROOT/'research/benchmarks/stgat_temporal_refinement_20261206/source_audit.json'
        d=json.loads(path.read_text(encoding='utf-8'))
        d['source_changed_since_audit']=sha(ROOT/d['source'])!=d['source_sha256']
        if d['certified_through']!=cfg['observed_through']:
            d['status']='audit_outdated'
        return jsonify(envelope(d))
    except Exception as e:return error(503,str(e))

@blueprint.get('/feedback')
def feedback():
    try:
        cfg=status()
        path=ROOT/'research/benchmarks/stgat_temporal_refinement_20261206/feedback_history.json'
        d=json.loads(path.read_text(encoding='utf-8'))
        if d['manifest_sha256']!=sha(ACTIVE/'manifest.json'):
            return error(503,'Feedback report outdated; run historical maintenance.')
        return jsonify(envelope(d))
    except Exception as e:return error(503,str(e))
