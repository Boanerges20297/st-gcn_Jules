"""Local-only Flask research surface, separate from legacy risk units."""
from functools import lru_cache
from flask import Blueprint, jsonify, render_template, request
from src.core.adaptive_hybrid_runtime import predict
from src.core.adaptive_hybrid_121 import ACTIVE

blueprint=Blueprint('adaptive_hybrid_research',__name__)
def local_request():
    return request.remote_addr in ('127.0.0.1','::1')
def active():
    return (ACTIVE/'manifest.json').is_file() and (ACTIVE/'smoke_test.json').is_file()
@lru_cache(maxsize=8)
def _cached(as_of,manifest_stamp):
    return predict(as_of or None)
def payload():
    if not active(): raise RuntimeError('Modelo de pesquisa ainda nao validado.')
    return _cached(request.args.get('as_of',''),(ACTIVE/'manifest.json').stat().st_mtime_ns)
@blueprint.get('/api/research/adaptive-hybrid')
def api():
    if not local_request(): return jsonify(error='Pesquisa somente local'),403
    try: return jsonify(payload())
    except Exception as e: return jsonify(error=str(e)),422
@blueprint.get('/research/adaptive-hybrid')
def page():
    if not local_request(): return 'Pesquisa somente local',403
    try: return render_template('adaptive_hybrid_research.html',data=payload())
    except Exception as e: return render_template('adaptive_hybrid_research.html',error=str(e)),422

