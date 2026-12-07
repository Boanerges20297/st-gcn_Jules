import sys, shutil, ast
from pathlib import Path
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from flask import Flask
from src.core.adaptive_hybrid_web import blueprint, active
assert active()
# Exercise actual route and template without starting background jobs from app.py.
test=Flask('adaptive_smoke',template_folder=str(ROOT/'templates'))
test.register_blueprint(blueprint)
client=test.test_client()
r=client.get('/api/research/adaptive-hybrid'); assert r.status_code==200,r.get_data(as_text=True)[:500]
d=r.get_json(); assert len(d['rankings']['1'])==len(d['rankings']['2'])==121
r=client.get('/research/adaptive-hybrid'); assert r.status_code==200 and b'121 bairros' in r.data
assert client.get('/api/research/adaptive-hybrid',environ_base={'REMOTE_ADDR':'192.0.2.1'}).status_code==403
assert client.get('/api/research/adaptive-hybrid?as_of=2027-01-01').status_code==422
p=ROOT/'app.py'; raw=p.read_bytes(); text=raw.decode('utf-8-sig')
old="def index():\n    return render_template('index.html', prediction_horizon_days=_prediction_horizon_days())"
new="def index():\n    if _adaptive_local_request() and _adaptive_active() and request.args.get('legacy') != '1':\n        return _adaptive_research_page()\n    return render_template('index.html', prediction_horizon_days=_prediction_horizon_days())"
nl='\r\n' if '\r\n' in text else '\n'
old=old.replace('\n',nl); new=new.replace('\n',nl)
marker="@app.route('/')"
registration="from src.core.adaptive_hybrid_web import blueprint as _adaptive_blueprint, local_request as _adaptive_local_request, active as _adaptive_active, page as _adaptive_research_page"+nl+"app.register_blueprint(_adaptive_blueprint)"+nl+nl
if 'app.register_blueprint(_adaptive_blueprint)' not in text:
    assert text.count(old)==1 and text.count(marker)==1
    updated=text.replace(marker,registration+marker,1).replace(old,new,1)
    ast.parse(updated)
    backup=ROOT/'data/runtime/research/official_geography_audit_20261206/app_before_adaptive_local.py'
    if not backup.exists(): backup.write_bytes(raw)
    p.write_bytes((b'\xef\xbb\xbf' if raw.startswith(b'\xef\xbb\xbf') else b'')+updated.encode('utf-8'))
print('FLASK_ROUTE_TEST_OK; LOCAL_HOME_ACTIVE; LEGACY_PRESERVED')

