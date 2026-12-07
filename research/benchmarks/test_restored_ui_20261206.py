"""Read-only smoke test of the restored UI and route registration."""
import ast,sys,json,hashlib
from pathlib import Path
from unittest.mock import patch
ROOT=Path.cwd();sys.path.insert(0,str(ROOT))
import threading
# Skip autonomous workers and avoid executing the predictive startup.
with patch.object(threading.Thread,'start',return_value=None):
    import app as legacy
legacy.app.config.update(TESTING=True)
client=legacy.app.test_client()
results={}
with patch.object(legacy,'health_monitor',None):
    for route in ('/','/connections','/memoria','/api/model-update-status','/api/agent/calibration-status','/api/export_static_snapshot/status'):
        r=client.get(route)
        results[route]=dict(status=r.status_code,content_type=r.content_type,bytes=len(r.data))
        assert r.status_code==200,(route,r.status_code)
    home=client.get('/').get_data(as_text=True)
    assert 'leaflet' in home.lower()
    assert '/api/risk' in home and '/api/polygons' in home
    assert 'stgat_85d7_research' not in home
rules=sorted((x.rule,sorted(x.methods-{'HEAD','OPTIONS'})) for x in legacy.app.url_map.iter_rules())
assert len(rules)>=31
assert any(x[0]=='/api/risk' for x in rules)
assert any(x[0]=='/api/polygons' for x in rules)
assert any(x[0]=='/api/simulate' for x in rules)
assert any(x[0].startswith('/api/admin/') for x in rules)
assert any(x[0].startswith('/api/v4/') for x in rules)
out=ROOT/'research/benchmarks/stgat_temporal_refinement_20261206/recovery_original_application'
(out/'UI_ROUTE_VALIDATION.json').write_text(json.dumps(dict(status='passed',routes=len(rules),checks=results,original_map_template_rendered=True,workers_started=False,model_startup_executed=False,external_sync_executed=False),indent=2),encoding='utf-8')
print('ORIGINAL_UI_SMOKE_OK',len(rules),json.dumps(results),flush=True)

