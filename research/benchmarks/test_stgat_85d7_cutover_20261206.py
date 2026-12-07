import sys,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from app import app
client=app.test_client()
for route,expected in [('/',200),('/research/stgat-85d7',200),('/api/research/stgat-85d7',200),('/memoria',200),('/api/risk',410),('/api/polygons',410),('/connections',410),('/api/export_static_snapshot/status',410),('/research/adaptive-hybrid',404)]:
    response=client.get(route)
    assert response.status_code==expected,(route,response.status_code,response.get_data(as_text=True)[:400])
    print('ROUTE_OK',route,expected,flush=True)
d=client.get('/api/research/stgat-85d7').get_json()
assert d['nodes']==121 and d['window_days']==85 and d['horizon_days']==7
assert [r['lead'] for r in d['rows']]==list(range(1,8))
assert abs(d['rl']-.5212765957446808)<1e-9
assert client.get('/',environ_base={'REMOTE_ADDR':'192.0.2.1'}).status_code==403
assert client.get('/api/research/stgat-85d7/replay?as_of=2026-12-01').status_code==422
print('CONTRACT_OK',flush=True)

