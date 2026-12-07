import sys,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from app import app
assert 'src.core.orchestrator' not in sys.modules
assert 'src.core.efficiency_monitor' not in sys.modules
c=app.test_client();prefix='/api/research/v1/'
def get(p):
    r=c.get(prefix+p);assert r.status_code==200,(p,r.status_code,r.get_data(as_text=True)[:200]);return r.get_json()['data']
d=get('catalog');assert d['counts']==dict(active=15,retired=46,total=61),d['counts']
g=get('coverage');assert g['nodes']==len(g['features'])==121
assert len({f['properties']['name'] for f in g['features']})==121
hist=[get('history?year='+str(y)) for y in range(2022,2027)]
assert sum(x['events'] for x in hist)==3436,[(x['year'],x['events']) for x in hist]
assert not hist[-1]['complete_year']
assert all(x['events']==sum(m['observed'] for m in x['months']) for x in hist)
assert c.get(prefix+'history?year=2027').status_code==422
assert get('explanation')['exact_leads']==list(range(1,8))
assert get('health')['state']=='ready'
assert c.get('/').status_code==200 and b"get('coverage')" in c.get('/').data
assert c.get('/memoria').status_code==200
assert c.get('/api/risk').status_code==410
assert c.get(prefix+'coverage',environ_base={'REMOTE_ADDR':'192.0.2.1'}).status_code==403
print('CLEAN_APP_OK',d['counts'],'HISTORICAL_TOTAL',sum(x['events'] for x in hist),'COVERAGE',g['nodes'],flush=True)
p=Path('research/benchmarks/stgat_temporal_refinement_20261206')
(p/'research_views_validation.json').write_text(json.dumps(dict(catalog=d['counts'],history=hist,coverage_nodes=g['nodes'],legacy_imports=False,tests='passed'),indent=2),encoding='utf-8')
with (p/'MIGRATION.md').open('a',encoding='utf-8') as f:f.write('\nClean Flask bootstrap: legacy imports removed, 46 compatibility tombstones retained; official 121 reference points, observed annual/monthly counts and structural explanation exposed in v1 APIs and dashboard. No legacy risk estimates. Automated checks passed.\n')

