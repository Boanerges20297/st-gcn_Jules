import sys,json,re
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from app import app
client=app.test_client()
base='/api/research/v1'
catalog=client.get(base+'/catalog')
assert catalog.status_code==200
d=catalog.get_json()['data'];results=[]
for r in d['routes']:
    if r['status']!='retired':continue
    path=re.sub(r'<(?:int|float):[^>]+>','1',r['path'])
    path=re.sub(r'<[^>]+>','contract-test',path)
    for method in r['methods']:
        response=client.open(path,method=method)
        assert response.status_code==410,(method,path,response.status_code)
        assert response.get_json()['code']=='legacy_contract_retired'
        results.append(dict(path=path,method=method,status=410))
print('LEGACY_GUARD_OK',len(results),flush=True)
for endpoint in ('catalog','model','metrics','health','snapshot'):
    response=client.get(base+'/'+endpoint)
    assert response.status_code==200,(endpoint,response.status_code)
    p=response.get_json()
    assert p['schema_version']=='1.0' and 'data' in p
    results.append(dict(path=base+'/'+endpoint,method='GET',status=200))
    assert client.get(base+'/'+endpoint,environ_base={'REMOTE_ADDR':'192.0.2.1'}).status_code==403
m=client.get(base+'/metrics').get_json()['data']
assert [r['lead'] for r in m['rows']]==list(range(1,8))
assert m['observed_events']==47 and not m['independent_validation']
assert abs(m['rl']-.5212765957446808)<1e-9
snapshot=client.get(base+'/snapshot').get_json()['data']
assert snapshot['historical_metrics']['rows']==m['rows']
assert snapshot['publication']=='none'
page=client.get('/')
assert page.status_code==200 and b'/api/research/v1/replay' in page.data and b'/api/research/v1/catalog' in page.data
assert client.get(base+'/replay?as_of=2026-12-01').status_code==422
assert client.get(base+'/replay?as_of=invalid').status_code==422
print('SCHEMA_AND_ERROR_OK',flush=True)
response=client.get(base+'/replay?as_of=2026-01-08')
assert response.status_code==200,response.get_data(as_text=True)
r=response.get_json()['data']
assert r['observed_through']=='2026-01-08' and r['nodes']==121
assert [h['target_date'] for h in r['horizons']]==['2026-01-'+str(i).zfill(2) for i in range(9,16)]
assert all(h['city_expected_cvli']>=0 for h in r['horizons'])
assert client.get(base+'/replay?as_of=2026-01-08',environ_base={'REMOTE_ADDR':'192.0.2.1'}).status_code==403
results.append(dict(path=base+'/replay',method='GET',status=200))
p=Path('research/benchmarks/stgat_temporal_refinement_20261206')
(p/'api_contract_validation.json').write_text(json.dumps(dict(catalog=d,tests=results,validated=True),indent=2),encoding='utf-8')
(p/'API_CONTRACT.md').write_text('# Research API v1\n\nVersion 1.0; local only; historical aggregate research. All seven outputs represent exact daily leads. No live ingestion or territorial risk calibration.\n\nRoutes: /api/research/v1/{catalog,model,metrics,replay,health,snapshot}. Replay takes as_of (YYYY-MM-DD) within certified dates. Successful responses contain schema_version, scope, data. Invalid dates: 422; unavailable artifacts: 503; non-local requests: 403. Retired contracts: explicit 410 with catalog link. Snapshot is read-only JSON, no publication.\n\n'+str(d['counts'])+'\n\nEvery retired route/method was tested for 410. The new endpoints, schema, historical replay dates, and local-only restriction passed. Old geographic, exogenous, explanation, admin and export contracts are not migrated; no semantic substitution.\n',encoding='utf-8')
print('API_CONTRACT_OK',d['counts'],len(results),flush=True)

