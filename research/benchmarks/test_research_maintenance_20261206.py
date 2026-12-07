import json,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from app import app
c=app.test_client();prefix='/api/research/v1/'
def get(p):
    r=c.get(prefix+p)
    assert r.status_code==200,(p,r.status_code,r.get_data(as_text=True)[:300])
    return r.get_json()['data']
d=get('catalog');assert d['counts']==dict(active=17,retired=46,total=63)
a=get('source-audit');assert a['certified_counts_match'] and a['certified_records']==3436
assert a['source_records']==3439 and a['new_records']==3 and not a['updated_active_snapshot']
assert not a['source_changed_since_audit']
assert not any(a[k] for k in ('invalid_dates','unmapped','duplicate_ids','missing_ids'))
f=get('feedback');assert f['observed_through']==a['certified_through']
assert [r['lead'] for r in f['rows']]==list(range(1,8))
for r in f['rows']:
    h=r['lead'];assert r['mature_issuances']==335-h and r['unmatured_issuances']==h
    assert r['last_mature_target']==a['certified_through']
    assert sum(m['mature_issuances'] for m in r['months'])==r['mature_issuances']
    assert sum(m['observed'] for m in r['months'])==r['base']['events']==r['rl']['events']
    assert 0<=r['base']['objective']<=1 and 0<=r['rl']['objective']<=1
assert c.get(prefix+'feedback',environ_base={'REMOTE_ADDR':'192.0.2.1'}).status_code==403
assert c.get(prefix+'source-audit',environ_base={'REMOTE_ADDR':'192.0.2.1'}).status_code==403
p=c.get('/');assert p.status_code==200 and b"get('feedback')" in p.data and b"get('source-audit')" in p.data
out=Path('research/benchmarks/stgat_temporal_refinement_20261206')
(out/'maintenance_validation.json').write_text(json.dumps(dict(status='passed',routes=d['counts'],mature=sum(r['mature_issuances'] for r in f['rows']),pending=sum(r['unmatured_issuances'] for r in f['rows']),source_status=a['status'],observed_through=f['observed_through']),indent=2),encoding='utf-8')
with (out/'MIGRATION.md').open('a',encoding='utf-8') as file:file.write('\nHistorical maintenance script and dashboard APIs: source-audit, feedback. Verified 3,436 prior records match the local raw source, three later records remain unconfirmed as a complete daily snapshot. Feedback replay covers 2,317 mature lead/issuance pairs and excludes 28 unmatured. No live ingestion or prospective forecast ledger.\n')
with (out/'API_CONTRACT.md').open('a',encoding='utf-8') as file:file.write('\nAdditional GET endpoints: coverage, history?year=YYYY, explanation, source-audit, feedback. Feedback has exact daily lead counts and monthly historical aggregate errors; source-audit reports source digest and historical reconciliation status. Reports refreshed by research_daily_maintenance_20261206.py.\n')
print('MAINTENANCE_TEST_OK',d['counts'],sum(r['mature_issuances'] for r in f['rows']),sum(r['unmatured_issuances'] for r in f['rows']))

