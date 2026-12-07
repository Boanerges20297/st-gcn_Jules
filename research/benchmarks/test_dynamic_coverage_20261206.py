import sys,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
from src.core.stgat_85d7_runtime import ACTIVE,manifest,sha
from app import app
p=Path('research/benchmarks/stgat_temporal_refinement_20261206')
cfg=manifest()
assert cfg['observed_through']=='2026-12-02'
with np.load(ACTIVE/cfg['observations_file']) as z:
    assert z['counts'].shape==(1797,121)
    assert int(z['counts'].sum())==3439
    assert z['counts'][-2:].sum(1).tolist()==[3.,0.]
with np.load(ACTIVE/'observed.npz') as z:assert int(z['counts'].sum())==3436
c=app.test_client();prefix='/api/research/v1/'
def get(path):
    r=c.get(prefix+path)
    assert r.status_code==200,(path,r.status_code,r.get_data(as_text=True)[:300])
    return r.get_json()['data']
model=get('model');assert model['observed_through']=='2026-12-02'
assert model['observation_source']['latest_cvli_date']=='2026-12-01'
assert get('health')['observed_through']=='2026-12-02'
h=get('history?year=2026');assert h['end']=='2026-12-02' and h['months'][-1]==dict(month='2026-12',observed=3)
a=get('source-audit');assert a['certified_counts_match'] and a['certified_records']==3439 and a['new_records']==0
f=get('feedback');assert f['observed_through']=='2026-12-02'
assert [r['mature_issuances'] for r in f['rows']]==list(range(336,329,-1))
assert sum(r['unmatured_issuances'] for r in f['rows'])==28
assert c.get('/').status_code==200 and b'2026-12-02' in c.get('/').data
assert c.get(prefix+'replay?as_of=2026-12-03').status_code==422
print('DYNAMIC_COVERAGE_TEST_OK',sum(r['mature_issuances'] for r in f['rows']),flush=True)
(p/'dynamic_coverage_validation.json').write_text(json.dumps(dict(status='passed',coverage='2026-12-02',latest_cvli='2026-12-01',mature=sum(r['mature_issuances'] for r in f['rows']),records=3439,coverage_independently_verified=False,manifest_sha256=sha(ACTIVE/'manifest.json')),indent=2),encoding='utf-8')
with (p/'MIGRATION.md').open('a',encoding='utf-8') as out:out.write('\nDynamic coverage: default cutoff is the latest date in the complete consolidated CSV across categories, not the latest Fortaleza CVLI date. Explicit --observed-through can set a bounded cutoff. On 2026-12-06 source covers records through 2026-12-02; 3 CVLI records on Dec 1, 0 recorded Dec 2; 3439 total, 1701 tensors. Completeness independently unverified. Frozen Nov 30 benchmark unchanged; active observation grid versioned and manifest switched. Data processing now invokes feedback maintenance after successful active rebuild. Historical/API tests passed.\n')

