import json, hashlib, shutil, sys
from pathlib import Path
import numpy as np
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from src.core.adaptive_hybrid_121 import WORK, ACTIVE, run
from src.core.adaptive_hybrid_runtime import predict, sha
report=json.loads((WORK/'adaptive_controller_report.json').read_text(encoding='utf-8'))
source=ROOT/'data/runtime/research/all_official_training/occurrences_full_coverage.csv'
candidate=ACTIVE
candidate.mkdir(parents=True,exist_ok=True)
files=['stgat.pth','poisson.pkl','tensor.npz','adaptive_controller_report.json','adaptive_controller_weights.csv','phase1_tensor.json','phase2_train.json']
for name in files:
    shutil.copy2(WORK/name,candidate/name)
cfg=dict(version='2026-12-06-v1',status='experimental_local',nodes=121,window_days=14,horizons_days=[1,2],source=str(source.relative_to(ROOT)),source_sha256=sha(source),observed_through='2026-11-30',controller={h:{k:report[h][k] for k in ('decay','eta','prior')} for h in ('1','2')},artifacts={name:sha(candidate/name) for name in files})
(candidate/'manifest.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
# Causality: changing any future outcome must not change previous predictions.
z=np.load(WORK/'sweep2026_predictions.npz')
for h in (1,2):
    p=z['poisson'][:,:,:h].sum(2); n=z['stgat'][:,:,:h].sum(2); y=z['actual'][:,:,:h].sum(2)
    params=cfg['controller'][str(h)]
    w,q,_=run(p,n,y,h,**params)
    y2=y.copy(); y2[100:]=99
    w2,q2,_=run(p,n,y2,h,**params)
    assert np.array_equal(w[:100+h],w2[:100+h])
    assert np.array_equal(q[:100+h],q2[:100+h])
    assert np.isfinite(w).all() and (w>=0).all() and (w<=1).all()
    assert np.allclose(q,w[:,None]*p+(1-w[:,None])*n)
print('CAUSALITY_OK',flush=True)
result=predict(directory=candidate)
for h in ('1','2'):
    assert len(result['rankings'][h])==121
    assert len({r['bairro'] for r in result['rankings'][h]})==121
    assert all(r['expected_cvli']>=0 for r in result['rankings'][h])
    assert abs(sum(result['horizons'][h][k] for k in ('poisson_weight','stgat_weight'))-1)<1e-10
(candidate/'smoke_test.json').write_text(json.dumps(dict(status='passed',nodes=121,observed_through=result['observed_through'],horizons=result['horizons'],forecast_start=result['forecast_start']),indent=2),encoding='utf-8')
print('RUNTIME_OK',json.dumps(dict(nodes=result['nodes'],horizons=result['horizons'],observed_through=result['observed_through'])),flush=True)

