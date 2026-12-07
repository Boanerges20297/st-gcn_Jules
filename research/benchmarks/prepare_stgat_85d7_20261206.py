"""Package and verify frozen research candidate before activation."""
import json,shutil,sys
from pathlib import Path
import numpy as np
import pandas as pd
root=Path.cwd();sys.path.insert(0,str(root))
from src.core.stgat_85d7_runtime import ACTIVE,SEEDS,sha,replay
from research.benchmarks.stgat_window_horizon_rl_20261206 import capture
bench=root/'research/benchmarks/stgat_temporal_refinement_20261206'
stage=bench/'candidate_85d7'
stage.mkdir(exist_ok=True)
archive=root/'models/archive/experiments/adaptive_121_w14_h2_20261206'
prior=json.loads((archive/'manifest.json').read_text())
assert sha(archive/'tensor.npz')==prior['artifacts']['tensor.npz']
assert sha(root/prior['source'])==prior['source_sha256']
with np.load(archive/'tensor.npz') as z:
    np.savez_compressed(stage/'observed.npz',counts=z['counts'],adj=z['adj'],names=z['names'])
report=json.loads((bench/'rl_grid.json').read_text())
assert len(report['windows'])==10 and all(len(v)==3 for v in report['windows'].values())
for seed in SEEDS:
    shutil.copy2(bench/f'w85_s{seed}.pth',stage/f'stg_at_{seed}.pth')
cfg=dict(version='2026-12-06-v2',status='candidate_local_research',nodes=121,window_days=85,horizon_days=7,lead_semantics='exact daily',source=prior['source'],source_sha256=prior['source_sha256'],observed_through=prior['observed_through'],controller={str(s):{h:{k:v[k] for k in ('lr','decay')} for h,v in report['windows']['85'][str(s)].items()} for s in SEEDS},artifacts={p.name:sha(p) for p in stage.iterdir() if p.suffix in ('.pth','.npz')},selection='Retrospective 85 days; three backbone seeds averaged; independent validation pending')
(stage/'manifest.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
print('CANDIDATE_PACKAGED',flush=True)
r=replay(directory=stage)
d=r['days']
results={}
for i,seed in enumerate(SEEDS):
    with np.load(bench/f'w85_s{seed}.npz') as z:
        n=len(z['days'])
        assert list(d[:n].strftime('%Y-%m-%d'))==z['days'].tolist()
        np.testing.assert_allclose(r['pred'][i,:n],z['pred'],rtol=2e-5,atol=1e-7)
        np.testing.assert_array_equal(r['actual'][:n],z['actual'])
    for h in range(1,8):
        target=d+pd.Timedelta(days=h-1)
        hold=(target>=pd.Timestamp('2026-09-07'))&(target<=pd.Timestamp('2026-11-24'))
        m=capture(r['scores'][i,hold,:,h-1],r['actual'][hold,:,h-1])
        expected=report['windows']['85'][str(seed)][str(h)]['holdout']['rl']
        assert m['events']==expected['events']==47
        assert m['captured10']==expected['captured10'] and m['captured20']==expected['captured20'], (seed,h,m,expected)
    print('REPLAY_PARITY_OK',seed,flush=True)
for h in range(1,8):
    target=d+pd.Timedelta(days=h-1)
    splits={'tune':(target>=pd.Timestamp('2026-01-07'))&(target<pd.Timestamp('2026-09-01')),'holdout':(target>=pd.Timestamp('2026-09-07'))&(target<=pd.Timestamp('2026-11-24'))}
    results[str(h)]={k:{'base':capture(r['pred'].mean(0)[m,:,h-1],r['actual'][m,:,h-1]),'rl':capture(r['scores'].mean(0)[m,:,h-1],r['actual'][m,:,h-1])} for k,m in splits.items()}
assert np.isfinite(r['pred']).all() and np.isfinite(r['scores']).all()
assert r['pred'].shape[2:]==(121,7)
print('ENSEMBLE_HOLDOUT',np.mean([v['holdout']['base']['objective'] for v in results.values()]),np.mean([v['holdout']['rl']['objective'] for v in results.values()]),flush=True)
(stage/'validation.json').write_text(json.dumps(dict(status='technical_replay_parity',ensemble=results,independent_validation=False),indent=2),encoding='utf-8')
print('CANDIDATE_VALIDATED',flush=True)

