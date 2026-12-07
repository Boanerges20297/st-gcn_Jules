from pathlib import Path
import sys,json
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import pandas as pd
from src.core.stgat_tensor_builder import make_tensor,targets,historical_splits
from src.core.stgat_85d7_runtime import ACTIVE,manifest
from app import app
p=Path('research/benchmarks/stgat_temporal_refinement_20261206')
r=json.loads((p/'tensors/processing_report.json').read_text())
assert r['X_shape']==[1699,8,121,85] and r['Y_shape']==[1699,121,7]
assert r['status']=='benchmark_parity_passed'
with np.load(ACTIVE/'observed.npz') as z:counts=z['counts'];dates=pd.date_range('2022-01-01',periods=len(counts))
cuts=np.array([len(counts)-3,len(counts)])
y,mask=targets(counts,cuts,allow_pending=True)
assert mask.sum(axis=1).tolist()==[3,0]
assert y.shape==(2,121,7)
assert np.array_equal(y[0,:,:3],counts[-3:].T)
try:targets(counts,cuts)
except ValueError:pass
else:raise AssertionError('Pending training targets accepted')
x=make_tensor(counts,dates,np.array([len(counts)]))
assert x.shape==(1,8,121,85)
assert np.array_equal(x[0,0],counts[-85:].T)
c=app.test_client()
assert c.get('/api/research/v1/health').status_code==200
assert c.get('/api/research/v1/feedback').status_code==200
assert c.get('/api/research/v1/source-audit').status_code==200
assert c.get('/').status_code==200
with (p/'MIGRATION.md').open('a',encoding='utf-8') as f:f.write('\nCanonical data_processing.py defaults to ST-GAT 121x85x7; shared stgat_tensor_builder.py used for training data and replay. 1699 samples, 3436 records, exact frozen test tensor/targets/adjacency parity. 54 legacy integrity and geography tests passed, plus pending-target and API smoke checks. Existing MySQL merge calls the new builder and propagates errors; live MySQL synchronization not executed. Certified historical cutoff remains 2026-11-30.\n')
print('TENSOR_CONTRACT_AND_API_OK',flush=True)

