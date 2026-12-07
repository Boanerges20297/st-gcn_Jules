"""Summarize the fixed-capacity historical sensitivity experiment."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
p=Path('research/benchmarks/stgat_temporal_refinement_20261206')
a=json.loads((p/'benchmark.json').read_text())
b=json.loads((p/'rl_grid.json').read_text())
rows=[]
for w,seeds in a['windows'].items():
    for seed,v in seeds.items():
        for h,lead in v['leads'].items():
            for split,m in lead.items():
                rows.append(dict(window=int(w),seed=int(seed),lead=int(h),split=split,model='base',**m))
for w,seeds in b['windows'].items():
    for seed,v in seeds.items():
        for h,lead in v.items():
            for split in ('tune','holdout'):
                rows.append(dict(window=int(w),seed=int(seed),lead=int(h),split=split,model='rl',**lead[split]['rl']))
d=pd.DataFrame(rows); d["windows"]=d["windows"].fillna(d["n"]); d=d.drop(columns=["n"])
keys=['window','seed','lead','split','model']
assert not d.duplicated(keys).any()
d.to_csv(p/'metrics.csv',index=False)
s=d.groupby(['window','seed','split','model'],as_index=False).objective.mean()
g=s.groupby(['window','split','model'],as_index=False).agg(mean=('objective','mean'),sd=('objective','std'),seeds=('seed','nunique'))
g.to_csv(p/'summary.csv',index=False)
print('PARAMS',a['params'],'COVERAGE',len(d)//2,flush=True)
print(g.pivot(index='window',columns=['split','model'],values='mean').round(5).to_string(),flush=True)
if len(d)!=840:
    print('PARTIAL_ONLY',flush=True)
else:
    assert d.groupby(['split','model']).size().eq(210).all()
    for split in ('tune','holdout'):
        x=d[d.split==split]
        assert x.events.nunique()==1 and x.windows.nunique()==1
        print('SAMPLE',split,int(x.events.iloc[0]),int(x.windows.iloc[0]),flush=True)
    lines=['# Fixed-capacity temporal refinement','',a['method'],b['method'],'',f"Trainable parameters: {a['params']}; 30 backbone fits; 420 paired model/seed/lead cells; both evaluation periods.",'',g.pivot(index='window',columns=['split','model'],values='mean').round(5).to_string(),'']
    for model in ('base','rl'):
        t=g[(g.split=='tune')&(g.model==model)].sort_values(['mean','window'],ascending=[False,True]).iloc[0]
        v=g[(g.split=='holdout')&(g.model==model)&(g.window==t.window)].iloc[0]
        h=g[(g.split=='holdout')&(g.model==model)].sort_values(['mean','window'],ascending=[False,True]).iloc[0]
        line=f'{model}: tuning-selected {int(t.window)} days, tune {t["mean"]:.5f}, holdout {v["mean"]:.5f}; retrospective best {int(h.window)} days, holdout {h["mean"]:.5f}.'
        lines.append(line);print(line,flush=True)
    lines.extend(['','Limitations: reused exploratory period, only 47 holdout records, overlapping targets across leads and seeds, fixed parameter count but varying temporal pooling resolution, no independent validation or formal equivalence test. RL has additional causal memory. No active model changes.','Artifacts: benchmark.json, rl_grid.json, metrics.csv, summary.csv, per-window seed checkpoints and prediction arrays.'])
    (p/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('CONSOLIDATED_OK',flush=True)


