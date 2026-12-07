"""Consolidate the aligned benchmark without choosing hyperparameters on holdout."""
from pathlib import Path
import json
import pandas as pd
p=Path('research/benchmarks/stgat_window_horizon_20261206')
a=json.loads((p/'aligned_grid.json').read_text())
rows=[]
for w,leads in a['windows'].items():
    for h,v in leads.items():
        for split in ('tune','holdout'):
            for model in ('base','rl'):
                rows.append(dict(window=int(w),lead=int(h),split=split,model=model,**v[split][model]))
d=pd.DataFrame(rows)
d.to_csv(p/'aligned_metrics.csv',index=False)
s=d.groupby(['window','split','model'],as_index=False).agg(objective=('objective','mean'),k10=('k10','mean'),k20=('k20','mean'))
s.to_csv(p/'aligned_summary.csv',index=False)
print('COVERAGE',d.window.nunique(),len(d),flush=True)
print(s.pivot(index='window',columns=['split','model'],values='objective').round(5).to_string(),flush=True)
if d.window.nunique()!=14:
    print('PARTIAL_REPORT_ONLY',flush=True)
else:
    assert d.groupby(['split','model']).size().eq(98).all()
    for split in ('tune','holdout'):
        x=d[d.split==split]
        assert x.events.nunique()==1 and x.windows.nunique()==1
        print('SAMPLE',split,int(x.events.iloc[0]),int(x.windows.iloc[0]),flush=True)
    lines=['# ST-GAT temporal window and horizon benchmark','',a['method'],'','14 windows (1,2,3,4,5,7,10,14,21,28,35,45,60,90), seven exact daily leads, 98 cells each for frozen ST-GAT and RL. Backbone uses one seed and six epochs; RL three seeds, four settings per cell. Same target dates and event denominators for all leads. No Poisson component.','', 'Mean of exact-lead K10/K20 capture objectives:','',s.pivot(index='window',columns=['split','model'],values='objective').round(5).to_string(),'']
    for model in ('base','rl'):
        t=s[(s.split=='tune')&(s.model==model)].sort_values(['objective','window'],ascending=[False,True]).iloc[0]
        h=s[(s.split=='holdout')&(s.model==model)&(s.window==t.window)].iloc[0]
        observed=s[(s.split=='holdout')&(s.model==model)].sort_values(['objective','window'],ascending=[False,True]).iloc[0]
        line=f'{model}: tuning-selected window {int(t.window)} (tune={t.objective:.5f}, holdout={h.objective:.5f}); retrospective holdout best {int(observed.window)} ({observed.objective:.5f}).'
        lines.append(line);print(line,flush=True)
    lines.extend(['','Limitations: repeated exploratory holdout, one backbone seed, no uncertainty intervals, graph and rolling features differ from older 14-day model; longer window also increases temporal convolution parameter count. RL uses additional causal history, so short backbone window is not total system memory. Seven leads use common outcomes and are not independent. No model promotion. Need multi-seed and new chronological validation before claiming an optimum.','', 'Artifacts: benchmark.json, aligned_grid.json, aligned_metrics.csv, aligned_summary.csv, per-window predictions and checkpoints.'])
    (p/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('CONSOLIDATED_OK',flush=True)

