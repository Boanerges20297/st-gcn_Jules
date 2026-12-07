import json, pickle, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts'))
import validate_stgat_v5_walk_forward as wf
wf.DEVICE=torch.device('cpu')
checkpoints={
 'top40':torch.load(ROOT/'models/active/legacy_torch/fortaleza_model_active.pth',map_location='cpu',weights_only=False),
 'all_official':torch.load(ROOT/'models/active/experiments/all_official/fortaleza_model_candidate_h14.pth',map_location='cpu',weights_only=False),
}
window=int(checkpoints['all_official']['window']); channels=int(checkpoints['all_official']['in_channels'])
models={}
for label,folder in [('top40','top40_official_source'),('all_official','all_official')]:
 ck=checkpoints[label]
 model_class=wf.get_model_class(ck.get('model_class') or ck.get('architecture') or 'DeepSTGAT_v5')
 data=pickle.loads((ROOT/'data/processed/experiments'/folder/'processed_fortaleza.pkl').read_bytes())
 model=model_class(num_nodes=len(data['nodes_gdf']),in_channels=channels,time_steps=window)
 model.load_state_dict(ck['model_state_dict'],strict=False); model.eval()
 models[label]=(data,model,wf.norm_adj(data['adj_geo'],data['adj_conflict']))
full=pickle.loads((ROOT/'data/processed/experiments/all_official/processed_fortaleza.pkl').read_bytes())
full_names=list(full['nodes_gdf']['name']); name_to_full={n:i for i,n in enumerate(full_names)}
dates=pd.to_datetime(full['dates']); start=pd.Timestamp('2026-09-01'); last_target=pd.Timestamp('2026-12-02')
indices=[i for i,d in enumerate(dates) if start<=d<=last_target-pd.Timedelta(days=14) and i>=window+60]
indices=indices[::14]
rows=[]
for ti in indices:
 yfull=full['node_features'][:,ti+1:ti+15,0].sum(axis=1)
 positive_total=int((yfull>0).sum()); event_total=float(yfull.sum()); date=dates[ti].strftime('%Y-%m-%d')
 for mesh,(data,model,adj) in models.items():
  names=list(data['nodes_gdf']['name']); idx=np.array([name_to_full[n] for n in names]); y=yfull[idx]
  cfg=wf.RegionConfig('fortaleza','fortaleza_model_active.pth','',window,channels)
  for method,scores in [('hybrid_stgat_v5',wf.score_stgat_v5(data,model,adj,cfg,ti)),('ewma',wf.score_ewma(data,ti))]:
   ranking=np.argsort(scores)[::-1]
   for k in (10,20):
    selected=ranking[:min(k,len(ranking))]; selected_full=idx[selected]
    hits=int((yfull[selected_full]>0).sum()); selected_events=float(yfull[selected_full].sum())
    rows.append({'date':date,'mesh':mesh,'method':method,'k':k,'mesh_nodes':len(names),'future_positive_bairros_full121':positive_total,'future_cvli_full121':event_total,'hits_bairros':hits,'precision_bairros':hits/len(selected),'recall_bairros_full121':hits/positive_total if positive_total else 0,'cvli_capturados':selected_events,'capture_cvli_full121':selected_events/event_total if event_total else 0})
df=pd.DataFrame(rows)
out=ROOT/'data/runtime/research/official_geography_audit_20261206'
out.mkdir(parents=True,exist_ok=True)
df.to_csv(out/'walk_forward_14d_candidate_h14_nonoverlap_rows.csv',index=False,encoding='utf-8-sig')
summary=df.groupby(['mesh','method','k'],as_index=False).agg(windows=('date','nunique'),mean_precision_bairros=('precision_bairros','mean'),mean_recall_bairros_full121=('recall_bairros_full121','mean'),mean_capture_cvli_full121=('capture_cvli_full121','mean'),total_cvli_captured=('cvli_capturados','sum'),total_cvli_full121=('future_cvli_full121','sum')).round(4)
summary.to_csv(out/'walk_forward_14d_candidate_h14_nonoverlap_summary.csv',index=False,encoding='utf-8-sig')
metadata={'checkpoint_train_end':str(checkpoints['all_official']['train_end']),'checkpoint_val_end':str(checkpoints['all_official']['val_end']),'evaluation_start':str(start.date()),'evaluation_last_target_date':str(last_target.date()),'stride_days':14,'horizon_days':14,'windows':len(indices),'top40_checkpoint':'active Top40 trained through 2026-06-30','all_official_checkpoint':'experimental 121-node candidate trained for 14 days','candidate_validation':checkpoints['all_official'].get('validation_metrics'),'candidate_train_end':checkpoints['all_official']['train_end'],'candidate_val_end':checkpoints['all_official']['val_end'],'user_production_data_modified':False}
(out/'walk_forward_14d_candidate_h14_nonoverlap_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
print('metadata',json.dumps(metadata))
print(summary.to_string(index=False))
print('OUTPUT',out)
