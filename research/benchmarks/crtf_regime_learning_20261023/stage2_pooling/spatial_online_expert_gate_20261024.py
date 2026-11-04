"""CRTF sequential, outcome-matured expert gate for spatial CVLI distribution.
At issue t, past expert errors may influence weights ONLY if their future
evaluation window t_old+30..89 has ENDED before t. This allows the
spatial regime strategy to adapt to observed performance without future
leakage.
Experts: long365, drift_g0.15, diffuse_g0.15. Hyperparameters selected
only on 2023/2024; fixed afterward, evaluated 2025 and partial 2026.
No new ST-GAT training, no commit, no push, no deployment.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run_pooling import load_data
from spatial_redistribution_forecast import forecasts,simple_geo_matrix,loss,normalize
EXPERTS=("long365","spatial_drift_g0.15","spatial_diffuse_g0.15")
ISSUES=[(year,m) for year in (2023,2024,2025) for m in (4,5,6,7,8,9,10)]
ISSUES +=[(2026,m) for m in (2,3,4,5,6)]
PRIOR=np.asarray([.75,.125,.125])
ETA_OPTIONS=(0,10,25,50)
MEMORY_OPTIONS=(3,6,12)
def prepare():
    x,dates,xy=load_data()
    ix={str(t.date()):i for i,t in enumerate(dates)}
    graph=simple_geo_matrix(xy)
    records=[]
    for year,month in ISSUES:
        t=ix[f"{year}-{month:02d}-01"]
        end=t+89
        assert dates[end] <= pd.Timestamp("2026-08-31")
        pred=forecasts(x,t,xy,graph)
        probs=np.stack([pred[k] for k in EXPERTS],axis=0)
        future=x[:,t+30:t+90].sum(axis=1)
        assert future.sum()>0 and np.allclose(probs.sum(axis=1),1)
        logs=np.array([loss(future,p) for p in probs])
        records.append({
             "year":year,"month":month,
             "issue":pd.Timestamp(year,month,1),
             "end":pd.Timestamp(dates[end]),"probabilities":probs,
             "future":future,"expert_nll":logs})
    return records
def prior_matured(records,i):
    t=records[i]["issue"]
    # STRICT: no expert response is available before its full future
    # scoring window completes. This is critical for overlapping windows.
    past=[z for z in records[:i] if z["end"] < t]
    assert all(z["end"] < t for z in past)
    return past
def dynamic_weight(past,eta,memory):
    if not past or eta==0:return PRIOR.copy()
    used=past[-memory:]
    values=np.stack([z["expert_nll"] for z in used])
    # Per-issue log score is comparable across different city event volumes
    # because it's a mean per observed future CVLI.
    # Recent data receives exponentially increasing weights.
    recency=(.85**np.arange(len(used)-1,-1,-1))
    avg=np.average(values,axis=0,weights=recency)
    centered=avg-avg[0]
    raw=np.log(PRIOR)-eta*centered
    return softmax(raw)
def score_policy(records,eta,memory):
    out=[]
    for i,z in enumerate(records):
        past=prior_matured(records,i)
        w=dynamic_weight(past,eta,memory)
        p=normalize(w@z["probabilities"])
        actual=loss(z["future"],p)
        out.append({
          "year":z["year"],"month":z["month"],"nll":actual,
          "eta":eta,"memory":memory,
          "matured_issue_count":len(past),
          "weight_long365":float(w[0]),
          "weight_drift":float(w[1]),
          "weight_diffuse":float(w[2]),
          "expert_long_nll":float(z["expert_nll"][0]),
          "expert_drift_nll":float(z["expert_nll"][1]),
          "expert_diffuse_nll":float(z["expert_nll"][2])})
    return pd.DataFrame(out)
def main():
    rec=prepare()
    grid=[]
    allruns={}
    for eta in ETA_OPTIONS:
        for memory in MEMORY_OPTIONS:
            key=f"eta{eta}_mem{memory}"
            result=score_policy(rec,eta,memory)
            allruns[key]=result
            f=result[result.year<=2024]
            grid.append({
                "policy":key,"eta":eta,"memory":memory,
                "train_2023_2024_mean_nll":float(f.nll.mean()),
                "mean_2023_2024_long_weight":float(f.weight_long365.mean())})
    grid=pd.DataFrame(grid).sort_values(["train_2023_2024_mean_nll","eta"],
                                       ascending=[True,True])
    winner=grid.iloc[0]
    best=allruns[str(winner.policy)]
    base=allruns["eta0_mem3"]
    # Fixed 75/25 mixture of historical365 + drift, benchmark discovered
    # in prior isolated study using 2023/24 only.
    fixed=[]
    for z in rec:
        p=normalize(.75*z["probabilities"][0]+.25*z["probabilities"][1])
        fixed.append({"year":z["year"],"month":z["month"],
                      "fixed75_25_nll":loss(z["future"],p),
                      "long365_nll":z["expert_nll"][0],
                      "drift_nll":z["expert_nll"][1],
                      "diffuse_nll":z["expert_nll"][2]})
    fixed=pd.DataFrame(fixed)
    combined=best.merge(fixed,on=["year","month"])
    combined["online_minus_fixed75_25"]=combined.nll-combined.fixed75_25_nll
    grid.to_csv(HERE/"spatial_online_gate_train_grid.csv",index=False)
    combined.to_csv(HERE/"spatial_online_gate_all_issues.csv",index=False)
    summary=combined.groupby("year",as_index=False).agg(
      n_issues=("month","size"),
      online_nll=("nll","mean"),
      fixed75_25_nll=("fixed75_25_nll","mean"),
      baseline_long365_nll=("long365_nll","mean"),
      pure_drift_nll=("drift_nll","mean"),
      pure_diffuse_nll=("diffuse_nll","mean"),
      long_weight=("weight_long365","mean"),
      drift_weight=("weight_drift","mean"),
      diffuse_weight=("weight_diffuse","mean"),
      mature_history_count=("matured_issue_count","mean"))
    summary.to_csv(HERE/"spatial_online_gate_by_year.csv",index=False)
    # Distinguish the 2026 change of the best pure expert
    # from any model's dynamic ability to identify it.
    print("=== TRAIN PARAMETER SELECTION (ONLY 2023-2024) ===",flush=True)
    print(grid.head(12).round(5).to_string(index=False),flush=True)
    print("=== LOCKED FOLLOWING YEARS ===",flush=True)
    print(summary.round(4).to_string(index=False),flush=True)
    print("=== POSTERIOR WEIGHTS AND ERRORS IN 2026 ===",flush=True)
    print(combined[combined.year==2026][
       ["month","matured_issue_count","weight_long365","weight_drift","weight_diffuse",
        "nll","fixed75_25_nll","long365_nll","drift_nll"]].round(4).to_string(index=False),flush=True)
    info={
       "title":"feedback-based sequential gate for CVLI spatial redistribution",
       "run_date":"2026-10-24",
       "selection_years":[2023,2024],
       "later_retro_years":[2025,2026],
       "prior_expert_mix":{"long365":float(PRIOR[0]),
                           "drift":float(PRIOR[1]),
                           "diffuse":float(PRIOR[2])},
       "selection_rates":list(ETA_OPTIONS),
       "selection_memories":list(MEMORY_OPTIONS),
       "decay_per_completed_issue":.85,
       "maturity_constraint":"past issue future outcome ending at t_old+89 must be STRICTLY earlier than current issue t",
       "frozen_selection_policy":str(winner.policy),
       "end_time_2026":"all future labels <= 2026-08-31",
       "concentration":"normalized spatial distributions; condition on actual future city count for evaluation ONLY",
       "negative_controls":["long365","pure drift","pure diffusion","fixed 75/25 mixture"],
       "disclaimer":"retrospective windows overlap, 2025/2026 explored before, not independent prospective proof",
       "no_offender_tracking":True,
       "no_commit":True,"no_push":True,"no_deploy":True}
    (HERE/"spatial_online_gate_protocol.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    print("SPATIAL_ONLINE_GATE_COMPLETE",flush=True)
if __name__=="__main__":
    main()
