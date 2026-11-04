"""CRTF research: point-in-time state-aware spatial allocation gate.
Separates two questions:
1. Has the spatial distribution of CVLI begun reorganizing BEFORE issue t?
2. Should we favor stable 365d shares, neighborhood diffusion, or drift?
2023-2024 selection; locked retrospective 2025 and partial 2026 checks.
No use of future crimes in features or state detection. Predictions are
normalized territory shares conditional on future city CVLI total, not
predictions of total CVLI or offender movement. No operational deployment.
"""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import expit
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run_pooling import load_data, spatial_partitions
from spatial_redistribution_forecast import forecasts, loss, simple_geo_matrix, normalize
TRAIN_YEARS=(2023,2024)
TEST_YEARS=(2025,2026)
PERIODS={2023:range(4,11),2024:range(4,11),
         2025:range(4,11),2026:range(2,7)}
FUTURE_GAP=30
FUTURE_DAYS=60
N_NULL=512
SEED=20261024
def past_shift_evidence(x,t,xy,geo35,seed):
    """Statistic and no-change Monte Carlo reference from PRE-ISSUE data.
    Split t-120..t-61 versus t-60..t-1 (independent past windows).
    Null spatial probabilities based only on t-365..t-121.
    Exposures match actual PAST city totals; no future observations.
    """
    hist=x[:,t-365:t-120].sum(axis=1)
    earlier=x[:,t-120:t-60].sum(axis=1)
    recent=x[:,t-60:t].sum(axis=1)
    assert int(hist.sum())>0 and int(earlier.sum())>0 and int(recent.sum())>0
    q=normalize(hist+.5)
    # Coarse spatial evidence avoids trivial low-count neighborhood volatility
    k=int(geo35.max())+1
    coarsen=lambda p:np.bincount(geo35,weights=p,minlength=k)
    p0=normalize(coarsen(earlier))
    p1=normalize(coarsen(recent))
    observed_tv=float(np.abs(p0-p1).sum()/2)
    c0=earlier/earlier.sum()
    c1=recent/recent.sum()
    observed_center=float(np.linalg.norm(c0@xy-c1@xy))
    rng=np.random.default_rng(int(seed))
    sim0=rng.multinomial(int(earlier.sum()),q,size=N_NULL)
    sim1=rng.multinomial(int(recent.sum()),q,size=N_NULL)
    M=np.zeros((k,len(q)))
    M[geo35,np.arange(len(q))]=1.
    a=sim0@M.T/int(earlier.sum())
    b=sim1@M.T/int(recent.sum())
    null_tv=np.abs(a-b).sum(axis=1)*.5
    null_center=np.linalg.norm((sim0/int(earlier.sum())-sim1/int(recent.sum()))@xy,axis=1)
    # The quantities are percentiles under the no-spatial-change model.
    # They are NOT calibrated probabilities of future crime/regime change.
    ptv=float((np.count_nonzero(null_tv<=observed_tv)+1)/(N_NULL+1))
    pcenter=float((np.count_nonzero(null_center<=observed_center)+1)/(N_NULL+1))
    return {
        "past_tv":observed_tv,
        "past_centroid_shift_km":observed_center,
        "null_tv_mean":float(null_tv.mean()),
        "null_centroid_mean":float(null_center.mean()),
        "past_tv_null_percentile":ptv,
        "past_centroid_null_percentile":pcenter,
        "past_tv_above_null95":bool(observed_tv>np.quantile(null_tv,.95)),
        "past_centroid_above_null95":bool(observed_center>np.quantile(null_center,.95)),
        "past_city_cvli_60d_older":int(earlier.sum()),
        "past_city_cvli_60d_recent":int(recent.sum())
    }
def issue_predictions(x,dates,xy,geo35,graph,year,month):
    day=pd.Timestamp(year=year,month=month,day=1)
    ids=np.where(dates==day)[0]
    assert len(ids)==1
    t=int(ids[0])
    assert t>=365 and dates[t+FUTURE_GAP+FUTURE_DAYS-1]<=pd.Timestamp("2026-08-31")
    # Any experiment that changes x after issue t should produce identical
    # feature vectors and all candidate distributions.
    state=past_shift_evidence(x,t,xy,geo35,
                               seed=SEED+year*100+month)
    pred=forecasts(x,t,xy,graph)
    selected={
        "long365":pred["long365"],
        "diffuse":pred["spatial_diffuse_g0.15"],
        "drift":pred["spatial_drift_g0.15"],
        "reverse_drift":pred["reverse_drift_g0.15"]}
    for name,p in selected.items():
        assert (p>0).all() and abs(p.sum()-1)<1e-10,name
    return t,state,selected
def candidates():
    """Small, predeclared and interpretable policy family, no black box."""
    names=[
        ("long365","long365","none",0.,0.),
        ("drift","drift","fixed",1.,0.),
        ("diffuse","diffuse","fixed",1.,0.),
        ("reverse","reverse_drift","fixed",1.,0.)]
    for route in ("drift","diffuse","reverse_drift"):
        for strength in (.25,.5,.75):
            names.append((f"fixed_{route}_{strength:.2f}",route,
                          "fixed",strength,0.))
        for feature in ("past_tv_null_percentile",
                        "past_centroid_null_percentile"):
            for pivot in (.7,.9):
                # Gate never goes fully to the volatile method: max 0.75.
                names.append((f"adaptive_{route}_{feature}_{pivot:.1f}",
                              route,feature,.75,pivot))
    return names
def weight(state,policy):
    name,route,mode,maxw,pivot=policy
    if mode=="none":return 0.
    if mode=="fixed":return float(maxw)
    return float(maxw*expit(12*(state[mode]-pivot)))
def pooled_forecast(state,preds,policy):
    name,route,mode,maxw,pivot=policy
    w=weight(state,policy)
    p=(1-w)*preds["long365"]+w*preds[route]
    return normalize(p),w
def build_issues(x,dates,xy,geo35,graph):
    rows=[];data={}
    for year,months in PERIODS.items():
        for month in months:
            t,state,pred=issue_predictions(x,dates,xy,geo35,graph,year,month)
            future=x[:,t+FUTURE_GAP:t+FUTURE_GAP+FUTURE_DAYS].sum(axis=1)
            assert future.sum()>0
            code=(int(year),int(month))
            data[code]=(state,pred,future)
            rows.append({"year":year,"month":month,
               "future_city_cvli_60d":int(future.sum()),**state})
            print("ISSUE_PREPARED",year,month,flush=True)
    frame=pd.DataFrame(rows)
    return data,frame
def evaluate(data,policies):
    rows=[]
    for (year,month),(state,preds,future) in data.items():
        for policy in policies:
            p,w=pooled_forecast(state,preds,policy)
            rows.append({"year":year,"month":month,
                 "method":policy[0],"route":policy[1],"mode":policy[2],
                 "weight":w,"negloglik_per_cvli":loss(future,p),
                 "true_future_cvli":int(future.sum())})
    return pd.DataFrame(rows)
def choose_policies(df,policies):
    train=df[df.year.isin(TRAIN_YEARS)]
    summary=train.groupby("method",as_index=False).agg(
       train_nll=("negloglik_per_cvli","mean"),
       n_cutoffs=("month","count"),
       mean_mixing_weight=("weight","mean"))
    assert summary.n_cutoffs.eq(14).all()
    name_to_policy={p[0]:p for p in policies}
    # Candidate selection only uses TRAIN years; later periods are untouched.
    winner=summary.sort_values(["train_nll","mean_mixing_weight"],
                              ascending=[True,True]).iloc[0]["method"]
    # Diagnostics: best *adaptive* rule and simple fixed reference.
    adaptive=summary[summary.method.str.startswith("adaptive_")]
    best_adaptive=adaptive.sort_values("train_nll").iloc[0]["method"]
    fixed=summary[(summary.method.str.startswith("fixed_")) &
                  (~summary.method.str.startswith("fixed_reverse"))]
    best_fixed=fixed.sort_values("train_nll").iloc[0]["method"]
    chosen=["long365","drift","diffuse","reverse",
            best_fixed,best_adaptive,winner]
    chosen=list(dict.fromkeys(chosen))
    return summary,name_to_policy,winner,best_adaptive,best_fixed,chosen
def present(df,chosen):
    for year in (2023,2024,2025,2026):
        subset=df[(df.year==year)&(df.method.isin(chosen))]
        table=subset.groupby("method",as_index=False).agg(
            n=("month","count"),
            nll=("negloglik_per_cvli","mean"),
            average_gate_weight=("weight","mean"))
        print("YEAR",year,flush=True)
        print(table.sort_values("nll").round(4).to_string(index=False),flush=True)
def main():
    x,dates,xy=load_data()
    parts,_=spatial_partitions(xy)
    graph=simple_geo_matrix(xy)
    policies=candidates()
    data,features=build_issues(x,dates,xy,parts[35],graph)
    allscores=evaluate(data,policies)
    train_summary,policy_map,winner,adaptive,fixed,chosen=choose_policies(allscores,policies)
    allscores.to_csv(HERE/"spatial_gate_all_policy_issues.csv",index=False)
    features.to_csv(HERE/"spatial_gate_past_state_features.csv",index=False)
    train_summary.to_csv(HERE/"spatial_gate_2023_2024_selection.csv",index=False)
    selected=allscores[allscores.method.isin(chosen)].copy()
    selected.to_csv(HERE/"spatial_gate_locked_2025_2026_results.csv",index=False)
    chosen_summary=selected.groupby(["year","method"],as_index=False).agg(
        cutoffs=("month","count"),mean_nll=("negloglik_per_cvli","mean"),
        mean_gate_weight=("weight","mean"))
    chosen_summary.to_csv(HERE/"spatial_gate_locked_summary.csv",index=False)
    # Gain relative to the unchanging 365d reference, by corresponding issue.
    baseline=selected[selected.method=="long365"].set_index(["year","month"])
    selected["gain_vs_long365"]=selected.apply(lambda z:
      baseline.loc[(int(z.year),int(z.month)),"negloglik_per_cvli"] -
      z.negloglik_per_cvli,axis=1)
    selected.to_csv(HERE/"spatial_gate_by_issue_gain.csv",index=False)
    print("===LOCKED TRAIN CHOICE===",winner,"ADAPTIVE",adaptive,"FIXED",fixed,flush=True)
    present(selected,chosen)
    print("===GATE PAST EVIDENCE BY YEAR===",flush=True)
    print(features.groupby("year").agg(
       n=("month","count"),
       tv_prior_mean=("past_tv_null_percentile","mean"),
       center_prior_mean=("past_centroid_null_percentile","mean"),
       tv_above95=("past_tv_above_null95","sum"),
       center_above95=("past_centroid_above_null95","sum")).round(3).to_string(),flush=True)
    protocol={
       "run_date":"2026-10-24",
       "mission":"Learn from past-state spatial reorganization whether to trust longterm persistence, diffusion or direction",
       "base_dataset":"corrected 121-bairro CVLI tensor, hash checked by run_pooling",
       "source_model":"spatial_redistribution_forecast, normalized conditional city totals, no ST-GAT",
       "selection_period":[2023,2024],
       "retrospective_later_periods":[2025,2026],
       "2026_months":[2,3,4,5,6],
       "future_window":"t+30..t+89 (never a feature)",
       "state_features":"observed changes between t-120..-61 and t-60..-1 relative to Monte Carlo fixed-geography null from t-365..-121",
       "null_repeats":N_NULL,
       "policy":"convex blend of long365 and one spatial alternative, weight from prior-state feature percentile",
       "selected_best_overall":winner,
       "best_adaptive":adaptive,
       "best_fixed":fixed,
       "target_metric":"negative log-likelihood per future CVLI; lower better",
       "controls":["stationary 365d","fixed mixtures","reversed drift"],
       "important_limitations":["all prior research has explored 2025 and 2026 before this run",
         "cutoffs and 60d future windows overlap; dependent evaluations",
         "simulation null assumes fixed geography and overlooks seasonal movement",
         "only 14 training cutoffs, extensive policy search may overfit",
         "relative spatial shares do not predict citywide crime count",
         "geospatial distribution of recorded CVLI cannot establish offender migration"],
       "no_commit":True,"no_push":True,"no_deploy":True,"production_modified":False}
    (HERE/"spatial_gate_protocol.json").write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding="utf-8")
    print("SPATIAL_STATE_GATE_COMPLETE",flush=True)
if __name__=="__main__":
    main()
