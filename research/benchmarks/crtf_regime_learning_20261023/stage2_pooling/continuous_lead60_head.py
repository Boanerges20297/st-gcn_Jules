"""CRTF experimental continuous change head on frozen ST-GAT fold outputs.
Predict a continuous *future 60-day city-normalized local share deviation*
using features known at issue time t. Model fitted on 2023+2024 only;
2024 acts as hyperparameter validation after fit on 2023, 2025 as later
retrospective evaluation. Strong baselines include no-change and recency
momentum. Never train against 61-day persistence as a hard target here:
too few independent events (15 neighborhood-year-direction cases).
This research-only head neither replaces nor modifies ST-GAT weights.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error,mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
BENCH=ROOT/"research/benchmarks"
sys.path.insert(0,str(BENCH))
import crtf_rupture_lead30_20261023 as ex
METHODS=("momentum","neural_surprise","ridge_head","momentum_head")
ALPHAS=(.1,1.,10.,100.,1000.)
def features_and_target():
    full=ex.engine.load(ex.SRC)
    x=np.asarray(full["node_features"][:,:,0],dtype=float)
    dates=pd.DatetimeIndex(full["dates"])
    index={str(date.date()):j for j,date in enumerate(dates)}
    X=[];Y=[];years=[];labels=[];reference=[]
    for yr in (2023,2024,2025):
        model,poisson=ex.checked_load(yr,ex.HASH)
        for month in (4,5,6,7,8,9,10):
            issue=f"{yr}-{month:02d}-01";t=index[issue]
            previous=str((pd.Timestamp(issue)-pd.DateOffset(years=1)).date())
            past=index[previous]
            pool=np.asarray(ex.engine.rolling_indices(full,t,60),dtype=int)
            scores=ex.score_methods(full,t,pool,model,poisson)
            h120=x[:,t-120:t].sum(axis=1)
            h60=x[:,t-60:t].sum(axis=1)
            h30=x[:,t-30:t].sum(axis=1)
            h_prevyr30=x[:,past-30:past].sum(axis=1)
            f1=x[:,t+30:t+60].sum(axis=1)
            f2=x[:,t+60:t+90].sum(axis=1)
            def share(arr):
                return (arr+.5)/(arr.sum()+.5*121)
            target=np.log(share(f1+f2)/share(h120))
            assert np.isfinite(target).all()
            rolling=np.stack([x[:,t+u-29:t+u+1].sum(axis=1)
                              for u in range(30,91)],axis=1)
            change=(rolling+.5)/(rolling.sum(axis=0)+.5*121)/share(h120)[:,None]-1
            gate=(f1>=2)&(f2>=2)
            yes_up=gate&np.all(change>=.2,axis=1)
            yes_down=gate&np.all(change<=-.2,axis=1)
            def percentile(arr):
                return pd.Series(arr).rank(pct=True).to_numpy()
            fmat=np.column_stack((
                np.log1p(h120[pool]),np.log1p(h60[pool]),
                np.log1p(h30[pool]),np.log1p(h_prevyr30[pool]),
                np.asarray(scores["share_momentum_30_vs_90"]),
                np.log(share(h30)[pool]/share(h_prevyr30)[pool]),
                percentile(scores["stgat_raw"]),
                percentile(scores["stgat_operational"]),
                percentile(scores["poisson"]),
                np.asarray(scores["stgat_surprise_vs_120"]),
                np.asarray(scores["operational_surprise_vs_120"])
            ))
            assert fmat.shape==(60,11) and np.isfinite(fmat).all()
            X.extend(fmat);Y.extend(np.clip(target[pool],-3,3))
            years.extend([yr]*60)
            labels.extend(np.select((yes_up[pool],yes_down[pool]),(1,-1),0))
            reference.extend(np.asarray(scores["share_momentum_30_vs_90"]))
        print("FEATURE_EXTRACTION_YEAR",yr,"COMPLETE",flush=True)
    return np.asarray(X),np.asarray(Y),np.asarray(years),np.asarray(labels),np.asarray(reference)
def metric(y,p):
    corr=float(spearmanr(y,p).statistic) if len(np.unique(p))>1 else float("nan")
    return {"mae":float(mean_absolute_error(y,p)),
            "rmse":float(np.sqrt(mean_squared_error(y,p))),
            "spearman":corr}
def grid_fit(X,y,year,cols):
    grid=[]
    for alpha in ALPHAS:
        model=make_pipeline(StandardScaler(),Ridge(alpha=alpha))
        train=year==2023;valid=year==2024
        model.fit(X[train][:,cols],y[train])
        score=metric(y[valid],model.predict(X[valid][:,cols]))
        grid.append({"alpha":alpha,**score})
    frame=pd.DataFrame(grid)
    best=float(frame.sort_values(["mae","rmse"]).iloc[0]["alpha"])
    final=make_pipeline(StandardScaler(),Ridge(alpha=best))
    final.fit(X[year<2025][:,cols],y[year<2025])
    return final,best,frame
def main():
    X,y,year,hard,momentum=features_and_target()
    assert X.shape==(1260,11) and len(year)==len(y)==len(hard)
    assert int(np.sum(hard!=0))==16
    model,alpha,grid=grid_fit(X,y,year,list(range(11)))
    simple,simple_alpha,baseline_grid=grid_fit(X,y,year,[4])
    test=year==2025
    predictions={
      "no_change":np.zeros(np.sum(test)),
      "raw_momentum":np.clip(momentum[test],-3,3),
      "calibrated_momentum":simple.predict(X[test][:,[4]]),
      "frozen_stgat_plus_head":model.predict(X[test])
    }
    scores=pd.DataFrame([{"method":k,**metric(y[test],p)}
                         for k,p in predictions.items()])
    scores.to_csv(HERE/"continuous_lead60_2025_metrics.csv",index=False)
    columns=[]
    for method,values in predictions.items():
        if method=="no_change":continue
        total=0
        for i in range(7):
            lo=i*60;hi=lo+60
            signal=values[lo:hi];truth=hard[test][lo:hi]
            for sign in (1,-1):
                rank=np.argsort(-sign*signal,kind="stable")[:10]
                total+=int(np.sum(truth[rank]==sign))
        columns.append({"method":method,"all_directional_top10_hits":total,
                        "total_directional_top10_slots":140,
                        "total_2025_positive_cases":int(np.sum(hard[test]!=0))})
    hits=pd.DataFrame(columns)
    hits.to_csv(HERE/"continuous_lead60_2025_top10.csv",index=False)
    # Scientifically essential ablation: test whether improvements come
    # from the neural network or merely from historical CVLI covariates.
    configs={
        "historical_only":list(range(6)),
        "history_plus_poisson":list(range(6))+[8],
        "history_plus_stgat":list(range(6))+[6,9],
        "stgat_only":[6,9],
        "all_inputs":list(range(11))
    }
    ablations=[]
    ablation_predictions={}
    for name,cols in configs.items():
        head,tuned_alpha,_=grid_fit(X,y,year,cols)
        pred=head.predict(X[test][:,cols])
        ablation_predictions[name]=pred
        hits_total=0
        for i in range(7):
            lo=i*60;hi=lo+60
            truth=hard[test][lo:hi]
            for sign in (1,-1):
                order=np.argsort(-sign*pred[lo:hi],kind="stable")[:10]
                hits_total+=int(np.sum(truth[order]==sign))
        ablations.append({"model":name,"alpha":tuned_alpha,
                          **metric(y[test],pred),
                          "directional_top10_hits_2025":hits_total,
                          "positives_2025":int(np.sum(hard[test]!=0)),
                          "top10_issued_slots":140})
    ablation_summary=pd.DataFrame(ablations)
    ablation_summary.to_csv(HERE/"continuous_lead60_2025_ablation.csv",index=False)
    # Block by monthly issuance (60 linked territories per month).
    # Monthly issuance windows overlap; even this CI is exploratory and
    # may understate uncertainty, not a p-value for true episodes.
    local_y=y[test]
    history=ablation_predictions["historical_only"]
    all_model=ablation_predictions["all_inputs"]
    block_rows=[]
    for j,issue_month in enumerate((4,5,6,7,8,9,10)):
        lo=j*60;hi=lo+60
        hist_err=float(np.mean(np.abs(local_y[lo:hi]-history[lo:hi])))
        all_err=float(np.mean(np.abs(local_y[lo:hi]-all_model[lo:hi])))
        block_rows.append({"year":2025,"month":issue_month,
                           "historical_only_mae":hist_err,
                           "all_features_mae":all_err,
                           "mae_improvement_from_neural_and_poisson":hist_err-all_err})
    by_issue=pd.DataFrame(block_rows)
    by_issue.to_csv(HERE/"continuous_lead60_2025_error_by_month.csv",index=False)
    rng=np.random.default_rng(261023)
    differences=by_issue.mae_improvement_from_neural_and_poisson.to_numpy()
    # The uncertainty interval is 7 monthly *issuances*, NOT 420 iid
    # neighborhood observations.
    draws=rng.choice(differences,size=(20000,7),replace=True).mean(axis=1)
    low,high=np.quantile(draws,[.025,.975])
    print("2025_ADDITIONAL_INPUTS_DELTA_MAE",round(float(np.mean(differences)),6),
          "MONTH_BLOCK_BOOTSTRAP_CI",round(float(low),6),round(float(high),6))
    print("2025_NEURAL_ABLATION_EXPERIMENT")
    print(ablation_summary.to_string(index=False))
    metadata={
        "task":"continuous 60d future deviation after a 30d lead buffer",
        "holdout_year":2025,
        "train_years":[2023,2024],
        "regression_hyperparam_selected_on_year":2024,
        "final_training_data":"2023+2024",
        "data":ex.HASH,
        "STGAT_weights_frozen":True,
        "model_score_provenance":"out-of-time fold ST-GAT scratch checkpoints; fixed Poisson",
        "features":"ONLY past history and frozen model scores as of issue date",
        "future_target":"log of future 60d share vs prior 120d territorial share, clipped +/-3",
        "hard_target_only_for_diagnostic":"20 percent with 61 consecutive future 30d windows and >=2 CVLI in each 30d confirmation window",
        "historical_years_explored":"2025 is not pristine holdout for the overall CRTF research program",
        "training_model":"ridge regression head; no full STGAT retrain",
        "alpha_selected":alpha,
        "simple_baseline_alpha":simple_alpha,
        "n_rows":len(y),"holdout_rows":int(test.sum()),
        "holdout_hard_episodes":int(np.sum(hard[test]!=0)),
        "do_not_operationalize":True,
        "no_git_commit_or_push":True
    }
    (HERE/"continuous_lead60_metadata.json").write_text(
        json.dumps(metadata,indent=2,ensure_ascii=False),encoding="utf8")
    print("2024_AUX_HEAD_VALIDATION")
    print(grid.to_string(index=False))
    print("2025_FUTURE_DEVIATION_METRICS")
    print(scores.to_string(index=False))
    print("2025_OPERATIONAL_HARD_EVENT_TOP10")
    print(hits.to_string(index=False))
    print("REGRESSION_HEAD_EXPLORATORY_COMPLETE")
if __name__=="__main__":main()
