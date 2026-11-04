"""CRTF: where does the geography of CVLI risk shift?
Predict WHICH territories receive the next CVLIs, conditional on the
realized city total. Models output spatial probability distributions
summing to 1; they do NOT predict crime counts or offender movements.
Method families: long-term persistence, recent local rates, relative share
acceleration, spatial diffusion, and extrapolated drift direction.
All information used in prediction predates the issue cutoff t.
Tune on 2023-2024 only, evaluate on retrospective 2025. This is
exploratory because CRTF research previously inspected 2025.
No operational modifications, no commit or push.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import rel_entr
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run_pooling import load_data,spatial_partitions,reduce_counts
ISSUES=[(year,month) for year in (2023,2024,2025)
        for month in (4,5,6,7,8,9,10)]
EVAL_YEAR=2025
PAST0=365
FUTURE_START=30
FUTURE_END=90
ALPHAS=(20.,80.)
BETAS=(0.25,0.65,1.0)
DIFUSION=(.15,.35)
DRIFT=(.15,.35)
def normalize(raw):
    z=np.asarray(raw,dtype=float)
    z=np.maximum(z,1e-12)
    return z/z.sum()
def simple_geo_matrix(xy,direction=None):
    """Column-stochastic neighbor flow, not a learned transport of offenders."""
    n=len(xy)
    d=xy[:,None,:]-xy[None,:,:] # dest j, source i: xy[dest]-xy[src]
    distance=np.linalg.norm(d,axis=2)
    W=np.zeros((n,n),dtype=float)
    for source in range(n):
        order=np.argsort(distance[:,source],kind="stable")[1:8]
        source_offsets=d[order,source]
        lengths=distance[order,source]
        weight=np.exp(-lengths/2.)
        if direction is not None:
            unit=np.asarray(direction,dtype=float)
            mag=np.linalg.norm(unit)
            if mag>.01:
                # positive direction increases flow toward neighbors in
                # the direction of the RECENT historical centroid movement.
                weight*=np.exp(2.0*(source_offsets@unit)/(np.maximum(lengths,1e-10)*mag))
        weight/=weight.sum()
        W[order,source]=weight
    assert np.allclose(W.sum(axis=0),1)
    return W
def forecasts(x,t,xy,Wneutral):
    n=len(xy)
    assert t>=365
    long=x[:,t-365:t].sum(axis=1)
    h120=x[:,t-120:t].sum(axis=1)
    old90=x[:,t-120:t-30].sum(axis=1)
    recent30=x[:,t-30:t].sum(axis=1)
    prior=normalize(long+.5)
    choices={"long365":prior}
    for alpha in ALPHAS:
        p120=normalize(h120+alpha*prior)
        p30=normalize(recent30+alpha*prior)
        tag=f"a{int(alpha)}"
        choices[f"persist120_{tag}"]=p120
        choices[f"recent30_{tag}"]=p30
        # Deliberately distinct models of where the risk goes.
        z=np.log(np.maximum(p30,1e-10)/np.maximum(p120,1e-10))
        for beta in BETAS:
            momentum=normalize(p120*np.exp(np.clip(beta*z,-3,3)))
            key=f"momentum_{tag}_b{beta:.2f}"
            choices[key]=momentum
            if alpha==80 and beta==.65:
                direction=p30@xy - normalize(old90+alpha*prior)@xy
                Wforward=simple_geo_matrix(xy,direction)
                Wbackward=simple_geo_matrix(xy,-direction)
                for gamma in DIFUSION:
                    choices[f"spatial_diffuse_g{gamma:.2f}"]=normalize(
                        (1-gamma)*momentum+gamma*Wneutral@momentum)
                for gamma in DRIFT:
                    choices[f"spatial_drift_g{gamma:.2f}"]=normalize(
                        (1-gamma)*momentum+gamma*Wforward@momentum)
                    # Falsification control: identical method but
                    # reversed observed motion vector.
                    choices[f"reverse_drift_g{gamma:.2f}"]=normalize(
                        (1-gamma)*momentum+gamma*Wbackward@momentum)
    return choices
def loss(future,p):
    future=np.asarray(future,dtype=float)
    p=normalize(p)
    return float(-np.sum(future*np.log(p))/future.sum())
def main():
    x,dates,xy=load_data()
    idate={str(day.date()):i for i,day in enumerate(dates)}
    graph= simple_geo_matrix(xy)
    groups,_=spatial_partitions(xy)
    labels=groups[35]
    rows=[]
    truth_centers=[]
    for year,month in ISSUES:
        t=idate[f"{year}-{month:02d}-01"]
        truth=x[:,t+FUTURE_START:t+FUTURE_END].sum(axis=1)
        assert truth.sum()>0
        obs=normalize(truth)
        pred=forecasts(x,t,xy,graph)
        for name,p in pred.items():
            # Metrics are conditional on the future total, so any
            # differences come from geographic allocation alone.
            ll=loss(truth,p)
            geo_counts=np.bincount(labels,weights=truth,minlength=35)
            geo_p=np.bincount(labels,weights=p,minlength=35)
            ll35=loss(geo_counts,geo_p)
            mae=float(.5*np.abs(p-obs).sum())
            center=float(np.linalg.norm(p@xy-obs@xy))
            rows.append({
              "year":year,"month":month,"method":name,
              "future_city_cvli":int(truth.sum()),
              "negloglik_per_cvli":ll,
              "nll_geo35":ll35,
              "total_variation_from_future":mae,
              "centroid_forecast_error_km":center})
        print("SPATIAL_FORECAST_ISSUE",year,month,flush=True)
    table=pd.DataFrame(rows)
    table.to_csv(HERE/"spatial_redistribution_all_candidates.csv",index=False)
    train=table[table.year<=2024]
    test=table[table.year==EVAL_YEAR]
    # We cannot tune against future test-year observations.
    grid=train.groupby("method",as_index=False).agg(
        mean_nll=("negloglik_per_cvli","mean"),
        mean_nll_geo35=("nll_geo35","mean"),
        mean_tv=("total_variation_from_future","mean"),
        mean_centroid_error_km=("centroid_forecast_error_km","mean"))
    def family(name):
        if name=="long365":return "longterm"
        if name.startswith("persist120"):return "persistence"
        if name.startswith("recent30"):return "recent"
        if name.startswith("momentum"):return "momentum"
        if name.startswith("spatial_diffuse"):return "diffusion"
        if name.startswith("spatial_drift"):return "drift"
        if name.startswith("reverse_drift"):return "reverse_direction_control"
        raise ValueError(name)
    grid["family"]=grid.method.map(family)
    grid.to_csv(HERE/"spatial_redistribution_2023_2024_validation_grid.csv",index=False)
    winners=grid.sort_values(["mean_nll","mean_nll_geo35"],ascending=True).groupby(
        "family",sort=False).head(1)
    chosen=winners.method.tolist()
    # Also preserve a literal single best among all methods.
    chosen_all=str(grid.sort_values("mean_nll").iloc[0].method)
    if chosen_all not in chosen:chosen.append(chosen_all)
    result=test[test.method.isin(chosen)].merge(winners,on="method",suffixes=("","_train"),
                                               how="left")
    summary=result.groupby(["method","family"],as_index=False).agg(
        issues=("month","count"),
        mean_nll=("negloglik_per_cvli","mean"),
        mean_nll_geo35=("nll_geo35","mean"),
        mean_tv=("total_variation_from_future","mean"),
        mean_centroid_error_km=("centroid_forecast_error_km","mean"))
    summary.to_csv(HERE/"spatial_redistribution_2025_family_comparison.csv",index=False)
    # Win/loss monthly against historical best *locked* reference.
    historical_name=winners[winners.family=="persistence"].iloc[0].method
    benchmark=test[test.method==historical_name].set_index("month")
    shift=table[(table.year==2025)&(table.method.isin(chosen))].copy()
    shift["delta_nll_vs_persist120"]=shift.apply(
        lambda r: float(benchmark.loc[r["month"]].negloglik_per_cvli
                        -r["negloglik_per_cvli"]),axis=1)
    shift.to_csv(HERE/"spatial_redistribution_2025_monthly_gains.csv",index=False)
    # Month-block bootstrap: overlapping issue windows mean not confirmatory.
    rng=np.random.default_rng(261023)
    ci=[]
    for name in chosen:
        errors=shift[shift.method==name].sort_values("month").delta_nll_vs_persist120.to_numpy()
        simulations=rng.choice(errors,size=(20000,len(errors)),replace=True).mean(axis=1)
        lo,hi=np.quantile(simulations,[.025,.975])
        ci.append({"method":name,"average_nll_gain_nats_per_cvli":float(errors.mean()),
                   "exploratory_bootstrap_p025":float(lo),
                   "exploratory_bootstrap_p975":float(hi),
                   "n_months":len(errors)})
    ci_frame=pd.DataFrame(ci)
    ci_frame.to_csv(HERE/"spatial_redistribution_2025_month_blocks_ci.csv",index=False)
    protocol={
      "task":"next-60d spatial allocation of CVLI conditioned on actual citywide total",
      "citywide_count_ignored":"all methods are normalized distributions, so city count trends do not drive geographic score",
      "issue_months":"April-October 2023/2024/2025",
      "history_features":"only t-365..t-1",
      "future_truth":"t+30..t+89, not a model feature",
      "tune_years":[2023,2024],"test_year":2025,
      "test_year_prior_exploration":"2025 not untouched in CRTF",
      "objective":"mean negative log likelihood per future CVLI, lower better",
      "spatial_aggregation":"35 centroid-neighborhood connected groups, fixed before evaluation",
      "negative_controls":["stationary spatial prior","reverse recent centroid displacement direction"],
      "stgat_in_this_trial":False,
      "displacement_interpretation":"geographic CVLI distribution shift only, not identifiable offender displacement",
      "no_new_commit":True,"no_push":True,"no_deploy":True,
      "trained_method_per_family":winners[["family","method","mean_nll"]].to_dict("records"),
      "chosen_best_overall_2023_2024":chosen_all}
    (HERE/"spatial_redistribution_protocol.json").write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding="utf-8")
    print("=== TRAINED FAMILY WINNERS 2023+2024 ===",flush=True)
    print(winners[["family","method","mean_nll","mean_tv","mean_centroid_error_km"]].round(3).to_string(index=False),flush=True)
    print("=== 2025 EVALUATION ===",flush=True)
    print(summary.round(3).to_string(index=False),flush=True)
    print("=== 2025 NLL GAINS OVER LOCKED PERSISTENCE ===",flush=True)
    print(ci_frame.round(4).to_string(index=False),flush=True)
    print("SPATIAL_REDISTRIBUTION_FORECAST_COMPLETE",flush=True)
if __name__=="__main__":
    main()
