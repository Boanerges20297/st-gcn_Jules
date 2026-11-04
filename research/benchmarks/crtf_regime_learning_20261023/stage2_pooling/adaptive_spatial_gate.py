"""CRTF adaptive spatial-state gate, isolated research experiment.
QUESTION: Does a measure of PRE-ISSUE geographic instability tell us when
to trust long-term CVLI distribution vs anticipated directional redistribution?
We predict WHERE the next 60d of CVLI occurs, conditional on total,
not citywide death counts and NOT offender movement.
Fixed preregistered gate: sigmoid(intercept + slope * standardized historical
share total variation), slope >= 0. Compare with a static learned mixture.
No 2025/26 outcomes tune gate; 2023->2024 backtest then 2023-24->2025 and
2026 stress. No commit/push/deploy or operational modification.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from spatial_redistribution_forecast import (
    HERE as ROOT, load_data, simple_geo_matrix, forecasts, normalize, loss,
)
HERE = Path(__file__).resolve().parent / "adaptive_spatial_gate"
MODELS = {
    "drift": "spatial_drift_g0.15",
    "diffusion": "spatial_diffuse_g0.15",
    "reverse_direction_control": "reverse_drift_g0.15",
}
TRAIN_2023 = [(2023,m) for m in range(4,11)]
VALID_2024 = [(2024,m) for m in range(4,11)]
TEST_2025 = [(2025,m) for m in range(4,11)]
STRESS_2026 = [(2026,m) for m in range(2,7)]
RIDGE_SLOPE = 0.01
RANDOM_SEED = 262024
def historical_instability(x, t):
    """Only t-120 through t-1 are read, never current/future CVLI."""
    old=x[:,t-120:t-30].sum(axis=1)
    new=x[:,t-30:t].sum(axis=1)
    p_old=normalize(old+0.5)
    p_new=normalize(new+0.5)
    return float(0.5*np.abs(p_old-p_new).sum())
def prepare():
    x,dates,xy=load_data()
    by_date={str(day.date()):i for i,day in enumerate(dates)}
    W=simple_geo_matrix(xy)
    output=[]
    all_dates=TRAIN_2023+VALID_2024+TEST_2025+STRESS_2026
    for yr,mo in all_dates:
        at=f"{yr}-{mo:02d}-01"
        t=by_date[at]
        assert t>=365 and t+89<len(dates)
        if yr==2026:
            assert dates[t+89]<=pd.Timestamp("2026-08-31")
        h=x[:,t+30:t+90].sum(axis=1).astype(float)
        assert h.sum()>0
        p=forecasts(x,t,xy,W)
        p_long=p["long365"]
        assert np.isclose(p_long.sum(),1)
        choices={name:p[key] for name,key in MODELS.items()}
        feature=historical_instability(x,t)
        output.append({"year":yr,"month":mo,"cutoff":at,
          "hist_instability_tv":feature,"future_city_cvli":int(h.sum()),
          "future_counts":h,"long":p_long,"choices":choices})
    return output
def normalize_feature(train):
    mu=float(np.mean([a["hist_instability_tv"] for a in train]))
    sd=float(np.std([a["hist_instability_tv"] for a in train]))
    return mu,max(sd,0.02)
def fit(train,method,variant):
    assert variant in ("static","adaptive")
    center,scale=normalize_feature(train)
    def objective(v):
        intercept=float(v[0])
        slope=float(v[1]) if variant=="adaptive" else 0.
        objective=0.
        for item in train:
            z=(item["hist_instability_tv"]-center)/scale
            w=float(expit(intercept+slope*z))
            q=(1-w)*item["long"]+w*item["choices"][method]
            objective+=loss(item["future_counts"],q)
        objective/=len(train)
        return objective + RIDGE_SLOPE*slope*slope
    if variant=="static":
        result=minimize(objective,x0=[-2.],method="L-BFGS-B",
                        bounds=[(-7.,7.)],options={"maxiter":300})
    else:
        result=minimize(objective,x0=[-2.,.4],method="L-BFGS-B",
                        bounds=[(-7.,7.),(0.,4.)],options={"maxiter":300})
    assert result.success,result.message
    return {"variant":variant,"method":method,"intercept":float(result.x[0]),
      "slope":float(result.x[1]) if variant=="adaptive" else 0.,
      "feature_mean_train":center,"feature_std_train":scale,
      "mean_training_loss":float(objective(result.x)),
      "n_training_issuances":len(train),"fit_success":True}
def predict(item,fitted):
    z=(item["hist_instability_tv"]-fitted["feature_mean_train"])/fitted["feature_std_train"]
    w=float(expit(fitted["intercept"]+fitted["slope"]*z))
    p=(1-w)*item["long"]+w*item["choices"][fitted["method"]]
    assert np.isclose(p.sum(),1) and np.all(p>0)
    return p,w
def results_for(test,models,split):
    rows=[]
    for item in test:
        counts=item["future_counts"]
        original=item["long"]
        ref_nll=loss(counts,original)
        rows.append({
          "split":split,"year":item["year"],"month":item["month"],
          "method":"long365","variant":"baseline","nll":ref_nll,
          "gain_over_long365":0.,"weight_on_dynamic":0.,
          "hist_instability_tv":item["hist_instability_tv"],
          "future_cvli":item["future_city_cvli"]})
        for trained in models:
            q,w=predict(item,trained)
            score=loss(counts,q)
            rows.append({
              "split":split,"year":item["year"],"month":item["month"],
              "method":trained["method"],"variant":trained["variant"],
              "nll":score,"gain_over_long365":ref_nll-score,
              "weight_on_dynamic":w,
              "hist_instability_tv":item["hist_instability_tv"],
              "future_cvli":item["future_city_cvli"]})
    return pd.DataFrame(rows)
def block_summary(frame):
    rng=np.random.default_rng(RANDOM_SEED)
    output=[]
    for (split,method,variant),grp in frame.groupby(["split","method","variant"]):
        ordered=grp.sort_values(["year","month"])
        dif=ordered.gain_over_long365.to_numpy()
        resamples=rng.choice(dif,size=(20000,len(dif)),replace=True).mean(axis=1)
        lb,ub=np.quantile(resamples,[.025,.975])
        output.append({"split":split,"method":method,"variant":variant,
          "n_issues":len(ordered),
          "mean_nll":float(ordered.nll.mean()),
          "mean_nll_gain_vs_long365":float(dif.mean()),
          "n_issues_better_than_long365":int(np.sum(dif>0)),
          "mean_weight_on_dynamic":float(ordered.weight_on_dynamic.mean()),
          "weight_std":float(ordered.weight_on_dynamic.std()),
          "exploratory_block_CI_low":float(lb),
          "exploratory_block_CI_high":float(ub)})
    return pd.DataFrame(output)
def main():
    cases=prepare()
    years={year:[item for item in cases if item["year"]==year]
            for year in (2023,2024,2025,2026)}
    pretrain=years[2023]
    train=years[2023]+years[2024]
    configs=[(method,variant) for method in MODELS for variant in ("static","adaptive")]
    short=[fit(pretrain,*config) for config in configs]
    final=[fit(train,*config) for config in configs]
    assert all(a["n_training_issuances"]==14 for a in final)
    assert all(a["n_training_issuances"]==7 for a in short)
    combined=pd.concat([
        results_for(years[2024],short,"2024_backtest_fit2023"),
        results_for(years[2025],final,"2025_test_fit2023_2024"),
        results_for(years[2026],final,"2026_stress_fit2023_2024")
    ],ignore_index=True)
    summary=block_summary(combined)
    HERE.mkdir(parents=True,exist_ok=True)
    combined.to_csv(HERE/"monthly_gate_comparison.csv",index=False)
    summary.to_csv(HERE/"gate_summary.csv",index=False)
    metadata={
      "date":"2026-10-24",
      "task":"predict spatial CVLI allocation, not count or offender movement",
      "tensor":"corrected_cvli_rebuilt_20261022",
      "city_future_counts":"only in scoring target, never used as model features",
      "feature":"TV(recent30 share versus previous90 share), fully historic at issue",
      "gate":"sigmoid(a+b*(historic_instability - train_mean)/train_std)",
      "adaptive_slope_constraint":"b >= 0 (higher prior instability cannot directly reduce dynamic weight)",
      "baseline":"long365 365-day historic shares",
      "dynamic_methods":MODELS,
      "alternatives":"static learned mixing coefficient vs adaptive gate, plus reversed-direction placebo",
      "ridge_slope":RIDGE_SLOPE,
      "training_2024_backtest":"fit on 2023 only",
      "training_for_2025_2026":"fit on 2023+2024 only, never 2025 or 2026",
      "data_as_of":"2026-08-31; do not use Sep2026 coverage-divergent data",
      "month_overlap":"60-day truth windows at monthly issues overlap; exploratory CIs are NOT independent-event significance tests",
      "not_completely_untouched_holdouts":"2025 and 2026 have already been explored in CRTF, no confirmatory claims",
      "models_2023_only":short,"models_2023_2024":final,
      "no_git_commit":True,"no_push":True,"no_deploy":True}
    (HERE/"gate_protocol_and_fits.json").write_text(
      json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf8")
    print("===TRAINED_GATE_COEFFICIENTS__2023+2024===",flush=True)
    print(pd.DataFrame(final)[["method","variant","intercept","slope","mean_training_loss"]].
        round(4).to_string(index=False),flush=True)
    print("===SCORES_BY_FUTURE_YEAR (LOWER NLL BETTER)===",flush=True)
    print(summary[["split","method","variant","mean_nll",
          "mean_nll_gain_vs_long365","n_issues_better_than_long365",
          "mean_weight_on_dynamic","exploratory_block_CI_low",
          "exploratory_block_CI_high"]].round(4).to_string(index=False),flush=True)
    print("GATE_EXPERIMENT_COMPLETE",flush=True)
if __name__=="__main__":
    main()
