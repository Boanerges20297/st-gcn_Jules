"""CRTF spatial-neighbor redistribution hypothesis, research-only.
Can neighbors' PRIOR share changes explain where the next 60d CVLI occurs
better than local recency or persistent 365d spatial shares?
Fixed, minimal 1-2 coefficient multinomial distribution, no ST-GAT retrain.
Optimize 2023 and 2023-24; test 2024, 2025 and partial 2026 with 30d
advance interval. Contiguity uses centroid proximity, not police flows.
Negative control: same size but randomly permuted neighbor signals.
NO future values used to construct features, no deployment or Git changes.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from spatial_redistribution_forecast import (
    load_data, simple_geo_matrix, forecasts, normalize, loss
)
HERE=Path(__file__).resolve().parent/"spatial_neighbor_learning"
VARIANTS={"local_only":(0,),
          "neighbors_only":(1,),
          "local_plus_neighbors":(0,1),
          "local_plus_shuffled_neighbors":(0,2)}
SEED=20261024
RIDGE=0.025
TRAIN_2023=[(2023,m) for m in range(4,11)]
VALID_2024=[(2024,m) for m in range(4,11)]
TEST_2025=[(2025,m) for m in range(4,11)]
STRESS_2026=[(2026,m) for m in range(2,7)]
def neighborhood_kernel(W):
    """Output is row-stochastic: each unit averages observed neighbor signals."""
    G=np.asarray(W+W.T,dtype=float).copy()
    np.fill_diagonal(G,0.)
    G=G/np.maximum(G.sum(axis=1,keepdims=True),1e-12)
    assert np.allclose(G.sum(axis=1),1.)
    return G
def features(x,t,W,shuffle_idx):
    assert t>=365
    historic=x[:,t-365:t].sum(axis=1)
    last120=x[:,t-120:t].sum(axis=1)
    last30=x[:,t-30:t].sum(axis=1)
    base=normalize(historic+.5)
    p120=normalize(last120+.5)
    p30=normalize(last30+.5)
    # Near neighbors can be gaining relative share even when focal node
    # has no local acceleration; this is candidate redistribution signal.
    local=np.log(p30/p120)
    local=np.clip((local-np.mean(local))/max(np.std(local),.1),-3,3)
    G=neighborhood_kernel(W)
    adjacent=G@local
    shuffled=G@local[shuffle_idx]
    features=np.column_stack([local,adjacent,shuffled])
    assert np.all(np.isfinite(features))
    assert np.isclose(base.sum(),1)
    return base,features
def prep():
    x,dates,xy=load_data()
    by_date={str(d.date()):i for i,d in enumerate(dates)}
    W=simple_geo_matrix(xy)
    shuffle_idx=np.random.default_rng(SEED).permutation(len(xy))
    all_issues=TRAIN_2023+VALID_2024+TEST_2025+STRESS_2026
    records=[]
    for yr,mo in all_issues:
        t=by_date[f"{yr}-{mo:02d}-01"]
        assert t+89<len(dates)
        if yr==2026:
            assert dates[t+89]<=pd.Timestamp("2026-08-31")
        future=x[:,t+30:t+90].sum(axis=1)
        base,ft=features(x,t,W,shuffle_idx)
        old=forecasts(x,t,xy,W)
        records.append({
            "year":yr,"month":mo,"future_counts":future,
            "base":base,"features":ft,
            "old_directional":old["spatial_drift_g0.15"],
            "old_diffusion":old["spatial_diffuse_g0.15"],
            "old_long365":old["long365"]})
    return records
def predict(item,fit,variant):
    coeff=np.asarray(fit["coefficients"])
    indexes=VARIANTS[variant]
    logits=np.log(np.maximum(item["base"],1e-12)) + item["features"][:,indexes]@coeff
    logits-=logsumexp(logits)
    result=np.exp(logits)
    assert np.all(result>0) and np.isclose(result.sum(),1)
    return result
def fit_model(train,variant):
    indexes=VARIANTS[variant]
    def objective(c):
        err=np.mean([loss(item["future_counts"],predict(item,{"coefficients":c},variant))
                     for item in train])
        return float(err + RIDGE*np.sum(np.asarray(c)**2))
    res=minimize(objective,np.zeros(len(indexes)),bounds=[(-2,2)]*len(indexes),
                 method="L-BFGS-B",options={"maxiter":400})
    assert res.success,res.message
    return {"variant":variant,"coefficients":list(map(float,res.x)),
            "objective_train":float(objective(res.x)),
            "n_train_issues":len(train),"fit_success":True}
def score_issuances(issues,models,split):
    rows=[]
    for v in issues:
        truth=v["future_counts"]
        baseline=loss(truth,v["old_long365"])
        comps={"long365":v["old_long365"],
               "fixed_drift015":v["old_directional"],
               "fixed_diffusion015":v["old_diffusion"]}
        for mode,fit in models.items():
            comps[mode]=predict(v,fit,mode)
        for mode,p in comps.items():
            nll=loss(truth,p)
            rows.append({"split":split,"year":v["year"],"month":v["month"],
                "model":mode,"nll_per_cvli":nll,
                "gain_vs_long365":baseline-nll,
                "future_cvli":int(truth.sum()),
                "predictive_probability_sums_one":bool(np.isclose(p.sum(),1))})
    return pd.DataFrame(rows)
def summarize(frame):
    rng=np.random.default_rng(SEED)
    report=[]
    for (period,model),part in frame.groupby(["split","model"]):
        part=part.sort_values(["year","month"])
        differences=part.gain_vs_long365.to_numpy()
        boot=rng.choice(differences,size=(10000,len(differences)),replace=True).mean(axis=1)
        q=np.quantile(boot,[.025,.975])
        report.append({
           "split":period,"model":model,"n_cutoffs":len(differences),
           "mean_nll":float(part.nll_per_cvli.mean()),
           "mean_gain_vs_long365":float(differences.mean()),
           "n_cutoffs_better_than_long365":int(np.sum(differences>0)),
           "exploratory_low":float(q[0]),"exploratory_high":float(q[1])})
    return pd.DataFrame(report)
def main():
    data=prep()
    def year(y):return [a for a in data if a["year"]==y]
    learned_2023={k:fit_model(year(2023),k) for k in VARIANTS}
    learned_2023_24={k:fit_model(year(2023)+year(2024),k) for k in VARIANTS}
    allresults=pd.concat([
      score_issuances(year(2024),learned_2023,"2024_test_train2023"),
      score_issuances(year(2025),learned_2023_24,"2025_test_train2023_24"),
      score_issuances(year(2026),learned_2023_24,"2026_stress_train2023_24")
    ],ignore_index=True)
    summary=summarize(allresults)
    HERE.mkdir(parents=True,exist_ok=True)
    allresults.to_csv(HERE/"neighbor_monthly_scores.csv",index=False)
    summary.to_csv(HERE/"neighbor_family_summary.csv",index=False)
    info={
       "date":"2026-10-24","research_only":True,
       "hypothesis":"adjacent territorial risk-share acceleration adds info about future geographic CVLI allocation",
       "input":"historical 365d prior, recent30 vs last120 local and centroid neighbor scores",
       "label":"conditional 60d CVLI spatial distribution, from t+30 to t+89",
       "training":"2023 only for 2024; 2023+24 only for 2025/26",
       "shared_weights":"global low-dimensional coefficients, not per-neighborhood trained parameters",
       "ridge_strength":RIDGE,
       "permutation_negative_control":"fixed random permutation of neighborhood acceleration before neighbor average",
       "no_stgat_trained":True,"no_commit":True,"no_push":True,"no_deploy":True,
       "cautions":["all month issue windows overlap",
                   "2025 and 2026 previously explored for CRTF hypotheses",
                   "centroid neighborhoods not administrative borders",
                   "unmeasured factors can explain spatial shift; no claim of offender movement"],
       "models_fit2023":learned_2023,"models_fit2023_2024":learned_2023_24}
    (HERE/"neighbor_protocol_and_fits.json").write_text(
        json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    print("===2023_2024 MODEL COEFFICIENTS===",flush=True)
    for k,v in learned_2023_24.items():
        print(k,[round(c,4) for c in v["coefficients"]],flush=True)
    print("===TEMPORAL_SPATIAL_PREDICTION_RESULTS===",flush=True)
    print(summary[["split","model","mean_nll","mean_gain_vs_long365",
         "n_cutoffs_better_than_long365","exploratory_low",
         "exploratory_high"]].round(4).to_string(index=False),flush=True)
    print("NEIGHBOR_MODEL_DONE",flush=True)
if __name__=="__main__":main()

