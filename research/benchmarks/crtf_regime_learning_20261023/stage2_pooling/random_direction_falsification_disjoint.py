"""Direction falsification: randomize ORIENTATION, preserving all model structure.
For each retrospective issue t, compare the true history-derived direction
with 128 alternative random directions.  All directional forecasts use the
same historical momentum and 15% neighbor redistribution, the same 121
coordinates and the same future horizon. Compare future conditional CVLI
log-loss. No authors/offender movement can be inferred.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from spatial_redistribution_forecast import (
  load_data,normalize,forecasts,loss,simple_geo_matrix
)
HERE=Path(__file__).resolve().parent/"spatial_direction_falsification_disjoint"
PER_ISSUE_RANDOM_ANGLES=128
SEED=10242026
ISSUES={2025:["2025-04-01","2025-06-01","2025-08-01","2025-10-01"],2026:["2026-02-01","2026-04-02","2026-06-02"]}
def forecasts_for_angles(x,t,xy):
    historic=x[:,t-365:t].sum(axis=1)
    last120=x[:,t-120:t].sum(axis=1)
    older90=x[:,t-120:t-30].sum(axis=1)
    last30=x[:,t-30:t].sum(axis=1)
    prior=normalize(historic+.5)
    a=80.
    p120=normalize(last120+a*prior)
    p30=normalize(last30+a*prior)
    p_older=normalize(older90+a*prior)
    z=np.log(p30/p120)
    momentum=normalize(p120*np.exp(np.clip(.65*z,-3,3)))
    direction=p30@xy - p_older@xy
    return momentum,direction
def main():
    x,dates,xy=load_data()
    lookup={str(v.date()):j for j,v in enumerate(dates)}
    normal=simple_geo_matrix(xy)
    rng=np.random.default_rng(SEED)
    rows=[]
    null_vectors={}
    for year,months in ISSUES.items():
        null_vectors[year]=[]
        previous_target_end=None
        for issue in months:
            t=lookup[issue]
            month=int(issue[5:7])
            first=dates[t+30];last=dates[t+89]
            if previous_target_end is not None:
                assert first>previous_target_end, "Future scoring intervals overlap"
            previous_target_end=last
            if year==2026:
                assert dates[t+89]<=pd.Timestamp("2026-08-31")
            target=x[:,t+30:t+90].sum(axis=1)
            actual=forecasts(x,t,xy,normal)
            momentum,history_direction=forecasts_for_angles(x,t,xy)
            W=simple_geo_matrix(xy,history_direction)
            q=normalize(.85*momentum+.15*(W@momentum))
            np.testing.assert_allclose(q,actual["spatial_drift_g0.15"],atol=1e-12)
            true_nll=loss(target,q)
            baseline_nll=loss(target,actual["long365"])
            reverse_nll=loss(target,actual["reverse_drift_g0.15"])
            diffusion_nll=loss(target,actual["spatial_diffuse_g0.15"])
            alternatives=[]
            for angle in rng.uniform(0,2*np.pi,size=PER_ISSUE_RANDOM_ANGLES):
                direction=np.array([np.cos(angle),np.sin(angle)])
                model=normalize(.85*momentum+.15*(simple_geo_matrix(xy,direction)@momentum))
                alternatives.append(loss(target,model))
            alternative=np.asarray(alternatives)
            null_vectors[year].append(alternative)
            rows.append({
               "year":year,"month":month,"issue_date":issue,"city_future_cvli":int(target.sum()),
               "history_vector_km":float(np.linalg.norm(history_direction)),
               "direction_loss":true_nll,"long365_loss":baseline_nll,
               "reverse_direction_loss":reverse_nll,"undirected_diffusion_loss":diffusion_nll,
               "null_random_direction_mean_nll":float(alternative.mean()),
               "random_direction_p05_nll":float(np.quantile(alternative,.05)),
               "rank_true_direction_among_random_percent":float(np.mean(alternative<=true_nll)*100),
               "directional_gain_over_random_mean":float(alternative.mean()-true_nll),
               "directional_gain_over_long365":float(baseline_nll-true_nll)
            })
        print("RANDOM_ANGLES_COMPLETED_YEAR",year,flush=True)
    result=pd.DataFrame(rows)
    HERE.mkdir(parents=True,exist_ok=True)
    result.to_csv(HERE/"per_issue_random_angle_control.csv",index=False)
    group=[]
    for year,randoms in null_vectors.items():
        idx=result.year==year
        real=float(result.loc[idx,"direction_loss"].mean())
        combined=np.stack(randoms).mean(axis=0)
        prob=(1+int(np.sum(combined<=real)))/(PER_ISSUE_RANDOM_ANGLES+1)
        group.append({
          "year":year,"n_issues":len(randoms),
          "n_random_angles_each_issue":PER_ISSUE_RANDOM_ANGLES,
          "real_direction_avg_nll":real,
          "average_random_direction_nll":float(combined.mean()),
          "average_long365_nll":float(result.loc[idx,"long365_loss"].mean()),
          "real_direction_gain_vs_random":float(combined.mean()-real),
          "real_direction_gain_vs_undirected":float(result.loc[idx,"undirected_diffusion_loss"].mean()-real),
          "random_orientation_empirical_p_low_tail":float(prob),
          "n_issues_better_than_average_random":int(np.sum(result.loc[idx,"directional_gain_over_random_mean"]>0)),
        })
    summary=pd.DataFrame(group)
    summary.to_csv(HERE/"year_random_angle_falsification.csv",index=False)
    meta={
       "method":"128 independently oriented simulated neighbor diffusion forecasts per historical issue, preserving momentum and 15% allocation, fixed algorithm",
       "test_years":[2025,2026],
       "2025_issues":ISSUES[2025],"2026_issues":ISSUES[2026],
        "future_target_intervals":"strictly nonoverlapping within each year",
       "disclosure":"post-hoc exploratory falsification; windows overlap and years previously explored",
       "p_value_caution":"random orientation percentile only, NOT formal test of all model/target selection",
       "interpretation":"spatial CVLI allocation, never displacement of perpetrators",
       "feature_guard":"all predictions only t-365..t-1; direction based on p30 vs p_older90",
       "no_commit":True,"no_push":True,"no_deploy":True}
    (HERE/"random_angle_protocol.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print("=== RANDOM DIRECTION CONTROL BY ISSUE ===",flush=True)
    print(result[["year","month","direction_loss","null_random_direction_mean_nll",
           "rank_true_direction_among_random_percent",
           "directional_gain_over_random_mean"]].round(4).to_string(index=False),flush=True)
    print("=== RANDOM DIRECTION CONTROL BY YEAR ===",flush=True)
    print(summary.round(4).to_string(index=False),flush=True)
    print("RANDOM_ORIENTATION_TEST_COMPLETED",flush=True)
if __name__=="__main__":
    main()
