"""CRTF: destination-of-redistribution diagnostic (not just future hot spots).
For each issue, ask: which areas GAINED SHARE of Fortaleza CVLI in the
60-day future window t+30..89, relative to their historical 365d shares?
Check whether point-in-time uplift forecasts selected these recipients.
Uses predeclared disjoint future windows: 2025 Apr/Jun/Aug/Oct;
2026 Feb01/Apr02/Jun02. 2025 and 2026 have been explored already,
so results are EXPLORATORY (not a pristine confirmatory holdout).
Never infer movements of perpetrators or that crimes cause each other.
NO commit/push/deploy or operational writes.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run_pooling import load_data, spatial_partitions
from spatial_redistribution_forecast import forecasts, simple_geo_matrix
HERE=Path(__file__).resolve().parent
OUT=HERE/"spatial_destinations_20261025"
DATES={
    2025:("2025-04-01","2025-06-01","2025-08-01","2025-10-01"),
    2026:("2026-02-01","2026-04-02","2026-06-02"),
}
PARTITIONS=((35,5),(12,3))
RANDOM_REPEATS=3000
SEED=20261025
def aggregation(values,ids,k):
    return np.bincount(ids,weights=np.asarray(values,dtype=float),minlength=k)
def candidate_gain_predictions(x,t,xy,graph):
    """Every model uses ONLY daily CVLI strictly BEFORE the issue t."""
    pred=forecasts(x,t,xy,graph)
    return {
      "static_historical_hotspot":pred["long365"],
      "recent_local_gain":pred["recent30_a80"],
      "recent_momentum_gain":pred["momentum_a80_b0.65"],
      "directional_gain":pred["spatial_drift_g0.15"],
      "reversed_direction_gain":pred["reverse_drift_g0.15"],
      "neighbor_diffusion_gain":pred["spatial_diffuse_g0.15"],
    }
def chosen_indices(model,baseline,k,method):
    delta=np.asarray(model)-np.asarray(baseline)
    if method=="static_historical_hotspot":
        # Honest benchmark: historical concentration, not a claim of uplift.
        score=np.asarray(baseline)
    else:
        # Predict who GAINS most of the city's share, not who is most
        # violent in absolute historical counts.
        score=delta
    return np.argsort(-score,kind="stable")[:k]
def evaluate():
    x,dates,xy=load_data()
    positions={str(dt.date()):i for i,dt in enumerate(dates)}
    ids,_=spatial_partitions(xy)
    graph=simple_geo_matrix(xy)
    rng=np.random.default_rng(SEED)
    rows=[]
    issue_records=[]
    for year,issues in DATES.items():
        occupied=[]
        for issue in issues:
            t=positions[issue]
            assert t>=365
            first=dates[t+30];last=dates[t+89]
            assert last<=pd.Timestamp("2026-08-31")
            assert all(first>end or last<start for start,end in occupied)
            occupied.append((first,last))
            future=x[:,t+30:t+90].sum(axis=1)
            prior=x[:,t-365:t].sum(axis=1)
            city_count=int(future.sum())
            assert city_count>0
            preds=candidate_gain_predictions(x,t,xy,graph)
            # Independent audit: a changed future must not change
            # any predictions using only data before the issue.
            altered=x.copy()
            altered[:,t+1:t+91]=0
            altered[0,t+1:t+91]=30
            checks=candidate_gain_predictions(altered,t,xy,graph)
            for name in preds:
                np.testing.assert_allclose(preds[name],checks[name],rtol=0,atol=0)
                assert abs(float(preds[name].sum())-1)<1e-10
            for k,topk in PARTITIONS:
                labels=ids[k]
                historic=aggregation(prior,labels,k)
                observed=aggregation(future,labels,k)
                q=aggregation(preds["static_historical_hotspot"],labels,k)
                assert np.isclose(q.sum(),1) and np.isclose(observed.sum(),city_count)
                future_share=observed/city_count
                gain=future_share-q
                gain_pos=np.maximum(gain,0)
                total_positive=float(gain_pos.sum())
                assert total_positive>0
                # Random destinations are a negative control; samples
                # share exactly the same number of destinations per issue.
                random_scores=rng.random((RANDOM_REPEATS,k))
                random_pick=np.argpartition(random_scores,topk-1,axis=1)[:,:topk]
                random_capture=gain_pos[random_pick].sum(axis=1)/total_positive
                null_mean=float(random_capture.mean())
                assert abs(null_mean-topk/k)<.02,(null_mean,topk/k)
                null_p95=float(np.quantile(random_capture,.95))
                for name,p in preds.items():
                    by_group=aggregation(p,labels,k)
                    idx=chosen_indices(by_group,q,topk,name)
                    captured=float(gain_pos[idx].sum()/total_positive)
                    precision=float(np.mean(gain[idx]>0))
                    num_cvli=int(observed[idx].sum())
                    prior_events=int(historic[idx].sum())
                    rows.append({
                      "year":year,"issue_date":issue,
                      "target_start":str(first.date()),
                      "target_end":str(last.date()),"k_groups":k,
                      "selected_topk":topk,"method":name,
                      "future_city_cvli":city_count,
                      "capture_positive_share_gain":captured,
                      "selected_groups_with_true_gain_fraction":precision,
                      "cvli_future_in_selected_groups":num_cvli,
                      "cvli_prior365_in_selected_groups":prior_events,
                      "expected_random_capture":null_mean,
                      "random_capture_p95":null_p95,
                      "beats_95pct_random":bool(captured>null_p95),
                      "oracle_topk_capture":float(
                         np.sort(gain_pos)[-topk:].sum()/total_positive),
                      "total_positive_redistributed_share":total_positive,
                      "note":"Gain means location's CVLI fraction; NOT movement of offenders"
                    })
                issue_records.append((year,issue,k,city_count,total_positive))
            print("DESTINATION_ISSUE",issue,"COMPLETE",flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/"destination_capture_by_issue.csv",index=False)
    summary=tab.groupby(["year","k_groups","method"],as_index=False).agg(
      windows=("issue_date","count"),
      captured_share_gain=("capture_positive_share_gain","mean"),
      sign_precision=("selected_groups_with_true_gain_fraction","mean"),
      future_cvli_selected=("cvli_future_in_selected_groups","mean"),
      random_expected=("expected_random_capture","mean"),
      random_p95=("random_capture_p95","mean"),
      beats_random95=("beats_95pct_random","sum"),
      oracle_upper_bound=("oracle_topk_capture","mean")
    )
    summary.to_csv(OUT/"destination_capture_year_summary.csv",index=False)
    # For primary geo35, paired differences against the recent-local
    # baseline (both seek recipients). Do not make significance claims.
    primary=tab[tab.k_groups==35].pivot(
      index=["year","issue_date"],columns="method",
      values="capture_positive_share_gain")
    diff=primary.subtract(primary["recent_local_gain"],axis=0)
    diff.to_csv(OUT/"destination_gain_vs_local_by_issue.csv")
    metadata={
      "question":"where CVLI share concentrates NEXT rather than how many CVLI",
      "data":"corrected 121-bairro tensor, hash checked by run_pooling",
      "input":"t-365..t-1 only",
      "actual_future":"t+30..t+89, exactly 60 days",
      "target_definition":"positive change in city's CVLI share per partition vs long365 spatial reference",
      "primary_resolution":"35 groups, choose five recipient groups; sensitivity=12 groups choose three",
      "methods":list(preds),
      "control":"3000 random same-size destination selections per cutoff + reversed directional forecast",
      "random_null_warning":"Uniform random picks do not model all real-world selection bias",
      "oracle_note":"oracle upper bound sees future and is never a forecast",
      "city_total_role":"future city CVLI used only to evaluate observed distribution",
      "neighborhood_names_not_exported":True,
      "tuning":"none on 2025 or 2026",
      "nonoverlap":"future 60-day windows do not share dates within each year",
      "hypothesis":"20% sustained >60d is a separate field hypothesis, not imposed here",
      "not_a_crime_flow":"No offender identity, path, or causal movement inference possible",
      "holdout_warning":"2025 and 2026 were previously explored in CRTF; diagnostic is not independently confirmatory",
      "no_commit":True,"no_push":True,"no_deploy":True
    }
    (OUT/"destination_protocol.json").write_text(
      json.dumps(metadata,indent=2,ensure_ascii=False),encoding="utf-8")
    print("===DESTINATION CAPTURE SUMMARY===",flush=True)
    print(summary[["year","k_groups","method","windows","captured_share_gain",
      "sign_precision","random_expected","beats_random95",
      "oracle_upper_bound"]].round(3).to_string(index=False),flush=True)
    print("===PAIRED GAINS VERSUS RECENT LOCAL, PRIMARY GEO35===",flush=True)
    print(diff.round(3).to_string(),flush=True)
    print("DESTINATION_STUDY_COMPLETE",flush=True)
if __name__=="__main__":
    evaluate()
