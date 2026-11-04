"""CRTF spatial redistribution audit: does the geography of CVLI shift?
Research-only, 2023-2025 retrospective; no production model changes.
Do NOT interpret geographic shift in deaths as movement of perpetrators.
Null: two independent city-conditional multinomial samples drawn from
same fixed geography q, estimated entirely from pre-issue historical data.
Compare observed past60 vs future60 total-variation and centroid distance
to this no-spatial-change reference at matching observed event counts.
Stationarity null is a simplified model, not a causal proof.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
sys.path.insert(0,str(HERE.parent))
from run_pooling import load_data,spatial_partitions,reduce_counts
CUTS=[(y,m) for y in (2023,2024,2025) for m in (4,5,6,7,8,9,10)]
ITERATIONS=2000
SEED=100239
def tv(a,b):
    return np.abs(a-b).sum(axis=-1)*.5
def main():
    raw,dates,xy=load_data()
    positions={str(t.date()):i for i,t in enumerate(dates)}
    partitions,_=spatial_partitions(xy)
    rng=np.random.default_rng(SEED)
    all_rows=[]
    for year,month in CUTS:
        t=positions[f"{year}-{month:02d}-01"]
        assert t>=365 and t+90<len(dates)
        training=raw[:,t-365:t-120].sum(axis=1).astype(float)
        past=raw[:,t-120:t-60].sum(axis=1).astype(int)
        future=raw[:,t+30:t+90].sum(axis=1).astype(int)
        assert int(training.sum())>0
        for scale in (121,35,20):
            labels=partitions[scale]
            b=np.bincount(labels,weights=past,minlength=scale)
            f=np.bincount(labels,weights=future,minlength=scale)
            hist=np.bincount(labels,weights=training,minlength=scale)
            # Alpha 0.5 per unit is a declared descriptive prior, not
            # a threshold discovered on the evaluation period.
            q=(hist+.5)/(hist.sum()+.5*scale)
            n0,n1=int(b.sum()),int(f.sum())
            # Use UNSMOOTHED empirical proportions on both sides.
            # The null is conditioned on EXACTLY the same n0,n1.
            pb=b/n0;pf=f/n1
            obs_tv=float(tv(pb,pf))
            r0=rng.multinomial(n0,q,size=ITERATIONS)/n0
            r1=rng.multinomial(n1,q,size=ITERATIONS)/n1
            sim_tv=tv(r0,r1)
            # The center of a grouped geography has to be the mean
            # spatial position of its pre-fixed contributing nodes.
            cx=np.stack([xy[labels==i].mean(axis=0) for i in range(scale)])
            obs_center=float(np.linalg.norm(pb@cx-pf@cx))
            sim_center=np.linalg.norm(r0@cx-r1@cx,axis=1)
            all_rows.append({
              "year":year,"month":month,"units":scale,
              "past_cvli":n0,"future_cvli":n1,
              "city_count_change_pct":float(100*(n1/n0-1)),
              "observed_tv":obs_tv,
              "null_mean_tv":float(sim_tv.mean()),
              "null_tv_p95":float(np.quantile(sim_tv,.95)),
              "tv_exceeds_null95":bool(obs_tv>np.quantile(sim_tv,.95)),
              "tv_one_sided_empirical_p":float((1+np.sum(sim_tv>=obs_tv))/(ITERATIONS+1)),
              "observed_centroid_km":obs_center,
              "null_mean_centroid_km":float(sim_center.mean()),
              "null_centroid_p95_km":float(np.quantile(sim_center,.95)),
              "centroid_exceeds_null95":bool(obs_center>np.quantile(sim_center,.95)),
              "centroid_one_sided_empirical_p":float((1+np.sum(sim_center>=obs_center))/(ITERATIONS+1)),
              "baseline_prior":"t-365..t-121, no future values",
              "comparator":"past=t-120..t-61 vs future=t+30..t+89"})
        print("AUDITED",year,month,flush=True)
    frame=pd.DataFrame(all_rows)
    frame.to_csv(HERE/"spatial_shift_vs_stationary_null_by_cutoff.csv",index=False)
    by=frame.groupby(["year","units"],as_index=False).agg(
        cutoffs=("month","count"),
        mean_tv=("observed_tv","mean"),
        stationary_expected_tv=("null_mean_tv","mean"),
        tv_above_null95=("tv_exceeds_null95","sum"),
        mean_center_km=("observed_centroid_km","mean"),
        expected_center_km=("null_mean_centroid_km","mean"),
        center_above_null95=("centroid_exceeds_null95","sum"))
    by.to_csv(HERE/"spatial_shift_vs_stationary_null_summary.csv",index=False)
    protocol={
       "source":"corrected CVLI tensor, SHA256 enforced by run_pooling.load_data",
       "counterfactual":"city-conditional stationary neighborhood shares",
       "counterfactual_prior":"245d baseline t-365..t-121, .5 smoothing per unit",
       "n_simulations_per_cutoff_and_scale":ITERATIONS,
       "test_sizes":[121,35,20],
       "geographic_polygon_warning":"clusters use centroid adjacency, not strict polygon contiguity",
       "windows":"past60 t-120..t-61 versus future60 t+30..t+89",
       "simulation_preserves":"observed total CVLI in each 60-day window",
       "no_future_features":True,
       "multiple_looks_warning":"21 dates overlap across months; no familywise significance reported",
       "hypothesis_warning":"TV/centroid change cannot identify movement of perpetrators",
       "synthetic_null_warning":"one stationary q conditioned on 245d history is a simplified reference",
       "no_commit":True,"no_push":True,"no_deploy":True}
    (HERE/"spatial_shift_null_protocol.json").write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding="utf8")
    print("===SPATIAL_SHIFT_NULL_SUMMARY===",flush=True)
    print(by.round(3).to_string(index=False),flush=True)
    print("SPATIAL_SHIFT_NULL_COMPLETE",flush=True)
if __name__=="__main__":
    main()

