"""Does REAL geographic adjacency help find the next recipient territories?
Negative control: permute geographic-neighbor graph labels (same total
edges/weights and node degrees under a relabeling) while keeping actual
spatial forecasts and observations fixed. This tests whether the real
neighbor relation outperforms arbitrary neighbors in *destination capture*,
not merely whether diffusion beats a static hotspot map.
Fixed diffusion weight 0.15, momentum alpha=80 beta=.65 selected before
this diagnostic, no tuning. Disjoint 2025/2026 future windows. No commit.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run_pooling import load_data,spatial_partitions
from spatial_redistribution_forecast import simple_geo_matrix,forecasts,normalize
from spatial_destination_capture_20261025 import (
    DATES,PARTITIONS,OUT,aggregation,chosen_indices)
N_SHUFFLES=256
SEED=20261025
GAMMA=.15
def capture(p,q,gain_positive,kpick):
    idx=chosen_indices(p,q,kpick,"neighbor_diffusion_gain")
    return float(gain_positive[idx].sum()/max(float(gain_positive.sum()),1e-12))
def main():
    x,dates,xy=load_data()
    labels=spatial_partitions(xy)[0]
    tmap={str(t.date()):i for i,t in enumerate(dates)}
    W=simple_geo_matrix(xy)
    assert np.allclose(W.sum(axis=0),1)
    rng=np.random.default_rng(SEED)
    shuffled=[W[np.ix_(perm,perm)]
              for perm in (rng.permutation(121) for _ in range(N_SHUFFLES))]
    assert all(np.allclose(A.sum(axis=0),1) for A in shuffled)
    records=[]
    per_issue=[]
    for year,issues in DATES.items():
        for issue in issues:
            t=tmap[issue]
            preds=forecasts(x,t,xy,W)
            old=preds["long365"]
            m=preds["momentum_a80_b0.65"]
            true_mix=normalize((1-GAMMA)*m+GAMMA*W@m)
            np.testing.assert_allclose(true_mix,preds["spatial_diffuse_g0.15"])
            future=x[:,t+30:t+90].sum(axis=1)
            for k,topk in PARTITIONS:
                gid=labels[k]
                q=aggregation(old,gid,k)
                observed=aggregation(future,gid,k)
                positive_gain=np.maximum(observed/observed.sum()-q,0)
                assert positive_gain.sum()>0
                true_capture=capture(aggregation(true_mix,gid,k),q,positive_gain,topk)
                simulated=[]
                for alternative in shuffled:
                    synthetic=normalize((1-GAMMA)*m+GAMMA*alternative@m)
                    score=aggregation(synthetic,gid,k)
                    simulated.append(capture(score,q,positive_gain,topk))
                simulated=np.asarray(simulated)
                assert np.all((simulated>=0)&(simulated<=1))
                records.append((year,issue,k,true_capture,simulated))
                per_issue.append({
                   "year":year,"issue_date":issue,"groups":k,
                   "real_geography_capture":true_capture,
                   "permuted_neighbors_mean_capture":float(simulated.mean()),
                   "permuted_neighbors_p95_capture":float(np.quantile(simulated,.95)),
                   "permuted_neighbors_p_at_least_real":float(
                        (1+np.sum(simulated>=true_capture))/(N_SHUFFLES+1)),
                   "real_exceeds_permuted_p95":bool(
                        true_capture>np.quantile(simulated,.95)),
                   "n_shuffle":N_SHUFFLES})
            print("SHUFFLED_NEIGHBORS",issue,"COMPLETE",flush=True)
    by_issue=pd.DataFrame(per_issue)
    by_issue.to_csv(OUT/"real_vs_shuffled_neighbors_by_issue.csv",index=False)
    result=[]
    for y in DATES:
        for k,_ in PARTITIONS:
            subset=[r for r in records if r[0]==y and r[2]==k]
            real=float(np.mean([r[3] for r in subset]))
            null=np.stack([r[4] for r in subset],axis=0).mean(axis=0)
            result.append({
               "year":y,"groups":k,"independent_target_windows":len(subset),
               "real_neighbor_avg_capture":real,
               "shuffled_neighbor_avg_capture":float(null.mean()),
               "shuffled_neighbor_p95":float(np.quantile(null,.95)),
               "real_above_shuffled_p95":bool(real>np.quantile(null,.95)),
               "empirical_tail_vs_256_shuffles":float(
                   (1+np.sum(null>=real))/(N_SHUFFLES+1)),
               "n_permutations":N_SHUFFLES})
    summary=pd.DataFrame(result)
    summary.to_csv(OUT/"real_vs_shuffled_neighbors_year_summary.csv",index=False)
    (OUT/"real_vs_shuffled_neighbors_protocol.json").write_text(json.dumps({
       "test":"real centroid-distance neighbor diffusion vs permuted relabeled graph",
       "candidate":"0.15 fixed spatial diffusion from momentum 80/.65",
       "negative_control":"256 SAME topology / edge weights relabeled across 121 neighborhoods",
       "shuffles_global":"same 256 permutations applied to all issues",
       "prior_hypothesis":"real geographic neighbors should add value beyond arbitrary smoothing",
       "cutoffs":"four disjoint 2025 future60 and three disjoint 2026 future60",
       "data":"121-bairro corrected Fortaleza CVLI tensor",
       "outcome":"next 60d positive change in citywide territorial share, not an offender trajectory",
       "small_samples":"4+3 time periods already explored, empirical percentiles exploratory, not confirmatory p-values",
       "no_future_features":True,"no_commit":True,"no_push":True,"no_deploy":True
    },indent=2,ensure_ascii=False),encoding="utf-8")
    print("===REAL NEIGHBORHOOD VS PERMUTED TOPOLOGY===",flush=True)
    print(summary.round(4).to_string(index=False),flush=True)
    print("SPATIAL_NEIGHBOR_SHUFFLE_COMPLETE",flush=True)
if __name__=="__main__":
    main()
