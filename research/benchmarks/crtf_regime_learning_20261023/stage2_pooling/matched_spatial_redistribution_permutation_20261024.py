"""CRTF research: matched Jan-Aug spatial share redistribution across years.
Do lower citywide CVLI totals explain apparent shifts? A pooled-count
conditional permutation/central multivariate-hypergeometric null respects
the actual 2025 vs 2026 unequal sample sizes. It tests distributional
difference, NOT territorial crime causation or ability to predict it.
Only matched Jan-Aug totals. All 121 bairros represented. 
Retrospective descriptive test with exploratory multiplicity correction.
No commit, push, network actions or operational model changes.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run_pooling import load_data,spatial_partitions,reduce_counts
from run_experiment import bh_adjust
PAIRS=((2022,2023),(2023,2024),(2024,2025),(2025,2026))
SCALES=(121,60,35,20,12)
REPLICATES=5000
SEED=20261024
def tv(a,b):
    a=np.asarray(a,dtype=float)
    b=np.asarray(b,dtype=float)
    assert a.sum()>0 and b.sum()>0
    return float(.5*np.abs(a/a.sum()-b/b.sum()).sum())
def main():
    x,dates,xy=load_data()
    partitions,_=spatial_partitions(xy)
    rng=np.random.default_rng(SEED)
    count_year={}
    for yr in range(2022,2027):
        mask=(dates.year==yr)&(dates.month<=8)
        count_year[yr]=x[:,mask].sum(axis=1).astype(int)
        assert len(count_year[yr])==121 and count_year[yr].sum()>0
    rows=[]
    for y0,y1 in PAIRS:
        for k in SCALES:
            labels=partitions[k]
            left=np.bincount(labels,weights=count_year[y0],minlength=k).astype(int)
            right=np.bincount(labels,weights=count_year[y1],minlength=k).astype(int)
            n0=int(left.sum());n1=int(right.sum())
            obs=tv(left,right)
            pooled=left+right
            # Under identical spatial allocation, conditional on each
            # neighborhood's combined year totals and city N, year labels
            # are exchangeable. A purely count-volume decrease is allowed.
            simulated_left=rng.multivariate_hypergeometric(
                pooled,n0,size=REPLICATES).astype(float)
            simulated_right=pooled[None,:]-simulated_left
            tvsim=np.abs(simulated_left/n0-simulated_right/n1).sum(axis=1)*.5
            p=(1+np.count_nonzero(tvsim>=obs))/(REPLICATES+1)
            rows.append({
                "reference_year":y0,"comparison_year":y1,
                "partition":f"geo_{k}","units":k,
                "reference_city_cvli_jan_aug":n0,
                "comparison_city_cvli_jan_aug":n1,
                "city_count_change_pct":float(100*(n1/n0-1)),
                "observed_spatial_tv":obs,
                "null_expected_tv":float(tvsim.mean()),
                "null_tv_p95":float(np.quantile(tvsim,.95)),
                "excess_spatial_tv_over_null_mean":float(obs-tvsim.mean()),
                "p_conditional_permutation":float(p),
                "n_null_permutations":REPLICATES})
        print("PAIRED_PERIOD",y0,y1,"COMPLETE",flush=True)
    df=pd.DataFrame(rows)
    df["q_bh_all_20"]=bh_adjust(df.p_conditional_permutation.values)
    df.to_csv(HERE/"matched_jan_aug_spatial_shift_permutation.csv",index=False)
    summary=df.pivot(index=["reference_year","comparison_year"],
                      columns="units",values="observed_spatial_tv").round(3)
    summary.to_csv(HERE/"matched_jan_aug_spatial_tv_by_scale.csv")
    print("===MATCHED JAN-AUG CVLI DISTRIBUTION CHANGE: 5000 PERMUTATIONS===",flush=True)
    print(df[["reference_year","comparison_year","units",
              "reference_city_cvli_jan_aug","comparison_city_cvli_jan_aug",
              "observed_spatial_tv","null_expected_tv","null_tv_p95",
              "p_conditional_permutation","q_bh_all_20"]].round(4).to_string(index=False),flush=True)
    meta={
       "date":"2026-10-24",
       "data":"corrected CVLI tensor, SHA256 checked in run_pooling",
       "test":"multivariate hypergeometric conditional randomization of year assignment with unequal year totals",
       "pairs":[list(p) for p in PAIRS],
       "period":"Jan-Aug each year, only 8 fully observed months",
       "scales":list(SCALES),"replicates":REPLICATES,
       "multiplicity":"BH FDR across 4 year-pairs and 5 geographic resolutions, exploratory",
       "criticism":"Year-label exchangeability assumes common stable spatial allocation under null; no causal conclusion",
       "data_quality":"2026 local total 199 vs publicly reported 193; 2025 local 522 vs official 524, exact record reconciliation pending",
       "effect_interpretation":"total variation between spatial fractions of lethality; not probability of offender movement",
       "not_forecast":"requires full 2025 and 2026 outcomes, is an ex-post diagnostic",
       "no_commit":True,"no_push":True,"no_deploy":True
    }
    (HERE/"matched_jan_aug_permutation_protocol.json").write_text(
        json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf-8")
    print("MATCHED_SPATIAL_PERMUTATION_COMPLETE",flush=True)
if __name__=="__main__":
    main()
