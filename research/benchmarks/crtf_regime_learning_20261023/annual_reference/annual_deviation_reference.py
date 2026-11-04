"""CRTF: empirical year-to-year CVLI deviation reference, not a regime cutoff.
The user proposed estimating the standard magnitude of observed annual changes
from 2022 onward. This script computes that standard and exports directional,
volume-aware features for later ST-GAT regime learning. No model is modified.
Important: year Y features are only available at the END of year Y. The
training-time normalizing reference for Y uses only earlier completed years.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]
HERE=Path(__file__).resolve().parent
SOURCE=ROOT/"data/runtime/research/cvli_rebuilt_20261022/all_official/processed_fortaleza.pkl"
SHA="aa32f5fe829ab8345d68e67e2a19523f3886d8740c2f2b392943d29324807d24"
YEARS=tuple(range(2022,2026))
PSEUDOCOUNT=1.
def signed_annual_deviation(before,after):
    """Signed smoothed symmetric percentage in [-200,200].
    The +2 pseudo-count makes 0->0 equal 0 and handles 0->1 smoothly.
    +100->120 is about +18.0%, not '20%' by this symmetric scale; labels
    always say WHICH definition is being shown. It is never a rupture rule.
    """
    a=np.asarray(before,dtype=float)
    b=np.asarray(after,dtype=float)
    if np.any(a<0) or np.any(b<0):
        raise ValueError("Negative CVLI counts")
    return 200*(b-a)/(a+b+2*PSEUDOCOUNT)
def signed_share_deviation(before,after):
    """Auxiliary city-share feature for distinguishing citywide shifts."""
    a=np.asarray(before,dtype=float)
    b=np.asarray(after,dtype=float)
    n=len(a)
    pa=(a+.5)/(a.sum()+.5*n)
    pb=(b+.5)/(b.sum()+.5*n)
    return 200*(pb-pa)/(pa+pb)
def load():
    actual=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    assert actual==SHA, f"Unexpected source tensor sha: {actual}"
    with SOURCE.open("rb") as f:d=pickle.load(f)
    ts=pd.DatetimeIndex(pd.to_datetime(d["dates"]))
    x=np.asarray(d["node_features"][:,:,0],dtype=float)
    assert x.shape[0]==121 and x.shape[1]==len(ts)
    assert np.all(np.isfinite(x)) and np.allclose(x,np.rint(x))
    yearly={}
    summary=[]
    for y in YEARS:
        idx=(ts.year==y)
        expected=366 if y%4==0 else 365
        assert idx.sum()==expected,(y,int(idx.sum()),expected)
        arr=x[:,idx].sum(axis=1)
        yearly[y]=arr
        summary.append({"year":y,"city_cvli":int(arr.sum()),
            "territories_with_cvli":int((arr>0).sum()),
            "territory_median_cvli":float(np.median(arr))})
    return yearly,summary
def calculate(yearly):
    rows=[]
    annual=[]
    cumulative_abs=[]
    for y in YEARS[1:]:
        a=yearly[y-1];b=yearly[y]
        signed=signed_annual_deviation(a,b)
        city_corrected=signed_share_deviation(a,b)
        # No future calibration: reference for the year Y comes only from
        # COMPLETE historical year pairs strictly before Y.
        previous_standard=float(np.mean(cumulative_abs)) if cumulative_abs else np.nan
        annual.append({"comparison":f"{y-1}->{y}",
                       "previous_year":y-1,"current_year":y,
                       "city_previous":int(a.sum()),"city_current":int(b.sum()),
                       "city_change_pct":float(100*(b.sum()/a.sum()-1)),
                       "mean_abs_count_change":float(np.mean(np.abs(b-a))),
                       "median_abs_count_change":float(np.median(np.abs(b-a))),
                       "mean_abs_smoothed_sym_pct":float(np.mean(np.abs(signed))),
                       "median_abs_smoothed_sym_pct":float(np.median(np.abs(signed))),
                       "mean_abs_city_adjusted_share_pct":float(np.mean(np.abs(city_corrected))),
                       "training_reference_from_prior_completed_pairs_pct":
                            previous_standard if np.isfinite(previous_standard) else None})
        for i in range(len(a)):
            rows.append({"territory_index":i,"asof_year_end":f"{y}-12-31",
                "previous_year":y-1,"current_year":y,
                "previous_cvli":int(a[i]),"current_cvli":int(b[i]),
                "annual_cvli_difference":int(b[i]-a[i]),
                "signed_smoothed_symmetric_pct":float(signed[i]),
                "signed_city_share_symmetric_pct":float(city_corrected[i]),
                "municipality_pct_change":float(100*(b.sum()/a.sum()-1)),
                "previous_reference_available":bool(np.isfinite(previous_standard)),
                "prior_years_standard_pct":previous_standard if np.isfinite(previous_standard) else None,
                "deviation_in_historical_units":(
                    float(signed[i]/previous_standard)
                    if np.isfinite(previous_standard) and previous_standard>0
                    else None),
                "total_events_two_years":int(a[i]+b[i])})
        cumulative_abs.extend(np.abs(signed).tolist())
    out=pd.DataFrame(rows)
    byyear=pd.DataFrame(annual)
    standard=float(np.mean(cumulative_abs))
    assert len(out)==121*3
    assert np.isfinite(standard) and standard>0, "Invalid annual variability reference"
    # Reference is an empirical noise/variation scale, NOT a statistically
    # validated threshold, probability, or learned decision boundary.
    summary={"method":"empirical mean absolute smoothed symmetric annual change",
       "formula":"200*(current CVLI - prior CVLI)/(current CVLI + prior CVLI + 2)",
       "current_complete_years":list(YEARS),
       "comparison_count":3,"territory_year_pairs":len(out),
       "global_reference_mean_abs_pct":standard,
       "global_reference_median_abs_pct":
           float(np.median(np.abs(out.signed_smoothed_symmetric_pct))),
       "global_reference_mean_abs_count_cvli":
           float(np.mean(np.abs(out.annual_cvli_difference))),
       "global_reference_mean_abs_city_share_pct":
           float(np.mean(np.abs(out.signed_city_share_symmetric_pct))),
       "global_absolute_change_quantiles_pct":{
            "q25":float(np.quantile(np.abs(out.signed_smoothed_symmetric_pct),.25)),
            "median":float(np.quantile(np.abs(out.signed_smoothed_symmetric_pct),.5)),
            "q75":float(np.quantile(np.abs(out.signed_smoothed_symmetric_pct),.75))},
       "asof_for_full_reference":"2025-12-31",
       "no_use_of_partial_2026_in_baseline":True,
       "training_leakage_guard":"Each row uses only historical mean deviations completed BEFORE current year; 2023 has no previous standard",
       "not_a_rupture_threshold":True,
       "warning_low_counts":"Even this smoothed percent exaggerates small count changes; provide counts as model feature",
       "no_commit":True,"no_operational_changes":True,
       "source_tensor_sha256":SHA}
    return out,byyear,summary
def self_test():
    assert abs(float(signed_annual_deviation([0],[0])[0]))<1e-12
    assert abs(float(signed_annual_deviation([0],[1])[0])-66.66666666667)<1e-8
    assert float(signed_annual_deviation([10],[12])[0])>0
    assert float(signed_annual_deviation([12],[10])[0])<0
    assert abs(float(signed_annual_deviation([10],[12])[0])
               +float(signed_annual_deviation([12],[10])[0]))<1e-12
    assert np.allclose(signed_share_deviation([10,20],[20,40]),[0,0],atol=1.0)
    print("METRIC_INVARIANTS_OK",flush=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    self_test()
    if args.check:return
    yearly,yearly_summary=load()
    detail,annual,reference=calculate(yearly)
    HERE.mkdir(parents=True,exist_ok=True)
    detail.to_csv(HERE/"annual_cvli_deviation_features_2023_2025.csv",index=False)
    annual.to_csv(HERE/"annual_cvli_deviation_metrics.csv",index=False)
    reference["annual_totals"]=yearly_summary
    reference["yearly_deviation_statistics"]=annual.to_dict("records")
    (HERE/"annual_cvli_reference.json").write_text(
        json.dumps(reference,ensure_ascii=False,indent=2),encoding="utf-8")
    print("ANNUAL_TOTAlS",yearly_summary,flush=True)
    print("===ANNUAL_DEVIATIONS===")
    print(annual.round(2).to_string(index=False),flush=True)
    print("EMPIRICAL_REFERENCE_PCT",round(reference["global_reference_mean_abs_pct"],2),
          "MEDIAN_PCT",round(reference["global_reference_median_abs_pct"],2),
          "CVLI_ABS_AVG",round(reference["global_reference_mean_abs_count_cvli"],2),
          "SHARE_ADJUSTED",round(reference["global_reference_mean_abs_city_share_pct"],2),flush=True)
    print("ANNUAL_BASELINE_READY__NOT_REGIME_CUTOFF",flush=True)
if __name__=="__main__":main()
