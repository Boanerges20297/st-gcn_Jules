"""CRTF matched-season falsification of 2026 directional gain.
Test identical February-June issue months in 2023,24,25,26, frozen experts.
No selection or tuning on these results. Overlapping 60d future outcomes
prevent treating 5 monthly issues as independent confirmations.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from run_pooling import load_data
from spatial_redistribution_forecast import forecasts,loss,simple_geo_matrix,normalize
HERE=Path(__file__).resolve().parent
YEARS=(2023,2024,2025,2026)
MONTHS=(2,3,4,5,6)
PICKS=("long365","spatial_drift_g0.15","spatial_diffuse_g0.15","reverse_drift_g0.15")
def main():
    x,dates,xy=load_data()
    indices={str(v.date()):i for i,v in enumerate(dates)}
    W=simple_geo_matrix(xy)
    rows=[]
    for year in YEARS:
        for month in MONTHS:
            t=indices[f"{year}-{month:02d}-01"]
            assert dates[t+89]<=pd.Timestamp("2026-08-31")
            future=x[:,t+30:t+90].sum(axis=1)
            p=forecasts(x,t,xy,W)
            vals={method:loss(future,p[method]) for method in PICKS}
            mix=.75*p["long365"]+.25*p["spatial_drift_g0.15"]
            rows.append({
                 "year":year,"month":month,
                 "future_cvli":int(future.sum()),
                 "city_recent30":int(x[:,t-30:t].sum()),
                 "long365":vals["long365"],
                 "drift":vals["spatial_drift_g0.15"],
                 "diffuse":vals["spatial_diffuse_g0.15"],
                 "reverse_drift":vals["reverse_drift_g0.15"],
                 "fixed75_25":loss(future,mix),
                 "gain_drift_vs_long":vals["long365"]-vals["spatial_drift_g0.15"],
                 "gain_drift_vs_reversed":vals["reverse_drift_g0.15"]-vals["spatial_drift_g0.15"]
            })
    df=pd.DataFrame(rows)
    df.to_csv(HERE/"spatial_frozen_matched_months_2023_2026.csv",index=False)
    agg=df.groupby("year",as_index=False).agg(
       months=("month","size"),mean_cvli_future=("future_cvli","mean"),
       long365=("long365","mean"),drift=("drift","mean"),
       fixed75_25=("fixed75_25","mean"),
       gain_drift_vs_long=("gain_drift_vs_long","mean"),
       gain_drift_vs_reversed=("gain_drift_vs_reversed","mean"),
       months_drift_wins=("gain_drift_vs_long",lambda s:int((s>0).sum()))
    )
    agg.to_csv(HERE/"spatial_frozen_matched_months_summary.csv",index=False)
    # Resampling the issue-level differences cannot remove overlapping
    # windows, but documents how few actual temporal cutoffs there are.
    rng=np.random.default_rng(20261024)
    uncert=[]
    for yr,g in df.groupby("year"):
        z=g.gain_drift_vs_long.to_numpy()
        sims=rng.choice(z,size=(30000,len(z)),replace=True).mean(axis=1)
        lo,hi=np.quantile(sims,[.025,.975])
        uncert.append({"year":int(yr),"monthly_mean_gain":float(z.mean()),
                       "naive_month_bootstrap_low":float(lo),
                       "naive_month_bootstrap_high":float(hi),
                       "windows_overlap":True})
    pd.DataFrame(uncert).to_csv(HERE/"spatial_frozen_matched_months_uncertainty.csv",index=False)
    (HERE/"spatial_matched_months_protocol.json").write_text(
      json.dumps({"comparison":"identical Feb-Jun issue months every year",
          "parameters":"frozen candidates from 2023-24",
          "forecast_window":"t+30..89, city volume only used for conditional evaluation",
          "dates_for_2026":"all complete by Aug31 2026, no Sep",
          "primary_limit":"monthly issues contain strongly overlapping future events",
          "data_source":"corrected 121-bairro CVLI tensor; checksum enforced in load_data",
          "no_future_features":True,"no_commit":True,"no_push":True},indent=2),encoding="utf-8")
    print("===MATCHED FEB-JUN EACH YEAR===",flush=True)
    print(agg.round(4).to_string(index=False),flush=True)
    print("===2025 & 2026 ISSUE DETAILS===",flush=True)
    print(df[df.year>=2025].round(4).to_string(index=False),flush=True)
    print("MATCHED_SEASON_CHECK_COMPLETE",flush=True)
if __name__=="__main__":main()
