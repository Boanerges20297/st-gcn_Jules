"""Nonoverlapping future-window check of trained spatial risk redistribution.
All candidates (including coefficients) were trained using 2023-2024 only.
2025 and 2026 dates selected BEFORE this run as fixed nonoverlapping
60-day target intervals:
2025 issue Apr/Jun/Aug/Oct -> May-Jun, Jul-Aug, Sep-Oct, Nov-Dec.
2026 issue Feb/Apr/Jun -> Mar-Apr, May-Jun, Jul-Aug.
This avoids double-counting target deaths within a year, but cannot
undo earlier research exploration of these years.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from spatial_redistribution_forecast import (
    load_data,forecasts,simple_geo_matrix,loss
)
import adaptive_spatial_gate as gate
import neighbor_share_learning as neigh
OUT=Path(__file__).resolve().parent/"spatial_disjoint_sensitivity"
DATES={2025:(4,6,8,10),2026:("2026-02-01","2026-04-02","2026-06-02")}
BASE=Path(__file__).resolve().parent
def main():
    x,dates,xy=load_data()
    W=simple_geo_matrix(xy)
    ids={str(z.date()):i for i,z in enumerate(dates)}
    gs=json.loads((BASE/"adaptive_spatial_gate"/"gate_protocol_and_fits.json").read_text(encoding="utf-8"))["models_2023_2024"]
    ns=json.loads((BASE/"spatial_neighbor_learning"/"neighbor_protocol_and_fits.json").read_text(encoding="utf-8"))["models_fit2023_2024"]
    shuffle_idx=np.random.default_rng(neigh.SEED).permutation(len(xy))
    rows=[]
    date_ranges={}
    for year,months in DATES.items():
        ranges=[]
        for month in months:
            issue=month if isinstance(month,str) else f"{year}-{month:02d}-01"
            t=ids[issue]
            start=dates[t+30];end=dates[t+89]
            assert t>=365
            if year==2026:
                assert end<=pd.Timestamp("2026-08-31")
            for oldstart,oldend in ranges:
                assert start>oldend or end<oldstart,"Targets overlap"
            ranges.append((start,end))
            count=x[:,t+30:t+90].sum(axis=1)
            pred=forecasts(x,t,xy,W)
            result={
              "historic365":pred["long365"],
              "directional":pred["spatial_drift_g0.15"],
              "diffusion":pred["spatial_diffuse_g0.15"],
              "reverse_direction":pred["reverse_drift_g0.15"]
            }
            h=gate.historical_instability(x,t)
            for trained in gs:
                if trained["method"] not in ("drift","diffusion"):
                    continue
                element={"hist_instability_tv":h,
                  "long":pred["long365"],
                  "choices":{"drift":pred["spatial_drift_g0.15"],
                             "diffusion":pred["spatial_diffuse_g0.15"]}}
                q,_=gate.predict(element,trained)
                result[f"gate_{trained['method']}_{trained['variant']}"]=q
            base,ft=neigh.features(x,t,W,shuffle_idx)
            element={"base":base,"features":ft}
            for m in ("local_only","local_plus_neighbors","local_plus_shuffled_neighbors"):
                result[f"regression_{m}"]=neigh.predict(element,ns[m],m)
            oldloss=loss(count,pred["long365"])
            for model,prob in result.items():
                score=loss(count,prob)
                rows.append({"year":year,"month":int(issue[5:7]),"issue_date":issue,"target_start":str(start.date()),
                  "target_end":str(end.date()),"model":model,
                  "city_cvli_60d":int(count.sum()),"nll_per_cvli":score,
                  "gain_vs_history":oldloss-score})
        date_ranges[year]=ranges
    OUT.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/"disjoint_2025_2026_monthly.csv",index=False)
    summary=frame.groupby(["year","model"],as_index=False).agg(
      n_independent_target_windows=("month","size"),
      mean_nll=("nll_per_cvli","mean"),
      average_gain_vs_historic=("gain_vs_history","mean"),
      improved_windows=("gain_vs_history",lambda z:int(np.sum(z>0))))
    summary.to_csv(OUT/"disjoint_2025_2026_summary.csv",index=False)
    protocol={"comparison":"disjoint future intervals",
      "dates":{"2025":[4,6,8,10],"2026":["2026-02-01","2026-04-02","2026-06-02"]},
      "target":"t+30..t+89 (60 days, city total conditioned)",
      "parametric_models_frozen":"all fits on 2023+2024 only",
      "holdout_reuse_warning":"2025/26 not clean untouched holdouts in overall CRTF research",
      "non_independence_warning":"spatial neighborhoods within each target are related; 4 vs 3 windows are too few for statistical validation",
      "source":"official corrected 121-bairro tensor; 2026 September excluded",
      "no_commit":True,"no_push":True,"no_deploy":True}
    (OUT/"disjoint_protocol.json").write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding="utf-8")
    print("===NONOVERLAPPING FUTURE WINDOW TEST===",flush=True)
    print(summary[["year","model","n_independent_target_windows","mean_nll",
          "average_gain_vs_historic","improved_windows"]].round(4).
          sort_values(["year","mean_nll"]).to_string(index=False),flush=True)
    print("DISJOINT_COMPLETED",flush=True)
if __name__=="__main__":
    main()

