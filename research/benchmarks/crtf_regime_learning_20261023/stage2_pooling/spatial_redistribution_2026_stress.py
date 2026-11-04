"""2026 partial chronological stress-check for the 2023-2024 spatial policies.
NO parameter tuning to 2026. Samples only dates whose future60 outcomes
finish by 2026-08-31. September is excluded owing to source differences.
This is an exploratory check, NOT a clean confirmatory generalization test.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from spatial_redistribution_forecast import (
    HERE,load_data,spatial_partitions,simple_geo_matrix,forecasts,loss)
def main():
    root=HERE
    protocol=json.loads((root/"spatial_redistribution_protocol.json").read_text(encoding="utf-8"))
    selected={v["method"] for v in protocol["trained_method_per_family"]}
    selected.add("long365")
    raw,dates,xy=load_data()
    dates_map={str(z.date()):i for i,z in enumerate(dates)}
    graph=simple_geo_matrix(xy)
    labels=spatial_partitions(xy)[0][35]
    rows=[]
    for month in (2,3,4,5,6):
        t=dates_map[f"2026-{month:02d}-01"]
        end=dates[t+89]
        assert end<=pd.Timestamp("2026-08-31"),str(end)
        observed=raw[:,t+30:t+90].sum(axis=1)
        assert observed.sum()>0
        by35=np.bincount(labels,weights=observed,minlength=35)
        methods=forecasts(raw,t,xy,graph)
        for name in selected:
            q=methods[name]
            agg=np.bincount(labels,weights=q,minlength=35)
            rows.append({"year":2026,"month":month,"method":name,
                "CVLI_city_future60":int(observed.sum()),
                "negloglik_per_cvli":loss(observed,q),
                "nll_geo35":loss(by35,agg),
                "centroid_error_km":float(np.linalg.norm(
                    q@xy-(observed/observed.sum())@xy))})
        print("2026_STRESS_MONTH",month,"future_end",str(end.date()),flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(root/"spatial_redistribution_2026_partial_stress.csv",index=False)
    summary=df.groupby("method",as_index=False).agg(
        n_months=("month","size"),
        mean_nll=("negloglik_per_cvli","mean"),
        mean_nll_geo35=("nll_geo35","mean"),
        mean_centroid_km=("centroid_error_km","mean"),
        total_future_cvli=("CVLI_city_future60","sum"))
    summary.to_csv(root/"spatial_redistribution_2026_partial_summary.csv",index=False)
    print("===2026 JAN-AUG DATA STRESS TEST===")
    print(summary.sort_values("mean_nll").round(3).to_string(index=False))
    print("2026_SPATIAL_STRESS_COMPLETE")
if __name__=="__main__":
    main()
