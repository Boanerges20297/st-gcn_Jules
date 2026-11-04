"""Research: persistence and destination-forecast overlap.
Point-in-time forecasts, retrospective 20% field-hypothesis labels.
Two independent future 30d windows signal preliminary persistence,
BUT DO NOT imply more than 60 consecutive days.
The stricter 61 consecutive trailing30 observations are serially
overlapping and also cannot be interpreted as 61 independent intervals.
No ranking or name of individual places is exported.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from spatial_destination_capture_20261025 import (
    OUT,DATES,PARTITIONS,aggregation,chosen_indices,candidate_gain_predictions)
from run_pooling import load_data,spatial_partitions
from spatial_redistribution_forecast import simple_geo_matrix
MIN_EVENTS_EACH_30D=2
FIELD_THRESHOLD=.20
FUTURE_ROLLING_DAYS=61
def main():
    raw,dates,xy=load_data()
    idate={str(d.date()):i for i,d in enumerate(dates)}
    labels=spatial_partitions(xy)[0]
    W=simple_geo_matrix(xy)
    rows=[];years=[]
    for year,issue_dates in DATES.items():
        for issue in issue_dates:
            t=idate[issue]
            assert dates[t+90]<=pd.Timestamp("2026-08-31")
            forecast=candidate_gain_predictions(raw,t,xy,W)
            one=raw[:,t+30:t+60].sum(axis=1)
            two=raw[:,t+60:t+90].sum(axis=1)
            raw_window=np.stack([
                raw[:,t+end-29:t+end+1].sum(axis=1)
                for end in range(30,91)],axis=1)
            assert raw_window.shape==(121,FUTURE_ROLLING_DAYS)
            for k,topk in PARTITIONS:
                group_ids=labels[k]
                q=aggregation(forecast["static_historical_hotspot"],group_ids,k)
                f1=aggregation(one,group_ids,k)
                f2=aggregation(two,group_ids,k)
                window=np.zeros((k,FUTURE_ROLLING_DAYS),dtype=float)
                for ri in range(FUTURE_ROLLING_DAYS):
                    window[:,ri]=aggregation(raw_window[:,ri],group_ids,k)
                assert np.all(window.sum(axis=0)>0)
                support=(f1>=MIN_EVENTS_EACH_30D)&(f2>=MIN_EVENTS_EACH_30D)
                delta1=(f1/f1.sum())/q-1
                delta2=(f2/f2.sum())/q-1
                ratio=window/window.sum(axis=0)[None,:]/q[:,None]-1
                up2=support&(delta1>=FIELD_THRESHOLD)&(delta2>=FIELD_THRESHOLD)
                down2=support&(delta1<=-FIELD_THRESHOLD)&(delta2<=-FIELD_THRESHOLD)
                up61=support&np.all(ratio>=FIELD_THRESHOLD,axis=1)
                down61=support&np.all(ratio<=-FIELD_THRESHOLD,axis=1)
                # A 61-day continuous rolling condition MAY include
                # the t+1..29 issue buffer, thus is not logically
                # guaranteed to satisfy both future30d block criteria.
                for method,p in forecast.items():
                    group=aggregation(p,group_ids,k)
                    idx=chosen_indices(group,q,topk,method)
                    rows.append({
                      "year":year,"issue_date":issue,"n_groups":k,
                      "method":method,"topk":topk,
                      "up_two30_count":int(up2.sum()),
                      "down_two30_count":int(down2.sum()),
                      "up_strict61_count":int(up61.sum()),
                      "down_strict61_count":int(down61.sum()),
                      "topk_hits_up_two30":int(up2[idx].sum()),
                      "topk_hits_up_strict61":int(up61[idx].sum()),
                      "future_cvli_60d":int(f1.sum()+f2.sum())
                    })
            print("PERSISTENCE_ISSUE",issue,"COMPLETE",flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"destination_persistence_by_issue.csv",index=False)
    summ=df.groupby(["year","n_groups","method"],as_index=False).agg(
       windows=("issue_date","count"),
       up_two30=("up_two30_count","sum"),
       down_two30=("down_two30_count","sum"),
       up_strict61=("up_strict61_count","sum"),
       down_strict61=("down_strict61_count","sum"),
       up_two30_topk_hits=("topk_hits_up_two30","sum"),
       up_strict61_topk_hits=("topk_hits_up_strict61","sum"))
    summ.to_csv(OUT/"destination_persistence_year_summary.csv",index=False)
    protocol={
      "threshold":FIELD_THRESHOLD,
      "hypothesis":"Field 20% persistence beyond 60d; currently descriptive, not a confirmed scientific rupture",
      "min_events":"2 events in EACH of two future independent 30-day blocks",
      "preliminary_label":"positive share change vs historical365 group baseline in both future t+30..59 and t+60..89",
      "strict_label":"61 consecutive overlapping trailing30 CVLI-share observations above/below 20% reference, windows ending t+30..90, support2 in each future30d block",
      "strict_limitation":"overlapping windows not 61 independent observations and partly overlap the 30d lead buffer",
      "issue_cutoffs":"2025 4 disjoint 60d outcomes; 2026 3 disjoint 60d outcomes through Aug31",
      "point_in_time":"predictions only use t-365..t-1",
      "research_uses_existing_study":"no parameter tuning, only checks receiver-label overlap",
      "no_commit":True,"no_push":True,"no_deploy":True
    }
    (OUT/"destination_persistence_protocol.json").write_text(
      json.dumps(protocol,indent=2,ensure_ascii=False),encoding="utf-8")
    print("===DESTINATION PERSISTENCE RESULTS===",flush=True)
    print(summ[["year","n_groups","method","up_two30","up_strict61",
      "up_two30_topk_hits","up_strict61_topk_hits","down_strict61"]].to_string(index=False),flush=True)
    print("DESTINATION_PERSISTENCE_COMPLETE",flush=True)
if __name__=="__main__":
    main()
