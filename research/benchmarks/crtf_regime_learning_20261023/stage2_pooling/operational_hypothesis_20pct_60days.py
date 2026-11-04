"""Test user operational hypothesis, do not assume it is proven.
Hypothesis: >=20% signed year-on-year change sustained for >60 consecutive
calendar days could mean drastic regime shift. A 30-day trailing rolling
rate compared to the corresponding 30-day window a year earlier tests
persistence at daily resolution. The reference data are from the CVLI
corrected 121-neighborhood tensor; 2026 ends on 31 August (SSPDS caveat).
Overlapping trailing windows create autocorrelation; independent calendar-
month checks are reported separately and are *not* independent trials.
"""
from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
import numpy as np
from simple_yoy_standard import OUT,read
EFFECT=.20
MIN_RUN=61
END=pd.Timestamp("2026-08-31")
def monthly_runs():
    src=pd.read_csv(OUT/"city_yoy_monthly_deviations.csv")
    src=src.sort_values(["year","month"])
    src["month_date"]=pd.to_datetime(
       src.year.astype(str)+"-"+src.month.astype(str)+"-01")
    src["category"]=np.where(src.yoy_signed_pct>=EFFECT*100,"alta",
                        np.where(src.yoy_signed_pct<=-EFFECT*100,"queda","normal"))
    runs=[]
    group=[]
    for obs in src.itertuples(index=False):
        if obs.category!="normal" and group and obs.category==group[-1].category and (
            obs.month_date.to_period("M").ordinal==group[-1].month_date.to_period("M").ordinal+1):
            group.append(obs)
        else:
            if len(group)>=3:runs.append(group)
            group=[obs] if obs.category!="normal" else []
    if len(group)>=3:runs.append(group)
    out=pd.DataFrame([{
        "start_month":str(items[0].month_date.date()),
        "end_month":str(items[-1].month_date.date()),
        "months":len(items),
        "direction":items[0].category,
        "mean_signed_yoy_pct":round(float(np.mean([z.yoy_signed_pct for z in items])),2),
        "min_abs_monthly_change_pct":round(float(min(abs(z.yoy_signed_pct) for z in items)),2),
        "definition":"3+ complete consecutive months of >=20% in one direction"
    } for items in runs])
    out.to_csv(OUT/"city_operational_hypothesis_monthly_runs.csv",index=False)
    return out
def trailing_window_runs():
    ts,counts=read()
    city=pd.Series(counts.sum(axis=0),index=ts).loc[:END]
    assert city.index.is_unique and city.index.is_monotonic_increasing
    full_index=pd.date_range(city.index.min(),END,freq="D")
    assert len(city)==len(full_index)
    series=city.reindex(full_index)
    daily=series.rolling(30,min_periods=30).sum()
    dates=daily.index[daily.index>=pd.Timestamp("2023-01-30")]
    records=[]
    for today in dates:
        previous=today-pd.DateOffset(years=1)
        if previous not in daily.index:
            continue
        a=float(daily.loc[previous])
        b=float(daily.loc[today])
        if a<=0: continue
        pct=(b/a-1)*100
        direction="alta" if pct>=20 else "queda" if pct<=-20 else "normal"
        records.append((today,pct,direction,int(a),int(b)))
    block=[];runs=[]
    for today,pct,direction,a,b in records:
        if direction!="normal" and block and direction==block[-1][2] and today==block[-1][0]+pd.Timedelta(days=1):
            block.append((today,pct,direction,a,b))
        else:
            if len(block)>=MIN_RUN:runs.append(block)
            block=[(today,pct,direction,a,b)] if direction!="normal" else []
    if len(block)>=MIN_RUN:runs.append(block)
    out=pd.DataFrame([{
        "start_date":str(block[0][0].date()),
        "end_date":str(block[-1][0].date()),
        "run_days":len(block),
        "direction":block[0][2],
        "mean_yoy_pct":round(float(np.mean([x[1] for x in block])),2),
        "minimum_abs_yoy_pct":round(float(min(abs(x[1]) for x in block)),2),
        "mean_city_events_previous_30d":round(float(np.mean([x[3] for x in block])),2),
        "mean_city_events_current_30d":round(float(np.mean([x[4] for x in block])),2),
        "definition":"30-day rolling city CVLI YOY vs same day prior year; >=20% for >=61 days",
        "warning":"Overlapping 30-day windows induce serial dependence; descriptive only",
    } for block in runs])
    out.to_csv(OUT/"city_operational_hypothesis_61day_runs.csv",index=False)
    return out,records
def main():
    months=monthly_runs()
    runs,all_dates=trailing_window_runs()
    assert all(x>60 for x in runs.run_days), "Incorrect persistence"
    metrics={
        "hypothesis_source":"Field-operational user hypothesis, not posthoc invented threshold",
        "threshold_change_abs_pct":20,
        "minimum_persistence_calendar_days":61,
        "reference":"30-day trailing sum versus same trailing 30-day period one calendar year before",
        "monthly_crosscheck":"3 or more complete calendar months with same-sign absolute YoY >=20%",
        "tensor_hash":"aa32f5fe829ab8345d68e67e2a19523f3886d8740c2f2b392943d29324807d24",
        "reported_through":"2026-08-31",
        "n_eligible_daily_observations":len(all_dates),
        "n_61day_runs":len(runs),
        "n_monthly_3period_runs":len(months),
        "limits":"A >=61 day run of overlapping 30-day windows is not 61 independent observations, and does not prove causal structural regime shift.",
        "next_test":"compare against null historical distribution; then test territorial scales / ST-GAT lead time and alarm precision",
        "no_future_data_for_detection":"The historical comparison and 30d trailing sum use data <= issue date.",
        "no_commit":True,"no_push":True
    }
    (OUT/"city_operational_hypothesis_20_60_protocol.json").write_text(
        json.dumps(metrics,indent=2,ensure_ascii=False),encoding="utf-8")
    print("MONTHLY CONSECUTIVE CONTROLS")
    print(months.to_string(index=False))
    print("DAILY ROLLING >=61 DAYS")
    print(runs.to_string(index=False))
    print("HYPOTHESIS_DIAGNOSTIC_COMPLETE")
if __name__=="__main__":
    main()
