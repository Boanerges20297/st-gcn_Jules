"""Prepare SIMPLE rolling year-over-year regime magnitude learning targets.
Observations/labels at dates after a period closed; historic scale must be
computed solely from earlier completed year-pairs. NO binary rupture label.
No model training or operational outputs.
"""
from __future__ import annotations
import calendar
import json
import numpy as np
import pandas as pd
from pathlib import Path
from simple_yoy_standard import read, OUT
K=121
def city_signals():
    source=pd.read_csv(OUT/"city_yoy_monthly_deviations.csv")
    history=source[source.month<=8].copy()
    signals=[]
    for record in history.itertuples(index=False):
        if int(record.year)<2024:
            continue
        ref=history[(history.year<int(record.year))]["yoy_absolute_pct"].mean()
        assert np.isfinite(ref) and ref>0
        target_date=f"{int(record.year)}-{int(record.month):02d}-{calendar.monthrange(int(record.year),int(record.month))[1]:02d}"
        signals.append({
            "label_date":target_date,
            "year":int(record.year),"month":int(record.month),
            "prior_city_cvli":int(record.prior_count),
            "current_city_cvli":int(record.current_count),
            "raw_year_change_pct":float(record.yoy_signed_pct),
            "past_mean_abs_yoy_reference_pct":float(ref),
            "normalized_signed_deviation":float(record.yoy_signed_pct/ref),
            "historical_scale_training_years":f"2023-{int(record.year)-1}",
            "target_is_lookahead_at_previous_yearend":True,
            "label_only_available_after":target_date
        })
    frame=pd.DataFrame(signals)
    assert len(frame)==24
    frame.to_csv(OUT/"city_yoy_learning_targets_2024_2026.csv",index=False)
    return frame
def neighborhood_signals(ts,x):
    years=np.asarray(ts.year)
    months=np.asarray(ts.month)
    ym=months<=8
    examples=[]
    yrprofiles={}
    for yr in range(2022,2027):
        yc=x[:,(years==yr)&ym].sum(axis=1).astype(float)
        city=float(yc.sum())
        assert city>0
        yrprofiles[yr]=(yc,city)
    past=[]
    annual=[]
    for year in range(2023,2027):
        a,Ac=yrprofiles[year-1]
        b,Bc=yrprofiles[year]
        # Adjusted share ratio is a scale-free way to show relative
        # territory changes after controlling for citywide CVLI pattern.
        s0=(a+.5)/(Ac+.5*K)
        s1=(b+.5)/(Bc+.5*K)
        delta=np.log(s1/s0)
        weight=np.sqrt(a+b+.5)
        m=float(np.average(np.abs(delta),weights=weight))
        reference=float(np.mean(past)) if past else None
        if year>=2024:
            assert reference is not None
            for i in range(K):
                examples.append({
                   "label_year":year,"paired_months":"Jan-Aug",
                   "territory_index":i,
                   "city_prior":int(Ac),"city_current":int(Bc),
                   "territory_prior_cvli":int(a[i]),"territory_current_cvli":int(b[i]),
                   "signed_share_change_pct":float(100*np.expm1(delta[i])),
                   "signed_log_share_change":float(delta[i]),
                   "past_reference_mean_abs_log_share":reference,
                   "normalized_signed_change":float(delta[i]/reference),
                   "count_support_prior_and_current":int(a[i]+b[i]),
                   "historic_scale_uses_year_pairs_through":year-1,
                   "label_available_after":f"{year}-08-31",
                   "percent_is_not_probability_or_binary_regime_label":True
                })
        annual.append({"year_pair":f"{year-1}->{year}",
                      "months":"Jan-Aug","city_before":int(Ac),"city_after":int(Bc),
                      "mean_abs_log_share_change":m,
                      "reference_available_before_this_year":reference})
        past.append(m)
    tbl=pd.DataFrame(examples)
    assert len(tbl)==363 and np.isfinite(tbl.normalized_signed_change).all()
    tbl.to_csv(OUT/"neighborhood_yoy_learning_targets_2024_2026.csv",index=False)
    summary=pd.DataFrame(annual)
    summary.to_csv(OUT/"territorial_jan_aug_yoy_reference.csv",index=False)
    return tbl,summary
def main():
    ts,x=read()
    a=city_signals()
    b,c=neighborhood_signals(ts,x)
    print("===DYNAMIC YEAR-ON-YEAR REFERENCE, NO FIXED %===")
    print(c.round(3).to_string(index=False))
    print("===CITY ROLLING TRAINING REFERENCES BY YEAR===")
    print(a.groupby("year").agg(
         n=("month","count"),past_standard_pct=("past_mean_abs_yoy_reference_pct","mean"),
         current_mean_signed_change_pct=("raw_year_change_pct","mean"),
         mean_abs_normalized_deviation=("normalized_signed_deviation",lambda z:float(np.mean(np.abs(z))))).round(3).to_string())
    print("===TARGET ROWS===")
    print("municipal",len(a),"territorial",len(b))
    (OUT/"learning_target_protocol.json").write_text(json.dumps({
       "output_type":"supervised continuous target only, NOT a fitted forecaster",
       "years":list(range(2024,2027)),
       "previous_years_required":"2022 & 2023 to initialize 2024 scales",
       "same_months_every_year":"January-August",
       "reference":"simple mean absolute year-to-year changes from prior completed pairs only",
       "city_change":"signed current vs year-ago same-month CVLI count in %",
       "city_normalizer":"mean historical abs YoY monthly % Jan-Aug, before target year",
       "territory_change":"log ratio of adjusted shares of municipal CVLI between matching Jan-Aug totals",
       "territory_normalizer":"mean (across earlier pairs) of weighted mean absolute log-share changes",
       "critical_guard":"continuous targets calculated only once outcome period closed; forecast features must be cut off BEFORE target period",
       "tensor_hash":"aa32f5fe829ab8345d68e67e2a19523f3886d8740c2f2b392943d29324807d24",
       "not_a_regime_detector":True,
       "no_fixed_percent_threshold":True,
       "no_commit":True,"no_push":True
    },ensure_ascii=False,indent=2),encoding="utf-8")
if __name__=="__main__":
    main()
