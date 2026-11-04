"""Simple historical year-over-year deviation baseline for CRTF.
No arbitrary change threshold. Establish one unitless standard using the
MEAN of historical absolute log changes, with magnitudes also shown as
percentages for interpretation. Same months compared year-on-year.
2026 compared to 2025 JAN-AUG ONLY due to SSPDS Sep incompleteness.
City and local-share series are distinguished. For local data, 121 areas
can have zero prior cases: Jeffreys +0.5 per neighborhood yields finite
scores, but low counts remain uncertain (not certified ruptures).
Outputs are aggregate only. No training, operational calls, commit or push.
"""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import pickle
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/runtime/research/cvli_rebuilt_20261022/all_official/processed_fortaleza.pkl"
SHA = "aa32f5fe829ab8345d68e67e2a19523f3886d8740c2f2b392943d29324807d24"
K=121
def read():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==SHA, "Source changed"
    with SOURCE.open("rb") as handle:data=pickle.load(handle)
    ts=pd.DatetimeIndex(pd.to_datetime(data["dates"]))
    counts=np.asarray(data["node_features"][:,:,0])
    assert counts.shape[0]==K and counts.shape[1]==len(ts)
    assert np.all(np.isfinite(counts)) and np.all(counts>=0)
    assert np.allclose(counts,np.rint(counts))
    return ts,counts.astype(int)
def monthly_city(ts, x):
    data=pd.DataFrame({"date":ts,"city_cvli":x.sum(axis=0)})
    data=data[(data.date>=pd.Timestamp("2022-01-01"))&
              (data.date<=pd.Timestamp("2026-08-31"))]
    month=data.set_index("date").resample("MS").agg(city_cvli=("city_cvli","sum"))
    month["year"]=month.index.year
    month["month"]=month.index.month
    pairs=[]
    look={(int(y),int(m)):int(n) for y,m,n in month[["year","month","city_cvli"]].itertuples(index=False,name=None)}
    for year in range(2023,2027):
        stop=8 if year==2026 else 12
        for m in range(1,stop+1):
            a=look[(year-1,m)]
            b=look[(year,m)]
            pairs.append({"year":year,"month":m,"year_pair":f"{year-1}->{year}",
                          "prior_count":a,"current_count":b,
                          "yoy_signed_pct":(b/a-1)*100 if a else float("nan"),
                          "yoy_absolute_pct":abs((b/a-1)*100) if a else float("nan"),
                          "yoy_log_change":float(np.log((b+.5)/(a+.5))),
                          "coverage":"Jan-Aug" if year==2026 else "Jan-Dec"})
    frame=pd.DataFrame(pairs)
    frame.to_csv(OUT/"city_yoy_monthly_deviations.csv",index=False)
    return frame,month
def paired_years(ts,x):
    years=np.asarray(ts.year)
    months=np.asarray(ts.month)
    # All complete years paired; 2026 only Jan-Aug against Jan-Aug 2025.
    pairs=[]
    for yr in (2023,2024,2025,2026):
        ym=months<=8 if yr==2026 else np.ones(len(months),dtype=bool)
        ma=(years==yr-1)&ym
        mb=(years==yr)&ym
        before=x[:,ma].sum(axis=1).astype(float)
        after=x[:,mb].sum(axis=1).astype(float)
        Nbefore=float(before.sum());Nafter=float(after.sum())
        assert Nbefore>0 and Nafter>0
        # Shares normalize out common city trend. 0.5 avoids dividing by zero
        # at each territory; no one-shot "20%" label is introduced.
        prior_share=(before+.5)/(Nbefore+.5*K)
        next_share=(after+.5)/(Nafter+.5*K)
        log_delta=np.log(next_share/prior_share)
        raw_delta_pct=np.expm1(log_delta)*100
        weight=np.sqrt(before+after+.5)
        std=float(np.average(np.abs(log_delta),weights=weight))
        # Arithmetic mean and median give complementary intuitive summaries;
        # 'typical change %' = mean |exp(logdiff)-1| weighted by event counts.
        mean_abs_pct=float(np.average(np.abs(raw_delta_pct),weights=weight))
        median_abs_pct=float(np.median(np.abs(raw_delta_pct)))
        significant_volume=int(np.sum((before+after)>=5))
        pairs.append({"year_pair":f"{yr-1}->{yr}",
                      "coverage":"Jan-Aug" if yr==2026 else "Jan-Dec",
                      "city_prior":int(Nbefore),"city_current":int(Nafter),
                      "city_signed_pct":round((Nafter/Nbefore-1)*100,3),
                      "mean_abs_local_share_pct_weighted":mean_abs_pct,
                      "median_abs_local_share_pct_unweighted":median_abs_pct,
                      "mean_abs_local_log_change_weighted":std,
                      "territories_min5_events":significant_volume,
                      "n_territories":K})
    result=pd.DataFrame(pairs)
    result.to_csv(OUT/"territorial_annual_yoy_aggregate.csv",index=False)
    return result
def summarize(city,territory):
    # Simple empirical scale: mean of observed absolute YoY monthly city
    # deviations, available since Jan 2022. No cut-point/threshold.
    typical_pct=float(city.yoy_absolute_pct.dropna().mean())
    median_pct=float(city.yoy_absolute_pct.dropna().median())
    p75=float(city.yoy_absolute_pct.dropna().quantile(.75))
    # Territory scale: mean of yearly mean|log share ratio| across four pairs.
    # Log deviations express x-fold shifts symmetrically for up/down.
    territory_log=float(territory.mean_abs_local_log_change_weighted.mean())
    typical_local_up_pct=float(100*(np.exp(territory_log)-1))
    typical_local_down_pct=float(100*(1-np.exp(-territory_log)))
    yoy_year=city.groupby("year_pair",sort=True).agg(
        n_months=("month","size"),
        mean_abs_city_pct=("yoy_absolute_pct","mean"),
        median_abs_city_pct=("yoy_absolute_pct","median"),
        signed_mean_city_pct=("yoy_signed_pct","mean"),
        city_monthly_deviation_std=("yoy_signed_pct","std")).reset_index()
    yoy_year.to_csv(OUT/"city_yoy_year_pairs.csv",index=False)
    # For a FAIR comparison with partial 2026, all pairs must use Jan-Aug.
    jan_aug=city[city.month<=8].copy()
    period_agg=jan_aug.groupby("year_pair",sort=True).agg(
        months=("month","size"),
        mean_abs_yoy_pct=("yoy_absolute_pct","mean"),
        median_abs_yoy_pct=("yoy_absolute_pct","median"),
        mean_signed_yoy_pct=("yoy_signed_pct","mean")).reset_index()
    period_agg.to_csv(OUT/"city_yoy_jan_aug_all_years.csv",index=False)
    baseline=jan_aug[jan_aug.year<=2025]
    future=jan_aug[jan_aug.year==2026]
    normal_abs=float(baseline.yoy_absolute_pct.mean())
    normal_median=float(baseline.yoy_absolute_pct.median())
    test_abs=float(future.yoy_absolute_pct.mean())
    ratio=float(test_abs/normal_abs)
    territory_baseline=float(territory.iloc[:3].mean_abs_local_log_change_weighted.mean())
    # Also put all geographic snapshots on an identical Jan-Aug basis in a
    # separate diagnostic; do not redefine the full-year 2022-2025 series.
    metrics={
        "tensor_sha256":SHA,
        "reference_years_start":2022,
        "city_n_yoy_month_pairs":int(len(city)),
        "city_jan_aug_baseline_month_pairs_2023_2025":int(len(baseline)),
        "city_jan_aug_baseline_mean_abs_yoy_pct":round(normal_abs,3),
        "city_jan_aug_baseline_median_abs_yoy_pct":round(normal_median,3),
        "city_jan_aug_2026_mean_abs_yoy_pct":round(test_abs,3),
        "city_jan_aug_2026_to_prior_norm_ratio":round(ratio,3),
        "territorial_log_reference_excluding_2026":round(territory_baseline,6),
        "city_jan_aug_pairs":period_agg.to_dict(orient="records"),
        "city_typical_mean_absolute_yoy_pct":round(typical_pct,3),
        "city_median_absolute_yoy_pct":round(median_pct,3),
        "city_p75_absolute_yoy_pct":round(p75,3),
        "territorial_reference_mean_abs_log_share_yoy_weighted":round(territory_log,6),
        "territorial_equivalent_increase_pct":round(typical_local_up_pct,3),
        "territorial_equivalent_decrease_pct":round(typical_local_down_pct,3),
        "mean_abs_weighted_local_share_pct_by_pair": {
            str(a.year_pair):round(float(a.mean_abs_local_share_pct_weighted),2)
            for a in territory.itertuples()},
        "year_pairs":[str(z) for z in territory.year_pair],
        "partial_2026_handling":"Jan-Aug 2026 versus Jan-Aug 2025 only; Sep 2026 excluded",
        "zero_handling":"add half event to each of 121 territory shares",
        "local_weights":"sqrt(prior+current+0.5), for a common citywide scale",
        "interpretation":"This is OBSERVED historical variability; not learned rupture probability, not a fixed threshold",
        "training_leakage_guard":"In any future temporal fold, fit scale only using year pairs COMPLETED before the fold's forecast date",
        "production_untouched":True,"git_unchanged":True,
    }
    (OUT/"empirical_standard.json").write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding="utf-8")
    print("===FORTALEZA MONTH MATCHED CITY CVLI===")
    print(yoy_year.round(2).to_string(index=False))
    print("===TERRITORIAL CHANGE IN SHARE OF CITY===")
    print(territory.round(2).to_string(index=False))
    print("===JAN-AUG, SAME MONTHS FOR ALL YEAR PAIRS===")
    print(period_agg.round(2).to_string(index=False))
    print("===SIMPLE HISTORICAL STANDARD===")
    print(json.dumps({k:metrics[k] for k in (
        "city_jan_aug_baseline_mean_abs_yoy_pct",
        "city_jan_aug_2026_mean_abs_yoy_pct",
        "city_jan_aug_2026_to_prior_norm_ratio",
        "territorial_log_reference_excluding_2026",
        "city_typical_mean_absolute_yoy_pct","city_median_absolute_yoy_pct",
        "territorial_reference_mean_abs_log_share_yoy_weighted",
        "territorial_equivalent_increase_pct","territorial_equivalent_decrease_pct")},indent=2))
    return metrics
def main():
    ts,x=read()
    c,m=monthly_city(ts,x)
    t=paired_years(ts,x)
    summarize(c,t)
if __name__=="__main__":
    main()
