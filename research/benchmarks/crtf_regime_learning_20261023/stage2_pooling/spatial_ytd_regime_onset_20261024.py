"""Point-in-time spatial redistribution signatures in Fortaleza CVLI.
At first day of a month, compare JAN through PREVIOUS MONTH of current year
with the same completed months of prior year. This uses no future records,
and can determine whether the redistribution signature was visible before
the end of the year. No causation or inference of offender relocation.
Conditional Monte Carlo hypergeometric null respects unequal CVLI volumes.
Repeated sequential monthly tests are dependent and exploratory.
"""
from __future__ import annotations
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run_pooling import load_data,spatial_partitions
N_MC=4000
SCALES=(12,20,35,121)
YR=range(2023,2027)
def run():
    x,dates,xy=load_data()
    labels,_=spatial_partitions(xy)
    rng=np.random.default_rng(20261024)
    rows=[]
    for year in YR:
        for first_month in range(2,10):
            # Issue on first day of this month; only completed Jan..month-1.
            # Thus September 2026 uses August 2026 but not September itself.
            this=(dates.year==year)&(dates.month<first_month)
            prior=(dates.year==year-1)&(dates.month<first_month)
            if not np.any(this) or not np.any(prior):continue
            a=x[:,prior].sum(axis=1)
            b=x[:,this].sum(axis=1)
            for k in SCALES:
                ids=labels[k]
                older=np.bincount(ids,weights=a,minlength=k).astype(int)
                recent=np.bincount(ids,weights=b,minlength=k).astype(int)
                n0=int(older.sum());n1=int(recent.sum())
                if min(n0,n1)<15:continue
                obs=.5*np.abs(older/n0-recent/n1).sum()
                combined=older+recent
                h=rng.multivariate_hypergeometric(combined,n0,size=N_MC)
                remaining=combined[None,:]-h
                null=.5*np.abs(h/n0-remaining/n1).sum(axis=1)
                p=(1+np.sum(null>=obs))/(N_MC+1)
                rows.append({
                  "issue_date":f"{year}-{first_month:02d}-01",
                  "year":year,"issue_month":first_month,"completed_months":first_month-1,
                  "scale":k,"prior_year_cvli":n0,"this_year_cvli":n1,
                  "observed_tv":float(obs),
                  "null_mean_tv":float(null.mean()),
                  "null_p95_tv":float(np.quantile(null,.95)),
                  "excess_tv":float(obs-null.mean()),
                  "empirical_p":float(p),
                  "above_null95":bool(obs>np.quantile(null,.95)),
                  "point_in_time_only":True})
            print("YTD_REORG",year,first_month,"done",flush=True)
    results=pd.DataFrame(rows)
    results.to_csv(HERE/"spatial_year_to_date_point_in_time_evidence.csv",index=False)
    summary=[]
    for (year,scale),part in results.groupby(["year","scale"]):
        part=part.sort_values("issue_month")
        positive=part.empirical_p.to_numpy()<=.05
        any2=[int(part.issue_month.iloc[j]) for j in range(1,len(part))
              if positive[j] and positive[j-1]]
        summary.append({
           "year":int(year),"scale":int(scale),
           "n_issues":len(part),
           "first_single_month_alert":str(part[positive].issue_date.iloc[0])
                 if np.any(positive) else None,
           "first_two_consecutive_signals_date":f"{year}-{any2[0]:02d}-01" if any2 else None,
           "p_at_last_issue":float(part.empirical_p.iloc[-1]),
           "tv_at_last_issue":float(part.observed_tv.iloc[-1]),
           "null95_at_last_issue":float(part.null_p95_tv.iloc[-1]),
           "n_positive_issues":int(positive.sum())})
    frame=pd.DataFrame(summary)
    frame.to_csv(HERE/"spatial_ytd_onset_by_year_scale.csv",index=False)
    print("===POINT_IN_TIME 2026 EVOLUTION===",flush=True)
    print(results[(results.year==2026)&(results.scale.isin([12,35]))]
        [["issue_date","scale","prior_year_cvli","this_year_cvli",
          "observed_tv","null_p95_tv","empirical_p"]].round(4).to_string(index=False),flush=True)
    print("===FIRST SEQUENTIAL EVIDENCE BY YEAR AND SCALE===",flush=True)
    print(frame[["year","scale","first_single_month_alert",
                 "first_two_consecutive_signals_date",
                 "tv_at_last_issue","p_at_last_issue"]].round(4).to_string(index=False),flush=True)
    metadata={
      "protocol_date":"2026-10-24",
      "question":"When was the same-months YoY spatial CVLI redistribution visible using only data already available?",
      "issue":"first of month, compare completed Jan..prior month with same months previous year",
      "null":"conditional two-sample hypergeometric at same spatial resolution, unequal year totals",
      "replicates":N_MC,
      "scales":list(SCALES),
      "sequential_threshold":"p<.05 used descriptively, consecutive months correlated; not calibrated familywise early-warning precision",
      "lookahead_guard":"date mask prevents accessing any crime observed on/after issue date",
      "sep_2026_handling":"Sep1 issue can use Jan-Aug; September occurrences never accessed",
      "source_quality":"2026 local 199 vs SSPDS 193; 2025 522 vs 524, reconciliation needed",
      "interpretation":"descriptive shifts of geographic victimization shares, no offender paths",
      "no_commit":True,"no_push":True,"no_deploy":True}
    (HERE/"spatial_ytd_onset_protocol.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding="utf-8")
    print("POINT_IN_TIME_REORG_AUDIT_COMPLETE",flush=True)
if __name__=="__main__":
    run()
