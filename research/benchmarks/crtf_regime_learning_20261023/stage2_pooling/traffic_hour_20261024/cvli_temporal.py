"""CVLI Fortaleza: temporal signatures, research only (hour/weekdays).
Data: corrected enriched CVLI row classification, not arbitrary crimes.
No street-level or person-level outputs. Night shift and weekday effects are
descriptive associations, not a proxy for the traffic time-of-day (unavailable).
"""
import hashlib,json
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import chi2_contingency,chi2
ROOT=Path(__file__).resolve().parents[5]
OUT=Path(__file__).resolve().parent
SOURCE=ROOT/"data/raw/dados_status_ocorrencias_gerais_ENRIQUECIDO.csv"
DAYS_START=pd.Timestamp("2022-01-01")
DAYS_END=pd.Timestamp("2026-08-31")
def load():
    cols=["tipo","cidade","data","hora","id_evento"]
    data=pd.read_csv(SOURCE,dtype=str,usecols=cols,low_memory=False)
    data=data[data.tipo.eq("cvli")&
        data.cidade.str.upper().str.strip().eq("FORTALEZA")].copy()
    data["dt"]=pd.to_datetime(data.data,errors="coerce")
    data=data[data.dt.between(DAYS_START,DAYS_END)].copy()
    data["hour"]=pd.to_numeric(data.hora.str[:2],errors="coerce")
    data["minute"]=pd.to_numeric(data.hora.str[3:5],errors="coerce")
    data["second"]=pd.to_numeric(data.hora.str[6:8],errors="coerce")
    valid=data.hour.between(0,23)&data.minute.between(0,59)&data.second.between(0,59)
    bad=int((~valid).sum())
    data=data[valid].copy()
    data["year"]=data.dt.dt.year
    data["is_weekend"]=data.dt.dt.weekday>=5
    data["weekday"]=data.dt.dt.weekday
    data["block"]=pd.Categorical(pd.cut(data.hour,bins=[-1,5,11,17,23],
        labels=["00-05","06-11","12-17","18-23"]),ordered=True)
    return data,bad
def main():
    d,bad=load()
    assert d.id_evento.nunique()==len(d),"Check duplicates/record semantics"
    counts=pd.crosstab(d.year,d.block)
    counts.to_csv(OUT/"cvli_hour6_by_year.csv")
    year_stats=d.groupby("year").agg(
        cvli=("hour","size"),
        hour_exact00=("minute",lambda x:int((x==0).sum())),
        halfhour_00_or_30=("minute",lambda x:int(x.isin([0,30]).sum())),
        seconds59=("second",lambda x:int((x==59).sum())),
        weekend_cvli=("is_weekend","sum")).reset_index()
    year_stats["share_evening_18_23"]=year_stats.year.map(
        lambda year: float(counts.loc[year,"18-23"]/counts.loc[year].sum()))
    year_stats["round_00_30_share"]=year_stats.halfhour_00_or_30/year_stats.cvli
    year_stats.to_csv(OUT/"cvli_hour_quality_and_temporal_coverage.csv",index=False)
    stable=d[d.year<=2025].copy()
    table=pd.crosstab(stable.year,stable.block)
    chi2_hour,p_hour,dof,_=chi2_contingency(table)
    cramer_v=float(np.sqrt(chi2_hour/(len(stable)*(min(table.shape)-1))))
    weekdays=pd.date_range("2022-01-01","2025-12-31",freq="D")
    exposures=pd.Series(weekdays.weekday>=5).value_counts()
    events=stable.is_weekend.value_counts()
    rate_week=float(events[True]/exposures[True])
    rate_work=float(events[False]/exposures[False])
    relative=rate_week/rate_work
    standard_error=np.sqrt(1/events[True]+1/events[False])
    ci=[float(np.exp(np.log(relative)+z*standard_error))
        for z in (-1.96,1.96)]
    # Against expected exposure fraction of days in the same 4yr period.
    expected=events.sum()*exposures/exposures.sum()
    chi2_week=float(((events-expected)**2/expected).sum())
    p_week=float(chi2.sf(chi2_week,1))
    # Structured evening/weekend interaction.
    interaction=pd.crosstab(stable.is_weekend,stable.block)
    chi2_inter,p_inter,df_inter,_=chi2_contingency(interaction)
    interaction.to_csv(OUT/"cvli_hour6_by_weekend_2022_2025.csv")
    metrics={
      "source_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
      "fortaleza_cvli_2022_2025":int(len(stable)),
      "fortaleza_cvli_2026_jan_aug":int((d.year==2026).sum()),
      "bad_timestamps":bad,
      "years_included":[2022,2023,2024,2025],
      "hour6_change_by_year_chi2":float(chi2_hour),
      "hour6_change_by_year_p":float(p_hour),
      "hour6_change_by_year_cramers_v":cramer_v,
      "weekday_exposure_adjusted_weekend_vs_weekday_daily_rate_ratio":relative,
      "weekend_rate_ratio_approx_ci95":ci,
      "weekend_rate_exposure_chi2_p":p_week,
      "weekend_hour6_interaction_p":float(p_inter),
      "hour_quality_note":"Times may be rounded and have 59-second endpoints. Six-hour blocks improve robustness but do not eliminate potential timestamp imputation.",
      "traffic_notice":"No hourly traffic measurements in official AMC monthly VMD dataset: hour-of-day causality or correlation with traffic cannot be tested from VMD.",
      "outcome_severity":"record-level CVLI, not cross-validated time of death or identity of offenders",
      "no_deploy":True,"no_commit":True}
    (OUT/"cvli_temporal_analysis_protocol.json").write_text(json.dumps(
        metrics,indent=2,ensure_ascii=False),encoding="utf-8")
    print("===HOURLY BY YEAR===\n",counts.to_string(),flush=True)
    print("===YEAR COVERAGE===\n",year_stats.round(3).to_string(index=False),flush=True)
    print("===WEEKDAY VS WEEKEND 2022-2025===")
    print("CVLI",events.to_dict(),"days",exposures.to_dict(),
        "RATE_RATIO",round(relative,3),"CI95",list(map(lambda a:round(a,3),ci)),
        "p",round(p_week,5))
    print("===YEAR HOUR DISTRIBUTION=== chi2",round(float(chi2_hour),3),"p",round(float(p_hour),5),"V",round(cramer_v,3))
    print("===WEEKEND HOUR6 INTERACTION p===",round(float(p_inter),5))
    print("TEMPORAL_CVLI_DONE")
if __name__=="__main__":
    main()

