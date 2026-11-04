"""Traffic/CVLI city-level monthly association, corrected matched-sensor panel.
Pairs the SAME camera ('Sitio') in month m and m-12, so equipment fleet
turnover does not create an artificial rise/fall in vehicle volume.
VMD is daily vehicle VOLUME, NOT measured congestion/travel speed.
Correlations are observational and exploratory, not causality.
"""
import sys,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import pearsonr,spearmanr
HERE=Path(__file__).resolve().parent
TRAFFIC=HERE.parent/"external_amc/volume_trafego_mensal_20250722.csv"
sys.path.insert(0,str(HERE.parent))
from run_pooling import load_data
def pairs():
    df=pd.read_csv(TRAFFIC,dtype={"Sitio":str})
    df["month"]=pd.PeriodIndex(df.DATA,freq="M")
    left=df[["Sitio","month","VMD"]].copy()
    right=left.rename(columns={"VMD":"prev_vmd"}).copy()
    right["month"]=right.month+12
    z=left.merge(right,on=["Sitio","month"],validate="one_to_one",how="inner")
    assert (z.VMD>0).all() and (z.prev_vmd>0).all()
    z["log_yoy_vmd"]=np.log(z.VMD/z.prev_vmd)
    agg=z.groupby("month").agg(
        sites=("Sitio","size"),
        median_log_yoy_vmd=("log_yoy_vmd","median"),
        mean_log_yoy_vmd=("log_yoy_vmd","mean")).reset_index()
    agg["month"]=agg.month.astype(str)
    return agg
def city_counts():
    x,dt,geo=load_data()
    data=pd.DataFrame({"month":dt.to_period("M"),"cvli":x.sum(axis=0)})
    month=data.groupby("month").cvli.sum()
    rows=[]
    for k,value in month.items():
        old=k-12
        if old in month.index and k>=pd.Period("2023-01") and k<=pd.Period("2025-06"):
            rows.append({"month":str(k),"year":k.year,
                         "cvli":int(value),"prior_year_cvli":int(month[old]),
                         "cvli_log_yoy":float(np.log((value+.5)/(month[old]+.5)))})
    return pd.DataFrame(rows)
def correlation(df,xcol,ycol):
    z=df[[xcol,ycol]].dropna()
    if len(z)<6 or z[xcol].std()<=0 or z[ycol].std()<=0:
        return {"n":len(z),"pearson":None,"spearman":None}
    return {"n":len(z),
       "pearson":float(pearsonr(z[xcol],z[ycol]).statistic),
       "pearson_nominal_p":float(pearsonr(z[xcol],z[ycol]).pvalue),
       "spearman":float(spearmanr(z[xcol],z[ycol]).statistic),
       "spearman_nominal_p":float(spearmanr(z[xcol],z[ycol]).pvalue)}
def main():
    traffic=pairs()
    city=city_counts()
    merged=city.merge(traffic,on="month",how="left")
    prev=traffic.copy()
    prev["month"]=(pd.PeriodIndex(prev.month,freq="M")+1).astype(str)
    prev=prev.rename(columns={
        "sites":"previous_month_sites",
        "median_log_yoy_vmd":"prev_month_median_log_yoy_vmd",
        "mean_log_yoy_vmd":"prev_month_mean_log_yoy_vmd"})
    merged=merged.merge(prev,on="month",how="left")
    # One month missing 2023-01 and 2024-01 has zero matched annual sensors.
    # >=30 site pairs is conservative enough to avoid a single-camera effect.
    lag=merged[(merged.previous_month_sites>=30)].copy()
    same=merged[(merged.sites>=30)].copy()
    lag["traffic_centered_year"]=lag.prev_month_median_log_yoy_vmd-lag.groupby("year").prev_month_median_log_yoy_vmd.transform("mean")
    lag["cvli_centered_year"]=lag.cvli_log_yoy-lag.groupby("year").cvli_log_yoy.transform("mean")
    same["traffic_centered_year"]=same.median_log_yoy_vmd-same.groupby("year").median_log_yoy_vmd.transform("mean")
    same["cvli_centered_year"]=same.cvli_log_yoy-same.groupby("year").cvli_log_yoy.transform("mean")
    results={
      "same_month":correlation(same,"median_log_yoy_vmd","cvli_log_yoy"),
      "same_month_centered_year":correlation(same,"traffic_centered_year","cvli_centered_year"),
      "previous_month_only":correlation(lag,"prev_month_median_log_yoy_vmd","cvli_log_yoy"),
      "previous_month_centered_year":correlation(lag,"traffic_centered_year","cvli_centered_year")
    }
    merged.to_csv(HERE/"amc_city_matched_site_cvli_months.csv",index=False)
    traffic.to_csv(HERE/"amc_matched_site_yoy_logchange.csv",index=False)
    protocol={
      "traffic_source":"AMC Fortaleza - Dados Abertos Volume Trafego Mensal (2017-2025/06)",
      "url":"https://dados.fortaleza.ce.gov.br/dataset/94e77a67-a8a5-4f54-a27c-f9f58c4fe176/resource/fcccc36d-50ee-488a-a814-e7e7e27f9872/download/dadosabertos_volumetrafegomensal.csv",
      "traffic_sha256":hashlib.sha256(TRAFFIC.read_bytes()).hexdigest(),
      "cvli_source":"corrected Fortaleza tensor checked SHA in run_pooling.load_data",
      "cities":"Fortaleza only",
      "coverage":"2023-02 to 2025-06, no Jan 2023 AMC and 0 annual site pairs in Jan 2024",
      "paired_sites_minimum":30,
      "explanatory_vmd":"monthly mean daily traffic VOLUME per camera, not congestion",
      "traffic_variable":"median log(VMD_month / VMD_same_site_year_ago)",
      "city_cvli_variable":"log( monthly CVLI / same calendar month last year )",
      "temporal_policy":"descriptive same month shown only as association; previous month is available before outcome period",
      "year_demeaning":"controls shared year drift within each year only, still confounded by temporal dependence",
      "correlation_warning":"not causal, year demean is not a full seasonal/spatial causal adjustment",
      "no_commit":True,"no_push":True,"no_deploy":True,
      "results":results}
    (HERE/"amc_city_correlations.json").write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding="utf-8")
    print("===MATCHED SITE CVLI===")
    print(merged[["month","cvli","prior_year_cvli","sites","previous_month_sites",
       "median_log_yoy_vmd","prev_month_median_log_yoy_vmd","cvli_log_yoy"]].round(3).to_string(index=False))
    print("===CITY ASSOCIATION===")
    print(json.dumps(results,indent=2,ensure_ascii=False))
    print("AMC_CITY_CORRELATION_DONE")
if __name__=="__main__":
    main()
