"""Spatial falsification for lagged AMC volume signals and CVLI allocation.
No retuning on the 2025 target: use beta trained on 2023+2024.
Null comparison randomly permutes which territory receives the historical
traffic anomaly. Keep one static random permutation across all six test
months to preserve anomaly trajectories, plus within-month shuffle control.
2000 permutations are experimental, NOT proof of causality.
"""
import json
from pathlib import Path
import numpy as np,pandas as pd
from amc_spatial import (HERE,load_data,spatial_partitions,preprocess_amc,
                         reduce_counts,score,MIN_CAMERAS)
PERMS=2000
SEED=10242026
def model(base,z,beta):
    q=np.log(base)+float(beta)*z
    y=np.exp(q-q.max())
    return y/y.sum()
def main():
    x,dates,xy=load_data()
    clusters,_=spatial_partitions(xy)
    sites,paired,mapped,coords,bad=preprocess_amc(xy,clusters)
    outcomes=pd.read_csv(HERE/"amc_traffic_geo_spatial_2025_summary.csv")
    rng=np.random.default_rng(SEED)
    results=[]
    monthly=[]
    for data in outcomes.itertuples(index=False):
        k=int(data.scale);beta=float(data.beta_from_2023_2024)
        geo=reduce_counts(x,clusters[k])
        loc=sites[k]
        bymonth={}
        for r in loc.itertuples(index=False):
            bymonth.setdefault(str(r.month),{})[int(r.geo)]=(float(r.z),int(r.n_sites))
        items=[]
        for m in range(1,7):
            current=pd.Period(f"2025-{m:02d}",freq="M")
            ti=np.where(dates==current.to_timestamp())[0]
            assert len(ti)==1
            t=int(ti[0])
            observed=geo[:,t:t+current.days_in_month].sum(axis=1)
            hist=geo[:,t-365:t].sum(axis=1)
            base=(hist+.5)/(hist.sum()+.5*k)
            known=bymonth[str(current-1)]
            z=np.zeros(k)
            for ix,(delta,coverage) in known.items():z[ix]=delta
            old=score(observed,base)
            actual=score(observed,model(base,z,beta))
            monthly.append({"scale":k,"month":m,"beta":beta,
                 "NLL_baseline":old,"NLL_with_AMC":actual,"gain":old-actual})
            items.append((base,z,observed,old))
        gains=np.asarray([z["gain"] for z in monthly if z["scale"]==k])
        assert len(gains)==6
        static=[]
        dynamic=[]
        for replicate in range(PERMS):
            permutation=rng.permutation(k)
            static_acc=0.
            dynamic_acc=0.
            for base,z,obs,old in items:
                static_acc+=old-score(obs,model(base,z[permutation],beta))
                shuffle=rng.permutation(k)
                dynamic_acc+=old-score(obs,model(base,z[shuffle],beta))
            static.append(static_acc/6)
            dynamic.append(dynamic_acc/6)
        static=np.asarray(static);dynamic=np.asarray(dynamic)
        bootstrap=rng.choice(gains,size=(20000,6),replace=True).mean(axis=1)
        observed_mean=float(gains.mean())
        results.append({
            "scale":k,"beta":beta,"n_2025_months":6,
            "mean_nll_gain_actual":observed_mean,
            "months_better":int(np.sum(gains>0)),
            "exploratory_month_bootstrap_95":[float(v) for v in np.quantile(bootstrap,[.025,.975])],
            "static_site_geo_shuffle_mean_gain":float(static.mean()),
            "static_site_geo_shuffle_p_greater_equal_actual":float((1+np.sum(static>=observed_mean))/(PERMS+1)),
            "monthly_random_geo_shuffle_mean_gain":float(dynamic.mean()),
            "monthly_random_geo_shuffle_p_greater_equal_actual":float((1+np.sum(dynamic>=observed_mean))/(PERMS+1))
        })
    result=pd.DataFrame(results)
    pd.DataFrame(monthly).to_csv(HERE/"amc_spatial_monthly_ablation_2025.csv",index=False)
    (HERE/"amc_spatial_permutation_summary.json").write_text(json.dumps({
       "method":"shuffle group index of traffic anomaly, keep fixed beta from 2023+2024",
       "null_1":"one static permutation shared across 6 months",
       "null_2":"independent monthly permutations",
       "year":"2025-Jan-Jun",
       "permutations":PERMS,
       "permutation_limitation":"group cameras uneven, months only 6, mapping by centroid; not causal significance",
       "results":results,"no_commit":True,"no_push":True},ensure_ascii=False,indent=2),encoding="utf8")
    print("===SPATIAL AMC FALSIFICATION===",flush=True)
    print(json.dumps(results,indent=2,ensure_ascii=False),flush=True)
    print("SPATIAL_AMC_PERMUTATION_DONE")
if __name__=="__main__":
    main()
