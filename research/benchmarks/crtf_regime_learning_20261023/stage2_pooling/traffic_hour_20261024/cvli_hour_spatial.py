"""Spatiotemporal CVLI signature: where do events occur by time/day?
Unlike the unconditional next-month spatial model, this model estimates
P(geo_area | time block, weekend) for a *scheduled* time window.
At future risk-map issuance, weekday and time block are known calendar
features, not future crime outcomes. Event-level time is used for
retrospective likelihood evaluation only.
2022-23 fit, 2024 hyperparameter choice; 2022-24 final fit and 2025
retrospective test. Static geometry from corrected 121-node tensor.
NO victims, coordinates, identities or tiny neighborhood scores exported.
"""
import json,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
sys.path.insert(0,str(HERE.parent))
from run_pooling import load_data,spatial_partitions
SRC=ROOT/"data/raw/dados_status_ocorrencias_gerais_ENRIQUECIDO.csv"
SHRINK=(5.,20.,80.,160.,320.,640.)
MODELS=("global","weekend","hourblock","weekend_hourblock")
def inputs(xy,partition):
    data=pd.read_csv(SRC,usecols=["tipo","cidade","data","hora","latitude","longitude","id_evento"],dtype=str,low_memory=False)
    data=data[data.tipo.eq("cvli")&data.cidade.str.strip().str.upper().eq("FORTALEZA")].copy()
    data["date"]=pd.to_datetime(data.data,errors="coerce")
    data=data[data.date.dt.year.between(2022,2025)].copy()
    data["hour"]=pd.to_numeric(data.hora.str[:2],errors="coerce")
    data["minute"]=pd.to_numeric(data.hora.str[3:5],errors="coerce")
    data["lat"]=pd.to_numeric(data.latitude,errors="coerce")
    data["lon"]=pd.to_numeric(data.longitude,errors="coerce")
    valid=(data.hour.between(0,23)&data.minute.between(0,59)&
        data.lat.between(-4.1,-3.2)&data.lon.between(-39.2,-38.1))
    excluded=int((~valid).sum())
    data=data[valid].copy()
    assert len(data)==data.id_evento.nunique()
    xyincident=np.column_stack([
        data.lat.to_numpy()*111.2,
        data.lon.to_numpy()*111.2*np.cos(np.deg2rad(-3.75))])
    nearest=cdist(xyincident,xy).argmin(axis=1)
    data["node"]=nearest
    data["year"]=data.date.dt.year
    data["month"]=data.date.dt.month
    data["weekend"]=data.date.dt.weekday.ge(5).astype(int)
    data["hourblock"]=(data.hour//6).astype(int)
    # Only aggregated geometry, centroid assignments approximate.
    data["geo"]=partition[nearest]
    return data,excluded
def category(row,model):
    if model=="global":return 0
    if model=="weekend":return int(row.weekend)
    if model=="hourblock":return int(row.hourblock)
    if model=="weekend_hourblock":return int(row.weekend)*4+int(row.hourblock)
    raise ValueError(model)
def train_model(train,k,model,alpha):
    counts=np.bincount(train.geo,minlength=k).astype(float)
    prior=(counts+.5)/(counts.sum()+.5*k)
    if model=="global":return (prior,None)
    number_categories={"weekend":2,"hourblock":4,"weekend_hourblock":8}[model]
    table=np.zeros((number_categories,k),dtype=float)
    for event in train.itertuples(index=False):
        table[category(event,model),int(event.geo)]+=1
    condition=(table+alpha*prior)
    condition=condition/condition.sum(axis=1)[:,None]
    return (prior,condition)
def score(test,trained,model):
    prior,conditional=trained
    if conditional is None:
        p=prior[test.geo.to_numpy(dtype=int)]
    else:
        cats=np.array([category(r,model) for r in test.itertuples(index=False)])
        p=conditional[cats,test.geo.to_numpy(dtype=int)]
    assert (p>0).all() and np.isfinite(p).all()
    return float(-np.log(p).mean())
def main():
    raw,dates,xy=load_data()
    groups,_=spatial_partitions(xy)
    results=[];monthly=[];model_selections=[]
    for scale in (20,35):
        d,excluded=inputs(xy,groups[scale])
        dtrain=d[d.year.isin([2022,2023])]
        dvalid=d[d.year==2024]
        dtest=d[d.year==2025]
        assert dtrain.size>0 and len(dvalid)>500 and len(dtest)>500
        candidates=[]
        for model in MODELS:
            for alpha in ((160.,) if model=="global" else SHRINK):
                fitted=train_model(dtrain,scale,model,alpha)
                validation_nll=score(dvalid,fitted,model)
                candidates.append({"model":model,"alpha":alpha,
                  "scale":scale,"nll_2024_validation":validation_nll})
        grid=pd.DataFrame(candidates)
        grid.sort_values("nll_2024_validation").to_csv(
            HERE/f"hour_geo{scale}_2024_validation.csv",index=False)
        variants=grid.sort_values("nll_2024_validation").groupby("model",sort=False).head(1)
        best=grid.sort_values("nll_2024_validation").iloc[0]
        training_final=d[d.year<=2024]
        for row in variants.itertuples(index=False):
            fitted=train_model(training_final,scale,row.model,row.alpha)
            value=score(dtest,fitted,row.model)
            results.append({"scale":scale,"model":row.model,"alpha_from_2024":row.alpha,
                "nll_2024_validation":row.nll_2024_validation,
                "nll_2025_test":value,"n_2025_cvli":len(dtest)})
            for m in range(1,13):
                subset=dtest[dtest.month==m]
                monthly.append({"scale":scale,"month":m,"model":row.model,
                    "n_test_events":len(subset),
                    "nll_2025_month":score(subset,fitted,row.model)})
        model_selections.append({"scale":scale,"best_model_from_2024":str(best.model),
            "best_alpha_from_2024":float(best.alpha),
            "excluded_invalid_hour_geo":excluded,
            "train_2022_23":len(dtrain),"validation_2024":len(dvalid),
            "test_2025":len(dtest)})
        print("SPATIOTEMPORAL_SCALE_DONE",scale,flush=True)
    summary=pd.DataFrame(results)
    summary.to_csv(HERE/"cvli_hour_spatial_2025_by_model.csv",index=False)
    m=pd.DataFrame(monthly)
    m.to_csv(HERE/"cvli_hour_spatial_2025_monthly.csv",index=False)
    errors=[]
    for scale in (20,35):
        p=m[m.scale==scale].pivot(index="month",columns="model",values="nll_2025_month")
        for name in MODELS[1:]:
            delta=p["global"]-p[name]
            errors.append({"scale":scale,"model":name,
                "n_months":len(delta),"months_better_than_unconditional":int((delta>0).sum()),
                "mean_unweighted_monthly_nll_gain":float(delta.mean())})
    met={
      "source_hash_enriched":hashlib.sha256(SRC.read_bytes()).hexdigest(),
      "population":"Fortaleza CVLI source 2022-25, 3182 source rows before invalid geo exclusion",
      "comparison_to_tensor_warning":"Yearly enriched hour counts exceed corrected tensor by 2-10 events; temporal source used only in exploratory hourly study.",
      "coordinate_assignment":"nearest of 121 historical neighborhood centroids; aggregate into 20 or 35 static clusters",
      "train":[2022,2023],"tune":[2024],"test":[2025],
      "models":list(MODELS),
      "conditional_score_interpretation":"P(territory | planned time window, weekend), not future event time leakage",
      "calendar_features":"hour6 block and calendar weekday/weekend",
      "evaluation":"conditional log probability of observed event's territory, lower NLL better",
      "warnings":"cannot attribute crime to traffic without hourly traffic series; conditional spatial map not a monthly allocation forecast",
      "no_commit":True,"no_push":True,"no_deploy":True,
      "selections":model_selections,"monthly_summary":errors}
    (HERE/"cvli_hour_spatial_protocol.json").write_text(json.dumps(met,ensure_ascii=False,indent=2),encoding="utf8")
    print("===SPATIAL_TIME_2025_BY_MODEL===",flush=True)
    print(summary.round(4).to_string(index=False),flush=True)
    print("===SPATIAL_TIME_MONTHLY_GAINS===",flush=True)
    print(pd.DataFrame(errors).round(5).to_string(index=False),flush=True)
    print("CVLI_HOUR_SPATIAL_DONE",flush=True)
if __name__=="__main__":
    main()


