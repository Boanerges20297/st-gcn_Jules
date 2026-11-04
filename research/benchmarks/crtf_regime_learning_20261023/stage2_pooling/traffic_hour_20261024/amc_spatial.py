"""Lagged AMC traffic anomalies vs next-month spatial allocation of CVLI.
Leakage guard: issue before month M. Only VMD in M-1 and M-13 from same
camera, plus prior 365 days of CVLI, can affect prediction for month M.
Site groups assigned by pre-fixed 121 neighborhood centroids then fixed
geo20/geo35 aggregations. Monthly VMD is VOLUME, not congestion.
Training 2023-2024; 2025 Jan-Jun retrospective check with beta FROZEN.
No crime person-level outputs, no production impact.
"""
from __future__ import annotations
import json,hashlib,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
HERE=Path(__file__).resolve().parent
AMC=HERE.parent/"external_amc/volume_trafego_mensal_20250722.csv"
sys.path.insert(0,str(HERE.parent))
from run_pooling import load_data,spatial_partitions,reduce_counts
GRID=(-3.,-2.,-1.,-.5,0.,.5,1.,2.,3.)
MIN_CAMERAS=2
MAX_DIST_KM=3.0
def preprocess_amc(xy,labels):
    d=pd.read_csv(AMC,dtype={"Sitio":str})
    d["month"]=pd.PeriodIndex(d.DATA,freq="M")
    coords=d.groupby("Sitio").agg(lat=("Lat","median"),lon=("Lon","median"),
      lat_range=("Lat",lambda z:z.max()-z.min()),
      lon_range=("Lon",lambda z:z.max()-z.min()))
    bad=coords[(coords.lat_range>.005)|(coords.lon_range>.005)].index
    coords=coords.drop(index=bad)
    assert len(bad)<=4,"Unexpected device coordinate shifts"
    # Same coordinate projection as run_pooling's neighborhood xy.
    meanlat=float(coords.lat.mean())
    stationxy=np.column_stack([coords.lat.to_numpy()*111.2,
       coords.lon.to_numpy()*111.2*np.cos(np.deg2rad(meanlat))])
    # Align center projection exactly with the geo-centroid setup.
    # Minor 0.2deg difference in mean latitude has negligible distance
    # impact but beware this is not polygon-precise geocoding.
    nearest=cdist(stationxy,xy)
    idx=nearest.argmin(axis=1)
    dist=nearest[np.arange(len(coords)),idx]
    ix=pd.DataFrame({"Sitio":coords.index.to_numpy(),
          "node_index":idx,"nearest_centroid_km":dist})
    ix=ix[ix.nearest_centroid_km<=MAX_DIST_KM]
    traffic=d.merge(ix,on="Sitio",how="inner")
    before=traffic[["Sitio","month","VMD"]].copy()
    before["month"]=before.month+12
    before=before.rename(columns={"VMD":"prev_yoy_vmd"})
    paired=traffic.merge(before,on=["Sitio","month"],how="inner",
          validate="one_to_one")
    paired["delta_log_vmd"]=np.log(paired.VMD/paired.prev_yoy_vmd)
    paired["delta_log_vmd"]=paired.delta_log_vmd.clip(-.7,.7)
    # Relative traffic changes, not differences in baseline volumes of
    # rich and poor corridors. Global centering compares local vs city.
    paired["global_median"]=paired.groupby("month").delta_log_vmd.transform("median")
    paired["traffic_excess"]=paired.delta_log_vmd-paired.global_median
    mappings={}
    for k in (20,35):
        temp=paired.copy()
        temp["geo"]=labels[k][temp.node_index.to_numpy(dtype=int)]
        by=temp.groupby(["month","geo"]).traffic_excess.agg(["median","size"]).reset_index()
        by=by.rename(columns={"median":"local_excess","size":"n_sites"})
        by["z"]=by.local_excess.clip(-.5,.5)*np.minimum(1,by.n_sites/5)
        by.loc[by.n_sites<MIN_CAMERAS,"z"]=0
        mappings[k]=by
    return mappings,paired,ix,coords,bad
def score(city_counts,prob):
    p=np.maximum(np.asarray(prob,dtype=float),1e-12)
    p/=p.sum()
    return float(-np.dot(city_counts,np.log(p))/city_counts.sum())
def main():
    x,dt,xy=load_data()
    labels,_=spatial_partitions(xy)
    sites,paired,site_geo,coords,bad=preprocess_amc(xy,labels)
    rows=[]
    for scale in (20,35):
        groups=reduce_counts(x,labels[scale])
        cam=sites[scale]
        bymonth={}
        for row in cam.itertuples(index=False):
            bymonth.setdefault(row.month,{})[int(row.geo)]=(float(row.z),int(row.n_sites))
        for yy in (2023,2024,2025):
            for mm in range(1,13 if yy<2025 else 7):
                issue=pd.Period(f"{yy}-{mm:02d}",freq="M")
                monthdate=issue.to_timestamp()
                ti=np.where(dt==monthdate)[0]
                if not len(ti):continue
                t=int(ti[0])
                if t<365:continue
                end=min(len(dt),t+monthdate.days_in_month)
                if end-t<monthdate.days_in_month:continue
                prev=issue-1
                observed=groups[:,t:end].sum(axis=1)
                if int(observed.sum())<1:continue
                background=groups[:,t-365:t].sum(axis=1)
                background120=groups[:,t-120:t].sum(axis=1)
                base=(background+.5)/(background.sum()+.5*scale)
                base120=(background120+.5)/(background120.sum()+.5*scale)
                locations=bymonth.get(prev,{})
                nmatch=int(sum(n for z,n in locations.values() if n>=MIN_CAMERAS))
                nregions=int(sum(n>=MIN_CAMERAS for z,n in locations.values()))
                z=np.zeros(scale)
                for g,(delta,n) in locations.items():
                    z[g]=delta
                if nmatch<20 or nregions<4:
                    continue
                for beta in GRID:
                    scores=np.log(base)+beta*z
                    pp=np.exp(scores-np.max(scores))
                    pp/=pp.sum()
                    rows.append({"year":yy,"month":mm,"scale":scale,
                       "beta":beta,"cvli_month":int(observed.sum()),
                       "matched_sites":nmatch,"covered_regions":nregions,
                       "traffic_spatial_feature_std":float(z.std()),
                       "nll_future":score(observed,pp),
                       "nll_baseline365":score(observed,base),
                       "nll_baseline120":score(observed,base120)})
                print("EVAL",yy,mm,"GEO",scale,"sites",nmatch,
                     "regions",nregions,flush=True)
    table=pd.DataFrame(rows)
    assert not table.empty,"No valid site-month mapping"
    table.to_csv(HERE/"amc_traffic_geo_spatial_all_months.csv",index=False)
    selected=[]
    for scale in (20,35):
        train=table[(table.year<=2024)&(table.scale==scale)]
        test=table[(table.year==2025)&(table.scale==scale)]
        assert train.month.nunique()>=8 and len(test.beta.unique())==len(GRID)
        rank=train.groupby("beta").nll_future.mean().sort_values()
        best=float(rank.index[0])
        pick=test[test.beta==best]
        ref=test[test.beta==0]
        assert len(pick)==len(ref)
        monthdiff=ref.sort_values(["year","month"]).nll_future.to_numpy()-pick.sort_values(["year","month"]).nll_future.to_numpy()
        # Per-month output avoids overstating independent observations.
        selected.append({
            "scale":scale,"train_months":int(train[train.beta==best].shape[0]),
            "test_months":int(len(pick)),
            "beta_from_2023_2024":best,
            "mean_train_nll_best":float(rank.iloc[0]),
            "mean_train_nll_no_traffic":float(train[train.beta==0].nll_future.mean()),
            "test_nll_with_traffic":float(pick.nll_future.mean()),
            "test_nll_without_traffic":float(ref.nll_future.mean()),
            "test_nll_past120":float(ref.nll_baseline120.mean()),
            "mean_test_nll_gain":float(monthdiff.mean()),
            "test_months_traffic_better":int(np.sum(monthdiff>0)),
            "test_months_traffic_worse":int(np.sum(monthdiff<0)),
            "mean_test_covered_sites":float(pick.matched_sites.mean()),
            "mean_test_covered_regions":float(pick.covered_regions.mean())})
    out=pd.DataFrame(selected)
    out.to_csv(HERE/"amc_traffic_geo_spatial_2025_summary.csv",index=False)
    summary={
       "traffic_sha256":hashlib.sha256(AMC.read_bytes()).hexdigest(),
       "sensor_count_total":int(len(coords)),
       "sensor_count_bad_coordinates":int(len(bad)),
       "sensor_count_within_3km_of_centroid":int(len(site_geo)),
       "site_annual_matched_rows":int(len(paired)),
       "method":"sensor volume YoY excess normalized within month, grouped by nearest neighborhood centroid",
       "spatial_groups":[20,35],
       "geolocation_caveat":"centroid nearest matching is an approximation, not polygon geocoding",
       "source_period":"AMC 2017-01 through 2025-06; missing 2023-01",
       "crime_period":"monthly CVLI counts from frozen corrected tensor",
       "feature_timing":"traffic at month M-1 compared same sensor M-13; crimes prior 365d",
       "output":"next-month conditional distribution over territories, not CVLI total",
       "beta_selected":"from 2023-24 only, 2025 Jan-Jun no refit",
       "vmd_warning":"VMD is traffic volume, not speed or congestion",
       "zero_imputation":"when fewer than 2 cameras a group has zero excess vs city, never a zero vehicle count",
       "coverage_warning":"matched sensor coverage changes over time; no causal claim",
       "no_commit":True,"no_push":True,"no_deploy":True,
       "results":out.to_dict(orient="records")}
    (HERE/"amc_traffic_geo_spatial_protocol.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print("=== SPATIAL AMC TEST ===",flush=True)
    print(out.round(4).to_string(index=False),flush=True)
    print("SPATIAL_TRAFFIC_CVLI_DONE",flush=True)
if __name__=="__main__":
    main()
