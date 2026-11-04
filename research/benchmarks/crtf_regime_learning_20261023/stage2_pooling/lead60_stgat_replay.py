"""Replay frozen ST-GAT/Poisson for 20% sustained 61-d operational hypothesis.
No model refit; 21 chronological 2023-2025 issues. At t use only existing
model scores, label future days t+30..t+90 (61 daily trailing30 windows).
Two 30d future blocks must each have >=2 CVLI. Distinct episodes deduped
by year/neighborhood/direction for diagnostics, not independent training data.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]
BENCH=ROOT/"research/benchmarks"
OUT=Path(__file__).resolve().parent/"lead60_replay"
sys.path.insert(0,str(BENCH))
import crtf_rupture_lead30_20261023 as ex
METHODS=("recency120","poisson","stgat_raw","stgat_operational",
         "stgat_surprise_vs_120","share_momentum_30_vs_90",
         "operational_surprise_vs_120")
def main():
    full=ex.engine.load(ex.SRC)
    x=full["node_features"][:,:,0]
    dates=pd.DatetimeIndex(full["dates"])
    dix={str(a.date()):i for i,a in enumerate(dates)}
    assert len(full["nodes_gdf"])==121
    rows=[]
    positives=[]
    for yr in (2023,2024,2025):
        model,poisson=ex.checked_load(yr,ex.HASH)
        for mo in (4,5,6,7,8,9,10):
            dt=f"{yr}-{mo:02d}-01"
            t=dix[dt]
            pool=np.asarray(ex.engine.rolling_indices(full,t,60),dtype=int)
            scores=ex.score_methods(full,t,pool,model,poisson)
            h=x[:,t-120:t].sum(axis=1)
            before=(h+.5)/(h.sum()+.5*121)
            w1=x[:,t+30:t+60].sum(axis=1)
            w2=x[:,t+60:t+90].sum(axis=1)
            roll=np.stack([x[:,t+u-29:t+u+1].sum(axis=1)
                           for u in range(30,91)],axis=1)
            delta=(roll+.5)/(roll.sum(axis=0)+.5*121)/before[:,None]-1
            gate=(w1>=2)&(w2>=2)
            targets={"alta":gate&np.all(delta>=.2,axis=1),
                     "queda":gate&np.all(delta<=-.2,axis=1)}
            for direction,label in targets.items():
                for index in np.where(label)[0]:
                    positives.append((yr,mo,int(index),direction))
                for method in METHODS:
                    values=np.asarray(scores[method],dtype=float)
                    assert len(values)==60 and np.isfinite(values).all()
                    # NOT a trained recovery predictor: just invert scores.
                    sign=1 if direction=="alta" else -1
                    order=np.argsort(-sign*values,kind="stable")
                    rows.append({"year":yr,"month":mo,"direction":direction,
                       "method":method,"positive_city":int(label.sum()),
                       "positive_in_pool":int(label[pool].sum()),
                       "hits_top10":int(label[pool[order[:10]]].sum()),
                       "hits_top20":int(label[pool[order[:20]]].sum())})
            print("REPLAY",dt,
                  "up",int(targets["alta"].sum()),
                  "down",int(targets["queda"].sum()),flush=True)
    assert len(rows)==21*2*len(METHODS)
    df=pd.DataFrame(rows)
    edf=pd.DataFrame(positives,columns=["year","month","neighborhood_index","direction"])
    distinct=len(edf.drop_duplicates(["year","neighborhood_index","direction"]))
    assert len(edf)==16 and distinct==15,(len(edf),distinct)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT/"operational_lead60_method_by_cutoff.csv",index=False)
    summary=df.groupby(["direction","method"],as_index=False).agg(
       positive_city=("positive_city","sum"),
       positive_in_pool=("positive_in_pool","sum"),
       hits10=("hits_top10","sum"),
       hits20=("hits_top20","sum"))
    summary["top10_precision_over_21_issues"]=summary.hits10/210
    summary.to_csv(OUT/"operational_lead60_score_summary.csv",index=False)
    annual=df.groupby(["year","direction","method"],as_index=False).agg(
       positives=("positive_city","sum"),hits10=("hits_top10","sum"))
    annual.to_csv(OUT/"operational_lead60_by_year.csv",index=False)
    print("INDEPENDENT_NEIGHBORHOOD_YEAR_DIRECTION",distinct)
    print("ALL_SCORING_AGGREGATES")
    print(summary.to_string(index=False))
    print("BY_YEAR")
    print(annual[annual.method.isin(["share_momentum_30_vs_90",
                "stgat_surprise_vs_120"])].to_string(index=False))
    print("REPLAY_COMPLETE",flush=True)
if __name__=="__main__":
    main()
