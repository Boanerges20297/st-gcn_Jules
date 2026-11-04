"""CRTF multitarget experimental head: magnitude, upward and downward persistence.
The original ST-GAT/Poisson checkpoints are FROZEN. At date t predict
(a) signed magnitude of city-share shift in future t+30..89 and (b) length
of the longest uninterrupted run of a >=20% increase or decrease among
61 future trailing-30d observations ending t+30..t+90.
The +/-20% comparator is an OPERATIONAL FIELD HYPOTHESIS used to give
persistence a meaning. It is not a fitted probability or proof of a regime.
Train initial 2023; choose ridge regularization with 2024; refit using
2023+2024; evaluate once on already-explored retrospective year 2025.
Compare historical-only, neural-only and historical+neural. No commit,
deploy, data mutation or ST-GAT weights modified.
"""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
BENCH=ROOT/"research/benchmarks"
sys.path.insert(0,str(BENCH))
import crtf_rupture_lead30_20261023 as ex
YEARS=(2023,2024,2025)
MONTHS=(4,5,6,7,8,9,10)
ALPHAS=(.1,1.,10.,100.,1000.)
TASKS=("signed_log_magnitude","longest_up_streak_61_normalized",
       "longest_down_streak_61_normalized")
FEAT={
 "historical_only":list(range(6)),
 "history_plus_stgat":list(range(6))+[6,9],
 "history_plus_poisson":list(range(6))+[8],
 "stgat_only":[6,9],
 "all_inputs":list(range(11))
}
def longest_true_streak(masks):
    masks=np.asarray(masks,dtype=bool)
    assert masks.ndim==2
    out=np.zeros(masks.shape[0],dtype=int)
    for row in range(masks.shape[0]):
        edges=np.diff(np.r_[False,masks[row],False].astype(int))
        begins=np.where(edges==1)[0]
        ends=np.where(edges==-1)[0]
        out[row]=int(max((z-a for a,z in zip(begins,ends)),default=0))
    return out
def prepare(years=YEARS):
    assert hashlib.sha256(ex.SRC.read_bytes()).hexdigest()==ex.HASH
    full=ex.engine.load(ex.SRC)
    nf=np.asarray(full["node_features"][:,:,0],dtype=float)
    times=pd.DatetimeIndex(full["dates"])
    index={str(z.date()):i for i,z in enumerate(times)}
    rows=[];labels=[];hard=[];meta=[]
    for year in years:
        model,poisson=ex.checked_load(year,ex.HASH)
        for month in (MONTHS if year < 2026 else (4,5,6)):
            day=f"{year}-{month:02d}-01"
            t=index[day]
            # All input features are constructed strictly before t.
            pool=np.asarray(ex.engine.rolling_indices(full,t,60),dtype=int)
            scored=ex.score_methods(full,t,pool,model,poisson)
            previous=str((pd.Timestamp(day)-pd.DateOffset(years=1)).date())
            past=index[previous]
            h120=nf[:,t-120:t].sum(axis=1)
            h60=nf[:,t-60:t].sum(axis=1)
            h30=nf[:,t-30:t].sum(axis=1)
            h_prevyr30=nf[:,past-30:past].sum(axis=1)
            future_1=nf[:,t+30:t+60].sum(axis=1)
            future_2=nf[:,t+60:t+90].sum(axis=1)
            def share(v):
                return (v+.5)/(float(v.sum())+.5*121)
            historical_share=share(h120)
            magnitude=np.log(share(future_1+future_2)/historical_share)
            rolling=np.stack([nf[:,t+u-29:t+u+1].sum(axis=1)
                              for u in range(30,91)],axis=1)
            difference=(rolling+.5)/(rolling.sum(axis=0)+.5*121)/historical_share[:,None]-1
            up=longest_true_streak(difference>=.2)
            down=longest_true_streak(difference<=-.2)
            future_support=(future_1>=2)&(future_2>=2)
            strict=np.select((future_support&(up>=61),
                              future_support&(down>=61)),(1,-1),0)
            assert np.all((up<=61)&(down<=61))
            def percentile(v):
                return pd.Series(v).rank(pct=True).to_numpy()
            feats=np.column_stack((
                np.log1p(h120[pool]),np.log1p(h60[pool]),
                np.log1p(h30[pool]),np.log1p(h_prevyr30[pool]),
                np.asarray(scored["share_momentum_30_vs_90"]),
                np.log(share(h30)[pool]/share(h_prevyr30)[pool]),
                percentile(scored["stgat_raw"]),
                percentile(scored["stgat_operational"]),
                percentile(scored["poisson"]),
                np.asarray(scored["stgat_surprise_vs_120"]),
                np.asarray(scored["operational_surprise_vs_120"])
            ))
            assert feats.shape==(60,11) and np.isfinite(feats).all()
            targets=np.column_stack((
                np.clip(magnitude[pool],-3,3),
                up[pool]/61.,down[pool]/61.))
            assert np.all(np.isfinite(targets))
            rows.extend(feats)
            labels.extend(targets)
            hard.extend(strict[pool])
            meta.extend([(year,month,int(node),int(h120[node]),
                          int(future_1[node]),int(future_2[node]))
                         for node in pool])
        print("MULTITASK_PREPARED_YEAR",year,flush=True)
    features=np.asarray(rows)
    outcomes=np.asarray(labels)
    hard=np.asarray(hard,dtype=int)
    meta=pd.DataFrame(meta,columns=["year","month","territory_idx",
                                  "historical_count120","f1_cvli","f2_cvli"])
    expected_n=60*sum((7 if year<2026 else 3) for year in years)
    assert features.shape==(expected_n,11) and outcomes.shape==(expected_n,3)
    if years==YEARS:
        assert int((hard!=0).sum())==16
    assert np.unique(hard,return_counts=True)[1].sum()==expected_n
    assert meta.groupby(["year","month"]).size().eq(60).all()
    return features,outcomes,hard,meta
def train(X,Y,years,cols,weighted=False):
    # Three aligned outputs (log magnitude, up-run/61, down-run/61).
    # Simple uniform loss weighting in normalized units. No future columns.
    candidates=[]
    for alpha in ALPHAS:
        head=make_pipeline(StandardScaler(),Ridge(alpha=alpha))
        head.fit(X[years==2023][:,cols],Y[years==2023])
        p=head.predict(X[years==2024][:,cols])
        # Balanced validation so magnitudes don't dominate persistence.
        err=np.mean(np.abs(Y[years==2024]-p),axis=0)
        objective=float(np.mean(err))
        candidates.append((objective,alpha,*err))
    best=min(candidates,key=lambda a:(a[0],a[1]))
    model=make_pipeline(StandardScaler(),Ridge(alpha=best[1]))
    model.fit(X[years<=2024][:,cols],Y[years<=2024])
    return model,best,pd.DataFrame(candidates,columns=[
        "validation_mean_mae","alpha",*TASKS])
def inspect(Ytrue,pred):
    return {
      "magnitude_mae":float(np.mean(np.abs(Ytrue[:,0]-pred[:,0]))),
      "up_streak_mae_days":float(np.mean(np.abs(Ytrue[:,1]-pred[:,1]))*61),
      "down_streak_mae_days":float(np.mean(np.abs(Ytrue[:,2]-pred[:,2]))*61),
      "up_streak_corr":float(spearmanr(Ytrue[:,1],pred[:,1]).statistic),
      "down_streak_corr":float(spearmanr(Ytrue[:,2],pred[:,2]).statistic)
    }
def top10_episode_hits(pred,truth):
    assert len(pred)==len(truth)==420
    hits_up=hits_down=0
    for i in range(7):
        a=i*60;b=a+60
        for direction,col in ((1,1),(-1,2)):
            order=np.argsort(-pred[a:b,col],kind="stable")[:10]
            hits=int(np.sum(truth[a:b][order]==direction))
            if direction==1:hits_up+=hits
            else:hits_down+=hits
    return hits_up,hits_down
def main():
    X,Y,hard,meta=prepare()
    years=meta.year.to_numpy()
    test=years==2025
    reports=[];preds={}
    for name,cols in FEAT.items():
        model,best,grid=train(X,Y,years,cols)
        prediction=model.predict(X[test][:,cols])
        prediction[:,1:]=np.clip(prediction[:,1:],0,1)
        preds[name]=prediction
        up,down=top10_episode_hits(prediction,hard[test])
        reports.append({"model":name,"alpha":best[1],
                        **inspect(Y[test],prediction),
                        "top10_up_hits":up,"top10_down_hits":down,
                        "top10_total_hits":up+down})
    # Physical zero and historical-only controls.
    nochange=np.zeros_like(Y[test])
    zero_up,zero_down=top10_episode_hits(nochange,hard[test])
    reports.insert(0,{"model":"no_change","alpha":None,
                   **inspect(Y[test],nochange),
                   "top10_up_hits":zero_up,
                   "top10_down_hits":zero_down,
                   "top10_total_hits":zero_up+zero_down})
    result=pd.DataFrame(reports)
    result.to_csv(HERE/"multitask_2025_ablation.csv",index=False)
    # Compare the historical-only model to full features by monthly issue
    # block rather than treating territories as independent trials.
    h=preds["historical_only"];n=preds["all_inputs"]
    blocks=[]
    for j,m in enumerate(MONTHS):
        sl=slice(j*60,(j+1)*60)
        blocks.append({"year":2025,"month":m,
          "historical_magnitude_mae":float(np.mean(np.abs(Y[test][sl,0]-h[sl,0]))),
          "all_magnitude_mae":float(np.mean(np.abs(Y[test][sl,0]-n[sl,0]))),
          "historical_total_streak_mae_days":float(61*np.mean(np.abs(Y[test][sl,1:]-h[sl,1:]))),
          "all_total_streak_mae_days":float(61*np.mean(np.abs(Y[test][sl,1:]-n[sl,1:])))})
    blocks=pd.DataFrame(blocks)
    blocks.to_csv(HERE/"multitask_2025_issue_blocks.csv",index=False)
    rng=np.random.default_rng(261023)
    bootstrap={}
    for k1,k2,key in [
      ("historical_magnitude_mae","all_magnitude_mae","magnitude_mae_gain"),
      ("historical_total_streak_mae_days","all_total_streak_mae_days","mean_streak_day_mae_gain")
    ]:
        differences=(blocks[k1]-blocks[k2]).to_numpy()
        sims=rng.choice(differences,size=(20000,7),replace=True).mean(axis=1)
        bootstrap[key]={"mean":float(np.mean(differences)),
             "95pct_exploratory_month_bootstrap":list(map(float,np.quantile(sims,[.025,.975])))}
    # Test that target run lengths can be weakly supported by crime counts.
    support=meta.loc[test]
    future_min2=(support.f1_cvli>=2)&(support.f2_cvli>=2)
    report={
      "task":"multitask continuous magnitude and longest up/down run duration",
      "data_sha256":ex.HASH,
      "temporal_training":{"tune_train":2023,"tune_validation":2024,
                           "final_fit":[2023,2024],"retrospective_test":2025},
      "n_train_rows":int((years<=2024).sum()),"n_test_rows":int(test.sum()),
      "n_issues_per_year":7,"pool_size_per_issue":60,
      "target_log_magnitude":"future t+30..89 city-normalized share vs past 120d, clipped",
      "target_run_duration":"longest 20% threshold exceedance in 61 overlapping 30-day future windows t+30..t+90, separately upward/downward, output 0..61 days",
      "strict_episode":"run61 up/down + >=2 deaths in each distinct future30d block; evaluation only",
      "strict_2025_cases":int(np.sum(hard[test]!=0)),
      "fraction_strict_support_2025":float(future_min2.mean()),
      "label_noise_warning":"up/down duration counts are NOT 61 independent days; zero-heavy low-count CVLI confounds targets",
      "network":"frozen ST-GAT checkpoint scores; Ridge experimental multioutput readout only",
      "historical_2025_holdout_warning":"2025 already explored, no clean confirmatory test",
      "optimization_objective":"equal-weight mean validation MAE of 3 normalized outputs",
      "monthly_issue_bootstrap_not_confirmatory":bootstrap,
      "no_git_commit":True,"no_git_push":True,"no_deploy":True}
    (HERE/"multitask_2025_protocol.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print("=== MULTITASK 2025 ABLACTION ===",flush=True)
    print(result.round(3).to_string(index=False),flush=True)
    print("=== MONTH-BLOCK UNCERTAINTY (EXPLORATORY) ===",flush=True)
    print(json.dumps(bootstrap,indent=2),flush=True)
    print("MULTITASK_COMPLETE",flush=True)
if __name__=="__main__":
    main()
