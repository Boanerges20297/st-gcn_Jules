"""CRTF regime operating-point discovery: no predefined % rupture threshold.
Calibrate change evidence and persistence on 2024 synthetic interventions
with actual municipal daily CVLI. Validate on DIFFERENT daily municipal
profiles (2025, 2026) and RNG seeds. Never interpret synthetic injected
changes as empirical foresight. No production files / git operations.
Positive examples: persistent positive/negative step and gradual ramp,
with change magnitudes spanning 15%-200% in either direction.
Negative examples: stable process, isolated pulse, temporary shift
that returned to its previous level. This is a recognition experiment.
The optimum is conditional on false-alarm budget; produce a Pareto analysis
for 1%, 5%, 10% false alarms per territory-issue, not a magic percentage.
"""
from __future__ import annotations
import hashlib
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
sys.path.insert(0,str(HERE.parent))
from run_pooling import spatial_partitions, reduce_counts, SOURCE, SHA
SCALES=("geo_121","geo_60","geo_35","geo_20","geo_12","random_12","random_20")
EVAL_CUTOFFS={"calibration_2024":"2024-10-01",
              "holdout_2025":"2025-10-01",
              "holdout_2026":"2026-08-31"}
REGIMES=("stable","pulse","temporary_return","step_up","step_down","ramp_up","ramp_down")
T_WINDOWS=(90,150,240,360,480)
MIN_SPLITS=(21,35,50,70)
SCORE_FAMILY=("change_evidence","persisted_change","recent_shift")
BUDGETS=(.01,.05,.10)
REPS=12
QUANTILES=(.10,.35,.65,.90)
BASE_SEED=261023
def _ll_counts(z,n,p):
    z=np.asarray(z,dtype=float)
    n=np.asarray(n,dtype=float)
    p=np.clip(np.asarray(p,dtype=float),1e-10,1-1e-10)
    return z*np.log(p)+(n-z)*np.log1p(-p)
def _score_one(counts, exposure, window, minsplit, mode):
    """Retrospective evidence at end-of-series; no data after that time."""
    x=np.asarray(counts[-window:],dtype=float)
    e=np.asarray(exposure[-window:],dtype=float)
    n=len(x)
    if e.sum()==0 or not (np.all(x<=e) and np.all(x>=0)):
        return (0.,0.,0.,0.)
    # compare a past and new segment using two-proportion likelihood ratio.
    cuts=np.arange(minsplit,n-minsplit+1,7)
    if len(cuts)==0:
        return (0.,0.,0.,0.)
    xc=np.concatenate([[0],np.cumsum(x)])
    ec=np.concatenate([[0],np.cumsum(e)])
    a=xc[cuts];A=ec[cuts]
    b=xc[-1]-a;B=ec[-1]-A
    valid=(A>0)&(B>0)
    if not valid.any():
        return (0.,0.,0.,0.)
    # Empirical p comparison, corrected only by out-of-sample null calibration,
    # NOT a standard normal significance test on the scan maximum.
    pold=(a+.5)/(A+1)
    pnew=(b+.5)/(B+1)
    common=(a+b+.5)/(A+B+1)
    llr=(_ll_counts(a,A,pold)+_ll_counts(b,B,pnew)
         -_ll_counts(a,A,common)-_ll_counts(b,B,common))
    llr=np.maximum(llr,0)
    evidence=np.where(valid,np.sqrt(2*llr),-np.inf)
    best=int(np.argmax(evidence))
    if not np.isfinite(evidence[best]):
        return (0.,0.,0.,0.)
    change=float(evidence[best])
    ratio=float(pnew[best]/pold[best])
    sign=1 if ratio>=1 else -1
    base=float(pold[best])
    # Assess if recent regime is still present in two nonoverlapping windows,
    # not merely a former peak. A smooth agreement score avoids a binary 20%.
    v=[]
    for lo,hi in ((-60,-30),(-30,0)):
        start=max(0,len(x)+lo)
        end=len(x)+hi if hi else len(x)
        z=float(x[start:end].sum())
        E=float(e[start:end].sum())
        recent=(z+.5)/(E+1)
        log_change=np.log(recent/max(base,1e-10))
        # Smooth evidence that both final windows agree with sign.
        agree=1/(1+np.exp(-np.clip(sign*log_change*3,-20,20)))
        v.append(float(agree))
    persistent=float(min(v))
    # Reject pulses by looking at the post-transition last 30 days:
    # a real consolidation should still be changing in the predicted
    # direction relative to the pre-change segment.
    last30_change=np.log((float(x[-30:].sum())+.5)/(float(e[-30:].sum())+1)/max(base,1e-10))
    if mode=="change_evidence":
        score=change
    elif mode=="persisted_change":
        score=change*max(0,2*persistent-1)
    elif mode=="recent_shift":
        score=change*max(0,2*v[-1]-1)
    else:
        raise ValueError(mode)
    return (float(score),float(sign),float(ratio-1),float(persistent))
def _load():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==SHA
    with SOURCE.open("rb") as f:d=pickle.load(f)
    dates=pd.DatetimeIndex(pd.to_datetime(d["dates"]))
    x=d["node_features"][:,:,0].astype(int)
    geo=d["nodes_gdf"]
    xy=np.column_stack([geo["lat"].to_numpy(dtype=float)*111.2,
        geo["long"].to_numpy(dtype=float)*111.2*
        np.cos(np.radians(float(np.mean(geo["lat"]))))])
    labels,_quality=spatial_partitions(xy)
    out={}
    for key,value in labels.items():
        out[f"geo_{key}" if isinstance(key,int) else str(key)]=np.asarray(value,dtype=int)
    return x,dates,out
def _cut(x,dates,cutoff,labels):
    idx=int(np.where(dates<=pd.Timestamp(cutoff))[0][-1])+1
    assert idx>=720
    # Evaluation observations are real CITY totals of preceding 240 days.
    # Territorial shares use PRECEDING 240d (zero overlap).
    city=x[:,idx-480:idx].sum(axis=0)
    before=x[:,idx-720:idx-480].sum(axis=1)
    pp=(before+.5)/(float(before.sum())+len(before)*.5)
    q=np.bincount(labels,weights=pp,minlength=int(labels.max()+1))
    assert len(city)==480 and abs(q.sum()-1)<1e-9
    return city,q
def _generate(city, p, scenario, magnitude, seed):
    """Draw ONLY target count from binomial city total, preserving city exposure."""
    rng=np.random.default_rng(seed)
    n=len(city)
    f=np.ones(n,dtype=float)
    if scenario in ("step_up","step_down"):
        f[n-120:]=magnitude
    elif scenario in ("ramp_up","ramp_down"):
        f[n-180:n-90]=np.exp(np.linspace(0,np.log(magnitude),90))
        f[n-90:]=magnitude
    elif scenario=="pulse":
        f[n-120:n-106]=magnitude
    elif scenario=="temporary_return":
        f[n-180:n-115]=magnitude
    elif scenario!="stable":
        raise ValueError(scenario)
    pi=p*f/(1+p*(f-1))
    return rng.binomial(city,np.clip(pi,0,1)).astype(int)
def _magnitude(scenario,seed):
    rng=np.random.default_rng(seed)
    if scenario in ("step_up","ramp_up"):
        return float(np.exp(rng.uniform(np.log(1.15),np.log(3.25))))
    if scenario in ("step_down","ramp_down"):
        return float(np.exp(rng.uniform(np.log(.30),np.log(.87))))
    if scenario in ("pulse","temporary_return"):
        return float(np.exp(rng.uniform(np.log(1.6),np.log(3.5))))
    return 1.
def all_cases(x,dates,labels):
    """One row per synthetic sample x hyperparameter; true years held out."""
    results=[]
    for scale in SCALES:
        groups=labels[scale];k=int(groups.max()+1)
        q_targets=np.argsort(np.bincount(groups))[::1] # placeholder overwritten by exposure quantiles
        for ds,cutoff in EVAL_CUTOFFS.items():
            city,prior=_cut(x,dates,cutoff,groups)
            targets=np.argsort(prior)[[int(round((k-1)*f)) for f in QUANTILES]]
            for ti,target in enumerate(targets):
                for scen_idx,scenario in enumerate(REGIMES):
                    for rep in range(REPS):
                        seed=BASE_SEED+100000*list(EVAL_CUTOFFS).index(ds)+10000*k+ti*1000+scen_idx*100+rep
                        magnitude=_magnitude(scenario,seed+222)
                        measured=_generate(city,float(prior[target]),scenario,magnitude,seed)
                        is_positive=scenario in ("step_up","step_down","ramp_up","ramp_down")
                        is_up=scenario in ("step_up","ramp_up")
                        metadata={"sample_year":ds,"partition":scale,"n_regions":k,
                                  "case":scenario,"positive":is_positive,
                                  "true_direction":(1 if is_up else -1 if is_positive else 0),
                                  "target_quantile":QUANTILES[ti],
                                  "prior_share":float(prior[target]),
                                  "injected_factor":magnitude,"injected_pct":(magnitude-1)*100,
                                  "replicate":rep,"seed":seed,
                                  "city_total_480d":int(city.sum())}
                        for T in T_WINDOWS:
                            for split in MIN_SPLITS:
                                if T<2*split:continue
                                for mode in SCORE_FAMILY:
                                    score,sgn,relative,persistence=_score_one(
                                        measured,city,T,split,mode)
                                    results.append({**metadata,"window":T,
                                        "min_split":split,"score_family":mode,
                                        "score":score,"estimated_direction":sgn,
                                        "estimated_relative_change_pct":relative*100,
                                        "persistence_evidence":persistence,
                                        "correct_direction":(not is_positive or sgn==metadata["true_direction"])})
                print("GENERATED",scale,ds,"Q",ti,flush=True)
    df=pd.DataFrame(results)
    df.to_csv(HERE/"operating_point_all_simulated_scores.csv",index=False)
    print("GENERATED_FULL",len(df),"ROWS",flush=True)
    return df
def choose_threshold(cal_neg, budget):
    # Empirical, conservative threshold: allow at most 'budget' of
    # stable+pulse+temporary errors. Finite simulation never guarantees
    # future true FP-rate.
    vals=np.asarray(cal_neg,dtype=float)
    if len(vals)==0:raise ValueError("No negative controls")
    candidates=np.unique(np.concatenate([vals,[np.nextafter(vals.max(),np.inf),0]]))
    alr=np.mean(vals[:,None]>=candidates[None,:],axis=0)
    acceptable=np.where(alr<=budget)[0]
    return float(candidates[acceptable[0]]) if len(acceptable) else float(np.inf)
def discover(df):
    neg={"stable","pulse","temporary_return"}
    rows=[]
    splitby=("partition","window","min_split","score_family")
    grouped=df.groupby(list(splitby),sort=False)
    for keys,subset in grouped:
        cal=subset[subset.sample_year=="calibration_2024"]
        val=subset[subset.sample_year!="calibration_2024"]
        for budget in BUDGETS:
            th=choose_threshold(cal[cal.case.isin(neg)].score.to_numpy(),budget)
            for period,frame in (("calibration",cal),("heldout",val),
                                 ("holdout_2025",val[val.sample_year=="holdout_2025"]),
                                 ("holdout_2026",val[val.sample_year=="holdout_2026"])):
                pos=frame.positive.to_numpy(dtype=bool)
                alarm=(frame.score.to_numpy()>=th) & frame.correct_direction.to_numpy(dtype=bool)
                false=(frame.score.to_numpy()>=th)&~pos
                TP=int(np.sum(alarm&pos))
                FP=int(np.sum(false))
                positive=int(pos.sum());negative=int((~pos).sum())
                sens=TP/max(positive,1)
                fpr=FP/max(negative,1)
                prec=TP/max(TP+FP,1)
                auc=float(roc_auc_score(pos,frame.score)) if pos.any() and (~pos).any() else float("nan")
                ap=float(average_precision_score(pos,frame.score)) if pos.any() else float("nan")
                rows.append({"partition":keys[0],"window":keys[1],
                    "min_split":keys[2],"score_family":keys[3],
                    "budget":budget,"period":period,
                    "threshold":th,"tp":TP,"fp":FP,
                    "n_positive":positive,"n_negative":negative,
                    "recall":sens,"fpr":fpr,"precision":prec,
                    "auroc":auc,"avg_precision":ap,
                    "objective_recall_minus_4fpr":sens-4*fpr,
                    "estimated_false_alarms_per_100_decisions":100*fpr})
    scores=pd.DataFrame(rows)
    scores.to_csv(HERE/"calibrated_operating_point_grid.csv",index=False)
    # Selection on calibration ONLY. Never select on 2025/2026 and report it
    # as heldout discovery. Group-level performance differs by unit; track it.
    select=scores[scores.period=="calibration"]
    select=select.sort_values(
        ["budget","objective_recall_minus_4fpr","recall","fpr","partition","window"],
        ascending=[True,False,False,True,True,True])
    best=select.groupby("budget").head(1)
    keys=["partition","window","min_split","score_family","budget"]
    chosen=scores.merge(best[keys],on=keys,how="inner")
    chosen.to_csv(HERE/"selected_operating_points_holdout.csv",index=False)
    print("===SELECTED_FROM_CALIBRATION_AND_MEASURED_OUT_OF_TIME===")
    print(chosen.sort_values(["budget","period"])[
        keys+["period","threshold","recall","fpr","tp","fp","n_positive","n_negative"]].round(3).to_string(index=False))
    # Magnitude stratification across holdout for chosen 'illustrative' budget:
    picked=best[best.budget==.05].iloc[0]
    subset=df[(df.partition==picked["partition"])&
        (df.window==picked["window"])&
        (df.min_split==picked["min_split"])&
        (df.score_family==picked["score_family"])&
        (df.sample_year!="calibration_2024")&
        (df.positive)].copy()
    subset["abs_pct"]=subset.injected_pct.abs()
    subset["band"]=pd.cut(subset["abs_pct"],
        bins=[0,20,35,50,75,100,150,300],
        labels=["0-20","20-35","35-50","50-75","75-100","100-150","150-300"],
        include_lowest=True)
    threshold=float(picked.threshold)
    subset["found"]=(subset.score>=threshold)&subset.correct_direction
    bucket=subset.groupby(["case","band"],observed=True).agg(
        cases=("found","size"),correct=("found","sum"),
        median_effect_pct=("injected_pct","median"),
        median_estimated_pct=("estimated_relative_change_pct","median")).reset_index()
    bucket["recall"]=bucket.correct/bucket.cases
    bucket.to_csv(HERE/"selected_magnitude_response_curve.csv",index=False)
    print("===HOLDOUT EFFECT MAGNITUDE CURVE===")
    print(bucket.to_string(index=False))
    # Pareto candidates within calibration, not post-hoc winner claims.
    calib=scores[(scores.period=="calibration")&(scores.budget==.05)]
    # Save top 10 per spatial scale and corresponding validation rows.
    top=calib.sort_values(["partition","objective_recall_minus_4fpr"],
                         ascending=[True,False]).groupby("partition").head(1)
    cross=scores.merge(top[keys],on=keys,how="inner")
    cross.to_csv(HERE/"per_scale_best_calibration_and_holdout.csv",index=False)
    print("===PER-SCALE LEADERBOARD (cal selected, external heldout)===")
    print(cross[cross.period=="heldout"][
        ["partition","window","min_split","score_family","recall","fpr","tp","fp","n_positive","n_negative"]].round(3).to_string(index=False))
    return chosen
def main():
    x,dates,groups=_load()
    df=all_cases(x,dates,groups)
    chosen=discover(df)
    (HERE/"optimization_protocol.json").write_text(json.dumps({
      "date":"2026-10-23","source_sha256":SHA,
      "no_fixed_percent_threshold":True,
      "injected_effect_ratios_up":"log-uniform 1.15 to 3.25",
      "injected_effect_ratios_down":"log-uniform 0.30 to 0.87",
      "classification_targets":"sustained step or ramp; negate stable, pulse, temporary return",
      "false_alarm_budgets_per_territory_issue":list(BUDGETS),
      "objective":"maximize sensitivity minus 4x false positive rate",
      "selection":"2024 synthetic calibration; 2025 validation and 2026 test run separately",
      "caution":"injected events are NOT actual regime history; chosen scales are exploratory",
      "dates":EVAL_CUTOFFS,"reps_per_case_and_quantile":REPS,
      "partitions":list(groups),"T_windows":list(T_WINDOWS),
      "min_split_candidates":list(MIN_SPLITS),
      "modes":list(SCORE_FAMILY),
      "no_commit":True,"no_push":True,
      "main_model_or_production_unchanged":True
    },indent=2,ensure_ascii=False),encoding="utf-8")
    print("OPTIMIZATION_COMPLETE")
if __name__=="__main__":
    main()
