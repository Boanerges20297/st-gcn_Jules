"""Adaptive, exposure-conditioned change-evidence thresholds.
Use the model/horizon selected with 2024 calibration and 2025 validation.
At recognition date (2026-08-31), draw null/pulse/reversal controls CONDITIONAL
on the exposure and historic territorial share that were already observed.
The 2026 injected scenario labels/scores are NEVER used to set thresholds.
No fixed effect percentage. Only one noise false-alarm budget of 5%.
This is a simulation robustness diagnostic, NOT an operational detector.
"""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from optimize_expanded import _load,_cut,_generate,_magnitude,_score_one
NEG=("stable","pulse","temporary_return")
TEST="holdout_2026"
CONFIG=HERE/"chronological_selected_2026_holdout.csv"
SOURCE=HERE/"operating_point_all_simulated_scores.csv"
SEED_BASE=891267
N_PER_TYPE=360
def main():
    config=pd.read_csv(CONFIG)
    row=config[(config.budget==.05)&(config.selection_scope=="geographic_only")].iloc[0]
    assert str(row.partition)=="geo_12",row.to_dict()
    k=int(row.partition.split("_")[1])
    T=int(row.window)
    minsplit=int(row.min_split)
    family=str(row.score_family)
    locked=float(row.calibrated_threshold_2024_2025)
    x,dt,labels=_load()
    groups=labels[row.partition]
    city,prior=_cut(x,dt,"2026-08-31",groups)
    ix=np.argsort(prior)[[int(round((k-1)*q)) for q in (.10,.35,.65,.90)]]
    thresholds={}
    rows=[]
    for quantile,target in zip((.10,.35,.65,.90),ix):
        scores=[]
        for si,scenario in enumerate(NEG):
            for rep in range(N_PER_TYPE):
                # New bootstrap draws disjoint from holdout evaluation seeds.
                seed=SEED_BASE+target*5000+si*1000+rep
                mag=_magnitude(scenario,seed+111)
                daily=_generate(city,float(prior[target]),scenario,mag,seed)
                score,sgn,r,p=_score_one(daily,city,T,minsplit,family)
                scores.append(score)
        scores=np.asarray(scores,dtype=float)
        candidates=np.unique(np.r_[scores,np.nextafter(scores.max(),np.inf)])
        fpr=np.mean(scores[:,None]>=candidates[None,:],axis=0)
        th=float(candidates[np.where(fpr<=.05)[0][0]])
        thresholds[float(quantile)]=th
        rows.append({"target_share_quantile":quantile,
             "historical_prior_share":float(prior[target]),
             "n_control_bootstrap":len(scores),
             "adaptive_score_threshold":th,
             "global_score_threshold":locked,
             "calibration_null_fpr":float(np.mean(scores>=th)),
             "median_null_score":float(np.median(scores)),
             "pct95_null_score":float(np.percentile(scores,95))})
        print("BOOTSTRAP",quantile,"PRIOR",round(prior[target],4),
              "LOCAL_SCORE_TH",round(th,3),"GLOBAL_TH",round(locked,3),flush=True)
    model=pd.read_csv(SOURCE)
    focus=model[
        (model.sample_year==TEST)&(model.partition==row.partition)&
        (model.window==T)&(model.min_split==minsplit)&
        (model.score_family==family)].copy()
    assert len(focus)==4*7*12
    focus["adapt_thresh"]=focus.target_quantile.map(thresholds)
    assert focus.adapt_thresh.notna().all()
    focus["global_alarm"]=focus.score>=locked
    focus["adaptive_alarm"]=focus.score>=focus.adapt_thresh
    for kind in ("global","adaptive"):
        focus[f"{kind}_true_hit"]=focus[f"{kind}_alarm"]&focus.correct_direction&focus.positive
        focus[f"{kind}_false_alarm"]=focus[f"{kind}_alarm"]&~focus.positive
    summaries=[]
    for kind in ("global","adaptive"):
        hit=int(focus[f"{kind}_true_hit"].sum())
        bad=int(focus[f"{kind}_false_alarm"].sum())
        n_pos=int(focus.positive.sum());n_neg=int((~focus.positive).sum())
        summaries.append({"method":kind,"TP":hit,"FP":bad,
            "n_positive":n_pos,"n_negative":n_neg,
            "recall":hit/n_pos,"false_alarm_rate":bad/n_neg,
            "precision":hit/max(hit+bad,1)})
    diag=pd.DataFrame(summaries)
    thresholds_df=pd.DataFrame(rows)
    diag.to_csv(HERE/"exposure_adaptive_2026_comparison.csv",index=False)
    thresholds_df.to_csv(HERE/"exposure_adaptive_2026_thresholds.csv",index=False)
    category=focus.groupby("case").agg(
        n=("case","size"),
        global_alerts=("global_alarm","sum"),
        adaptive_alerts=("adaptive_alarm","sum"),
        global_correct=("global_true_hit","sum"),
        adaptive_correct=("adaptive_true_hit","sum")).reset_index()
    category.to_csv(HERE/"exposure_adaptive_2026_by_regime.csv",index=False)
    print("===ADAPTIVE_VS_STATIC_LOCKED===",flush=True)
    print(diag.round(4).to_string(index=False),flush=True)
    print("===CASES===",flush=True)
    print(category.to_string(index=False),flush=True)
    print("===ADAPTIVE_SCORE_THRESHOLDS===",flush=True)
    print(thresholds_df.round(3).to_string(index=False),flush=True)
    (HERE/"exposure_adaptive_protocol.json").write_text(json.dumps({
        "stage":"robustness check only",
        "selected_config":{"partition":row.partition,"window":T,
                           "min_split":minsplit,"score_family":family},
        "geography":"static coordinates, 12 connected centroids groups",
        "threshold_method":"2026 exposures and historic shares; 1080 negative synthetic curves per share quantile",
        "threshold_budget":.05,
        "no_effect_pct_threshold":True,
        "holdout_label_blind":True,
        "limitations":"Simulation generated from same null family as calibration. Matched threshold can be optimistic. Only synthetic change detection and 4 selected share quantiles.",
        "no_commit":True,"no_push":True
    },ensure_ascii=False,indent=2),encoding="utf-8")
if __name__=="__main__":
    main()
