"""Chronological optimization: train threshold on 2024, select on 2025,
freeze then evaluate on 2026 city-profile synthetic interventions.
2024 -> 2025 -> 2026 ONLY. No future-year calibration to evaluate prior years.
This is a controlled simulation, NOT real held-out crime outcome prediction.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
SOURCE=HERE/"operating_point_all_simulated_scores.csv"
YEARS=("calibration_2024","holdout_2025","holdout_2026")
NEG=("stable","pulse","temporary_return")
KEYS=("partition","window","min_split","score_family")
BUDGETS=(.01,.05,.10)
def threshold(neg, budget):
    values=np.asarray(neg,dtype=float)
    candidates=np.unique(np.r_[values,np.nextafter(values.max(),np.inf)])
    fp=np.mean(values[:,None]>=candidates[None,:],axis=0)
    ok=np.where(fp<=budget)[0]
    assert len(ok)
    return float(candidates[ok[0]])
def metrics(frame,t):
    pos=frame.positive.to_numpy(dtype=bool)
    alert=frame.score.to_numpy(dtype=float)>=t
    correct=frame.correct_direction.to_numpy(dtype=bool)
    tp=int(np.sum(pos&alert&correct))
    fp=int(np.sum((~pos)&alert))
    npos=int(pos.sum()); nneg=int((~pos).sum())
    recall=tp/npos
    false_alarm=fp/nneg
    return dict(tp=tp,fp=fp,npos=npos,nneg=nneg,
                sensitivity=recall,FalseAlarm=false_alarm,
                precision=tp/max(tp+fp,1),
                objective=recall-4*false_alarm)
def selected():
    d=pd.read_csv(SOURCE)
    records=[]
    group=d.groupby(list(KEYS))
    for key,frame in group:
        a=frame[frame.sample_year==YEARS[0]]
        v=frame[frame.sample_year==YEARS[1]]
        h=frame[frame.sample_year==YEARS[2]]
        for budget in BUDGETS:
            t2024=threshold(a[a.case.isin(NEG)].score,budget)
            mv=metrics(v,t2024)
            records.append({**dict(zip(KEYS,key)),
                 "budget":budget,"training_threshold_2024":t2024,
                 **{"validation_"+k:vv for k,vv in mv.items()}})
    c=pd.DataFrame(records)
    c.to_csv(HERE/"chronological_candidate_validation_2025.csv",index=False)
    winners=[]
    for budget in BUDGETS:
        x=c[c.budget==budget]
        for scope in ("geographic_only","random_control","all"):
            if scope=="geographic_only":
                xscope=x[x.partition.str.startswith("geo_")]
            elif scope=="random_control":
                xscope=x[x.partition.str.startswith("random_")]
            else:
                xscope=x
            w=xscope.sort_values(
                ["validation_objective","validation_sensitivity","validation_FalseAlarm",
                 "window","partition"],
                ascending=[False,False,True,False,True]).iloc[0]
            config={k:w[k] for k in KEYS}
            data=group.get_group(tuple(config[k] for k in KEYS))
            cal=data[data.sample_year.isin(YEARS[:2])]
            hold=data[data.sample_year==YEARS[-1]]
            locked=threshold(cal[cal.case.isin(NEG)].score,budget)
            m=metrics(hold,locked)
            winners.append({**config,"budget":budget,"selection_scope":scope,
               "2024_threshold":float(w.training_threshold_2024),
               "calibrated_threshold_2024_2025":locked,
               "2025_validation_recall":float(w.validation_sensitivity),
               "2025_validation_fpr":float(w.validation_FalseAlarm),
               **{"2026_test_"+k:v for k,v in m.items()}})
    o=pd.DataFrame(winners)
    o.to_csv(HERE/"chronological_selected_2026_holdout.csv",index=False)
    print("===CHRONOLOGICALLY VALID SELECTION: 2024 threshold, 2025 config, 2026 FINAL===")
    print(o[["budget","selection_scope","partition","window","min_split","score_family",
        "2024_threshold","calibrated_threshold_2024_2025",
        "2025_validation_recall","2025_validation_fpr",
        "2026_test_sensitivity","2026_test_FalseAlarm",
        "2026_test_tp","2026_test_fp"]].round(3).to_string(index=False),flush=True)
    # Detailed response for the 2026-only geopartition at 5%-budget.
    w=o[(o.budget==.05)&(o.selection_scope=="geographic_only")].iloc[0]
    v=d[(d.partition==w.partition)&(d.window==w.window)&
        (d.min_split==w.min_split)&(d.score_family==w.score_family)&
        (d.sample_year==YEARS[-1])].copy()
    v["alert"]=v.score>=w.calibrated_threshold_2024_2025
    v["correct"]=v.alert&v.correct_direction
    p=v[v.positive].copy()
    p["magnitude_band"]=pd.cut(p.injected_pct.abs(),
        bins=(0,30,50,75,100,150,250),
        labels=("0-30","30-50","50-75","75-100","100-150","150-250"),
        include_lowest=True)
    response=p.groupby(["case","magnitude_band"],observed=True).agg(
       n=("correct","size"),detected=("correct","sum"),
       median_true_change=("injected_pct","median"),
       median_estimated_change=("estimated_relative_change_pct","median"),
       prior_share_median=("prior_share","median")).reset_index()
    response["sensitivity"]=response.detected/response.n
    response.to_csv(HERE/"chronological_2026_effect_response.csv",index=False)
    p["territory_share_group"]=pd.cut(p.target_quantile,
         bins=(0,.2,.5,.75,1),labels=("bottom10","lower35","upper65","top90"))
    volume=p.groupby("territory_share_group",observed=True).agg(
        n=("correct","size"),detected=("correct","sum"),
        median_share=("prior_share","median"),
        median_abs_effect=("injected_pct",lambda x:float(np.median(np.abs(x))))).reset_index()
    volume["sensitivity"]=volume.detected/volume.n
    volume.to_csv(HERE/"chronological_2026_volume_response.csv",index=False)
    print("===2026 EFFECT RESPONSE (VALIDATED GEOGRAPHIC ONLY)===")
    print(response[["case","magnitude_band","n","detected","sensitivity"]].round(3).to_string(index=False))
    print("===2026 VOLUME RESPONSE (VALIDATED GEOGRAPHIC ONLY)===")
    print(volume.round(4).to_string(index=False))
    (HERE/"chronological_protocol.json").write_text(json.dumps({
      "selection":"calibrate evidence threshold 2024, choose parameters based on 2025, re-calibrate fixed config on 2024+2025, evaluate 2026 unseen",
      "years":YEARS,"detection_target":"persistent regime up/down with no fixed percentage",
      "false_alarm_budgets":BUDGETS,"relative_magnitude":"model score independent of % labels",
      "limitations":"synthetic scenarios in real municipal exposures; no real rupture ground truth; no deployment",
      "no_commit":True,"no_push":True
    },ensure_ascii=False,indent=2),encoding="utf-8")
if __name__=="__main__":
    selected()
