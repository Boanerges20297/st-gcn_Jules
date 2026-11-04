"""Check whether a purported optimal regime geometry survives leave-one-year-out.
All observations below are synthetic injections (with real city exposures).
For EACH left-out year: fit score threshold + select hyperparameters with
ONLY the OTHER two years, report results on the held-out year. Crucially,
test urban geographic partitions and noncontiguous random controls.
No percent trigger is fixed or optimized here.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
HERE=Path(__file__).resolve().parent
SOURCE=HERE/"operating_point_all_simulated_scores.csv"
PARTITIONS=("geo_121","geo_60","geo_35","geo_20","geo_12","random_12","random_20")
SEEDS=("calibration_2024","holdout_2025","holdout_2026")
BUDGETS=(.01,.05,.10)
NEG=("stable","pulse","temporary_return")
KEYS=("partition","window","min_split","score_family")
def threshold_from_negative(a, budget):
    a=np.asarray(a,dtype=float)
    candidates=np.unique(np.r_[a, np.nextafter(a.max(),np.inf)])
    fpr=np.mean(a[:,None]>=candidates[None,:],axis=0)
    return float(candidates[np.where(fpr<=budget)[0][0]])
def evaluate(a, th):
    pos=a.positive.to_numpy(dtype=bool)
    active=a.score.to_numpy(dtype=float)>=th
    right=a.correct_direction.to_numpy(dtype=bool)
    tp=int(np.sum(pos&active&right))
    fp=int(np.sum((~pos)&active))
    npos=int(pos.sum());nneg=int((~pos).sum())
    recall=tp/max(1,npos);fpr=fp/max(1,nneg)
    return {"TP":tp,"FP":fp,"Npos":npos,"Nneg":nneg,"recall":recall,
            "false_alarm_rate":fpr,"precision":tp/max(1,tp+fp),
            "objective":recall-4*fpr}
def cross_validate():
    x=pd.read_csv(SOURCE)
    assert set(x.sample_year.unique())==set(SEEDS)
    assert set(x.partition.unique())==set(PARTITIONS)
    rows=[]
    calrows=[]
    for hold in SEEDS:
        sub_train=x[x.sample_year!=hold]
        sub_test=x[x.sample_year==hold]
        grouped_train=sub_train.groupby(list(KEYS),sort=False)
        grouped_test=sub_test.groupby(list(KEYS),sort=False)
        for key,train in grouped_train:
            test=grouped_test.get_group(key)
            neg=train[train.case.isin(NEG)].score.to_numpy()
            for budget in BUDGETS:
                th=threshold_from_negative(neg,budget)
                m=evaluate(train,th)
                t=evaluate(test,th)
                meta=dict(zip(KEYS,key))
                rows.append({**meta,"holdout":hold,"budget":budget,
                    "threshold":th,
                    **{"train_"+k:v for k,v in m.items()},
                    **{"test_"+k:v for k,v in t.items()}})
    grid=pd.DataFrame(rows)
    grid.to_csv(HERE/"leave_one_year_out_all_candidates.csv",index=False)
    selected=[]
    for (year,budget),candidate in grid.groupby(["holdout","budget"]):
        # Groupwise falses controlled on calibration, but may rise OOT.
        overall=candidate.sort_values(
            ["train_objective","train_recall","train_false_alarm_rate","partition"],
            ascending=[False,False,True,True]).iloc[0].to_dict()
        overall["selection_scope"]="all_partitions_including_random_negative_controls"
        selected.append(overall)
        for area in ("geo","random"):
            region=candidate[candidate.partition.str.startswith(area+"_")]
            chosen=region.sort_values(
                ["train_objective","train_recall","train_false_alarm_rate","partition"],
                ascending=[False,False,True,True]).iloc[0].to_dict()
            chosen["selection_scope"]=area+"_only"
            selected.append(chosen)
    selected=pd.DataFrame(selected)
    selected.to_csv(HERE/"leave_one_year_out_selected_models.csv",index=False)
    print("===STRICT LEAVE-ONE-YEAR-OUT SELECTION (n=3 independent municipal profiles)===",flush=True)
    cols=["holdout","budget","selection_scope","partition","window","min_split",
          "score_family","threshold","train_recall","train_false_alarm_rate",
          "test_recall","test_false_alarm_rate","test_TP","test_FP"]
    print(selected[cols].round(3).to_string(index=False),flush=True)
    print("===ALTERNATIVE SPATIAL SCALES HELDOUT BY YEAR===")
    s=grid[(grid.budget==.05)&(grid.partition.str.startswith("geo_"))]
    z=s.sort_values(["holdout","partition","train_objective"],
                    ascending=[True,True,False]).groupby(["holdout","partition"]).head(1)
    print(z[["holdout","partition","window","score_family","test_recall",
             "test_false_alarm_rate","test_TP","test_FP"]].round(3).to_string(index=False))
    meta={
      "cross_validated_holds":list(SEEDS),
      "objective":"recall - 4 * false-alarm-rate; from other two years",
      "false_alarm_budgets":list(BUDGETS),
      "no_test_year_model_selection":True,
      "geometry_caveat":"one partition may be randomly selected in one fold; MUST NOT promote as optimum",
      "all_evidence_synthetic_injections":True,
      "holdout_count_year_profiles":3,
      "strict_no_commit":True
    }
    (HERE/"nested_optimization_protocol.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    return selected
if __name__=="__main__":
    cross_validate()
