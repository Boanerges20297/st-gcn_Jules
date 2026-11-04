"""Recalculate data-driven operating frontier WITHOUT repeating simulations."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from adaptive_optimum import (HERE,TRAIN_YEAR,TEST_YEAR,load_data,
    spatial_partitions,matrices,select_policies,holdout_test,run_real_check)
def restore(year):
    with np.load(HERE/f"year_{year}_synthetic_scores.npz") as f:
        n=f["null"].copy();s=f["signal"].copy();p=f["pulse"].copy()
    return n,s,p,pd.read_csv(HERE/f"year_{year}_injection_cases.csv")
def main():
    raw,dates,xy=load_data()
    labs,_=spatial_partitions(xy)
    mats,arms=matrices(labs)
    train=restore(TRAIN_YEAR)
    test=restore(TEST_YEAR)
    table,selected=select_policies(train[0],train[1],train[2],arms)
    selected.to_csv(HERE/"selected_from_2024_simulation.csv",index=False)
    results,effects=holdout_test(selected,train,test,arms)
    observed=run_real_check(raw,dates,mats,arms,selected)
    path=HERE/"adaptive_optimum_protocol.json"
    data=json.loads(path.read_text(encoding="utf-8"))
    data["optimization"]="maximize 2024 synthetic recall + early benefit - delay - pulse penalties under explicit false-alarm budget; no second FPR penalty"
    data["selected_policies"]=selected.to_dict("records")
    data["heldout_results"]=results.to_dict("records")
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")
    print("===TRAINED PARETO POINTS===")
    print(selected[["false_alarm_budget","scale","reference_days","scan_mode",
      "q","evidence_threshold","recall_by_day30","recall_by_day90",
      "fpr_snapshot","pulse_false_at_day90"]].round(4).to_string(index=False))
    print("===2025 FROZEN TEST===")
    print(results[["false_alarm_budget","scale","ref_days","scan",
      "recall_by_day30","recall_by_day90","fpr_snapshot",
      "pulse_false_at_day90"]].round(4).to_string(index=False))
    print("===EFFECT_RESPONSE_BY_FACTOR===")
    print(effects[effects.budget==.10][["factor","effect_pct_median","cases","recall_by_day30",
                 "recall_by_day90"]].round(3).to_string(index=False))
    print("RESCORE_DONE")
if __name__=="__main__":main()
