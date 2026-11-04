"""Post-hoc falsification of naive state-based spatial model switching.
Uses already saved point-in-time YTD evidence in geo12 and pre-existing
candidate spatial forecast losses. A two-consecutive-month p<.05 signal
switches from long365 to full directional model. Does NOT select/tune
using future test-year labels; however the rule was inspected AFTER
seeing 2026, so evidence is exploratory and cannot validate performance.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
def run():
    states=pd.read_csv(HERE/"spatial_year_to_date_point_in_time_evidence.csv")
    candidates=pd.read_csv(HERE/"spatial_gate_all_policy_issues.csv")
    p=candidates[candidates.method.isin(["long365","drift"])].pivot(
       index=["year","month"],columns="method",values="negloglik_per_cvli").reset_index()
    p=p[p.month<=9].copy()
    g=states[states.scale==12][["year","issue_month","empirical_p"]].rename(
       columns={"issue_month":"month"}).copy()
    g["alert_this_month"]=g.empirical_p<.05
    g["alert_previous_month"]=g.groupby("year").alert_this_month.shift(1).fillna(False).astype(bool)
    g["persistent_reorg_signal"]=g.alert_this_month&g.alert_previous_month
    out=p.merge(g,on=["year","month"],validate="one_to_one",how="left")
    assert not out.empirical_p.isna().any()
    out["naive_switch_loss"]=np.where(out.persistent_reorg_signal,out.drift,out.long365)
    fixed=candidates[candidates.method=="fixed_drift_0.25"].set_index(["year","month"])
    out["fixed75_25_loss"]=[float(fixed.loc[(int(y),int(m))].negloglik_per_cvli)
                             for y,m in zip(out.year,out.month)]
    out.to_csv(HERE/"spatial_ytd_state_switch_falsification.csv",index=False)
    summary=out.groupby("year",as_index=False).agg(
       n_cutoffs=("month","size"),switch_issued=("persistent_reorg_signal","sum"),
       naive_switch_nll=("naive_switch_loss","mean"),
       long365_nll=("long365","mean"),
       pure_drift_nll=("drift","mean"),
       fixed75_25_nll=("fixed75_25_loss","mean"))
    summary.to_csv(HERE/"spatial_ytd_state_switch_year_summary.csv",index=False)
    print(summary.round(4).to_string(index=False))
    print("YTD_NAIVE_GATE_FALSIFICATION_COMPLETE")
if __name__=="__main__":
    run()
