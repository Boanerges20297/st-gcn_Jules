"""Run Stage 1 visual/time-series regime recognition diagnostics.
No future CVLI is used for the real-data descriptive snapshot. No model
training or operational inference is performed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
from regime_detector import detect_regime
from synthetic_curves import SCENARIOS, synthesize
SOURCE=ROOT/"data/runtime/research/cvli_rebuilt_20261022/all_official/processed_fortaleza.pkl"
SOURCE_SHA="aa32f5fe829ab8345d68e67e2a19523f3886d8740c2f2b392943d29324807d24"
SEEDS=range(20261001,20261001+50)
def synthetic_benchmark():
    rows=[]
    for scenario in SCENARIOS:
        for seed in SEEDS:
            local,city,meta=synthesize(scenario,seed=seed)
            outcome=detect_regime(local,city)
            rows.append({
                "scenario":scenario,"seed":seed,"true_type":meta["ground_truth_at_day90"],
                "returned_regime":outcome.regime,"returned_shape":outcome.shape_type,
                "direction":outcome.direction,"share_change_pct":outcome.share_change_pct,
                "corrected_p":outcome.corrected_p,"persistent":outcome.persistent,
                "historical_count":outcome.historical_count,
                "recent_count":outcome.current_count
            })
    frame=pd.DataFrame(rows)
    frame.to_csv(HERE/"synthetic_case_results.csv",index=False)
    frame["correct_reversion"]=frame.returned_regime.eq("retorno_ao_patamar_anterior")
    frame["insufficient_counts"]=frame.returned_regime.eq("evidencia_esparsa")
    frame["pulse_detected"]=frame.returned_regime.eq("pico_ou_reversao")
    frame["high_confirmed"]=frame.returned_regime.eq("novo_regime_alto")
    frame["low_confirmed"]=frame.returned_regime.eq("novo_regime_baixo")
    frame["any_confirmed"]=frame.high_confirmed | frame.low_confirmed
    totals=frame.groupby("scenario",sort=False).agg(
        cases=("seed","size"),
        confirmed_high=("high_confirmed","sum"),confirmed_low=("low_confirmed","sum"),
        confirmed_total=("any_confirmed","sum"),
        recovered_baseline=("correct_reversion","sum"),
        sparse_evidence=("insufficient_counts","sum"),
        pulse_or_reversion=("pulse_detected","sum"),
        median_observed_share_change_pct=("share_change_pct","median"),
        median_p_scan_adjusted=("corrected_p","median"),
        median_historic_events=("historical_count","median"),
        median_current_events=("recent_count","median")).reset_index()
    totals["confirmed_rate_pct"]=100*totals.confirmed_total/totals.cases
    totals.to_csv(HERE/"synthetic_scenario_summary.csv",index=False)
    print("===SYNTHETIC 50 SEEDS PER CASE===",flush=True)
    print(totals[["scenario","confirmed_high","confirmed_low","confirmed_rate_pct",
                  "median_observed_share_change_pct","median_historic_events",
                  "median_current_events"]].round(1).to_string(index=False),flush=True)
    return totals
def bh_adjust(pvalues):
    """Benjamini-Hochberg for the 121 territory-level hypotheses per cutoff."""
    p=np.asarray(pvalues,dtype=float)
    order=np.argsort(p)
    sortedq=p[order]*len(p)/np.arange(1,len(p)+1)
    q=np.empty_like(p)
    q[order]=np.minimum.accumulate(sortedq[::-1])[::-1].clip(0,1)
    return q
def real_diagnostics():
    actual=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    assert actual==SOURCE_SHA,("unexpected source version",actual)
    with SOURCE.open("rb") as file:
        data=pickle.load(file)
    dates=pd.DatetimeIndex(pd.to_datetime(data["dates"]))
    x=np.asarray(data["node_features"][:,:,0],dtype=float)
    assert x.shape[0]==121 and x.shape[1]==len(dates)
    assert np.isfinite(x).all() and np.allclose(x,np.rint(x))
    city=x.sum(axis=0)
    slices=[]
    cut_dates=["2023-12-31","2024-12-31","2025-12-31","2026-08-31"]
    for ds in cut_dates:
        indexes=np.where(dates<=pd.Timestamp(ds))[0]
        assert len(indexes)>=150
        pos=int(indexes[-1])+1
        outcomes=[detect_regime(x[i,:pos],city[:pos]) for i in range(121)]
        q=bh_adjust([item.corrected_p for item in outcomes])
        high=sum(item.regime=="novo_regime_alto" for item in outcomes)
        low=sum(item.regime=="novo_regime_baixo" for item in outcomes)
        qhigh=sum(item.regime=="novo_regime_alto" and q[i]<.05 for i,item in enumerate(outcomes))
        qlow=sum(item.regime=="novo_regime_baixo" and q[i]<.05 for i,item in enumerate(outcomes))
        enough=sum(item.historical_count+item.current_count>=5 for item in outcomes)
        pos_counts=city[pos-30:pos].sum()
        base_counts=city[pos-150:pos-120].sum()
        slices.append({
           "cutoff":ds,"bairros":121,"cumulative_city_cvli":int(city[:pos].sum()),
           "city_last30_cvli":int(pos_counts),
           "city_first30_of_last150_cvli":int(base_counts),
           "n_bairros_min5_events_in_scanned_segments":int(enough),
           "uncorrected_up_regimes":int(high),"uncorrected_down_regimes":int(low),
           "fdr5pct_up_regimes":int(qhigh),"fdr5pct_down_regimes":int(qlow),
           "transitions_unconfirmed":int(sum(a.regime=="transicao_em_observacao" for a in outcomes)),
           "pulses_or_reversals":int(sum(a.regime=="pico_ou_reversao" for a in outcomes)),
           "not_established":int(sum(a.regime=="sem_ruptura_demonstrada" for a in outcomes)),
           "insufficient_exposure":int(sum(a.regime=="dados_insuficientes" for a in outcomes)),
           "evidence_sparse":int(sum(a.regime=="evidencia_esparsa" for a in outcomes)),
           "returns_to_baseline":int(sum(a.regime=="retorno_ao_patamar_anterior" for a in outcomes))
        })
        print("REAL_CUTOFF",slices[-1],flush=True)
    frame=pd.DataFrame(slices)
    frame.to_csv(HERE/"real_cutoff_citywide_aggregate.csv",index=False)
    return slices
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--synthetic-only",action="store_true")
    args=parser.parse_args()
    totals=synthetic_benchmark()
    real=[] if args.synthetic_only else real_diagnostics()
    meta={
        "stage":1,
        "status":"descriptive_only_not_forecasting",
        "date":"2026-10-23",
        "source_sha256":SOURCE_SHA,
        "synthetic_replicates_per_case":len(SEEDS),
        "synthetic_city_count_per_day_for_positive_controls":100,
        "synthetic_low_city_count_per_day":3,
        "fisher_exact_split_search_min_segment_days":30,
        "max_input_history_days":150,
        "break_scan_step_days":7,
        "p_adjustment_within_series":"Bonferroni",
        "p_adjustment_across_real_territories":"BH FDR per cutoff",
        "persistence":"two latest 30-day windows in same direction above/below 20% baseline territorial share",
        "minimum_event_research_guard":"at least ten events in each side of selected split for a confirmed regime; otherwise sparse_evidence",
        "return_to_baseline":"first and last 30-day share within +/-25%; intervening 30-day blocks above/below baseline",
        "percent":"100 * (city-normalized territorial share after change point / before - 1)",
        "probability_warning":"Bayesian direction evidence is NOT a calibrated chance of future regime transition",
        "interpretation":"A failure to detect is not evidence of no regime change, especially with sparse CVLI",
        "synthetic_scenario_summary":totals.to_dict(orient="records"),
        "real_cutoff_summaries":real,
        "production_unchanged":True,"no_future_labels_in_diagnostics":True,
        "no_neighborhood_rankings_exported":True
    }
    (HERE/"protocol_and_summary.json").write_text(
        json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf-8")
    print("STAGE1_EXPERIMENT_COMPLETED",flush=True)
if __name__=="__main__":
    main()
