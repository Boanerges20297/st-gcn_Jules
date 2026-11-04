"""CRTF Stage 2: spatial scale / MAUP and regime-detection power under sparse CVLI.
Run on frozen corrected 121-bairro tensor. All groups use ONLY static coordinates
(no future crime features). Descriptive real cuts do not imply predictive power.
Synthetic intervention uses REAL observed municipal 150-day CVLI totals as
exposure but RE-SAMPLES territorial allocation from a historical base measure.
Ground-truth interventions are on group share, not on known future outcomes.
No changes to production or operational models. No person/territory-level
rankings are exported.
"""
from __future__ import annotations
import hashlib
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import kneighbors_graph
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(HERE.parent))
from regime_detector import detect_regime
from run_experiment import bh_adjust
SOURCE=ROOT/"data/runtime/research/cvli_rebuilt_20261022/all_official/processed_fortaleza.pkl"
SHA="aa32f5fe829ab8345d68e67e2a19523f3886d8740c2f2b392943d29324807d24"
SCALES=(121,60,35,20,12)
REAL_CUTOFFS=("2023-12-31","2024-06-30","2024-12-31",
              "2025-06-30","2025-12-31","2026-08-31")
SCENARIOS=("null","up20","down20","up50","down50","pulse100")
SEEDS=range(3401,3413)
def load_data():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==SHA, "Source hash mismatch"
    with SOURCE.open("rb") as f: data=pickle.load(f)
    x=np.asarray(data["node_features"][:,:,0],dtype=float)
    dt=pd.DatetimeIndex(pd.to_datetime(data["dates"]))
    assert x.shape==(121,len(dt)) and np.allclose(x,np.rint(x))
    assert x.min()>=0
    geo=data["nodes_gdf"]
    assert "lat" in geo and "long" in geo
    xy=np.column_stack([geo["lat"].to_numpy(dtype=float)*111.2,
        geo["long"].to_numpy(dtype=float)*111.2*
        np.cos(np.radians(float(np.mean(geo["lat"]))))])
    assert np.isfinite(xy).all()
    return x.astype(int),dt,xy
def spatial_partitions(xy):
    graph=kneighbors_graph(xy,n_neighbors=7,include_self=False,mode="connectivity")
    graph=graph.maximum(graph.T).tocsr()
    assert connected_components(graph,directed=False)[0]==1
    labels={121:np.arange(121,dtype=int)}
    quality=[]
    for k in SCALES:
        if k==121:
            ids=labels[k]
        else:
            ids=AgglomerativeClustering(n_clusters=k,linkage="ward",
                                        connectivity=graph).fit_predict(xy).astype(int)
            labels[k]=ids
        sizes=np.bincount(ids,minlength=k)
        all_connected=True
        if k!=121:
            all_connected=all(connected_components(
                graph[ix][:,ix],directed=False)[0]==1
                for ix in (np.where(ids==v)[0] for v in range(k)))
        quality.append({"scale":f"geo_{k}","n_territories":k,
                        "min_nodes_per_group":int(sizes.min()),
                        "median_nodes_per_group":float(np.median(sizes)),
                        "max_nodes_per_group":int(sizes.max()),
                        "graph_connected_all":bool(all_connected),
                        "is_admin_polygon_contiguous":False})
    # Negative control: grouping with the same number and sizes, but random
    # membership, to separate benefits of MORE CVLIs from geographic coherence.
    rng=np.random.default_rng(91057)
    for k in (12,20):
        original=labels[k]
        sample=original.copy()
        rng.shuffle(sample)
        labels[f"random_{k}"]=sample
        sizes=np.bincount(sample,minlength=k)
        quality.append({"scale":f"random_{k}","n_territories":k,
            "min_nodes_per_group":int(sizes.min()),
            "median_nodes_per_group":float(np.median(sizes)),
            "max_nodes_per_group":int(sizes.max()),
            "graph_connected_all":False,"is_admin_polygon_contiguous":False})
    return labels,pd.DataFrame(quality)
def reduce_counts(raw, ids):
    n=int(np.max(ids)+1)
    result=np.zeros((n,raw.shape[1]),dtype=int)
    np.add.at(result,ids,raw)
    assert np.array_equal(result.sum(axis=0),raw.sum(axis=0))
    return result
def real_snapshots(x,dt,labels):
    rows=[]
    for cutoff in REAL_CUTOFFS:
        indexes=np.where(dt<=pd.Timestamp(cutoff))[0]
        assert len(indexes)>=150
        t=int(indexes[-1])+1
        city=x[:,:t].sum(axis=0)
        for scale,groups in labels.items():
            pooled=reduce_counts(x[:,:t],groups)
            out=[detect_regime(row,city) for row in pooled]
            q=bh_adjust([item.corrected_p for item in out])
            region_n=pooled.shape[0]
            before=np.array([a.historical_count for a in out])
            after=np.array([a.current_count for a in out])
            positive=np.array([r.regime in ("novo_regime_alto",
                                          "novo_regime_baixo") for r in out])
            rows.append({"cutoff":cutoff,"partition":f"geo_{scale}" if isinstance(scale,int) else scale,
                "units":region_n,
                "median_events_both_segments":float(np.median(before+after)),
                "pct_units_min10_each_side":float(100*np.mean((before>=10)&(after>=10))),
                "pointwise_confirmed_regimes":int(sum(positive)),
                "confirmed_regimes_bh_fdr5pct":int(np.sum(positive&(q<.05))),
                "evidence_sparse":sum(r.regime=="evidencia_esparsa" for r in out),
                "transitions_observation":sum(r.regime=="transicao_em_observacao" for r in out),
                "pulses":sum(r.regime=="pico_ou_reversao" for r in out)})
        print("REAL",cutoff,"DONE",flush=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(HERE/"spatial_scale_real_snapshots.csv",index=False)
    return frame
def historical_probabilities(x,dt,groups):
    # Prior 150 days, ending when the 150-day evaluation starts. No
    # information from the simulated evaluation or its injected regimes.
    t=int(np.where(dt<=pd.Timestamp("2025-12-31"))[0][-1])+1
    assert t>=300
    city=x[:,t-150:t].sum(axis=0).astype(int)
    prior=x[:,t-300:t-150].sum(axis=1).astype(float)
    # Jeffreys smoothing prevents zero-probability units.
    prob=(prior+.5)/(prior.sum()+.5*len(prior))
    pgroup=np.bincount(groups,weights=prob,minlength=int(groups.max()+1))
    assert abs(pgroup.sum()-1)<1e-10
    return city,pgroup
def synth_counts(city, prob, target, scenario, rng):
    n=len(prob)
    counts=np.zeros((n,len(city)),dtype=int)
    raw={"null":1.0,"up20":1.2,"down20":.8,
         "up50":1.5,"down50":.5,"pulse100":2.0}[scenario]
    for t,total in enumerate(city):
        weight=prob.copy()
        apply=(t>=75 and scenario!="null" and
                (scenario!="pulse100" or t<105))
        if apply:weight[target]*=raw
        weight/=weight.sum()
        counts[:,t]=rng.multinomial(int(total),weight)
    assert np.array_equal(counts.sum(axis=0),city)
    return counts
def targets_for_power(prob,k):
    # Select across prevalence quartiles. Never use future outcomes.
    sorted_ix=np.argsort(prob)
    quantile_positions=np.array([.10,.35,.65,.90])
    return [int(sorted_ix[min(k-1,int(round((k-1)*z)))]) for z in quantile_positions]
def power_study(x,dt,labels):
    records=[]
    # Interventions are on one target group at a time. False-positive rates
    # are estimated separately under null for ALL units in each partition.
    # A one-sided target success is a true confirmed regime in the injected
    # direction and p_scan <.05. A conservative multi-territory comparison
    # uses p_scan < .05/k, NOT claiming to be exact BH power.
    for scale,group in labels.items():
        pooled_n=int(group.max()+1)
        city,prob=historical_probabilities(x,dt,group)
        targets=targets_for_power(prob,pooled_n)
        scale_key=f"geo_{scale}" if isinstance(scale,int) else scale
        for scenario in SCENARIOS:
            if scenario=="null":
                for seed in SEEDS:
                    rng=np.random.default_rng(seed+pooled_n*100)
                    generated=synth_counts(city,prob,targets[2],scenario,rng)
                    observed=[detect_regime(generated[i],city) for i in range(pooled_n)]
                    q=bh_adjust([v.corrected_p for v in observed])
                    alarms=[i for i,v in enumerate(observed) if
                        v.regime in ("novo_regime_alto","novo_regime_baixo")]
                    records.append({"partition":scale_key,"units":pooled_n,
                        "scenario":scenario,"seed":seed,"target":None,
                        "expected_relative_effect_pct":0.0,"prior_share":None,
                        "effective_relative_effect_pct":0.0,
                        "confirmed":bool(alarms),
                        "confirmed_familywise":bool(any(observed[i].corrected_p<.05/pooled_n
                                                       for i in alarms)),
                        "confirmed_bh":bool(any(q[i]<.05 for i in alarms)),
                        "false_alarms_count_pointwise":len(alarms),
                        "false_alarms_count_bh":int(sum(q[i]<.05 for i in alarms)),
                        "target_pre_events":None,"target_post_events":None,
                        "evidence_sparse":None})
            else:
                for target in targets:
                    for seed in SEEDS:
                        rng=np.random.default_rng(seed+pooled_n*100+target*10000)
                        sample=synth_counts(city,prob,target,scenario,rng)
                        result=detect_regime(sample[target],city)
                        expected_dir="queda" if "down" in scenario else "alta"
                        if scenario=="pulse100":expected_dir=None
                        confirmed=(result.regime in ("novo_regime_alto","novo_regime_baixo"))
                        exact=(confirmed and result.direction==expected_dir)
                        factor={"up20":1.2,"down20":.8,"up50":1.5,"down50":.5,
                                "pulse100":2.0}[scenario]
                        realized_factor=factor/(1+prob[target]*(factor-1))
                        records.append({"partition":scale_key,"units":pooled_n,
                            "scenario":scenario,"seed":seed,"target":target,
                            "expected_relative_effect_pct":100*(factor-1),
                            "prior_share":float(prob[target]),
                            "effective_relative_effect_pct":100*(realized_factor-1),
                            "confirmed":bool(exact) if expected_dir else bool(confirmed),
                            "confirmed_familywise":bool(exact and
                                result.corrected_p<.05/pooled_n) if expected_dir
                                else bool(confirmed and result.corrected_p<.05/pooled_n),
                            "confirmed_bh":None,
                            "false_alarms_count_pointwise":int(confirmed) if scenario=="pulse100" else None,
                            "false_alarms_count_bh":None,
                            "target_pre_events":result.historical_count,
                            "target_post_events":result.current_count,
                            "evidence_sparse":result.regime=="evidencia_esparsa"})
            print("SIM",scale_key,scenario,"DONE",flush=True)
    results=pd.DataFrame(records)
    results.to_csv(HERE/"spatial_scale_synthetic_power_rows.csv",index=False)
    # Scenario-level summary only, not per-unit speculative hotspot map.
    agg=results.groupby(["partition","units","scenario"],as_index=False).agg(
        n_cases=("confirmed","size"),
        rate_confirmation=("confirmed","mean"),
        rate_bonferroni=("confirmed_familywise","mean"),
        rate_bh=("confirmed_bh","mean"),
        median_true_effect_pct=("effective_relative_effect_pct","median"),
        median_target_hist_events=("target_pre_events","median"),
        median_target_post_events=("target_post_events","median"),
        mean_false_alarms_count_pointwise=("false_alarms_count_pointwise","mean"),
        mean_false_alarms_count_bh=("false_alarms_count_bh","mean"),
        rate_sparse=("evidence_sparse","mean"))
    agg.to_csv(HERE/"spatial_scale_synthetic_power_summary.csv",index=False)
    return agg
def main():
    x,dt,coords=load_data()
    partitions,quality=spatial_partitions(coords)
    HERE.mkdir(parents=True,exist_ok=True)
    quality.to_csv(HERE/"partition_diagnostics.csv",index=False)
    real=real_snapshots(x,dt,partitions)
    power=power_study(x,dt,partitions)
    meta={"timestamp":"2026-10-23","tensor_sha256":SHA,
      "method":"geographic centroid Ward; 7-nearest-neighbor connectivity",
      "geometry_policy":"static lat/long ONLY; no future CVLI features",
      "geometry_warning":"coordinate graph connectivity does not prove official polygon contiguity",
      "scales":list(SCALES),"random_controls":["random_12","random_20"],
      "real_cutoffs":list(REAL_CUTOFFS),
      "simulation_exposure":"actual daily city CVLI 2025-08..2025-12",
      "simulation_baseline":"node shares estimated from preceding 150d, smoothed Jeffreys",
      "simulation_intervention_day":75,
      "simulation_target_sampling":"4 share quantiles [10%,35%,65%,90%] fixed ex ante",
      "simulation_replicates":len(SEEDS),"synthetic":True,
      "null_global_false_alarm":"BH-FDR and Bonferroni within partitions, all units",
      "non_null_power":"exact target state plus Bonferroni / unit count",
      "caution":"not a supervised predictor, no holdout test of intervention effects",
      "production_untouched":True,"no_commit":True,
      "no_neighborhood_names_or_person_data_exported":True}
    (HERE/"stage2_protocol.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf8")
    print("===PARTITION_DIAGNOSTICS===")
    print(quality.to_string(index=False))
    print("===REAL_FDR_COUNTS===")
    print(real.pivot(index="partition",columns="cutoff",values="confirmed_regimes_bh_fdr5pct").to_string())
    print("===SYNTHETIC_POWER__%"+"===")
    print(power[["partition","scenario","n_cases","rate_confirmation","rate_bonferroni",
                 "rate_bh","mean_false_alarms_count_bh"]].round(3).to_string(index=False))
    print("STAGE2_COMPLETE",flush=True)
if __name__=="__main__":main()
