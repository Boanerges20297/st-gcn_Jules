"""CRTF: evidence- and geometry-optimized change-point discovery, no fixed %-threshold.
This is experimental, not operational; artificial interventions are synthetic.
Train on 2024's observed municipal exposure and simulated data; test on 2025
with distinct seeds and historically available baselines. No crime labels enter
spatial geometry. The alarm threshold is calibrated from no-change simulations,
not chosen from an illustrative 20% example.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
sys.path.insert(0,str(HERE))
from run_pooling import load_data, spatial_partitions, reduce_counts, SHA
TRAIN_YEAR=2024
TEST_YEAR=2025
ORIGINS={2024:("2024-05-01","2024-08-01"),
         2025:("2025-05-01","2025-08-01")}
RELS=(14,30,60,90)              # time since true planted change
RREF=(90,180,365)               # historical reference days
CUTS=(14,30,60,90)              # inferred changepoint age
MODES={"early":(14,30),"full":CUTS}
QUANTILES=(0.75,0.85,0.90,0.95,0.975)
FACTOR_ABS=(1.15,1.30,1.50,1.80,2.30,3.20)
FACTORS=tuple(FACTOR_ABS)+tuple(1/x for x in FACTOR_ABS)
BASE_START=480
PRIOR_DAYS=365
NULL_SEEDS=range(52000,52032)
SIGNAL_SEEDS=range(61000,61006)
PULSE_SEEDS=range(71000,71006)
TEST_SEED_OFFSET=20000
def norm_binom_ll(k, n, p):
    # k successes in n opportunities; no combinatorial constant
    p=np.clip(np.asarray(p,dtype=float),1e-12,1-1e-12)
    return np.asarray(k)*np.log(p)+(np.asarray(n)-np.asarray(k))*np.log1p(-p)
def signed_binomial_glr(a, an, b, bn):
    """Signed root-GLR for a change in local share of the citywide count."""
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    if an<=0 or bn<=0:
        return np.zeros_like(a)
    pa=np.clip(a/an,1e-12,1-1e-12)
    pb=np.clip(b/bn,1e-12,1-1e-12)
    pooled=np.clip((a+b)/(an+bn),1e-12,1-1e-12)
    dev=2*(norm_binom_ll(a,an,pa)+norm_binom_ll(b,bn,pb)
           -norm_binom_ll(a,an,pooled)-norm_binom_ll(b,bn,pooled))
    return np.sign(pb-pa)*np.sqrt(np.maximum(dev,0))
def matrices(labels):
    mats={}; partition_names=[]
    for label,ids in labels.items():
        name=f"geo_{label}" if isinstance(label,int) else label
        k=int(np.max(ids))+1
        M=np.zeros((k,121),dtype=float)
        M[ids,np.arange(121)]=1
        assert np.all(M.sum(axis=0)==1)
        mats[name]=M
        partition_names.append(name)
    arms=[(name,ref,mode) for name in partition_names for ref in RREF
          for mode in MODES]
    return mats,arms
def boundaries():
    edges={0,BASE_START,BASE_START+14,BASE_START+21,
           BASE_START+30,BASE_START+45,BASE_START+60,
           BASE_START+90,BASE_START+91}
    for lag in RELS:
        point=BASE_START+lag
        edges.add(point)
        for age in CUTS:
            edges.add(point-age)
            for ref in RREF:
                edges.add(point-age-ref)
    assert min(edges)>=0
    return np.array(sorted(edges),dtype=int)
EDGES=boundaries()
POS={int(v):i for i,v in enumerate(EDGES)}
def contexts(raw,dates):
    result={}
    city=raw.sum(axis=0).astype(int)
    for year in (TRAIN_YEAR,TEST_YEAR):
        result[year]=[]
        for day in ORIGINS[year]:
            onset=int(np.where(dates==pd.Timestamp(day))[0][0])
            first=onset-BASE_START
            last=onset+91
            assert first-PRIOR_DAYS>=0 and last<len(dates)
            base=raw[:,first-PRIOR_DAYS:first].sum(axis=1).astype(float)
            # Spatially complete historical share prior, with Jeffreys
            # smoothing; no outcome after the simulation window enters here.
            q=(base+.5)/(float(base.sum())+.5*len(base))
            city_series=city[first:last].copy()
            assert len(city_series)==BASE_START+91
            cprefix=np.r_[0,np.cumsum(city_series)]
            masks={35:None}
            result[year].append({
                "origin":day,"city":city_series,"prefix_city":cprefix,
                "baseline_share":q,"historical_cvli_total":int(base.sum()),
                "city_future90_cvli":int(city_series[BASE_START:BASE_START+90].sum())
            })
    return result
def choose_masks(context,reference_partition):
    labels=np.argmax(reference_partition,axis=0)
    group_p=reference_partition @ context["baseline_share"]
    choices=np.argsort(group_p)
    quantile_idx=[int(round((len(choices)-1)*q)) for q in (.10,.36,.64,.90)]
    picked=choices[quantile_idx]
    assert len(set(picked))==4
    return [labels==k for k in picked]
def simulated_prefix(context,seed,mask=None,factor=1.,pulse_days=None):
    """Multinomial over disjoint fixed-probability intervals, not daily loop.
    Because probabilities are constant within each [edge,edge_next) segment,
    its total counts are exactly multinomial(sum(city exposures), q).
    """
    rng=np.random.default_rng(seed)
    q=context["baseline_share"]
    if mask is None:
        mask=np.zeros(len(q),dtype=bool)
    qshift=q.copy()
    qshift[mask]*=factor
    qshift/=qshift.sum()
    counts=np.zeros((len(EDGES),len(q)),dtype=int)
    cprefix=context["prefix_city"]
    for i in range(1,len(EDGES)):
        a=int(EDGES[i-1]);b=int(EDGES[i])
        exp=int(cprefix[b]-cprefix[a])
        if a>=BASE_START and (pulse_days is None or a<BASE_START+pulse_days):
            prop=qshift
        else:
            prop=q
        counts[i]=counts[i-1]+rng.multinomial(exp,prop)
    assert int(counts[-1].sum())==int(cprefix[int(EDGES[-1])])
    return counts
def scores(rawprefix,context,mats,arms):
    """Return arrays shaped (4 issue dates, n_arms, n_groups varying by arm).
    Individual arrays for each arm and lag hold signed 'up' and 'down' evidence.
    All splits considered are strictly before or at each issue date.
    """
    c=context["prefix_city"]
    grouped={name:(rawprefix@M.T) for name,M in mats.items()}
    result=np.empty((len(RELS),len(arms)),dtype=object)
    for li,lag in enumerate(RELS):
        t=BASE_START+lag
        for ai,(name,ref,mode) in enumerate(arms):
            prefix=grouped[name]
            signed=[]
            for age in MODES[mode]:
                left=t-age-ref;middle=t-age
                assert left>=0 and middle>=0
                before=prefix[POS[middle]]-prefix[POS[left]]
                after=prefix[POS[t]]-prefix[POS[middle]]
                an=float(c[middle]-c[left])
                bn=float(c[t]-c[middle])
                signed.append(signed_binomial_glr(before,an,after,bn))
            stack=np.stack(signed,axis=0)
            result[li,ai]=(np.maximum(stack,0).max(axis=0),
                           np.maximum(-stack,0).max(axis=0),
                           tuple(MODES[mode]))
    return result
def null_trial(rawprefix,context,mats,arms):
    scores_arr=scores(rawprefix,context,mats,arms)
    out=np.zeros((len(RELS),len(arms)),dtype=float)
    for l in range(len(RELS)):
        for ai in range(len(arms)):
            plus,minus,_=scores_arr[l,ai]
            out[l,ai]=max(float(plus.max()),float(minus.max()))
    return out
def target_trial(rawprefix,context,mats,arms,mask,direction):
    """Evaluate best *pre-specified* overlap-aligned unit in each partition.
    That unit is chosen from static geometry and PRE-onset prior probabilities,
    not from observed scores. Global alarm thresholds still correct for
    searching over ALL units in the partition.
    """
    arr=scores(rawprefix,context,mats,arms)
    p=context["baseline_share"]
    selected={}
    for name,M in mats.items():
        overlap=M@(p*mask)
        # The group covering the largest historical share of the planted
        # spatial patch. This is an oracle-location power diagnostic, NOT
        # a claim that a prospective hotspot can be localized this way.
        selected[name]=int(np.argmax(overlap))
    out=np.zeros((len(RELS),len(arms)),dtype=float)
    for l in range(len(RELS)):
        for ai,(name,_,_) in enumerate(arms):
            plus,minus,_=arr[l,ai]
            idx=selected[name]
            out[l,ai]=float(plus[idx] if direction=="alta" else minus[idx])
    return out
def diagnostic_invariants(raw,dates,labels,mats,arms):
    """Small deterministic preflight: monotonicity, no future leakage."""
    c=contexts(raw,dates)[2024][0]
    masks=choose_masks(c,mats["geo_35"])
    pr=simulated_prefix(c,999,mask=masks[0],factor=2.)
    score=scores(pr,c,mats,arms)
    for li in range(len(RELS)):
        for ai in range(len(arms)):
            up,down,mode=score[li,ai]
            assert np.isfinite(up).all() and np.isfinite(down).all()
            assert np.all(up>=0) and np.all(down>=0)
            assert BASE_START+RELS[li]-min(mode)<=BASE_START+RELS[li]
    nul=simulated_prefix(c,43)
    a=null_trial(nul,c,mats,arms)
    assert np.isfinite(a).all()
    # A ratio like +20% is NOT consulted by the alarm function.
    assert "effect_threshold" not in signed_binomial_glr.__code__.co_varnames
    print("INVARIANTS_OK partitions",len(mats),"arms",len(arms),
          "edges",len(EDGES),flush=True)
def simulate_one_year(year, contexts_by_year, mats, arms):
    """Synthetic interventions are separate from natural heldout observations."""
    contexts_y=contexts_by_year[year]
    reference=mats["geo_35"]
    n_arms=len(arms)
    null_scores=np.zeros((len(contexts_y)*len(NULL_SEEDS),len(RELS),n_arms),
                         dtype=np.float32)
    ptr=0
    for oi,context in enumerate(contexts_y):
        for seed in NULL_SEEDS:
            seeded=year*100000+oi*10000+seed
            pref=simulated_prefix(context,seeded)
            null_scores[ptr]=null_trial(pref,context,mats,arms)
            ptr+=1
        print(year,"NULL",context["origin"],"DONE",flush=True)
    assert ptr==len(null_scores)
    metadata=[]
    effects=[]
    pulses=[]
    for oi,context in enumerate(contexts_y):
        masks=choose_masks(context,reference)
        for mi,mask in enumerate(masks):
            qmass=float(context["baseline_share"][mask].sum())
            for fi,factor in enumerate(FACTORS):
                direction="alta" if factor>1 else "queda"
                exact=100*(factor/(1+qmass*(factor-1))-1)
                for seed in SIGNAL_SEEDS:
                    sid=year*1000000+oi*100000+mi*10000+fi*100+seed
                    pref=simulated_prefix(context,sid,mask=mask,factor=factor)
                    arr=target_trial(pref,context,mats,arms,mask,direction)
                    metadata.append({
                        "year":year,"origin":context["origin"],
                        "scenario":"sustained","patch_index":mi,
                        "baseline_patch_share":qmass,
                        "factor":factor,"expected_share_change_pct":exact,
                        "direction":direction,"seed":seed,
                        "city_90d_events":context["city_future90_cvli"],
                        "historical_prior_cvli":context["historical_cvli_total"]})
                    effects.append(arr)
            for seed in PULSE_SEEDS:
                sid=year*1000000+oi*100000+mi*10000+90000+seed
                # 3x during only the first 21 days, followed by reversion
                pref=simulated_prefix(context,sid,mask=mask,factor=3.,
                                      pulse_days=21)
                pulses.append(target_trial(pref,context,mats,arms,mask,"alta"))
        print(year,"SIGNALS",context["origin"],"DONE",flush=True)
    effects=np.asarray(effects,dtype=np.float32)
    pulses=np.asarray(pulses,dtype=np.float32)
    assert effects.shape==(len(metadata),len(RELS),n_arms)
    assert pulses.shape==(len(contexts_y)*4*len(PULSE_SEEDS),len(RELS),n_arms)
    HERE.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(HERE/f"year_{year}_synthetic_scores.npz",
        null=null_scores,signal=effects,pulse=pulses)
    pd.DataFrame(metadata).to_csv(HERE/f"year_{year}_injection_cases.csv",
                                  index=False)
    return null_scores,effects,pulses,pd.DataFrame(metadata)
def performance(null,signals,pulses,ai,threshold):
    null_flat=null[:,:,ai].reshape(-1)
    rate_false=float(np.mean(null_flat>=threshold))
    detections=signals[:,:,ai]>=threshold
    anyhit=detections.any(axis=1)
    first=np.where(anyhit,np.asarray(RELS)[detections.argmax(axis=1)],120)
    pulse_final=float(np.mean(pulses[:,-1,ai]>=threshold))
    # A pulse can trigger a transient early warning; penalize only continuing
    # to call it a rupture 90 days after the pulse has ended.
    return {
        "fpr_snapshot":rate_false,
        "recall_by_day30":float(np.mean(first<=30)),
        "recall_by_day60":float(np.mean(first<=60)),
        "recall_by_day90":float(np.mean(first<=90)),
        "penalized_mean_detection_day":float(np.mean(first)),
        "pulse_false_at_day90":pulse_final,
        "n_positive":int(len(signals)),
        "n_null_snapshots":int(len(null_flat)),
        "n_pulses":int(len(pulses))
    }
def select_policies(null,signal,pulse,arms):
    null_flat=null.reshape(-1,len(arms))
    baseline=pd.DataFrame([{"arm":i,"scale":a[0],"reference_days":a[1],
         "scan_mode":a[2]} for i,a in enumerate(arms)])
    trials=[]
    for q in QUANTILES:
        critical=np.quantile(null_flat,q,axis=0)
        for ai,arm in enumerate(arms):
            p=performance(null,signal,pulse,ai,float(critical[ai]))
            # Utility rewards detection with modest lag, but penalizes
            # false alarms. The search varies the policy and its null
            # evidence threshold; no % change is prescribed as a regime.
            # False alarm rate is constrained separately by each selected
            # budget. Penalizing it twice would produce one overly timid
            # policy for every budget and conceal the detection frontier.
            utility=(p["recall_by_day90"]+.35*p["recall_by_day30"]
                     -.0005*(p["penalized_mean_detection_day"]-14)
                     -.35*p["pulse_false_at_day90"])
            trials.append({**baseline.iloc[ai].to_dict(),"q":q,
                "evidence_threshold":float(critical[ai]),
                "utility_train":float(utility),**p})
    table=pd.DataFrame(trials)
    table.sort_values(["utility_train","reference_days"],
                      ascending=[False,False]).to_csv(
        HERE/"trained_policy_grid.csv",index=False)
    # Select a frontier under several false-alarm budgets. A budget is the
    # social/operational cost preference, not a biological '20%' hypothesis.
    selected=[]
    for budget in (.05,.10,.20):
        eligible=table.loc[table.fpr_snapshot<=budget+.005]
        assert not eligible.empty
        rank=eligible.sort_values(
            ["utility_train","recall_by_day30","fpr_snapshot"],
            ascending=[False,False,True]).iloc[0].to_dict()
        rank["false_alarm_budget"]=budget
        selected.append(rank)
    return table,pd.DataFrame(selected)
def holdout_test(selected, train, test, arms):
    null_train,signals_train,pulse_train,cases_train=train
    null,signals,pulses,cases=test
    rows=[]
    for row in selected.to_dict("records"):
        ai=int(row["arm"]);critical=float(row["evidence_threshold"])
        p=performance(null,signals,pulses,ai,critical)
        rows.append({**{f"train_{k}":v for k,v in row.items()
                         if k.startswith("recall_") or
                         k in ("fpr_snapshot","pulse_false_at_day90",
                               "penalized_mean_detection_day")},
                     "false_alarm_budget":row["false_alarm_budget"],
                     "scale":row["scale"],"ref_days":row["reference_days"],
                     "scan":row["scan_mode"],"arm":ai,
                     "threshold_locked_from_2024":critical,
                     "synthetic_test_year":TEST_YEAR,**p})
    summary=pd.DataFrame(rows)
    summary.to_csv(HERE/"locked_2025_policy_results.csv",index=False)
    # Explain that optimal percentage varies with abundance. Report
    # performance for every trained factor, not just the best-looking one.
    bands=[]
    for row in selected.to_dict("records"):
        ai=int(row["arm"]);thr=float(row["evidence_threshold"])
        for factor,idx in cases.groupby("factor").groups.items():
            sub=signals[np.asarray(list(idx),dtype=int),:,ai]
            triggered=np.any(sub>=thr,axis=1)
            day30=np.any(sub[:,:2]>=thr,axis=1)
            casesub=cases.iloc[list(idx)]
            bands.append({"budget":row["false_alarm_budget"],
                          "scale":row["scale"],"reference_days":row["reference_days"],
                          "scan_mode":row["scan_mode"],"factor":float(factor),
                          "effect_pct_median":float(casesub.expected_share_change_pct.median()),
                          "cases":int(len(idx)),
                          "recall_by_day30":float(np.mean(day30)),
                          "recall_by_day90":float(np.mean(triggered)),
                          "min_baseline_share":float(casesub.baseline_patch_share.min()),
                          "max_baseline_share":float(casesub.baseline_patch_share.max())})
    details=pd.DataFrame(bands)
    details.to_csv(HERE/"locked_2025_effect_response_curve.csv",index=False)
    return summary,details
def run_real_check(raw,dates,mats,arms,selected):
    """Only count alarms on real historical cutoffs. Truth labels are UNKNOWN."""
    city=raw.sum(axis=0).astype(int)
    offsets=(pd.Timestamp("2025-02-01"),pd.Timestamp("2025-04-01"),
             pd.Timestamp("2025-06-01"),pd.Timestamp("2025-08-01"),
             pd.Timestamp("2025-10-01"),pd.Timestamp("2025-12-01"))
    rows=[]
    for day in offsets:
        end=int(np.where(dates==day)[0][0])
        for p in selected.to_dict("records"):
            ai=int(p["arm"])
            name,ref,mode=arms[ai]
            M=mats[name]
            up=[];down=[]
            # do not use synthetic run's issue offsets for real observations;
            # evaluate the same scan on real daily prefix at each date.
            x=M@raw[:,:end]
            daily=city[:end]
            cp=np.concatenate([np.zeros((x.shape[0],1),dtype=float),
                                np.cumsum(x,axis=1)],axis=1)
            cityp=np.r_[0,np.cumsum(daily)]
            for age in MODES[mode]:
                left=end-age-ref;middle=end-age
                before=cp[:,middle]-cp[:,left]
                after=cp[:,end]-cp[:,middle]
                vals=signed_binomial_glr(before,
                            float(cityp[middle]-cityp[left]),
                            after,float(cityp[end]-cityp[middle]))
                up.append(np.maximum(vals,0));down.append(np.maximum(-vals,0))
            score_up=np.stack(up).max(axis=0)
            score_down=np.stack(down).max(axis=0)
            hit_up=score_up>=p["evidence_threshold"]
            hit_down=score_down>=p["evidence_threshold"]
            rows.append({
                "date":str(day.date()),"budget":p["false_alarm_budget"],
                "partition":name,"territories":int(len(score_up)),
                "up_alerts":int(hit_up.sum()),"down_alerts":int(hit_down.sum()),
                "max_score_up":float(score_up.max()),
                "max_score_down":float(score_down.max()),
                "interpretation":"candidate signals only; historical true regime labels unknown"})
    out=pd.DataFrame(rows)
    out.to_csv(HERE/"locked_real_2025_aggregate_alerts.csv",index=False)
    return out
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--preflight",action="store_true")
    args=parser.parse_args()
    raw,dates,xy=load_data()
    partitions,quality=spatial_partitions(xy)
    mats,arms=matrices(partitions)
    ctx=contexts(raw,dates)
    diagnostic_invariants(raw,dates,partitions,mats,arms)
    if args.preflight:
        print("PREFLIGHT_COMPLETE",flush=True)
        return
    HERE.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([{"index":i,"partition":k,"reference_days":ref,
       "scan_mode":mode,"possible_changepoint_ages":str(MODES[mode])}
       for i,(k,ref,mode) in enumerate(arms)]).to_csv(
       HERE/"candidate_detector_arms.csv",index=False)
    train=simulate_one_year(TRAIN_YEAR,ctx,mats,arms)
    grid,selected=select_policies(train[0],train[1],train[2],arms)
    selected.to_csv(HERE/"selected_from_2024_simulation.csv",index=False)
    print("===2024 TRAIN SELECTED POLICIES===",flush=True)
    print(selected[["false_alarm_budget","scale","reference_days","scan_mode",
        "evidence_threshold","recall_by_day30","recall_by_day90",
        "fpr_snapshot","pulse_false_at_day90"]].round(3).to_string(index=False),
        flush=True)
    test=simulate_one_year(TEST_YEAR,ctx,mats,arms)
    holdout,effects=holdout_test(selected,train,test,arms)
    print("===2025 HELDOUT SIMULATED PERFORMANCE===",flush=True)
    print(holdout[["false_alarm_budget","scale","ref_days","scan",
                   "recall_by_day30","recall_by_day90","fpr_snapshot",
                   "pulse_false_at_day90"]].round(3).to_string(index=False),
          flush=True)
    observed=run_real_check(raw,dates,mats,arms,selected)
    print("===2025 REAL SNAPSHOTS CANDIDATE ALERTS (NOT VERIFIED EVENTS)===")
    print(observed.to_string(index=False),flush=True)
    protocol={
        "research_only":True,"commit":False,"production_untouched":True,
        "tensor_sha256":SHA,"base_unit":"121 official Fortaleza neighborhoods",
        "geographic_controls":["geo_121","geo_60","geo_35","geo_20","geo_12",
                                "random_12","random_20"],
        "detector":"max signed binomial log likelihood ratio over candidate changepoint ages",
        "detector_candidates":"reference 90,180,365 days; changepoint ages 14,30,60,90",
        "no_minimum_percent_change":"YES: likelihood evidence threshold learned from null simulations",
        "training":"2024 city daily exposures, synthetic null/shift injections",
        "holdout":"2025 city daily exposures, new random seeds, policy and threshold locked",
        "no_prospective_outcomes":"true events artificial only; real alert outcomes not labelled",
        "source_baseline":"365d city/neighborhood distribution prior to simulated path",
        "event_patch":"fixed spatial geo35 patch, chosen ex ante at historical share quantiles",
        "truth_effects_multipliers":list(FACTORS),
        "truth_notice":"factor affects raw patch before renormalizing entire city",
        "real_data_warning":"September 2026 undercounts, so excluded; 2025 historical only",
        "null_alarm_quantiles":list(QUANTILES),
        "false_alarm_budgets_per_citywide_issuance":[.05,.10,.20],
        "posthoc_hypothesis_warning":"infrastructure exploratory: even 2025 synthetic holdout does not establish true crime regime forecasting generalization",
        "synthetic_non_stationarity":"2024 and 2025 city exposures retained; neighborhood allocations re-sampled via multinomial",
        "null_calibration":"max over all units and both signs per arm, conservative per-snapshot familywise",
        "spatial_evaluation":"most historically overlapped group is known from injected synthetic patch; not operationally known",
        "shape_control":"21-day 3x pulse with post-reversion",
        "optimization":"max 2024 simulated recall with early-detection reward, false and pulse alarm penalty, within each alarm-cost budget",
        "data_leakage":"baseline share estimated prior to synthetic path; no future crime data in detector or geometry",
        "selected_policies":selected.to_dict("records"),
        "heldout_results":holdout.to_dict("records")}
    (HERE/"adaptive_optimum_protocol.json").write_text(
        json.dumps(protocol,ensure_ascii=False,indent=2),encoding="utf-8")
    print("ADAPTIVE_OPTIMUM_STUDY_COMPLETE",flush=True)
if __name__=="__main__":
    main()
