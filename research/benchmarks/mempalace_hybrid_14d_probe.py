"""Offline causal probe for a missed-CVLI memory atop the current hybrid ranking."""
from __future__ import annotations

import json
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.benchmarks.hybrid_weight_sweep_20261022 import ROOT, measure
from scripts.validate_stgat_v5_walk_forward import RegionConfig, load_region, norm_adj, score_stgat_v5
from src.core.fortaleza_poisson_backend import FortalezaPoissonRuntime, load_payload, normalize_name

OUT = ROOT / 'outputs' / 'experiments' / 'mempalace_hybrid_14d_probe.json'
ALPHAS = (0.0, 0.10, 0.20, 0.30)


def order_for(p, s, memory, alpha):
    p_rank = pd.Series(p).rank(pct=True).to_numpy()
    s_rank = pd.Series(s).rank(pct=True).to_numpy()
    hybrid = 0.8 * p_rank + 0.2 * s_rank
    memory_rank = pd.Series(memory).rank(pct=True).to_numpy()
    score = (1 - alpha) * hybrid + alpha * memory_rank
    return np.lexsort((np.arange(len(p)), -p, -score))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--all-121', action='store_true')
    args = parser.parse_args()
    data, model, adj, cfg = load_region(RegionConfig('fortaleza', 'fortaleza_model_active.pth', 'processed_fortaleza.pkl', 120))
    if args.all_121:
        with (ROOT / 'data/processed/experiments/all_official/processed_fortaleza.pkl').open('rb') as source:
            data = pickle.load(source)
        transferred = type(model)(num_nodes=len(data['nodes_gdf']), in_channels=cfg.channels, time_steps=cfg.window)
        transferred.load_state_dict(model.state_dict(), strict=True)
        transferred.eval()
        model = transferred
        adj = norm_adj(data['adj_geo'], data['adj_conflict'])
    payload = load_payload(ROOT / 'models/active/production/poisson/fortaleza_poisson_regressor.pkl')
    dates = pd.DatetimeIndex(pd.to_datetime(data['dates']))
    nf = np.asarray(data['node_features'])
    names = [normalize_name(n) for n in data['nodes_gdf']['name']]
    cutoffs = [i for i, d in enumerate(dates) if pd.Timestamp('2026-07-01') <= d <= pd.Timestamp('2026-10-08')
               and i >= cfg.window + 60 and i + 14 <= len(dates)][::14]
    memory = np.zeros(len(names))
    rows = []
    for ti in cutoffs:
        hist = dict(data)
        hist['node_features'] = nf[:, :ti, :]
        hist['dates'] = dates[:ti]
        nodes = data['nodes_gdf'].copy().reset_index(drop=True)
        nodes['total_cvli'] = nf[:, :ti, 0].sum(axis=1)
        nodes['recent_cvli'] = nf[:, max(0, ti - 30):ti, 0].sum(axis=1)
        hist['nodes_gdf'] = nodes
        pmap, _ = FortalezaPoissonRuntime(payload, hist).predict_scores()
        p = np.array([pmap[n] for n in names])
        s = score_stgat_v5(hist, model, adj, cfg, ti)
        y = nf[:, ti:ti + 14, 0].sum(axis=1).astype(float)
        base_order = order_for(p, s, memory, 0)
        for alpha in ALPHAS:
            metrics = measure(order_for(p, s, memory, alpha), y)
            rows.append({'date': str(dates[ti].date()), 'alpha': alpha, 'events': float(y.sum()), **metrics})
        # Only outcomes from a completed window may influence the next cutoff.
        missed = np.zeros(len(names))
        missed[np.setdiff1d(np.where(y > 0)[0], base_order[:10])] = y[np.setdiff1d(np.where(y > 0)[0], base_order[:10])]
        memory = 0.5 * memory + missed
        print('window', dates[ti].date(), 'events', int(y.sum()), flush=True)

    frame = pd.DataFrame(rows)
    dates_unique = sorted(frame.date.unique())
    tune, test = dates_unique[:3], dates_unique[3:]
    def summary(days):
        part = frame[frame.date.isin(days)]
        return {str(a): {'windows': len(g), 'capture10': round(g.capture10.mean(), 4),
                          'capture20': round(g.capture20.mean(), 4), 'p10': round(g.p10.mean(), 4),
                          'p20': round(g.p20.mean(), 4), 'false10': round(g.false10.mean(), 4)}
                for a, g in part.groupby('alpha')}
    tune_results = summary(tune)
    chosen = max(ALPHAS, key=lambda a: (tune_results[str(a)]['capture10'], -a))
    result = {'method': 'proxy memory of previously missed CVLI, half-life one 14-day window',
              'node_count': len(names), 'experimental_zero_shot_transfer': args.all_121,
              'horizon_days': 14, 'tune_dates': tune, 'test_dates': test, 'selected_alpha': chosen,
              'tune': tune_results, 'test': summary(test), 'rows': rows,
              'limitations': ['Proxy is not the textual MemPalace or a trained memory channel',
                              'Small holdout; 40-node and 121-node datasets have different event counts and are not directly comparable',
                              '121-node variant transfers a checkpoint trained on 40 nodes without retraining',
                              'Static graph and tension snapshot may contain later information',
                              'ST-GAT checkpoint has a 30-day training horizon and July-August validation']}
    output = OUT.with_name('mempalace_hybrid_14d_probe_121.json') if args.all_121 else OUT
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('selected_alpha', 'tune', 'test')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
