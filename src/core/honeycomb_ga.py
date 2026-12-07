"""Select hexagonal cells by estimated pressure coverage with an elitist GA."""

import numpy as np


def select_honeycomb_cells(features, limit=100, seed=42, generations=40, population_size=24):
    if not features:
        return [], {'candidate_count': 0, 'selected_count': 0}
    limit = min(limit, len(features))
    centers = np.array([[f['properties']['center_x'], f['properties']['center_y']] for f in features])
    scores = np.array([max(0.0, f['properties']['risk_score']) for f in features])
    recent = np.array([max(0.0, f['properties']['recent_crime_weight']) for f in features])
    weights = (scores / 100.0) * (1.0 + np.log1p(recent))
    radius = features[0]['properties']['radius_m']
    distances = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    # A nearby selected cell contributes partial coverage, capped per target cell.
    coverage = np.clip(1.0 - distances / (3.0 * radius), 0.0, 1.0)
    np.fill_diagonal(coverage, 1.0)

    def fitness(genes):
        return float(np.dot(coverage[genes].max(axis=0), weights))

    rng = np.random.default_rng(seed)
    baseline = np.argsort(-scores, kind='stable')[:limit]
    population = [baseline] + [rng.choice(len(features), limit, replace=False) for _ in range(population_size - 1)]
    for _ in range(generations):
        ranked = sorted(population, key=fitness, reverse=True)
        elites = ranked[:max(2, population_size // 4)]
        population = list(elites)
        while len(population) < population_size:
            parents = rng.choice(len(elites), 2, replace=False)
            pool = np.union1d(elites[parents[0]], elites[parents[1]])
            child = rng.choice(pool, limit, replace=False)
            available = np.setdiff1d(np.arange(len(features)), child)
            changes = min(max(1, limit // 10), len(available))
            if changes:
                child[rng.choice(limit, changes, replace=False)] = rng.choice(available, changes, replace=False)
            population.append(child)
    best = max(population, key=fitness)
    selected = [features[i] for i in sorted(best, key=lambda i: (-scores[i], i))]
    return selected, {
        'algorithm': 'elitist_genetic_algorithm',
        'objective': 'estimated_pressure_coverage',
        'candidate_count': len(features),
        'selected_count': len(selected),
        'generations': generations,
        'population': population_size,
        'seed': seed,
        'baseline_fitness': round(fitness(baseline), 6),
        'best_fitness': round(fitness(best), 6),
        'weighted_coverage_pct': round(100 * fitness(best) / weights.sum(), 2) if weights.sum() else 0.0,
    }
