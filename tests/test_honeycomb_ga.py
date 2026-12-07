import copy

from src.core.honeycomb_ga import select_honeycomb_cells


def cell(x, score):
    return {'properties': {
        'center_x': x, 'center_y': 0.0, 'radius_m': 500,
        'risk_score': score, 'recent_crime_weight': 1.0,
    }}


def test_ga_improves_spatial_coverage_and_responds_to_new_crime():
    features = [cell(0, 100), cell(100, 99), cell(5000, 80)]
    selected, metrics = select_honeycomb_cells(features, limit=2)
    assert {f['properties']['center_x'] for f in selected} == {0, 5000}
    assert metrics['best_fitness'] > metrics['baseline_fitness']
    assert select_honeycomb_cells(features, limit=2) == (selected, metrics)
    changed = copy.deepcopy(features)
    changed[1]['properties']['recent_crime_weight'] = 100
    selected, metrics = select_honeycomb_cells(changed, limit=1)
    assert selected[0]['properties']['center_x'] == 100
    assert metrics['selected_count'] == 1


def test_small_or_empty_candidate_pools_are_supported():
    selected, metrics = select_honeycomb_cells([cell(0, 0)], limit=100)
    assert len(selected) == 1
    assert metrics['weighted_coverage_pct'] == 0
    assert select_honeycomb_cells([])[0] == []
