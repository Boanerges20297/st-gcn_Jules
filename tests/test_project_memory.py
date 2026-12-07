from datetime import date

import numpy as np
import pandas as pd

from src.core.project_memory import CRITICALITY_DECISION, ProjectMemory


def test_prospective_memory_waits_for_full_window_and_persists_comparison(tmp_path):
    database = tmp_path / 'memory.sqlite3'
    memory = ProjectMemory(database)
    issued_on = date(2026, 12, 6)
    results = [
        dict(region_type=region, clean_name=name, risk_score=score,
             prediction_horizon_days=14, expected_cvli=0.4)
        for region, name, score in [
            ('fortaleza', 'CENTRO', 50), ('fortaleza', 'OUTRO', 49),
            ('rmf', 'CENTRO', 71), ('rmf', 'AUSENTE', 60),
        ]
    ]
    memory.record_forecast(issued_on, '2026-12-04', results)
    memory.record_forecast(issued_on, '2026-12-05', results)
    memory.record_forecast(date(2026, 12, 19), '2026-12-18', results)
    assert len(memory.windows(CRITICALITY_DECISION)) == 1

    def specialist(names, counts, end):
        dates = pd.date_range('2026-12-07', end)
        features = np.zeros((len(names), len(dates), 1))
        features[:, 0, 0] = counts
        return {'data': {'dates': dates, 'nodes_gdf': pd.DataFrame({'name': names}), 'node_features': features}}

    specialists = {
        'fortaleza': specialist(['CENTRO', 'OUTRO'], [3, 1], '2026-12-20'),
        'rmf': specialist(['CENTRO'], [4], '2026-12-19'),
    }
    reloaded = ProjectMemory(database)
    reloaded.evaluate(date(2026, 12, 21), specialists, str.upper)
    assert reloaded.windows(CRITICALITY_DECISION)[0]['outcome'] is None
    specialists['rmf'] = specialist(['CENTRO'], [4], '2026-12-20')
    reloaded.evaluate(date(2026, 12, 20), specialists, str.upper)
    assert reloaded.windows(CRITICALITY_DECISION)[0]['outcome'] is None
    reloaded.evaluate(date(2026, 12, 21), specialists, str.upper)
    row = reloaded.windows(CRITICALITY_DECISION)[0]
    assert row['data_through'] == '2026-12-04'
    assert row['outcome'] == {
        'covered': 3, 'forecast_count': 4, 'critical_cases': 2,
        'current': {'threshold': 47, 'alerts': 3, 'hits': 2, 'false_alerts': 1, 'f1_pct': 80.0},
        'previous': {'threshold': 71, 'alerts': 1, 'hits': 1, 'false_alerts': 0, 'f1_pct': 66.7},
    }
    reloaded.record_forecast(date(2026, 12, 20), '2026-12-19', results)
    assert len(reloaded.windows(CRITICALITY_DECISION)) == 2
