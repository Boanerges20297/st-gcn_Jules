"""Persist issued risk classifications and measure their subsequent CVLI outcomes."""

import json
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

import pandas as pd


CRITICALITY_DECISION = 'criticality-2026-12-06'
HORIZON_DAYS = 14
CRITICAL_SCORE = 47
PREVIOUS_CRITICAL_SCORE = 71
CRITICAL_DEATHS = 3


class ProjectMemory:
    def __init__(self, path: Path):
        self.path = path

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=3)
        connection.row_factory = sqlite3.Row
        connection.execute('''
            CREATE TABLE IF NOT EXISTS criticality_windows (
                decision_id TEXT NOT NULL,
                issued_on TEXT NOT NULL,
                data_through TEXT NOT NULL,
                starts_on TEXT NOT NULL,
                ends_on TEXT NOT NULL,
                forecasts TEXT NOT NULL,
                outcome TEXT,
                PRIMARY KEY (decision_id, issued_on)
            )
        ''')
        return connection

    def record_forecast(self, issued_on: date, data_through: str, results):
        forecasts = {
            (row['region_type'], row['clean_name']): row['risk_score']
            for row in results
            if row.get('prediction_horizon_days') == HORIZON_DAYS
            and row.get('expected_cvli') is not None
        }
        if not forecasts:
            return

        starts_on = issued_on + timedelta(days=1)
        ends_on = issued_on + timedelta(days=HORIZON_DAYS)
        with closing(self._connect()) as connection, connection:
            connection.execute('BEGIN IMMEDIATE')
            last = connection.execute('''
                SELECT ends_on FROM criticality_windows
                WHERE decision_id = ? ORDER BY issued_on DESC LIMIT 1
            ''', (CRITICALITY_DECISION,)).fetchone()
            if last and starts_on <= date.fromisoformat(last['ends_on']):
                return
            connection.execute('''
                INSERT INTO criticality_windows
                (decision_id, issued_on, data_through, starts_on, ends_on, forecasts)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                CRITICALITY_DECISION, issued_on.isoformat(), data_through,
                starts_on.isoformat(), ends_on.isoformat(),
                json.dumps([(region, name, score) for (region, name), score in forecasts.items()]),
            ))

    def evaluate(self, today: date, specialists, normalize_name):
        if not self.path.is_file():
            return
        with closing(self._connect()) as connection:
            pending = connection.execute('''
                SELECT * FROM criticality_windows
                WHERE decision_id = ? AND outcome IS NULL AND ends_on < ?
            ''', (CRITICALITY_DECISION, today.isoformat())).fetchall()
            for window in pending:
                forecasts = json.loads(window['forecasts'])
                outcome = self._measure(window, forecasts, specialists, normalize_name)
                if outcome is not None:
                    with connection:
                        connection.execute('''
                            UPDATE criticality_windows SET outcome = ?
                            WHERE decision_id = ? AND issued_on = ? AND outcome IS NULL
                        ''', (json.dumps(outcome), CRITICALITY_DECISION, window['issued_on']))

    @staticmethod
    def _measure(window, forecasts, specialists, normalize_name):
        observed = {}
        expected_dates = pd.date_range(window['starts_on'], window['ends_on'])
        for region in {row[0] for row in forecasts}:
            data = specialists.get(region, {}).get('data', {})
            dates = pd.DatetimeIndex(data.get('dates', []))
            positions = dates.get_indexer(expected_dates)
            if (positions < 0).any():
                return None

            deaths = data['node_features'][:, positions, 0].sum(axis=1)
            observed.update({
                (region, normalize_name(name)): float(count)
                for name, count in zip(data['nodes_gdf']['name'], deaths)
            })

        matched = [(score, observed[region, name] >= CRITICAL_DEATHS)
                   for region, name, score in forecasts if (region, name) in observed]
        if not matched:
            return None
        critical_cases = sum(critical for _, critical in matched)
        result = {'covered': len(matched), 'forecast_count': len(forecasts), 'critical_cases': critical_cases}
        for label, threshold in [('current', CRITICAL_SCORE), ('previous', PREVIOUS_CRITICAL_SCORE)]:
            alerts = sum(score >= threshold for score, _ in matched)
            hits = sum(critical and score >= threshold for score, critical in matched)
            result[label] = {
                'threshold': threshold,
                'alerts': alerts,
                'hits': hits,
                'false_alerts': alerts - hits,
                'f1_pct': round(200 * hits / (alerts + critical_cases), 1) if alerts + critical_cases else None,
            }
        return result

    def windows(self, decision_id: str):
        if not self.path.is_file():
            return []
        with closing(self._connect()) as connection:
            rows = connection.execute('''
                SELECT issued_on, data_through, starts_on, ends_on, outcome
                FROM criticality_windows WHERE decision_id = ? ORDER BY issued_on DESC
            ''', (decision_id,)).fetchall()
        return [{**dict(row), 'outcome': json.loads(row['outcome']) if row['outcome'] else None} for row in rows]
