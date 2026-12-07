# Research API v1

Version 1.0; local only; historical aggregate research. All seven outputs represent exact daily leads. No live ingestion or territorial risk calibration.

Routes: /api/research/v1/{catalog,model,metrics,replay,health,snapshot}. Replay takes as_of (YYYY-MM-DD) within certified dates. Successful responses contain schema_version, scope, data. Invalid dates: 422; unavailable artifacts: 503; non-local requests: 403. Retired contracts: explicit 410 with catalog link. Snapshot is read-only JSON, no publication.

{'active': 12, 'retired': 46, 'total': 58}

Every retired route/method was tested for 410. The new endpoints, schema, historical replay dates, and local-only restriction passed. Old geographic, exogenous, explanation, admin and export contracts are not migrated; no semantic substitution.

Additional GET endpoints: coverage, history?year=YYYY, explanation, source-audit, feedback. Feedback has exact daily lead counts and monthly historical aggregate errors; source-audit reports source digest and historical reconciliation status. Reports refreshed by research_daily_maintenance_20261206.py.
