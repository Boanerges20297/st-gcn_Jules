"""Controlled synthetic CVLI curves with known ground-truth generating regimes.
Used for diagnostic design, NOT evidence of real-world prediction skill.
"""
from __future__ import annotations
import numpy as np
SCENARIOS = (
    "estavel",
    "alta_20pct",
    "alta_50pct",
    "queda_20pct",
    "queda_50pct",
    "pico_isolado",
    "crescimento_municipal_comum",
    "transicao_gradual_alta",
    "reversao_ao_nivel_anterior",
    "territorio_raro_dobra",
)
def synthesize(scenario: str, *, seed: int, days: int = 180):
    """Generate city totals and subset counts; change at day 90.
    In the high-volume diagnostic cases, city mean=100/day and local share
    4%. These are statistical positive controls, NOT Fortaleza neighborhoods.
    The rare-territory control uses city mean=3/day and local share ~2.5%,
    similar to small-area count-sparsity.
    """
    if scenario not in SCENARIOS:
        raise ValueError(scenario)
    if days != 180:
        raise ValueError("Protocol uses 180 days to make windows comparable")
    rng = np.random.default_rng(seed)
    rare = scenario == "territorio_raro_dobra"
    city = rng.poisson(3.0 if rare else 100.0, days)
    change = np.ones(days)
    if scenario == "alta_20pct":
        change[90:] = 1.20
    elif scenario == "alta_50pct":
        change[90:] = 1.50
    elif scenario == "queda_20pct":
        change[90:] = 0.80
    elif scenario == "queda_50pct":
        change[90:] = 0.50
    elif scenario == "pico_isolado":
        change[110] = 15
    elif scenario == "crescimento_municipal_comum":
        city[90:] = rng.poisson(180.0, days-90)
    elif scenario == "transicao_gradual_alta":
        change[90:] = np.linspace(1.0,1.90,days-90)
    elif scenario == "reversao_ao_nivel_anterior":
        change[60:120] = 1.80
    elif scenario == "territorio_raro_dobra":
        change[90:] = 2.00
    base = .025 if rare else .04
    local = rng.binomial(city, np.minimum(.95,base*change))
    return local, city, {
        "scenario":scenario,"ground_truth_at_day90":(
            "alta" if scenario.startswith("alta_") or scenario in (
                 "transicao_gradual_alta","territorio_raro_dobra") else
            "queda" if scenario.startswith("queda_") else
            "pico" if scenario=="pico_isolado" else
            "reversao" if scenario=="reversao_ao_nivel_anterior" else "estavel"),
        "absolute_city_shift":scenario=="crescimento_municipal_comum",
        "seed":seed,
        "synthetic":True,
        "intended_percent_change":(
            20 if scenario=="alta_20pct" else
            -20 if scenario=="queda_20pct" else
            50 if scenario=="alta_50pct" else -50 if scenario=="queda_50pct" else
            100 if scenario=="territorio_raro_dobra" else None)
    }
