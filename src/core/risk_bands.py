import math


RISK_SCORE_THRESHOLDS = {
    "critical_min": 47.0,
    "high_min": 28.0,
    "moderate_min": 10.0,
}


def normalize_risk_score(score) -> float:
    try:
        value = float(score)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return round(max(0.0, min(100.0, value)), 1)


def risk_level(normalized_score: float) -> str:
    if normalized_score >= RISK_SCORE_THRESHOLDS["critical_min"]:
        return "crítico"
    if normalized_score >= RISK_SCORE_THRESHOLDS["high_min"]:
        return "alto"
    if normalized_score >= RISK_SCORE_THRESHOLDS["moderate_min"]:
        return "moderado"
    return "baixo"


def get_risk_thresholds_meta() -> dict:
    return {
        **RISK_SCORE_THRESHOLDS,
        "low_max": round(RISK_SCORE_THRESHOLDS["moderate_min"] - 0.1, 1),
        "moderate_max": round(RISK_SCORE_THRESHOLDS["high_min"] - 0.1, 1),
        "high_max": round(RISK_SCORE_THRESHOLDS["critical_min"] - 0.1, 1),
    }
