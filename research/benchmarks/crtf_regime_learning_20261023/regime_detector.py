"""Detect descriptive CVLI share regime changes, with no future observations.
Research-only. A regime is NOT a cause, nor a probability of future crime.
The 'city exposure' normalises territorial shares to distinguish local change
from citywide contraction/expansion. Fisher p-values are Bonferroni-adjusted
for the cut point scan, not for 121 territories or selection across methods.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Optional
import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import fisher_exact
@dataclass(frozen=True)
class RegimeResult:
    regime: str
    shape_type: str
    monthly_shape_ratios: tuple[float, ...]
    monthly_shape_slope_pct: float
    direction: str
    reference_days: int
    observed_days: int
    candidate_cut_day: Optional[int]
    historical_count: int
    current_count: int
    historical_city_count: int
    current_city_count: int
    share_change_pct: float
    absolute_change_pct: float
    citywide_change_pct: float
    change_ci95_pct: tuple[float, float]
    evidence_direction: float
    raw_p: float
    corrected_p: float
    scans: int
    last30_share_ratio: float
    previous30_share_ratio: float
    persistent: bool
    note: str
    def to_dict(self):
        return asdict(self)
def _positive_share(local: int, city: int, smooth: float = 0.5) -> float:
    return (float(local) + smooth) / (float(city) + 2.0 * smooth)
def _ratio(l1: int, c1: int, l2: int, c2: int) -> float:
    return _positive_share(l2, c2) / _positive_share(l1, c1)
def _direction(current: float, threshold: float = 0.20) -> str:
    if current >= 1.0 + threshold:
        return "alta"
    if current <= 1.0 - threshold:
        return "queda"
    return "sem_mudanca_relevante"
def _repeated_evidence(window: np.ndarray, city: np.ndarray,
                       baseline: float, direction: str,
                       threshold: float) -> tuple[float, float, bool]:
    if len(window) < 60:
        return float("nan"), float("nan"), False
    old_l = int(window[-60:-30].sum())
    old_c = int(city[-60:-30].sum())
    new_l = int(window[-30:].sum())
    new_c = int(city[-30:].sum())
    previous = _positive_share(old_l, old_c) / baseline
    latest = _positive_share(new_l, new_c) / baseline
    if direction == "alta":
        consistent = previous >= 1 + threshold and latest >= 1 + threshold
    elif direction == "queda":
        consistent = previous <= 1 - threshold and latest <= 1 - threshold
    else:
        consistent = False
    return previous, latest, bool(consistent)
def detect_regime(local_daily, city_daily, *, history_days: int = 150,
                  min_segment_days: int = 30, scan_step: int = 7,
                  effect_threshold: float = .20,
                  significance: float = .05,
                  seed: int = 261023) -> RegimeResult:
    """Describe past/current regime using only the supplied prefix of daily data.
    Finds the most discriminative change point by an exact Fisher test and
    corrects within-series scan multiplicity via Bonferroni. A statistically
    significant split is never enough: a consolidated regime must also show
    stable direction in the final two nonoverlapping 30-day windows.
    Results for small counts should be read as inconclusive, never as
    proof that a regime does not exist.
    """
    local = np.asarray(local_daily, dtype=float).reshape(-1)
    city = np.asarray(city_daily, dtype=float).reshape(-1)
    if len(local) != len(city) or len(local) < 90:
        raise ValueError("Expect aligned daily counts, at least 90 days")
    if not np.all(np.isfinite(local)) or not np.all(np.isfinite(city)):
        raise ValueError("Nonfinite counts")
    if np.any(local < 0) or np.any(city < 0) or np.any(local > city):
        raise ValueError("City totals must include each territory's nonnegative counts")
    if not np.allclose(local, np.rint(local)) or not np.allclose(city, np.rint(city)):
        raise ValueError("Counts must be integers")
    if not 0 < effect_threshold < 2 or not 0 < significance < 1:
        raise ValueError("Invalid effect or significance")
    x = local[-min(len(local), history_days):].astype(int)
    e = city[-min(len(city), history_days):].astype(int)
    n = len(x)
    cuts = list(range(min_segment_days, n-min_segment_days+1, scan_step))
    if not cuts:
        raise ValueError("No valid split in history")
    base_period = max(30, n//2)
    bcount = int(x[:base_period].sum())
    bcity = int(e[:base_period].sum())
    ncount = int(x[-30:].sum())
    ncity = int(e[-30:].sum())
    if int(e.sum()) == 0:
        return RegimeResult(regime="dados_insuficientes",shape_type="sem_dados",
            monthly_shape_ratios=(),monthly_shape_slope_pct=float("nan"),
            direction="indefinido",reference_days=base_period,observed_days=n,
            candidate_cut_day=None,historical_count=0,current_count=0,
            historical_city_count=0,current_city_count=0,
            share_change_pct=0.0,absolute_change_pct=0.0,citywide_change_pct=0.0,
            change_ci95_pct=(-100.0,100.0),evidence_direction=0.5,
            raw_p=1.0,corrected_p=1.0,scans=len(cuts),
            last30_share_ratio=float("nan"),previous30_share_ratio=float("nan"),
            persistent=False,
            note="Sem registros municipais no intervalo; impossivel estimar participacao.")
    candidates = []
    for cut in cuts:
        a = int(x[:cut].sum())
        ac = int(e[:cut].sum())
        b = int(x[cut:].sum())
        bc = int(e[cut:].sum())
        if ac == 0 or bc == 0:
            continue
        table = [[a, ac-a], [b, bc-b]]
        p = float(fisher_exact(table, alternative="two-sided").pvalue)
        candidates.append((p,cut,a,ac,b,bc))
    if not candidates:
        raise ValueError("No positive municipal exposure in valid segments")
    p_raw,cut,a,ac,b,bc = min(candidates,key=lambda t:(t[0],t[1]))
    ratio = _ratio(a,ac,b,bc)
    magnitude_pct = (ratio-1.0)*100
    abs_before = a/max(cut,1)
    abs_after = b/max(n-cut,1)
    absolute_pct = (abs_after/max(abs_before,1e-12)-1)*100 if a else float("nan")
    city_before = ac/max(cut,1)
    city_after = bc/max(n-cut,1)
    city_change_pct = (city_after/max(city_before,1e-12)-1)*100
    rng = np.random.default_rng(seed)
    posterior_a = rng.beta(a+0.5,ac-a+0.5,12000)
    posterior_b = rng.beta(b+0.5,bc-b+0.5,12000)
    draws = posterior_b / np.maximum(posterior_a, 1e-12)
    low,high=np.percentile((draws-1)*100,[2.5,97.5])
    direction = _direction(ratio,effect_threshold)
    evidence = (float(np.mean(draws > 1)) if direction=="alta"
                else float(np.mean(draws < 1)) if direction=="queda"
                else float(max(np.mean(draws > 1),np.mean(draws < 1))))
    p_corrected = min(1.0,p_raw*len(candidates))
    prev30,last30,persistent = _repeated_evidence(
        x,e,_positive_share(a,ac),direction,effect_threshold)
    # Five 30-day bins describe the visible time-series shape. The FIRST and
    # LAST bins can reveal a return to the previous baseline even when the
    # changepoint scan prefers the fall from an intervening temporary spike.
    raw_month_shares = [
        _positive_share(int(x[start:start+30].sum()),int(e[start:start+30].sum()))
        for start in range(n % 30,n,30) if start+30<=n
    ]
    previous_level_recovered = False
    temporary_level_count = 0
    transient_type = None
    if len(raw_month_shares)>=5:
        initial=raw_month_shares[0]
        final=raw_month_shares[-1]
        similar_to_initial=.75 <= final/max(initial,1e-12) <=1.25
        middle=np.asarray(raw_month_shares[1:-1])
        temporary_high=int(np.sum(middle >= 1.35*max(initial,final)))
        temporary_low=int(np.sum(middle <= 0.75*min(initial,final)))
        previous_level_recovered=(similar_to_initial
            and int(x[:30].sum())>=10 and int(x[-30:].sum())>=10)
        if previous_level_recovered and temporary_high:
            temporary_level_count=temporary_high
            transient_type="alta_temporaria"
        elif previous_level_recovered and temporary_low:
            temporary_level_count=temporary_low
            transient_type="queda_temporaria"
    significant = (p_corrected < significance)
    if significant and direction!="sem_mudanca_relevante" and persistent:
        regime = "novo_regime_alto" if direction=="alta" else "novo_regime_baixo"
        note = "Mudanca relativa sustentada em dois blocos finais de 30 dias."
    elif significant and direction!="sem_mudanca_relevante":
        if direction=="alta" and last30 < 1+effect_threshold:
            regime="pico_ou_reversao"
            note="Desvio significativo no passado, mas ultimo mes nao sustenta a alta."
        elif direction=="queda" and last30 > 1-effect_threshold:
            regime="pico_ou_reversao"
            note="Desvio significativo no passado, mas ultimo mes nao sustenta a queda."
        else:
            regime="transicao_em_observacao"
            note="Desvio detectado, persistencia de dois meses ainda nao demonstrada."
    else:
        regime="sem_ruptura_demonstrada"
        note="Sem evidencia suficiente para afirmar novo regime; nao implica estabilidade real."
    if significant and regime in ("novo_regime_alto","novo_regime_baixo"):
        if previous_level_recovered and transient_type is not None:
            if temporary_level_count>=2:
                regime="retorno_ao_patamar_anterior"
                note=("A serie retornou ao patamar observado antes da "
                      "fase temporaria; nao chamar de novo regime permanente.")
            else:
                regime="pico_ou_reversao"
                note="Um unico bloco anomalo foi seguido de retorno ao patamar inicial."
    # Conservative evidence floor: avoid declaring a consolidated regime from
    # a handful of events, even if extreme ratios yield a small exact p-value.
    # This floor is a research heuristic; partial pooling is a planned remedy.
    if regime in ("novo_regime_alto","novo_regime_baixo") and min(a,b)<10:
        regime="evidencia_esparsa"
        note=("A serie sugere mudanca, mas um dos segmentos tem menos "
              "de dez CVLIs; nao confirmar regime sem compartilhamento espacial.")
    months = [value/_positive_share(a,ac) for value in raw_month_shares]
    monthly_shape_ratios = tuple(round(v,3) for v in months[-5:])
    if len(months) >= 3:
        slope = float(np.polyfit(np.arange(len(months)), months, 1)[0])*100
    else:
        slope = float("nan")
    if regime == "retorno_ao_patamar_anterior":
        shape="recuperacao_ou_retorno"
    elif regime == "evidencia_esparsa":
        shape="variacao_de_baixa_contagem"
    elif regime == "pico_ou_reversao":
        shape="pulso_transitorio"
    elif regime == "novo_regime_alto":
        shape = "subida_persistente"
    elif regime == "novo_regime_baixo":
        shape = "descida_persistente"
    elif regime == "transicao_em_observacao":
        shape="transicao_nao_consolidada"
    else:
        shape="oscilacao_ou_evidencia_insuficiente"
    return RegimeResult(regime=regime,shape_type=shape,
         monthly_shape_ratios=monthly_shape_ratios,
         monthly_shape_slope_pct=round(slope,2),direction=direction,
         reference_days=int(cut),observed_days=n,candidate_cut_day=int(cut),
         historical_count=a,current_count=b,historical_city_count=ac,
         current_city_count=bc,share_change_pct=round(magnitude_pct,2),
         absolute_change_pct=round(absolute_pct,2) if np.isfinite(absolute_pct) else float("nan"),
         citywide_change_pct=round(city_change_pct,2),
         change_ci95_pct=(round(float(low),2),round(float(high),2)),
         evidence_direction=round(evidence,4),raw_p=round(p_raw,8),
         corrected_p=round(p_corrected,8),scans=len(candidates),
         last30_share_ratio=round(last30,3),
         previous30_share_ratio=round(prev30,3),persistent=persistent,note=note)
def detect_at(local_daily, city_daily, cutoff: int, **kwargs) -> RegimeResult:
    """Point-in-time facade: a suffix of future observations is never accessed."""
    if cutoff > len(local_daily) or cutoff > len(city_daily) or cutoff < 90:
        raise ValueError("Invalid cutoff")
    return detect_regime(local_daily[:cutoff],city_daily[:cutoff],**kwargs)
