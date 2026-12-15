"""Risk and performance metrics.

All metrics work on R multiples (one R = the distance to the stop), which keeps
results comparable across symbols, volatility regimes and account sizes.

Rules of thumb encoded here:

* fewer than 30 closed trades → ``verdict`` says the sample is too small;
* Sharpe is reported per period and only annualised when the caller supplies
  a real periods-per-year figure;
* deflated Sharpe penalises the number of variants that were tried.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

EULER_GAMMA = 0.5772156649015329
MIN_TRADES_FOR_VERDICT = 30


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        return num / den
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        return -num / den
    q = p - 0.5
    r = q * q
    num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
    den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
    return num / den


def win_rate(r_multiples: Sequence[float]) -> float | None:
    if not r_multiples:
        return None
    wins = sum(1 for r in r_multiples if r > 0)
    return wins / len(r_multiples)


def expectancy_r(r_multiples: Sequence[float]) -> float | None:
    """Mean R per trade — the number that decides whether a system pays."""
    if not r_multiples:
        return None
    return sum(r_multiples) / len(r_multiples)


def profit_factor(r_multiples: Sequence[float]) -> float | None:
    gains = sum(r for r in r_multiples if r > 0)
    losses = -sum(r for r in r_multiples if r < 0)
    if losses == 0:
        return math.inf if gains > 0 else None
    return gains / losses


def equity_curve(r_multiples: Sequence[float]) -> list[float]:
    curve = [0.0]
    running = 0.0
    for r in r_multiples:
        running += r
        curve.append(running)
    return curve


def max_drawdown_r(r_multiples: Sequence[float]) -> float | None:
    """Largest peak-to-trough decline of the R equity curve, as a positive number."""
    if not r_multiples:
        return None
    peak = 0.0
    worst = 0.0
    running = 0.0
    for r in r_multiples:
        running += r
        peak = max(peak, running)
        worst = max(worst, peak - running)
    return worst


def max_losing_streak(r_multiples: Sequence[float]) -> int:
    streak = 0
    worst = 0
    for r in r_multiples:
        if r < 0:
            streak += 1
            worst = max(worst, streak)
        else:
            streak = 0
    return worst


def sharpe(returns: Sequence[float], periods_per_year: float | None = None) -> float | None:
    """Mean/std of per-period returns. Annualise only with a real period count."""
    if len(returns) < 2:
        return None
    mean = sum(returns) / len(returns)
    variance = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    if variance <= 0:
        return None
    sr = mean / math.sqrt(variance)
    if periods_per_year:
        sr *= math.sqrt(periods_per_year)
    return sr


def sample_skew(returns: Sequence[float]) -> float:
    n = len(returns)
    if n < 3:
        return 0.0
    mean = sum(returns) / n
    m2 = sum((r - mean) ** 2 for r in returns) / n
    if m2 <= 0:
        return 0.0
    m3 = sum((r - mean) ** 3 for r in returns) / n
    return m3 / (m2 ** 1.5)


def sample_kurtosis(returns: Sequence[float]) -> float:
    """Non-excess kurtosis (normal distribution ≈ 3.0)."""
    n = len(returns)
    if n < 4:
        return 3.0
    mean = sum(returns) / n
    m2 = sum((r - mean) ** 2 for r in returns) / n
    if m2 <= 0:
        return 3.0
    m4 = sum((r - mean) ** 4 for r in returns) / n
    return m4 / (m2 ** 2)


def deflated_sharpe(
    observed_sharpe: float | None,
    n_trials: int,
    n_observations: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float | None:
    """Probability that the observed Sharpe is not just the best of ``n_trials``.

    Uses the Bailey / López de Prado deflated Sharpe ratio. ``kurtosis`` is
    non-excess (3.0 for a normal distribution). Returns ``None`` when the
    sample is too small to say anything.
    """
    if observed_sharpe is None or n_observations < 3 or n_trials < 1:
        return None
    variance_sr = (
        1.0
        - skew * observed_sharpe
        + (kurtosis - 1.0) / 4.0 * observed_sharpe ** 2
    ) / (n_observations - 1)
    if variance_sr <= 0:
        return None
    if n_trials == 1:
        sr0 = 0.0
    else:
        sr0 = math.sqrt(variance_sr) * (
            (1.0 - EULER_GAMMA) * _norm_ppf(1.0 - 1.0 / n_trials)
            + EULER_GAMMA * _norm_ppf(1.0 - 1.0 / (n_trials * math.e))
        )
    return _norm_cdf((observed_sharpe - sr0) / math.sqrt(variance_sr))


@dataclass
class Summary:
    trades: int
    wins: int
    losses: int
    win_rate: float | None
    expectancy_r: float | None
    profit_factor: float | None
    total_r: float
    max_drawdown_r: float | None
    max_losing_streak: int
    sharpe: float | None
    deflated_sharpe: float | None
    verdict: str

    def as_dict(self) -> dict:
        return {
            "trades": self.trades,
            "wins": self.wins,
            "losses": self.losses,
            "win_rate": self.win_rate,
            "expectancy_r": self.expectancy_r,
            "profit_factor": self.profit_factor,
            "total_r": self.total_r,
            "max_drawdown_r": self.max_drawdown_r,
            "max_losing_streak": self.max_losing_streak,
            "sharpe": self.sharpe,
            "deflated_sharpe": self.deflated_sharpe,
            "verdict": self.verdict,
        }


def summarise(
    r_multiples: Iterable[float],
    *,
    n_trials: int = 1,
    periods_per_year: float | None = None,
) -> Summary:
    """One call that produces every number the journal and README talk about."""
    values = [float(r) for r in r_multiples]
    wins = sum(1 for r in values if r > 0)
    losses = sum(1 for r in values if r < 0)
    sr = sharpe(values, periods_per_year)
    dsr = deflated_sharpe(
        sr,
        n_trials=n_trials,
        n_observations=len(values),
        skew=sample_skew(values),
        kurtosis=sample_kurtosis(values),
    )
    if len(values) < MIN_TRADES_FOR_VERDICT:
        verdict = "ยังสรุปไม่ได้: ไม้ปิดน้อยกว่า 30 (insufficient sample)"
    elif (expectancy_r(values) or 0.0) > 0 and (profit_factor(values) or 0.0) > 1.0:
        verdict = "ผ่านเกณฑ์ขั้นต้น: expectancy > 0 และ PF > 1 (ยังต้อง forward test)"
    else:
        verdict = "ยังไม่ผ่าน: expectancy หรือ PF ไม่ถึงเกณฑ์"
    return Summary(
        trades=len(values),
        wins=wins,
        losses=losses,
        win_rate=win_rate(values),
        expectancy_r=expectancy_r(values),
        profit_factor=profit_factor(values),
        total_r=sum(values),
        max_drawdown_r=max_drawdown_r(values),
        max_losing_streak=max_losing_streak(values),
        sharpe=sr,
        deflated_sharpe=dsr,
        verdict=verdict,
    )
