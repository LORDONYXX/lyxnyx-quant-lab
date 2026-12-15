"""Institutional Quant Trading Math Suite (10 Levels) for LYXNYX Quant Lab.

Adapted & vectorized from open-source reference `51bodila/quant-trading-math` (MIT License):
- Level 1.1: Bayesian Regime Posterior Update
- Level 2.2 & 2.5: Sharpe t-Statistic & Multiple-Testing False Discovery Probability
- Level 3.5: Ledoit-Wolf style Linear Covariance Shrinkage
- Level 4.5: Volatility Drag (Compound Growth Rate)
- Level 5.4: Ornstein-Uhlenbeck Mean-Reversion Half-Life (Causal Rolling)
- Level 5.5: Recursive GARCH(1,1) Volatility Forecast (Zero-Lookahead)
- Level 8.4 & 8.5: Discrete/Continuous Fractional Kelly, Parametric VaR & Expected Shortfall
- Level 9.1 & 9.3: Spread in bps & Square-Root Market Impact
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.stats import norm


def bayes_regime_update(prior: float, likelihood_given_event: float, likelihood_given_not: float) -> float:
    """Level 1.1: Posterior P(Regime | Signal) via Bayes' theorem."""
    p = float(np.clip(prior, 1e-6, 1.0 - 1e-6))
    num = likelihood_given_event * p
    den = num + likelihood_given_not * (1.0 - p)
    return float(num / max(den, 1e-12))


def sharpe_t_stat(annual_sharpe: float, years: float) -> float:
    """Level 2.2: t-statistic of annualized Sharpe ratio: t ≈ SR * sqrt(T_years)."""
    return float(annual_sharpe * math.sqrt(max(years, 0.0)))


def multiple_testing_false_win_prob(n_trials: int, alpha: float = 0.05) -> float:
    """Level 2.5: Probability of >= 1 false positive across N independent trials."""
    n = max(1, int(n_trials))
    a = float(np.clip(alpha, 0.0, 1.0))
    return float(1.0 - (1.0 - a) ** n)


def shrink_covariance(sample_cov: np.ndarray, delta: float = 0.25) -> np.ndarray:
    """Level 3.5: Shrink noisy sample covariance S toward constant-variance diagonal target F."""
    s = np.asarray(sample_cov, dtype=np.float64)
    avg_var = float(np.trace(s) / max(s.shape[0], 1))
    target = np.eye(s.shape[0], dtype=np.float64) * avg_var
    d = float(np.clip(delta, 0.0, 1.0))
    return d * target + (1.0 - d) * s


def compound_growth_vol_drag(mean_annual: float, vol_annual: float) -> float:
    """Level 4.5: Geometric compound growth rate accounting for volatility drag (μ - σ²/2)."""
    return float(mean_annual - 0.5 * (vol_annual**2))


def ou_half_life(series: np.ndarray) -> float:
    """Level 5.4: Ornstein-Uhlenbeck mean-reversion half-life via OLS Δy_t = α + λ y_{t-1}.

    Returns half-life in bars if mean-reverting (λ < 0), else np.inf.
    """
    y = np.asarray(series, dtype=np.float64)
    if len(y) < 12 or np.isnan(y).any():
        return float("inf")
    y_lag = y[:-1]
    dy = np.diff(y)
    x = np.column_stack([np.ones(len(y_lag)), y_lag])
    beta, *_ = np.linalg.lstsq(x, dy, rcond=None)
    lam = float(beta[1])
    if lam >= -1e-6 or lam <= -1.999:
        return float("inf")
    return float(-math.log(2.0) / math.log(1.0 + lam))


@njit(cache=True)
def garch11_vol_numba(
    log_returns: np.ndarray,
    omega: float = 1e-6,
    alpha: float = 0.08,
    beta: float = 0.88,
    annualize: float = 252.0,
) -> np.ndarray:
    """Level 5.5: Strictly causal recursive GARCH(1,1) annualized volatility forecast."""
    n = len(log_returns)
    vol = np.zeros(n, dtype=np.float64)
    if n == 0:
        return vol
    long_run = omega / max(1.0 - alpha - beta, 1e-6)
    var_t = long_run
    for t in range(n):
        if t > 0:
            r_prev = log_returns[t - 1]
            var_t = omega + alpha * (r_prev * r_prev) + beta * var_t
        vol[t] = math.sqrt(max(var_t, 1e-12) * annualize)
    return vol


def fractional_kelly_discrete(win_prob: float, payoff_ratio: float, fraction: float = 0.25) -> float:
    """Level 8.4: Discrete Fractional Kelly sizing f = fraction * (b*p - q) / b."""
    p = float(np.clip(win_prob, 0.0, 1.0))
    q = 1.0 - p
    b = max(float(payoff_ratio), 1e-9)
    full = (b * p - q) / b
    return float(max(0.0, full * fraction))


def fractional_kelly_continuous(mu: float, sigma: float, rf: float = 0.0, fraction: float = 0.25) -> float:
    """Level 8.4: Continuous Fractional Kelly f* = fraction * (μ - r_f) / σ²."""
    var = max(float(sigma) ** 2, 1e-12)
    return float(max(0.0, ((mu - rf) / var) * fraction))


def var_and_expected_shortfall(
    portfolio_value: float,
    daily_vol: float,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Level 8.5: Parametric Gaussian VaR and Expected Shortfall (CVaR)."""
    z = float(norm.ppf(confidence))
    var_val = z * daily_vol * portfolio_value
    es_val = (float(norm.pdf(z)) / (1.0 - confidence)) * daily_vol * portfolio_value
    return {
        "confidence": confidence,
        "var_dollars": round(var_val, 2),
        "expected_shortfall_dollars": round(es_val, 2),
    }


def spread_bps(bid: float, ask: float) -> float:
    """Level 9.1: Bid-ask spread in basis points."""
    mid = 0.5 * (bid + ask)
    if mid <= 0.0:
        return 0.0
    return float(((ask - bid) / mid) * 10_000.0)


def square_root_market_impact(daily_vol: float, order_qty: float, daily_volume: float, y_coeff: float = 0.7) -> float:
    """Level 9.3: Square-root price impact ΔP/P ≈ Y * σ * sqrt(Q / V)."""
    if daily_volume <= 0.0 or order_qty <= 0.0:
        return 0.0
    return float(y_coeff * daily_vol * math.sqrt(order_qty / daily_volume))
