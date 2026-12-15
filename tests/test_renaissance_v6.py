"""Tests for Renaissance v6 modules: Zero-Lookahead, Numba Monte Carlo, MESA v6, Causal HMM."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lyxnyx_lab.renaissance import (
    BacktestConfig,
    CausalHMMRegimeDetector,
    VectorizedBacktester,
    ehlers_mesa_numba,
    frac_diff_ffd,
    variance_ratio_hurst,
)


def _sample_ohlcv(n: int = 900, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    rets = 0.0004 + 0.012 * rng.standard_normal(n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_p = np.roll(close, 1) * np.exp(0.001 * rng.standard_normal(n))
    open_p[0] = 100.0
    high = np.maximum(open_p, close) * (1.0 + 0.008 * rng.random(n))
    low = np.minimum(open_p, close) * (1.0 - 0.008 * rng.random(n))
    return pd.DataFrame({"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": 1e6}, index=dates)


def test_mesa_ffd_hurst_no_lookahead() -> None:
    df = _sample_ohlcv(500)
    cut = 380

    hl2_full = ((df["High"] + df["Low"]) * 0.5).to_numpy()
    mama_f, fama_f, _ = ehlers_mesa_numba(hl2_full)
    mama_t, fama_t, _ = ehlers_mesa_numba(hl2_full[:cut])
    np.testing.assert_allclose(mama_f[:cut], mama_t, atol=1e-12)
    np.testing.assert_allclose(fama_f[:cut], fama_t, atol=1e-12)

    ffd_f = frac_diff_ffd(np.log(df["Close"]), d=0.4)
    ffd_t = frac_diff_ffd(np.log(df["Close"].iloc[:cut]), d=0.4)
    np.testing.assert_allclose(ffd_f.iloc[:cut].to_numpy(), ffd_t.to_numpy(), equal_nan=True, atol=1e-12)

    h_f = variance_ratio_hurst(df["Close"])
    h_t = variance_ratio_hurst(df["Close"].iloc[:cut])
    np.testing.assert_allclose(h_f.iloc[:cut].to_numpy(), h_t.to_numpy(), equal_nan=True, atol=1e-12)


def test_causal_hmm_no_lookahead() -> None:
    df = _sample_ohlcv(600)
    log_ret = np.log(df["Close"]).diff().fillna(0.0)
    gk = log_ret.rolling(20, min_periods=20).std().bfill() * np.sqrt(252.0)
    feats = pd.DataFrame(
        {
            "ret_1d": log_ret,
            "gk_vol_20": gk,
            "vol_ratio_10_60": (gk / (gk.rolling(60, min_periods=1).mean() + 1e-8)),
            "efficiency_ratio_20": (df["Close"].diff(20).abs() / (df["Close"].diff().abs().rolling(20).sum() + 1e-8)).fillna(0.3),
        },
        index=df.index,
    )
    hmm = CausalHMMRegimeDetector(n_regimes=3, max_iter=100, seed=42).fit(feats.iloc[:350])
    p_full = hmm.predict_proba_causal(feats.iloc[350:])[:100]
    p_trunc = hmm.predict_proba_causal(feats.iloc[350:450])
    np.testing.assert_allclose(p_full, p_trunc, atol=1e-10)


def test_numba_backtester_and_monte_carlo() -> None:
    df = _sample_ohlcv(800)
    fast = df["Close"].ewm(span=12, adjust=False).mean()
    slow = df["Close"].ewm(span=36, adjust=False).mean()
    sig = np.where(fast > slow, 1, -1)

    bt = VectorizedBacktester(BacktestConfig(mc_iterations=1000, seed=42))
    rep = bt.run(df, sig, run_stress_tests=True)
    assert rep.metrics["total_trades"] > 10
    assert rep.monte_carlo["iterations"] == 1000
    assert "slippage_1.5x" in rep.slippage_stress
    assert "slippage_2.0x" in rep.slippage_stress


def test_quant_trading_math_suite() -> None:
    from lyxnyx_lab.renaissance import (
        bayes_regime_update,
        compound_growth_vol_drag,
        fractional_kelly_discrete,
        garch11_vol_numba,
        multiple_testing_false_win_prob,
        ou_half_life,
        sharpe_t_stat,
        spread_bps,
        square_root_market_impact,
        var_and_expected_shortfall,
    )

    assert abs(bayes_regime_update(0.01, 0.99, 0.01) - 0.5) < 1e-6
    assert abs(sharpe_t_stat(1.0, 4.0) - 2.0) < 1e-9
    assert multiple_testing_false_win_prob(20, 0.05) > 0.63
    assert abs(compound_growth_vol_drag(0.10, 0.20) - 0.08) < 1e-9

    # Mean-reverting OU synthetic process should yield finite positive half-life
    rng = np.random.default_rng(7)
    x = np.zeros(200)
    for t in range(1, 200):
        x[t] = 0.85 * x[t - 1] + 0.1 * rng.standard_normal()
    hl = ou_half_life(x)
    assert 1.0 < hl < 15.0

    # Causal GARCH(1,1) truncation invariance
    r = 0.01 * rng.standard_normal(120)
    g_full = garch11_vol_numba(r)
    g_trunc = garch11_vol_numba(r[:80])
    np.testing.assert_allclose(g_full[:80], g_trunc, atol=1e-12)

    assert fractional_kelly_discrete(0.55, 2.5, 0.25) > 0.0
    risk = var_and_expected_shortfall(1_000_000.0, 0.02, 0.95)
    assert risk["expected_shortfall_dollars"] > risk["var_dollars"] > 30_000.0
    assert abs(spread_bps(99.95, 100.05) - 10.0) < 1e-6
    assert square_root_market_impact(0.02, 10_000, 1_000_000, 1.0) > 0.0019
