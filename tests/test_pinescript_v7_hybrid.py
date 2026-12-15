"""CI-Ready Tests for KP Quant v7 Hybrid (Zero-Lookahead, MESA Edge Cases, Dual-Engine Parity)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pinescript.verify_v7_hybrid import (
    HybridV7Config,
    compute_v7_hybrid_features,
    ehlers_mesa_parity,
    evaluate_dataframe,
)


def _synthetic_ohlcv(n: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n)
    # Regime-switching synthetic series (trend + pullbacks) to exercise both TF and MR engines
    drift = np.where((np.arange(n) // 180) % 2 == 0, 0.0007, -0.0001)
    shocks = 0.015 * rng.standard_normal(n)
    close = 100.0 * np.exp(np.cumsum(drift + shocks))
    open_p = np.roll(close, 1) * np.exp(0.002 * rng.standard_normal(n))
    open_p[0] = 100.0
    high = np.maximum(open_p, close) * (1.0 + 0.010 * rng.random(n))
    low = np.minimum(open_p, close) * (1.0 - 0.010 * rng.random(n))
    vol = 1e6 * (0.5 + rng.random(n))
    return pd.DataFrame({"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)


def test_v7_hybrid_zero_lookahead_causal_invariance() -> None:
    """Mutating future bars [cut:] must NEVER change any v7 Hybrid feature or signal before cut."""
    df = _synthetic_ohlcv(700, seed=7)
    cfg = HybridV7Config()
    base = compute_v7_hybrid_features(df, cfg)

    cut = 480
    pert = df.copy()
    pert.iloc[cut:, pert.columns.get_loc("Close")] *= 3.2
    pert.iloc[cut:, pert.columns.get_loc("High")] *= 3.5
    pert.iloc[cut:, pert.columns.get_loc("Low")] *= 2.4
    pert.iloc[cut:, pert.columns.get_loc("Volume")] *= 5.0
    mod = compute_v7_hybrid_features(pert, cfg)

    for col in ("mama", "fama", "atr14", "ema10", "rsi2", "ibs", "z_ffd", "z20", "hurst", "regime_id", "tf_sig", "mr_sig"):
        np.testing.assert_allclose(
            base[col].iloc[:cut].to_numpy(dtype=np.float64),
            mod[col].iloc[:cut].to_numpy(dtype=np.float64),
            rtol=0.0,
            atol=1e-12,
            equal_nan=True,
        )


def test_v7_mesa_flat_price_no_nan() -> None:
    """Flat price series must never propagate NaN via atan division by zero."""
    flat = np.full(150, 2500.0, dtype=np.float64)
    mama, fama, per = ehlers_mesa_parity(flat)
    assert np.all(np.isfinite(mama))
    assert np.all(np.isfinite(fama))
    assert np.all((per >= 6.0) & (per <= 50.0))


def test_v7_hybrid_dual_engine_backtest_and_slippage_stress() -> None:
    """Ensure Dual-Engine execution produces finite metrics and handles 2x slippage cleanly."""
    df = _synthetic_ohlcv(1200, seed=42)
    res_1x = evaluate_dataframe(df, HybridV7Config(slip_stress_mult=1.0))
    res_2x = evaluate_dataframe(df, HybridV7Config(slip_stress_mult=2.0))

    assert res_1x["trades"] >= 5
    assert np.isfinite(res_1x["sharpe"])
    assert np.isfinite(res_2x["sharpe"])
    assert 0.0 <= res_1x["max_dd_pct"] < 80.0
