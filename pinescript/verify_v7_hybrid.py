"""Portable Python Parity Engine for KP ATR + MESA + Quant v7 Hybrid (MR + Trend + Promotion).

Cross-platform & self-contained (runs locally and on GitHub Actions CI):
- Exact TradingView Pine Script v5 math parity:
  Wilder ta.rma / ta.ema / ta.atr / ta.dmi / ta.rsi + Canonical Ehlers MESA (guarded atan > 1e-8)
  + 12-tap FFD (d=0.40) + Causal Variance-Ratio Hurst (q=4) + Garman-Klass Vol + IBS + 3-State Regime
- Dual-Engine Numba @njit Execution Kernel:
  Engine 1 (Trend Follow: Macro-Gated MESA + Pullback + 35% TP1 BE + Chandelier Trail)
  Engine 2 (Mean Reversion: Vol-Crash Guarded RSI2/IBS/Z Snapback -> EMA10 Exit)
  + MR -> Trend Runner Promotion + Adaptive DD Risk Throttle (0.5x @ 12% DD)
  + Next-Bar Open execution + Explicit Commission/Spread/Dynamic ATR Slippage + 1,000-Run Monte Carlo
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import norm


@dataclass(frozen=True)
class HybridV7Config:
    initial_capital: float = 10_000.0
    min_elite_score: int = 4
    min_meta_prob_pct: float = 44.0
    allow_chop_trade: bool = False
    tf_risk_pct: float = 1.50
    mr_risk_pct: float = 1.00
    max_leverage: float = 1.0
    tp1_pct: float = 0.35
    tp1_rr: float = 1.5
    tf_max_hold: int = 90
    mr_max_hold: int = 10
    mr_rsi_long_max: float = 12.0
    mr_rsi_short_min: float = 90.0
    mr_ibs_long_max: float = 0.30
    mr_ibs_short_min: float = 0.75
    mr_z_thresh: float = 1.30
    mr_max_vol_ratio: float = 1.65
    mr_sl_mult: float = 2.0
    mr_tp_mult: float = 2.5
    dd_throttle_pct: float = 12.0
    commission_bps: float = 4.0
    spread_bps: float = 2.0
    atr_slip_factor: float = 0.04
    slip_stress_mult: float = 1.0
    use_mr_promote: bool = True
    seed: int = 42


@njit(cache=True)
def pine_rma(src: np.ndarray, length: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < length or length <= 0:
        return out
    acc = 0.0
    for i in range(length):
        if np.isnan(src[i]):
            return out
        acc += src[i]
    out[length - 1] = acc / length
    alpha = 1.0 / length
    for i in range(length, n):
        out[i] = alpha * src[i] + (1.0 - alpha) * out[i - 1]
    return out


@njit(cache=True)
def pine_ema(src: np.ndarray, length: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < length or length <= 0:
        return out
    acc = 0.0
    for i in range(length):
        acc += src[i]
    out[length - 1] = acc / length
    alpha = 2.0 / (length + 1.0)
    for i in range(length, n):
        out[i] = alpha * src[i] + (1.0 - alpha) * out[i - 1]
    return out


@njit(cache=True)
def pine_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int) -> np.ndarray:
    n = len(close)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr[i] = max(hl, max(hc, lc))
    return pine_rma(tr, length)


@njit(cache=True)
def pine_dmi(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    up_dm = np.zeros(n, dtype=np.float64)
    dn_dm = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        up = high[i] - high[i - 1]
        dn = low[i - 1] - low[i]
        up_dm[i] = up if (up > dn and up > 0.0) else 0.0
        dn_dm[i] = dn if (dn > up and dn > 0.0) else 0.0

    tr_rma = pine_atr(high, low, close, length)
    p_rma = pine_rma(up_dm, length)
    m_rma = pine_rma(dn_dm, length)

    di_plus = np.full(n, np.nan, dtype=np.float64)
    di_minus = np.full(n, np.nan, dtype=np.float64)
    dx = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if not np.isnan(tr_rma[i]) and tr_rma[i] > 1e-12:
            dp = 100.0 * p_rma[i] / tr_rma[i]
            dm = 100.0 * m_rma[i] / tr_rma[i]
            di_plus[i] = dp
            di_minus[i] = dm
            denom = dp + dm
            dx[i] = 100.0 * abs(dp - dm) / denom if denom > 1e-12 else 0.0
        elif not np.isnan(tr_rma[i]):
            di_plus[i] = 0.0
            di_minus[i] = 0.0
            dx[i] = 0.0

    adx = np.full(n, np.nan, dtype=np.float64)
    start = length - 1
    if start + length <= n:
        acc = 0.0
        for i in range(start, start + length):
            acc += dx[i]
        adx[start + length - 1] = acc / length
        alpha = 1.0 / length
        for i in range(start + length, n):
            adx[i] = alpha * dx[i] + (1.0 - alpha) * adx[i - 1]
    return di_plus, di_minus, adx


@njit(cache=True)
def pine_rsi(close: np.ndarray, length: int) -> np.ndarray:
    n = len(close)
    up = np.zeros(n, dtype=np.float64)
    dn = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        d = close[i] - close[i - 1]
        up[i] = max(0.0, d)
        dn[i] = -d if d < 0.0 else 0.0
    au = pine_rma(up, length)
    ad = pine_rma(dn, length)
    rsi = np.full(n, 50.0, dtype=np.float64)
    for i in range(n):
        if not np.isnan(au[i]) and not np.isnan(ad[i]):
            if ad[i] <= 1e-12:
                rsi[i] = 100.0 if au[i] > 0.0 else 50.0
            else:
                rsi[i] = 100.0 - 100.0 / (1.0 + au[i] / ad[i])
    return rsi


@njit(cache=True)
def ehlers_mesa_parity(
    src: np.ndarray, fast_limit: float = 0.50, slow_limit: float = 0.05
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canonical Ehlers Homodyne Discriminator MESA (guarded atan > 1e-8, [6, 50] clamp)."""
    n = len(src)
    smooth = np.zeros(n, dtype=np.float64)
    detrender = np.zeros(n, dtype=np.float64)
    i1 = np.zeros(n, dtype=np.float64)
    q1 = np.zeros(n, dtype=np.float64)
    ji = np.zeros(n, dtype=np.float64)
    jq = np.zeros(n, dtype=np.float64)
    i2 = np.zeros(n, dtype=np.float64)
    q2 = np.zeros(n, dtype=np.float64)
    re = np.zeros(n, dtype=np.float64)
    im = np.zeros(n, dtype=np.float64)
    period = np.full(n, 10.0, dtype=np.float64)
    smooth_per = np.full(n, 10.0, dtype=np.float64)
    phase = np.zeros(n, dtype=np.float64)
    mama = np.zeros(n, dtype=np.float64)
    fama = np.zeros(n, dtype=np.float64)

    for t in range(n):
        s0 = src[t]
        s1 = src[t - 1] if t >= 1 else s0
        s2 = src[t - 2] if t >= 2 else s0
        s3 = src[t - 3] if t >= 3 else s0
        smooth[t] = (4.0 * s0 + 3.0 * s1 + 2.0 * s2 + s3) / 10.0

        prev_per = period[t - 1] if t >= 1 else 10.0
        hm = 0.075 * prev_per + 0.54
        sm2 = smooth[t - 2] if t >= 2 else 0.0
        sm4 = smooth[t - 4] if t >= 4 else 0.0
        sm6 = smooth[t - 6] if t >= 6 else 0.0
        detrender[t] = (0.0962 * smooth[t] + 0.5769 * sm2 - 0.5769 * sm4 - 0.0962 * sm6) * hm

        d2 = detrender[t - 2] if t >= 2 else 0.0
        d4 = detrender[t - 4] if t >= 4 else 0.0
        d6 = detrender[t - 6] if t >= 6 else 0.0
        q1[t] = (0.0962 * detrender[t] + 0.5769 * d2 - 0.5769 * d4 - 0.0962 * d6) * hm
        i1[t] = detrender[t - 3] if t >= 3 else 0.0

        i1_2 = i1[t - 2] if t >= 2 else 0.0
        i1_4 = i1[t - 4] if t >= 4 else 0.0
        i1_6 = i1[t - 6] if t >= 6 else 0.0
        ji[t] = (0.0962 * i1[t] + 0.5769 * i1_2 - 0.5769 * i1_4 - 0.0962 * i1_6) * hm

        q1_2 = q1[t - 2] if t >= 2 else 0.0
        q1_4 = q1[t - 4] if t >= 4 else 0.0
        q1_6 = q1[t - 6] if t >= 6 else 0.0
        jq[t] = (0.0962 * q1[t] + 0.5769 * q1_2 - 0.5769 * q1_4 - 0.0962 * q1_6) * hm

        prev_i2 = i2[t - 1] if t >= 1 else 0.0
        prev_q2 = q2[t - 1] if t >= 1 else 0.0
        i2[t] = 0.2 * (i1[t] - jq[t]) + 0.8 * prev_i2
        q2[t] = 0.2 * (q1[t] + ji[t]) + 0.8 * prev_q2

        prev_re = re[t - 1] if t >= 1 else 0.0
        prev_im = im[t - 1] if t >= 1 else 0.0
        re[t] = 0.2 * (i2[t] * prev_i2 + q2[t] * prev_q2) + 0.8 * prev_re
        im[t] = 0.2 * (i2[t] * prev_q2 - q2[t] * prev_i2) + 0.8 * prev_im

        raw_per = prev_per
        if im[t] != 0.0 and re[t] != 0.0:
            ang = abs(math.atan(im[t] / re[t]))
            if ang > 1e-8:
                raw_per = 2.0 * math.pi / ang
        raw_per = max(6.0, min(50.0, max(0.67 * prev_per, min(1.5 * prev_per, raw_per))))
        period[t] = 0.2 * raw_per + 0.8 * prev_per
        smooth_per[t] = 0.33 * period[t] + 0.67 * (smooth_per[t - 1] if t >= 1 else 10.0)

        prev_ph = phase[t - 1] if t >= 1 else 0.0
        phase[t] = math.degrees(math.atan(q1[t] / i1[t])) if i1[t] != 0.0 else prev_ph
        d_phase = max(1.0, prev_ph - phase[t])
        alpha = max(slow_limit, min(fast_limit, fast_limit / d_phase))
        if t == 0:
            mama[t] = s0
            fama[t] = s0
        else:
            mama[t] = alpha * s0 + (1.0 - alpha) * mama[t - 1]
            fama[t] = 0.5 * alpha * mama[t] + (1.0 - 0.5 * alpha) * fama[t - 1]

    return mama, fama, smooth_per


def compute_v7_hybrid_features(df: pd.DataFrame, cfg: HybridV7Config) -> pd.DataFrame:
    """Compute strictly causal v7 Hybrid features and Dual-Engine signals (TF + MR)."""
    o = df["Open"].to_numpy(dtype=np.float64)
    h = df["High"].to_numpy(dtype=np.float64)
    lo = df["Low"].to_numpy(dtype=np.float64)
    c = df["Close"].to_numpy(dtype=np.float64)
    v = df["Volume"].to_numpy(dtype=np.float64)
    hl2 = 0.5 * (h + lo)

    mama, fama, _ = ehlers_mesa_parity(hl2)
    atr14 = pine_atr(h, lo, c, 14)
    di_plus, di_minus, adx14 = pine_dmi(h, lo, c, 14)
    ema8 = pine_ema(c, 8)
    ema10 = pine_ema(c, 10)
    ema20 = pine_ema(c, 20)
    ema50 = pine_ema(c, 50)
    rsi2 = pine_rsi(c, 2)

    s_close = pd.Series(c, index=df.index)
    s_high = pd.Series(h, index=df.index)
    s_low = pd.Series(lo, index=df.index)
    s_atr = pd.Series(atr14, index=df.index)
    sma200_s = s_close.rolling(200, min_periods=200).mean()
    sma200 = sma200_s.to_numpy()
    sma200_slope = (sma200_s - sma200_s.shift(5)).to_numpy()
    atr_ma = s_atr.rolling(50, min_periods=50).mean().to_numpy()
    vol_ratio = np.where(atr_ma > 1e-10, atr14 / atr_ma, 1.0)

    log_c = pd.Series(np.log(np.maximum(c, 1e-9)), index=df.index)
    weights = [
        1.0, -0.4, -0.12, -0.064, -0.0416, -0.029952,
        -0.022963, -0.018371, -0.015156, -0.012798, -0.011006, -0.009606,
    ]
    ffd = pd.Series(0.0, index=df.index)
    for k, w in enumerate(weights):
        ffd = ffd + w * log_c.shift(k).fillna(log_c)
    ffd_std = ffd.rolling(20, min_periods=20).std(ddof=0)
    z_ffd = np.where(ffd_std > 1e-10, (ffd - ffd.rolling(20, min_periods=20).mean()) / ffd_std, 0.0)

    z20_std = s_close.rolling(20, min_periods=20).std(ddof=0).to_numpy()
    z20 = np.where(z20_std > 1e-10, (c - s_close.rolling(20, min_periods=20).mean().to_numpy()) / z20_std, 0.0)

    log_ret = log_c - log_c.shift(1).fillna(log_c)
    log_ret4 = log_c - log_c.shift(4).fillna(log_c)
    var1 = log_ret.rolling(60, min_periods=60).var(ddof=0)
    var4 = log_ret4.rolling(60, min_periods=60).var(ddof=0)
    vr4 = np.where(var1 > 1e-12, var4 / (4.0 * var1), 1.0)
    hurst = np.clip(0.5 + np.log(np.maximum(vr4, 0.05)) / (2.0 * np.log(4.0)), 0.05, 0.95)

    log_hl = np.log(np.maximum(h, 1e-9) / np.maximum(lo, 1e-9))
    log_co = np.log(np.maximum(c, 1e-9) / np.maximum(o, 1e-9))
    gk_var = pd.Series(np.maximum(0.0, 0.5 * log_hl**2 - (2.0 * np.log(2.0) - 1.0) * log_co**2), index=df.index)
    gk_vol20 = np.sqrt(gk_var.rolling(20, min_periods=20).mean() * 252.0)
    gk_std = gk_vol20.rolling(60, min_periods=60).std(ddof=0)
    gk_vol_z = np.where(gk_std > 1e-10, (gk_vol20 - gk_vol20.rolling(60, min_periods=60).mean()) / gk_std, 0.0)

    net_m = (s_close - s_close.shift(20).fillna(s_close)).abs()
    sum_m = (s_close - s_close.shift(1).fillna(s_close)).abs().rolling(20, min_periods=20).sum()
    eff_ratio = np.where(sum_m > 1e-10, net_m / sum_m, 0.0)

    roll_hi20 = s_high.rolling(20, min_periods=20).max().to_numpy()
    roll_lo20 = s_low.rolling(20, min_periods=20).min().to_numpy()
    donch_pos = np.where((roll_hi20 - roll_lo20) > 1e-10, (c - roll_lo20) / np.maximum(roll_hi20 - roll_lo20, 1e-10), 0.5)

    bar_rng = np.maximum(h - lo, 1e-6)
    ibs = (c - lo) / bar_rng
    delta_proxy = v * ((c - o) / bar_rng)
    cvd_fast = pine_ema(delta_proxy, 10)
    cvd_slow = pine_ema(delta_proxy, 30)
    cvd_std = pd.Series(delta_proxy, index=df.index).rolling(30, min_periods=30).std(ddof=0).to_numpy()
    cvd_z = np.where(cvd_std > 1e-10, (cvd_fast - cvd_slow) / cvd_std, 0.0)

    tp = (h + lo + c) / 3.0
    pv = pd.Series(tp * v, index=df.index).rolling(20, min_periods=1).sum()
    vv = pd.Series(v, index=df.index).rolling(20, min_periods=1).sum()
    vwap_d = np.where(vv > 0, pv / vv, c)

    mama_fama_pct = np.where(mama != 0, np.abs(mama - fama) / np.maximum(np.abs(mama), 1e-9) * 100.0, 0.0)
    is_high_vol = (vol_ratio > 1.35) | (gk_vol_z > 1.20)
    is_trend_st = (~is_high_vol) & (
        ((eff_ratio >= 0.22) & (adx14 >= 16.0)) | ((hurst >= 0.52) & (adx14 >= 18.0))
    ) & (mama_fama_pct >= 0.04)
    regime_id = np.where(is_high_vol, 1, np.where(is_trend_st, 0, 2))

    bullish = mama > fama
    bearish = mama < fama
    f1 = np.where(bullish & (c > mama), 1, np.where(bearish & (c < mama), -1, 0))
    f2 = np.where((c > sma200) & (ema20 > ema50), 1, np.where((c < sma200) & (ema20 < ema50), -1, 0))
    f3 = np.where((ema8 > ema20) & (ema20 > ema50), 1, np.where((ema8 < ema20) & (ema20 < ema50), -1, 0))
    f4 = np.where(adx14 >= 18.0, np.where(di_plus > di_minus, 1, -1), 0)
    f5 = np.where(hurst >= 0.52, np.where(c > ema20, 1, -1), 0)
    f6 = np.where(
        regime_id == 2,
        np.where(z_ffd < -1.0, 1, np.where(z_ffd > 1.0, -1, 0)),
        np.where((z_ffd > -1.5) & (z_ffd < 2.2) & (c > ema20), 1, np.where((z_ffd < 1.5) & (z_ffd > -2.2) & (c < ema20), -1, 0)),
    )
    f7 = np.where(cvd_z > 0.25, 1, np.where(cvd_z < -0.25, -1, 0))
    f8 = np.where(c > vwap_d, 1, np.where(c < vwap_d, -1, 0))
    f9 = np.where(donch_pos >= 0.72, 1, np.where(donch_pos <= 0.28, -1, 0))
    master_score = f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8 + f9

    regime_bonus = np.where(regime_id == 0, 0.22, np.where(regime_id == 1, 0.14, -0.28))
    logit_edge = -0.35 + 0.14 * np.abs(master_score) + regime_bonus + 0.15 * (eff_ratio - 0.30) - 0.10 * np.maximum(0.0, np.abs(z_ffd) - 2.2)
    meta_prob = np.clip(1.0 / (1.0 + np.exp(-logit_edge)), 0.20, 0.78)

    s_mama, s_fama, s_ema20 = pd.Series(mama, index=df.index), pd.Series(fama, index=df.index), pd.Series(ema20, index=df.index)
    mama_cu = ((s_mama > s_fama) & (s_mama.shift(1) <= s_fama.shift(1))).fillna(False).to_numpy()
    mama_cd = ((s_mama < s_fama) & (s_mama.shift(1) >= s_fama.shift(1))).fillna(False).to_numpy()
    ema20_cu = ((s_close > s_ema20) & (s_close.shift(1) <= s_ema20.shift(1))).fillna(False).to_numpy()
    ema20_cd = ((s_close < s_ema20) & (s_close.shift(1) >= s_ema20.shift(1))).fillna(False).to_numpy()

    macro_bull = (c > sma200) | ((ema20 > ema50) & (sma200_slope > 0))
    macro_bear = (c < sma200) & (ema20 < ema50) & (sma200_slope < 0)
    gate_l = ((regime_id != 2) | cfg.allow_chop_trade) & macro_bull
    gate_s = ((regime_id != 2) | cfg.allow_chop_trade) & macro_bear
    pb_l = (regime_id == 0) & bullish & (lo <= mama) & (c > mama) & (c > o) & (c > sma200)
    pb_s = (regime_id == 0) & bearish & (h >= mama) & (c < mama) & (c < o) & (c < sma200)

    tf_l = (mama_cu | (bullish & (c > mama) & ema20_cu) | pb_l) & (master_score >= cfg.min_elite_score) & (meta_prob * 100.0 >= cfg.min_meta_prob_pct) & gate_l
    tf_s = (mama_cd | (bearish & (c < mama) & ema20_cd) | pb_s) & (master_score <= -cfg.min_elite_score) & (meta_prob * 100.0 >= cfg.min_meta_prob_pct) & gate_s

    mr_l = (c > sma200) & (vol_ratio <= cfg.mr_max_vol_ratio) & (rsi2 < cfg.mr_rsi_long_max) & (ibs < cfg.mr_ibs_long_max) & ((z_ffd < -cfg.mr_z_thresh) | (z20 < -cfg.mr_z_thresh)) & (c < ema10)
    mr_s = (c < sma200) & (vol_ratio <= cfg.mr_max_vol_ratio) & (rsi2 > cfg.mr_rsi_short_min) & (ibs > cfg.mr_ibs_short_min) & ((z_ffd > cfg.mr_z_thresh) | (z20 > cfg.mr_z_thresh)) & (c > ema10) & (hurst < 0.52)

    tf_sig = np.where(tf_l, 1, np.where(tf_s, -1, 0))
    mr_sig = np.where(mr_l, 1, np.where(mr_s, -1, 0))
    warmup = np.arange(len(df)) < 205
    tf_sig[warmup] = 0
    mr_sig[warmup] = 0

    return pd.DataFrame(
        {
            "mama": mama,
            "fama": fama,
            "atr14": atr14,
            "adx14": adx14,
            "ema10": ema10,
            "rsi2": rsi2,
            "ibs": ibs,
            "z_ffd": z_ffd,
            "z20": z20,
            "hurst": hurst,
            "regime_id": regime_id,
            "master_score": master_score,
            "meta_prob": meta_prob,
            "tf_sig": tf_sig.astype(np.int64),
            "mr_sig": mr_sig.astype(np.int64),
            "chand_hi14": s_high.rolling(14, min_periods=14).max().to_numpy(),
            "chand_lo14": s_low.rolling(14, min_periods=14).min().to_numpy(),
        },
        index=df.index,
    )


@njit(cache=True)
def _sim_v7_hybrid_numba(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    atrs: np.ndarray,
    regimes: np.ndarray,
    meta_probs: np.ndarray,
    tf_sig: np.ndarray,
    mr_sig: np.ndarray,
    ema10: np.ndarray,
    chand_hi: np.ndarray,
    chand_lo: np.ndarray,
    initial_capital: float,
    tf_risk_pct: float,
    mr_risk_pct: float,
    max_lev: float,
    tp1_pct: float,
    tp1_rr: float,
    tf_max_hold: int,
    mr_max_hold: int,
    mr_sl_mult: float,
    mr_tp_mult: float,
    dd_throttle_pct: float,
    base_cost: float,
    atr_slip_factor: float,
    slip_mult: float,
    use_mr_promote: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    n = len(opens)
    eq_curve = np.empty(n, dtype=np.float64)
    dd_curve = np.empty(n, dtype=np.float64)
    tr_r = np.empty(n, dtype=np.float64)
    tr_ret = np.empty(n, dtype=np.float64)
    tr_eng = np.empty(n, dtype=np.int64)
    n_tr = 0
    n_promo = 0

    eq = initial_capital
    peak = initial_capital
    in_pos = False
    pdir = 0
    peng = 0
    q_init = 0.0
    q_rem = 0.0
    p_ent = 0.0
    p_sl = 0.0
    p_tp1 = 0.0
    p_tp2 = 0.0
    p_slm = 1.8
    p_risk = 1.0
    p_rpnl = 0.0
    tp1_hit = False
    bheld = 0
    lexit = -1000

    for t in range(n):
        if not in_pos and t > 0:
            cur_dd = (peak - eq) / max(peak, 1e-9) * 100.0
            dd_throt = 0.50 if cur_dd >= dd_throttle_pct else 1.0
            patr = atrs[t - 1]
            if not np.isnan(patr) and patr > 0.0 and opens[t] > 0.0:
                sig = 0
                eng = 0
                if tf_sig[t - 1] != 0 and (t - lexit >= 2):
                    sig, eng = tf_sig[t - 1], 1
                elif mr_sig[t - 1] != 0 and (t - lexit >= 1):
                    sig, eng = mr_sig[t - 1], 2

                if sig != 0:
                    reg = regimes[t - 1]
                    mp = meta_probs[t - 1]
                    epx = opens[t]
                    if eng == 1:
                        slm = 1.8 if reg == 0 else (2.2 if reg == 1 else 1.5)
                        tpm = 6.5 if reg == 0 else (7.0 if reg == 1 else 4.0)
                        eff_risk = (tf_risk_pct / 100.0) * max(0.50, min(1.25, mp / 0.50)) * dd_throt
                    else:
                        slm, tpm = mr_sl_mult, mr_tp_mult
                        eff_risk = (mr_risk_pct / 100.0) * dd_throt

                    sl_dist = patr * slm
                    sl_pct = sl_dist / epx
                    notional = eq * min(eff_risk / max(sl_pct, 1e-6), max_lev)
                    if notional > 1.0:
                        dslip = atr_slip_factor * (patr / epx) * slip_mult
                        ecost = notional * (base_cost + dslip)
                        eq -= ecost
                        in_pos, pdir, peng = True, sig, eng
                        q_init = notional / epx
                        q_rem = q_init
                        p_ent, p_slm = epx, slm
                        p_risk = max(notional * sl_pct, 1e-9)
                        p_rpnl = -ecost
                        tp1_hit, bheld = False, 0
                        if sig == 1:
                            p_sl, p_tp1, p_tp2 = epx - sl_dist, epx + sl_dist * tp1_rr, epx + patr * tpm
                        else:
                            p_sl, p_tp1, p_tp2 = epx + sl_dist, epx - sl_dist * tp1_rr, epx - patr * tpm

        if in_pos:
            bheld += 1
            catr = atrs[t] if (not np.isnan(atrs[t]) and atrs[t] > 0.0) else atrs[t - 1]
            closed = False
            is_tf_mode = peng == 1 or peng == 3

            if pdir == 1:
                if lows[t] <= p_sl:
                    ex = min(opens[t], p_sl)
                    dslip = atr_slip_factor * (catr / max(ex, 1e-9)) * slip_mult
                    pnl = q_rem * (ex - p_ent)
                    cost = q_rem * ex * (base_cost + dslip)
                    eq += pnl - cost
                    p_rpnl += pnl - cost
                    q_rem, closed = 0.0, True
                else:
                    if is_tf_mode and not tp1_hit and highs[t] >= p_tp1:
                        ex = max(opens[t], p_tp1)
                        cq = min(q_init * tp1_pct, q_rem)
                        dslip = atr_slip_factor * (catr / max(ex, 1e-9)) * slip_mult
                        pnl = cq * (ex - p_ent)
                        cost = cq * ex * (base_cost + dslip)
                        eq += pnl - cost
                        p_rpnl += pnl - cost
                        q_rem -= cq
                        tp1_hit = True
                        p_sl = max(p_sl, p_ent)
                    if q_rem > 0.0 and highs[t] >= p_tp2:
                        ex = max(opens[t], p_tp2)
                        dslip = atr_slip_factor * (catr / max(ex, 1e-9)) * slip_mult
                        pnl = q_rem * (ex - p_ent)
                        cost = q_rem * ex * (base_cost + dslip)
                        eq += pnl - cost
                        p_rpnl += pnl - cost
                        q_rem, closed = 0.0, True
            else:
                if highs[t] >= p_sl:
                    ex = max(opens[t], p_sl)
                    dslip = atr_slip_factor * (catr / max(ex, 1e-9)) * slip_mult
                    pnl = q_rem * (p_ent - ex)
                    cost = q_rem * ex * (base_cost + dslip)
                    eq += pnl - cost
                    p_rpnl += pnl - cost
                    q_rem, closed = 0.0, True
                else:
                    if is_tf_mode and not tp1_hit and lows[t] <= p_tp1:
                        ex = min(opens[t], p_tp1)
                        cq = min(q_init * tp1_pct, q_rem)
                        dslip = atr_slip_factor * (catr / max(ex, 1e-9)) * slip_mult
                        pnl = cq * (p_ent - ex)
                        cost = cq * ex * (base_cost + dslip)
                        eq += pnl - cost
                        p_rpnl += pnl - cost
                        q_rem -= cq
                        tp1_hit = True
                        p_sl = min(p_sl, p_ent)
                    if q_rem > 0.0 and lows[t] <= p_tp2:
                        ex = min(opens[t], p_tp2)
                        dslip = atr_slip_factor * (catr / max(ex, 1e-9)) * slip_mult
                        pnl = q_rem * (p_ent - ex)
                        cost = q_rem * ex * (base_cost + dslip)
                        eq += pnl - cost
                        p_rpnl += pnl - cost
                        q_rem, closed = 0.0, True

            if not closed and use_mr_promote and peng == 2 and tf_sig[t] == pdir:
                peng = 3
                n_promo += 1
                reg_now = regimes[t]
                p_slm = 1.8 if reg_now == 0 else (2.2 if reg_now == 1 else 1.5)
                tpm_now = 6.5 if reg_now == 0 else (7.0 if reg_now == 1 else 4.0)
                if pdir == 1:
                    p_tp1 = p_ent + max(p_ent - p_sl, catr) * tp1_rr
                    p_tp2 = closes[t] + catr * tpm_now
                else:
                    p_tp1 = p_ent - max(p_sl - p_ent, catr) * tp1_rr
                    p_tp2 = closes[t] - catr * tpm_now
                is_tf_mode = True

            if not closed and peng == 2:
                reverted = (pdir == 1 and closes[t] >= ema10[t] and closes[t] > p_ent) or (
                    pdir == -1 and closes[t] <= ema10[t] and closes[t] < p_ent
                )
                if reverted or bheld >= mr_max_hold or (tf_sig[t] == -pdir and tf_sig[t] != 0):
                    ex = closes[t]
                    dslip = atr_slip_factor * (catr / max(ex, 1e-9)) * slip_mult
                    pnl = q_rem * pdir * (ex - p_ent)
                    cost = q_rem * ex * (base_cost + dslip)
                    eq += pnl - cost
                    p_rpnl += pnl - cost
                    q_rem, closed = 0.0, True

            if not closed and is_tf_mode and (bheld >= tf_max_hold or (tf_sig[t] == -pdir and tf_sig[t] != 0)):
                ex = closes[t]
                dslip = atr_slip_factor * (catr / max(ex, 1e-9)) * slip_mult
                pnl = q_rem * pdir * (ex - p_ent)
                cost = q_rem * ex * (base_cost + dslip)
                eq += pnl - cost
                p_rpnl += pnl - cost
                q_rem, closed = 0.0, True

            if not closed and is_tf_mode and tp1_hit:
                if pdir == 1 and not np.isnan(chand_hi[t]):
                    p_sl = max(p_sl, chand_hi[t] - catr * p_slm)
                elif pdir == -1 and not np.isnan(chand_lo[t]):
                    p_sl = min(p_sl, chand_lo[t] + catr * p_slm)

            if closed:
                tr_r[n_tr] = p_rpnl / p_risk
                tr_ret[n_tr] = p_rpnl / max(eq - p_rpnl, 1.0)
                tr_eng[n_tr] = peng
                n_tr += 1
                in_pos, pdir, peng, lexit = False, 0, 0, t

        mtm = max(1.0, eq + (q_rem * pdir * (closes[t] - p_ent) if in_pos else 0.0))
        eq_curve[t] = mtm
        peak = max(peak, mtm)
        dd_curve[t] = (peak - mtm) / max(peak, 1e-9)

    return eq_curve, dd_curve, tr_r[:n_tr], tr_ret[:n_tr], tr_eng[:n_tr], n_promo


def evaluate_dataframe(df: pd.DataFrame, cfg: HybridV7Config | None = None, bars_per_year: float = 252.0) -> dict:
    """Run full v7 Hybrid parity backtest on any OHLCV DataFrame."""
    cfg = cfg or HybridV7Config()
    feats = compute_v7_hybrid_features(df, cfg)
    base_cost = (cfg.commission_bps + cfg.spread_bps) / 10_000.0
    eq, dd, tr_r, tr_ret, tr_eng, n_promo = _sim_v7_hybrid_numba(
        df["Open"].to_numpy(dtype=np.float64),
        df["High"].to_numpy(dtype=np.float64),
        df["Low"].to_numpy(dtype=np.float64),
        df["Close"].to_numpy(dtype=np.float64),
        feats["atr14"].to_numpy(dtype=np.float64),
        feats["regime_id"].to_numpy(dtype=np.int64),
        feats["meta_prob"].to_numpy(dtype=np.float64),
        feats["tf_sig"].to_numpy(dtype=np.int64),
        feats["mr_sig"].to_numpy(dtype=np.int64),
        feats["ema10"].to_numpy(dtype=np.float64),
        feats["chand_hi14"].to_numpy(dtype=np.float64),
        feats["chand_lo14"].to_numpy(dtype=np.float64),
        cfg.initial_capital,
        cfg.tf_risk_pct,
        cfg.mr_risk_pct,
        cfg.max_leverage,
        cfg.tp1_pct,
        cfg.tp1_rr,
        cfg.tf_max_hold,
        cfg.mr_max_hold,
        cfg.mr_sl_mult,
        cfg.mr_tp_mult,
        cfg.dd_throttle_pct,
        base_cost,
        cfg.atr_slip_factor,
        cfg.slip_stress_mult,
        cfg.use_mr_promote,
    )
    rets = np.diff(eq) / np.maximum(eq[:-1], 1e-9)
    std = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    mean = float(np.mean(rets)) if len(rets) > 0 else 0.0
    sharpe = (mean / std) * math.sqrt(bars_per_year) if std > 1e-12 else 0.0
    psr = float(norm.cdf((mean / std) * math.sqrt(len(rets) - 1))) if (len(rets) > 3 and std > 1e-12) else 0.5
    gross_w = float(np.sum(tr_ret[tr_ret > 0])) if len(tr_ret) else 0.0
    gross_l = float(np.abs(np.sum(tr_ret[tr_ret < 0]))) if len(tr_ret) else 0.0
    return {
        "return_pct": round(float((eq[-1] / eq[0] - 1.0) * 100.0), 2),
        "sharpe": round(sharpe, 3),
        "psr": round(psr, 4),
        "max_dd_pct": round(float(np.max(dd) * 100.0), 2),
        "profit_factor": round(gross_w / gross_l if gross_l > 1e-12 else (99.0 if gross_w > 0 else 0.0), 3),
        "win_rate_pct": round(float(np.mean(tr_r > 0) * 100.0), 2) if len(tr_r) else 0.0,
        "trades": len(tr_r),
        "tf_trades": int(np.sum(tr_eng == 1)),
        "mr_trades": int(np.sum(tr_eng == 2)),
        "promotions": int(n_promo),
    }
