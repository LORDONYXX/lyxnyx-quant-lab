"""Canonical Ehlers MESA (Numba JIT), Fractional Differentiation (d=0.4),
and True Causal Variance-Ratio Hurst matching KP ATR + MESA + Quant Suite v6 Pine Script.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit


@njit(cache=True)
def ehlers_mesa_numba(
    src: np.ndarray,
    fast_limit: float = 0.50,
    slow_limit: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canonical Ehlers Homodyne Discriminator MESA (MAMA / FAMA / SmoothPeriod)."""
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

        if im[t] != 0.0 and re[t] != 0.0:
            ang = abs(np.arctan(im[t] / re[t]))
            raw_per = (2.0 * np.pi / ang) if ang > 1e-8 else prev_per
        else:
            raw_per = prev_per

        raw_per = max(6.0, min(50.0, max(0.67 * prev_per, min(1.5 * prev_per, raw_per))))
        period[t] = 0.2 * raw_per + 0.8 * prev_per
        prev_sp = smooth_per[t - 1] if t >= 1 else 10.0
        smooth_per[t] = 0.33 * period[t] + 0.67 * prev_sp

        prev_ph = phase[t - 1] if t >= 1 else 0.0
        phase[t] = np.degrees(np.arctan(q1[t] / i1[t])) if i1[t] != 0.0 else prev_ph
        d_phase = max(1.0, prev_ph - phase[t])
        alpha = max(slow_limit, min(fast_limit, fast_limit / d_phase))

        if t == 0:
            mama[t] = s0
            fama[t] = s0
        else:
            mama[t] = alpha * s0 + (1.0 - alpha) * mama[t - 1]
            fama[t] = 0.5 * alpha * mama[t] + (1.0 - 0.5 * alpha) * fama[t - 1]

    return mama, fama, smooth_per


def frac_diff_ffd(series: pd.Series, d: float = 0.4, threshold: float = 1e-4) -> pd.Series:
    """Strictly causal Fixed-Width Window Fractional Differentiation (Lopez de Prado)."""
    weights = [1.0]
    for k in range(1, 500):
        w_k = -weights[-1] * (d - k + 1) / k
        if abs(w_k) < threshold:
            break
        weights.append(w_k)
    w = np.array(weights[::-1], dtype=np.float64)
    width = len(w)
    vals = series.to_numpy(dtype=np.float64)
    out = np.full(len(vals), np.nan, dtype=np.float64)
    for i in range(width - 1, len(vals)):
        win = vals[i - width + 1 : i + 1]
        if not np.isnan(win).any():
            out[i] = float(np.dot(w, win))
    return pd.Series(out, index=series.index, name=f"ffd_{d:.2f}")


def variance_ratio_hurst(close: pd.Series, window: int = 60, q: int = 4) -> pd.Series:
    """Strictly causal Variance-Ratio Hurst Exponent on Log Returns."""
    log_c = np.log(close.clip(lower=1e-9))
    r1 = log_c.diff(1)
    rq = log_c.diff(q)
    v1 = r1.rolling(window, min_periods=window).var()
    vq = rq.rolling(window, min_periods=window).var()
    vr = (vq / (q * v1.replace(0.0, np.nan))).clip(lower=0.05, upper=10.0)
    return (0.5 + np.log(vr) / (2.0 * np.log(q))).clip(0.05, 0.95).rename("vr_hurst")
