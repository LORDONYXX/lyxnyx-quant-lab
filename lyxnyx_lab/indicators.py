"""Causal indicators.

Every function here computes the value at index ``i`` using only ``values[0..i]``.
That property is what makes the backtest engine safe: if an indicator peeked
forward, the no-lookahead tests would fail.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .data import Bar


def ema(values: Sequence[float], period: int) -> list[float | None]:
    """Exponential moving average. ``None`` until the first full window is seen."""
    if period <= 0:
        raise ValueError("period must be positive")
    alpha = 2.0 / (period + 1.0)
    out: list[float | None] = [None] * len(values)
    if len(values) < period:
        return out
    seed = sum(values[:period]) / period
    out[period - 1] = seed
    previous = seed
    for i in range(period, len(values)):
        previous = alpha * values[i] + (1.0 - alpha) * previous
        out[i] = previous
    return out


def true_range(bar: Bar, prev_close: float | None) -> float:
    """Wilder true range for one bar."""
    if prev_close is None:
        return bar.high - bar.low
    return max(bar.high - bar.low, abs(bar.high - prev_close), abs(bar.low - prev_close))


def atr(bars: Sequence[Bar], period: int = 14) -> list[float | None]:
    """Average true range with Wilder smoothing, causal at every index."""
    if period <= 0:
        raise ValueError("period must be positive")
    out: list[float | None] = [None] * len(bars)
    if len(bars) < period + 1:
        return out
    ranges = [true_range(bars[0], None)]
    for i in range(1, len(bars)):
        ranges.append(true_range(bars[i], bars[i - 1].close))
    first = sum(ranges[1 : period + 1]) / period
    out[period] = first
    previous = first
    for i in range(period + 1, len(bars)):
        previous = (previous * (period - 1) + ranges[i]) / period
        out[i] = previous
    return out


def adx(bars: Sequence[Bar], period: int = 14) -> list[float | None]:
    """Wilder ADX. Returns ``None`` until 2*period bars are available."""
    n = len(bars)
    out: list[float | None] = [None] * n
    if n < 2 * period + 1:
        return out
    plus_dm: list[float] = [0.0]
    minus_dm: list[float] = [0.0]
    for i in range(1, n):
        up = bars[i].high - bars[i - 1].high
        down = bars[i - 1].low - bars[i].low
        plus_dm.append(up if up > down and up > 0 else 0.0)
        minus_dm.append(down if down > up and down > 0 else 0.0)
    trs = [true_range(bars[0], None)] + [
        true_range(bars[i], bars[i - 1].close) for i in range(1, n)
    ]

    def wilder_series(values: Sequence[float]) -> list[float | None]:
        series: list[float | None] = [None] * n
        if n <= period:
            return series
        seed = sum(values[1 : period + 1]) / period
        series[period] = seed
        prev = seed
        for i in range(period + 1, n):
            prev = (prev * (period - 1) + values[i]) / period
            series[i] = prev
        return series

    tr_s = wilder_series(trs)
    plus_s = wilder_series(plus_dm)
    minus_s = wilder_series(minus_dm)
    dx: list[float | None] = [None] * n
    for i in range(n):
        if tr_s[i] in (None, 0.0) or plus_s[i] is None or minus_s[i] is None:
            continue
        plus_di = 100.0 * plus_s[i] / tr_s[i]  # type: ignore[operator]
        minus_di = 100.0 * minus_s[i] / tr_s[i]  # type: ignore[operator]
        denom = plus_di + minus_di
        if denom == 0:
            continue
        dx[i] = 100.0 * abs(plus_di - minus_di) / denom
    first = 2 * period - 1
    window = [v for v in dx[period:first + 1] if v is not None]
    if len(window) < period:
        return out
    prev = sum(window) / len(window)
    out[first] = prev
    for i in range(first + 1, n):
        if dx[i] is None:
            continue
        prev = (prev * (period - 1) + dx[i]) / period  # type: ignore[operator]
        out[i] = prev
    return out


def zscore(values: Sequence[float], period: int) -> list[float | None]:
    """Rolling z-score of the last ``period`` values, causal."""
    out: list[float | None] = [None] * len(values)
    for i in range(period - 1, len(values)):
        window = values[i - period + 1 : i + 1]
        mean = sum(window) / period
        variance = sum((v - mean) ** 2 for v in window) / period
        if variance <= 0:
            continue
        out[i] = (values[i] - mean) / math.sqrt(variance)
    return out


def hurst_rs(closes: Sequence[float], max_chunk: int = 48) -> float | None:
    """Hurst exponent from rescaled range over log returns.

    Needs at least 64 closes. Returns ``None`` when there is not enough data,
    so callers can show N/A instead of a made-up number.
    """
    if len(closes) < 64:
        return None
    returns = [
        math.log(closes[i] / closes[i - 1])
        for i in range(1, len(closes))
        if closes[i] > 0 and closes[i - 1] > 0
    ]
    sizes = [s for s in (8, 12, 16, 24, 32, 48) if s <= max_chunk and s <= len(returns) // 2]
    if len(sizes) < 2:
        return None
    xs: list[float] = []
    ys: list[float] = []
    for size in sizes:
        chunks = len(returns) // size
        rs_values: list[float] = []
        for c in range(chunks):
            chunk = returns[c * size : (c + 1) * size]
            mean = sum(chunk) / size
            deviations = [v - mean for v in chunk]
            cumulative: list[float] = []
            running = 0.0
            for d in deviations:
                running += d
                cumulative.append(running)
            spread = max(cumulative) - min(cumulative)
            stdev = math.sqrt(sum((v - mean) ** 2 for v in chunk) / size)
            if stdev > 0 and spread > 0:
                rs_values.append(spread / stdev)
        if rs_values:
            xs.append(math.log(size))
            ys.append(math.log(sum(rs_values) / len(rs_values)))
    if len(xs) < 2:
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom == 0:
        return None
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
    return slope
