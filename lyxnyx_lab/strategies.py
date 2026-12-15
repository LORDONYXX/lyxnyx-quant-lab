"""Reference strategies.

These exist to exercise the engine and to give the README something honest to
demo. They are *not* recommendations: each one is a simple, well-known rule with
no tuning, and the demo output is there to show the tooling works.
"""

from __future__ import annotations

from collections.abc import Sequence

from .data import Bar
from .indicators import ema


class NoopStrategy:
    """Never trades. Useful for plumbing tests."""

    def signal(self, bars: Sequence[Bar]) -> int:
        return 0


class AlwaysLongStrategy:
    """Enters long on every call. Used to test engine mechanics, not edge."""

    def signal(self, bars: Sequence[Bar]) -> int:
        return 1


class EmaCrossStrategy:
    """Long when fast EMA crosses above slow EMA, flat otherwise."""

    def __init__(self, fast: int = 10, slow: int = 30) -> None:
        if fast >= slow:
            raise ValueError("fast must be shorter than slow")
        self.fast = fast
        self.slow = slow

    def signal(self, bars: Sequence[Bar]) -> int:
        if len(bars) < self.slow + 2:
            return 0
        closes = [bar.close for bar in bars]
        fast = ema(closes, self.fast)
        slow = ema(closes, self.slow)
        last, prev = len(closes) - 1, len(closes) - 2
        values = (fast[last], slow[last], fast[prev], slow[prev])
        if any(v is None for v in values):
            return 0
        f_now, s_now, f_prev, s_prev = values
        if f_prev <= s_prev and f_now > s_now:  # type: ignore[operator]
            return 1
        if f_prev >= s_prev and f_now < s_now:  # type: ignore[operator]
            return -1
        return 0


class BreakoutStrategy:
    """Long when close breaks the prior ``period``-bar high, short on the low."""

    def __init__(self, period: int = 20) -> None:
        if period < 2:
            raise ValueError("period must be >= 2")
        self.period = period

    def signal(self, bars: Sequence[Bar]) -> int:
        if len(bars) < self.period + 1:
            return 0
        window = bars[-self.period - 1 : -1]
        last = bars[-1]
        if last.close > max(bar.high for bar in window):
            return 1
        if last.close < min(bar.low for bar in window):
            return -1
        return 0
