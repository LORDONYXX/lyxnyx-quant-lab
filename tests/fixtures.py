"""Shared test fixtures. Deterministic: same seed, same bars."""

from __future__ import annotations

import random
from collections.abc import Sequence

from lyxnyx_lab.data import Bar


def make_bars(
    n: int = 300,
    seed: int = 42,
    start: float = 100.0,
    vol: float = 0.01,
    drift: float = 0.0,
) -> list[Bar]:
    rng = random.Random(seed)
    price = start
    bars: list[Bar] = []
    for i in range(n):
        open_ = price
        close = open_ * (1.0 + drift + rng.gauss(0.0, vol))
        high = max(open_, close) * (1.0 + abs(rng.gauss(0.0, vol / 3)))
        low = min(open_, close) * (1.0 - abs(rng.gauss(0.0, vol / 3)))
        bars.append(
            Bar(
                ts=1_700_000_000_000 + i * 3_600_000,
                open=round(open_, 6),
                high=round(high, 6),
                low=round(low, 6),
                close=round(close, 6),
                volume=1000.0,
            )
        )
        price = close
    return bars


def flat_bars(n: int = 40, price: float = 100.0, spread: float = 1.0) -> list[Bar]:
    """Quiet bars: ATR equals ``2 * spread`` once warmed up."""
    return [
        Bar(
            ts=1_700_000_000_000 + i * 3_600_000,
            open=price,
            high=price + spread,
            low=price - spread,
            close=price,
            volume=500.0,
        )
        for i in range(n)
    ]


def replace_bar(bars: Sequence[Bar], index: int, *, high: float, low: float, close: float | None = None) -> list[Bar]:
    """Return a copy of ``bars`` with bar ``index`` replaced (open/close kept flat)."""
    out = list(bars)
    original = out[index]
    new_close = original.close if close is None else close
    out[index] = Bar(
        ts=original.ts,
        open=original.open,
        high=high,
        low=low,
        close=new_close,
        volume=original.volume,
    )
    return out


def mutate_future(bars: Sequence[Bar], from_index: int, factor: float = 1.3) -> list[Bar]:
    """Scale every bar from ``from_index`` onward. Past bars are untouched."""
    out = list(bars)
    for i in range(from_index, len(out)):
        bar = out[i]
        out[i] = Bar(
            ts=bar.ts,
            open=bar.open * factor,
            high=bar.high * factor,
            low=bar.low * factor,
            close=bar.close * factor,
            volume=bar.volume,
        )
    return out


def trade_key(trade) -> tuple:
    """Stable comparable identity for a trade, ignoring float noise beyond 9 dp."""
    return (
        trade.entry_index,
        trade.exit_index,
        trade.side,
        round(trade.entry_price, 9),
        round(trade.exit_price, 9),
        round(trade.r_multiple, 9),
        trade.reason,
    )


def signals_over_prefixes(strategy, bars: Sequence[Bar], upto: int) -> list[int]:
    """Replay the strategy exactly like the engine does: prefix only.

    Uses bars ``0..upto-1``, so a caller mutating the series from index
    ``upto`` gets a clean before/after comparison.
    """
    return [int(strategy.signal(bars[: i + 1])) for i in range(1, upto)]
