"""Single-timeline backtest engine.

The engine walks bars exactly once, in order, and hands the strategy a *prefix*
``bars[:i + 1]``. A strategy therefore cannot see the future even by accident:
there is nothing after the last element of the list it receives.

Trade mechanics (all documented, all deliberate):

* Signal is evaluated on the closed bar ``i``; entry is the open of bar ``i + 1``.
* Stop distance = ``sl_atr * ATR(i)``; target distance = ``tp_r * stop distance``.
* If stop and target are both inside the same bar, the stop wins (conservative).
* Gaps fill at the bar open, not at the stop/target price.
* Costs are charged per side as commission plus slippage, converted into R.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from .data import Bar
from .indicators import atr

LONG = 1
SHORT = -1
FLAT = 0


class Strategy(Protocol):
    """Anything with a ``signal`` method that reads only the bars it is given."""

    def signal(self, bars: Sequence[Bar]) -> int:
        """Return ``1`` long, ``-1`` short, ``0`` flat, based on closed bars only."""


@dataclass(frozen=True)
class Trade:
    entry_index: int
    exit_index: int
    side: int
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    risk_per_unit: float
    r_multiple: float
    bars_held: int
    reason: str


@dataclass
class BacktestResult:
    trades: list[Trade] = field(default_factory=list)
    equity_r: list[float] = field(default_factory=list)
    params: dict = field(default_factory=dict)

    @property
    def total_r(self) -> float:
        return sum(trade.r_multiple for trade in self.trades)

    def __len__(self) -> int:
        return len(self.trades)


@dataclass(frozen=True)
class Costs:
    commission_bps: float = 4.0
    slippage_bps: float = 1.0

    @property
    def slip_rate(self) -> float:
        return self.slippage_bps / 10_000.0

    @property
    def commission_rate(self) -> float:
        return self.commission_bps / 10_000.0


def run_backtest(
    strategy: Strategy,
    bars: Sequence[Bar],
    *,
    atr_period: int = 14,
    sl_atr: float = 1.5,
    tp_r: float = 2.0,
    max_bars: int = 20,
    costs: Costs | None = None,
    allow_short: bool = True,
    warmup: int | None = None,
) -> BacktestResult:
    """Run one pass over ``bars`` and return trades plus the R equity curve."""
    if len(bars) < 3:
        raise ValueError("need at least 3 bars to backtest")
    if sl_atr <= 0 or tp_r <= 0 or max_bars < 1:
        raise ValueError("sl_atr, tp_r and max_bars must be positive")
    cost = costs or Costs()
    atr_values = atr(bars, atr_period)
    start = max(atr_period + 1, warmup if warmup is not None else 0)

    result = BacktestResult(params={
        "atr_period": atr_period,
        "sl_atr": sl_atr,
        "tp_r": tp_r,
        "max_bars": max_bars,
        "commission_bps": cost.commission_bps,
        "slippage_bps": cost.slippage_bps,
        "allow_short": allow_short,
        "bars": len(bars),
    })

    i = start
    last_index = len(bars) - 1
    while i < last_index:
        atr_value = atr_values[i]
        if atr_value is None or atr_value <= 0:
            i += 1
            continue

        raw = strategy.signal(bars[: i + 1])
        side = int(raw) if raw in (LONG, SHORT) else FLAT
        if side == SHORT and not allow_short:
            side = FLAT
        if side == FLAT:
            i += 1
            continue

        entry_bar = bars[i + 1]
        entry_price = entry_bar.open * (1.0 + side * cost.slip_rate)
        stop_distance = sl_atr * float(atr_value)
        stop_price = entry_price - side * stop_distance
        target_price = entry_price + side * tp_r * stop_distance
        risk_per_unit = abs(entry_price - stop_price)
        if risk_per_unit <= 0:
            i += 1
            continue

        exit_index, exit_price, reason = _simulate_exit(
            bars, i + 1, side, entry_price, stop_price, target_price, max_bars, cost
        )
        exit_price *= 1.0 - side * cost.slip_rate
        gross_r = side * (exit_price - entry_price) / risk_per_unit
        cost_r = cost.commission_rate * (entry_price + exit_price) / risk_per_unit
        r_multiple = gross_r - cost_r

        result.trades.append(
            Trade(
                entry_index=i + 1,
                exit_index=exit_index,
                side=side,
                entry_price=entry_price,
                exit_price=exit_price,
                stop_price=stop_price,
                target_price=target_price,
                risk_per_unit=risk_per_unit,
                r_multiple=r_multiple,
                bars_held=exit_index - i,
                reason=reason,
            )
        )
        i = exit_index
        if exit_index >= last_index:
            break

    equity = 0.0
    result.equity_r = [0.0]
    for trade in result.trades:
        equity += trade.r_multiple
        result.equity_r.append(equity)
    return result


def _simulate_exit(
    bars: Sequence[Bar],
    entry_index: int,
    side: int,
    entry_price: float,
    stop_price: float,
    target_price: float,
    max_bars: int,
    cost: Costs,
) -> tuple[int, float, str]:
    """Find the exit bar for one trade. Stop is checked before target."""
    last_allowed = min(entry_index + max_bars, len(bars) - 1)
    for index in range(entry_index, last_allowed + 1):
        bar = bars[index]
        if side == LONG:
            gapped_stop = index > entry_index and bar.open <= stop_price
            gapped_target = index > entry_index and bar.open >= target_price
            if gapped_stop:
                return index, bar.open, "stop-gap"
            if gapped_target:
                return index, bar.open, "target-gap"
            if bar.low <= stop_price:
                return index, stop_price, "stop"
            if bar.high >= target_price:
                return index, target_price, "target"
        else:
            gapped_stop = index > entry_index and bar.open >= stop_price
            gapped_target = index > entry_index and bar.open <= target_price
            if gapped_stop:
                return index, bar.open, "stop-gap"
            if gapped_target:
                return index, bar.open, "target-gap"
            if bar.high >= stop_price:
                return index, stop_price, "stop"
            if bar.low <= target_price:
                return index, target_price, "target"
    return last_allowed, bars[last_allowed].close, "timeout"


class PrefixGuard:
    """Wraps a strategy and records how many bars each call received.

    Used by the tests to prove the engine never passes more than the prefix.
    """

    def __init__(self, strategy: Strategy) -> None:
        self._strategy = strategy
        self.prefix_lengths: list[int] = []

    def signal(self, bars: Sequence[Bar]) -> int:
        self.prefix_lengths.append(len(bars))
        return self._strategy.signal(bars)
