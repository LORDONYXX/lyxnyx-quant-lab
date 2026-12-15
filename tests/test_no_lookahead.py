"""The point of this file: prove the engine cannot look ahead.

Three independent checks:

1. The strategy only ever receives ``bars[:i + 1]``.
2. Changing bars after index ``k`` changes nothing about trades that closed
   at or before ``k``.
3. Truncating the series changes nothing about trades that already closed.

A deliberately cheating strategy is included to show the methodology detects
leakage rather than just asserting that good code is good.
"""

from __future__ import annotations

import unittest

from fixtures import make_bars, mutate_future, signals_over_prefixes, trade_key

from lyxnyx_lab.backtest import BacktestResult as _Result
from lyxnyx_lab.backtest import (
    Costs,
    PrefixGuard,
    run_backtest,
)
from lyxnyx_lab.data import Bar
from lyxnyx_lab.indicators import atr
from lyxnyx_lab.strategies import EmaCrossStrategy, NoopStrategy

NO_COST = Costs(commission_bps=0.0, slippage_bps=0.0)


def closed_before(result: _Result, cutoff: int) -> list[tuple]:
    """Trades fully finished before the first mutated bar."""
    return [trade_key(t) for t in result.trades if t.exit_index < cutoff]


class GlobalZScoreStrategy:
    """Deliberately broken: normalises with full-sample statistics.

    The z-scores of *past* bars change when future bars change, which is the
    classic normalisation leak. The methodology below must catch it.
    """

    z: list[float] | None = None

    def signal(self, bars) -> int:
        assert self.z is not None
        i = len(bars) - 1
        if self.z[i] > 0.5:
            return 1
        if self.z[i] < -0.5:
            return -1
        return 0

    @classmethod
    def from_series(cls, bars) -> GlobalZScoreStrategy:
        closes = [bar.close for bar in bars]
        mean = sum(closes) / len(closes)
        stdev = (sum((c - mean) ** 2 for c in closes) / len(closes)) ** 0.5 or 1.0
        instance = cls()
        instance.z = [(c - mean) / stdev for c in closes]
        return instance


class TestPrefixContract(unittest.TestCase):
    def test_strategy_never_sees_more_than_the_prefix(self):
        bars = make_bars(220)
        guard = PrefixGuard(NoopStrategy())
        run_backtest(guard, bars, costs=NO_COST)
        self.assertTrue(guard.prefix_lengths)
        self.assertEqual(guard.prefix_lengths, list(range(16, 220)))

    def test_prefix_keeps_growing_and_never_reaches_the_end(self):
        bars = make_bars(220)
        guard = PrefixGuard(EmaCrossStrategy(fast=5, slow=15))
        run_backtest(guard, bars, costs=NO_COST)
        self.assertTrue(all(b > a for a, b in zip(guard.prefix_lengths, guard.prefix_lengths[1:])))
        self.assertLessEqual(max(guard.prefix_lengths), len(bars) - 1)

    def test_last_bar_given_is_the_signal_bar(self):
        bars = make_bars(160)
        seen: list[Bar] = []

        class Recorder:
            def signal(self, prefix):
                seen.append(prefix[-1])
                return 0

        run_backtest(Recorder(), bars, costs=NO_COST)
        expected = bars[15:159]
        self.assertEqual(len(seen), len(expected))
        for got, want in zip(seen, expected):
            self.assertEqual((got.ts, got.close), (want.ts, want.close))

    def test_full_series_is_never_handed_to_the_strategy(self):
        bars = make_bars(150)

        class SizeCheck:
            def signal(self, prefix):
                assert len(prefix) < 150, "strategy received the full series"
                return 0

        run_backtest(SizeCheck(), bars, costs=NO_COST)


class TestFutureMutation(unittest.TestCase):
    def test_trades_closed_before_the_mutation_are_identical(self):
        bars = make_bars(320, seed=5, drift=0.0002)
        first = run_backtest(EmaCrossStrategy(fast=8, slow=24), bars, costs=NO_COST)
        self.assertGreater(len(first.trades), 5, "test needs trades to compare")

        cutoff = 180
        mutated = mutate_future(bars, cutoff, factor=1.6)
        second = run_backtest(EmaCrossStrategy(fast=8, slow=24), mutated, costs=NO_COST)

        self.assertGreater(len(closed_before(first, cutoff)), 2)
        self.assertEqual(closed_before(first, cutoff), closed_before(second, cutoff))

    def test_atr_values_before_the_mutation_are_identical(self):
        bars = make_bars(200, seed=9)
        mutated = mutate_future(bars, 120, factor=2.0)
        a = atr(bars, 14)
        b = atr(mutated, 14)
        # ATR at i uses bar i, so indices strictly before 120 must match.
        for i in range(120):
            if a[i] is None:
                self.assertIsNone(b[i])
            else:
                self.assertAlmostEqual(a[i], b[i], places=12, msg=f"ATR changed at {i}")

    def test_signals_before_the_mutation_are_identical(self):
        bars = make_bars(260, seed=11)
        mutated = mutate_future(bars, 200, factor=1.4)
        causal = EmaCrossStrategy(fast=6, slow=18)
        self.assertEqual(
            signals_over_prefixes(causal, bars, 200),
            signals_over_prefixes(causal, mutated, 200),
        )


class TestTruncation(unittest.TestCase):
    def test_earlier_trades_survive_truncation(self):
        bars = make_bars(300, seed=3, drift=0.0001)
        full = run_backtest(EmaCrossStrategy(fast=8, slow=24), bars, costs=NO_COST)
        short = run_backtest(EmaCrossStrategy(fast=8, slow=24), bars[:220], costs=NO_COST)
        self.assertGreater(len(closed_before(short, 200)), 1)
        self.assertEqual(closed_before(full, 200), closed_before(short, 200))


class TestLeakDetectionMethod(unittest.TestCase):
    def test_method_flags_a_full_sample_normalisation_leak(self):
        bars = make_bars(240, seed=13)
        mutated = mutate_future(bars, 150, factor=1.5)

        clean = EmaCrossStrategy(fast=6, slow=18)
        self.assertEqual(
            signals_over_prefixes(clean, bars, 150),
            signals_over_prefixes(clean, mutated, 150),
            "causal strategy must be stable",
        )

        leaky_original = GlobalZScoreStrategy.from_series(bars)
        leaky_mutated = GlobalZScoreStrategy.from_series(mutated)
        self.assertNotEqual(
            signals_over_prefixes(leaky_original, bars, 150),
            signals_over_prefixes(leaky_mutated, mutated, 150),
            "full-sample normalisation must be detected",
        )


class TestEngineMechanics(unittest.TestCase):
    def test_no_signal_means_no_trades(self):
        result = run_backtest(NoopStrategy(), make_bars(120), costs=NO_COST)
        self.assertEqual(len(result.trades), 0)
        self.assertEqual(result.equity_r, [0.0])

    def test_unknown_signal_values_are_flattened(self):
        class Weird:
            def signal(self, prefix):
                return 7

        self.assertEqual(len(run_backtest(Weird(), make_bars(80), costs=NO_COST).trades), 0)

    def test_result_is_deterministic(self):
        bars = make_bars(240, seed=21)
        a = run_backtest(EmaCrossStrategy(fast=5, slow=20), bars, costs=NO_COST)
        b = run_backtest(EmaCrossStrategy(fast=5, slow=20), bars, costs=NO_COST)
        self.assertEqual([trade_key(t) for t in a.trades], [trade_key(t) for t in b.trades])
        self.assertEqual(a.equity_r, b.equity_r)


if __name__ == "__main__":
    unittest.main()
