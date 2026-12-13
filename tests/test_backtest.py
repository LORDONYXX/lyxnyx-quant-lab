"""Engine mechanics: fills, stop-before-target, costs, short side, exits."""

from __future__ import annotations

import unittest

from lyxnyx_lab.backtest import Costs, run_backtest
from lyxnyx_lab.data import Bar
from lyxnyx_lab.strategies import AlwaysLongStrategy

from fixtures import flat_bars, replace_bar

NO_COST = Costs(commission_bps=0.0, slippage_bps=0.0)


class AlwaysShort:
    def signal(self, bars):
        return -1


def first_trade(result):
    if not result.trades:
        raise AssertionError("expected at least one trade")
    return result.trades[0]


class TestStopAndTarget(unittest.TestCase):
    def test_stop_wins_when_the_same_bar_touches_both(self):
        # Warm-up bars have high-low = 2, so ATR = 2, stop distance = 3 at 1.5x.
        bars = flat_bars(20)
        bars = replace_bar(bars, 16, high=110.0, low=90.0)
        result = run_backtest(AlwaysLongStrategy(), bars, max_bars=5, costs=NO_COST)
        trade = first_trade(result)
        self.assertEqual(trade.reason, "stop")
        self.assertAlmostEqual(trade.r_multiple, -1.0, places=9)
        self.assertEqual((trade.entry_index, trade.exit_index), (16, 16))

    def test_target_pays_two_r_without_costs(self):
        bars = flat_bars(20)
        bars = replace_bar(bars, 16, high=106.5, low=99.0)
        trade = first_trade(run_backtest(AlwaysLongStrategy(), bars, max_bars=5, costs=NO_COST))
        self.assertEqual(trade.reason, "target")
        self.assertAlmostEqual(trade.r_multiple, 2.0, places=9)

    def test_gap_through_stop_fills_at_the_open(self):
        bars = flat_bars(22)
        bars[17] = Bar(ts=bars[17].ts, open=94.0, high=95.0, low=93.0, close=93.5, volume=1.0)
        trade = first_trade(run_backtest(AlwaysLongStrategy(), bars, max_bars=5, costs=NO_COST))
        self.assertEqual(trade.reason, "stop-gap")
        self.assertAlmostEqual(trade.exit_price, 94.0, places=9)
        self.assertLess(trade.r_multiple, -1.0)

    def test_timeout_exits_at_the_close(self):
        bars = flat_bars(30)
        result = run_backtest(AlwaysLongStrategy(), bars, max_bars=3, costs=NO_COST)
        trade = first_trade(result)
        self.assertEqual(trade.reason, "timeout")
        self.assertEqual(trade.exit_index, trade.entry_index + 3)

    def test_short_side_mirrors_the_long_side(self):
        bars = flat_bars(20)
        bars = replace_bar(bars, 16, high=101.0, low=93.0)
        trade = first_trade(run_backtest(AlwaysShort(), bars, max_bars=5, costs=NO_COST))
        self.assertEqual(trade.side, -1)
        self.assertEqual(trade.reason, "target")
        self.assertAlmostEqual(trade.r_multiple, 2.0, places=9)


class TestCosts(unittest.TestCase):
    def test_costs_reduce_r_and_never_increase_it(self):
        bars = flat_bars(20)
        bars = replace_bar(bars, 16, high=106.5, low=99.0)
        free = first_trade(run_backtest(AlwaysLongStrategy(), bars, max_bars=5, costs=NO_COST))
        paid = first_trade(
            run_backtest(
                AlwaysLongStrategy(),
                bars,
                max_bars=5,
                costs=Costs(commission_bps=10.0, slippage_bps=5.0),
            )
        )
        self.assertLess(paid.r_multiple, free.r_multiple)
        self.assertGreater(paid.r_multiple, 1.5)

    def test_risk_per_unit_matches_stop_distance(self):
        bars = flat_bars(20)
        trade = first_trade(run_backtest(AlwaysLongStrategy(), bars, max_bars=5, costs=NO_COST))
        self.assertAlmostEqual(trade.risk_per_unit, abs(trade.entry_price - trade.stop_price), places=9)


class TestValidation(unittest.TestCase):
    def test_rejects_too_few_bars(self):
        with self.assertRaises(ValueError):
            run_backtest(AlwaysLongStrategy(), flat_bars(2))

    def test_rejects_bad_parameters(self):
        for kwargs in ({"sl_atr": 0}, {"tp_r": 0}, {"max_bars": 0}):
            with self.assertRaises(ValueError):
                run_backtest(AlwaysLongStrategy(), flat_bars(40), **kwargs)


if __name__ == "__main__":
    unittest.main()
