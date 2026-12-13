"""Hand-checked metric values. If these change, the numbers are wrong."""

from __future__ import annotations

import math
import unittest

from lyxnyx_lab import metrics


class TestCoreMetrics(unittest.TestCase):
    def test_known_values(self):
        r = [1.0, -1.0, 2.0, -1.0, 2.5]
        self.assertAlmostEqual(metrics.expectancy_r(r), 0.7, places=12)
        self.assertAlmostEqual(metrics.win_rate(r), 0.6, places=12)
        self.assertAlmostEqual(metrics.profit_factor(r), 5.5 / 2.0, places=12)
        self.assertAlmostEqual(metrics.max_drawdown_r(r), 1.0, places=12)
        self.assertEqual(metrics.max_losing_streak(r), 1)
        self.assertAlmostEqual(sum(r), 3.5, places=12)

    def test_empty_inputs_return_none(self):
        for fn in (
            metrics.expectancy_r,
            metrics.win_rate,
            metrics.profit_factor,
            metrics.max_drawdown_r,
        ):
            self.assertIsNone(fn([]))

    def test_all_wins_have_infinite_profit_factor(self):
        self.assertEqual(metrics.profit_factor([1.0, 2.0]), math.inf)

    def test_drawdown_uses_peak_not_start(self):
        # +3 then -2 leaves the peak at 3, so drawdown is 2, not 0.
        self.assertAlmostEqual(metrics.max_drawdown_r([3.0, -2.0, 1.0]), 2.0, places=12)
        self.assertAlmostEqual(metrics.max_drawdown_r([-2.0, 3.0]), 2.0, places=12)

    def test_losing_streak(self):
        self.assertEqual(metrics.max_losing_streak([-1, -1, 2, -1, -1, -1, 3]), 3)

    def test_sharpe(self):
        self.assertIsNone(metrics.sharpe([1.0]))
        self.assertAlmostEqual(metrics.sharpe([1.0, -1.0]), 0.0, places=12)
        base = metrics.sharpe([1.0, 2.0, 3.0])
        annual = metrics.sharpe([1.0, 2.0, 3.0], periods_per_year=252)
        self.assertAlmostEqual(annual, base * math.sqrt(252), places=12)


class TestNormalQuantiles(unittest.TestCase):
    def test_known_quantiles(self):
        self.assertAlmostEqual(metrics._norm_ppf(0.975), 1.959964, places=4)
        self.assertAlmostEqual(metrics._norm_ppf(0.5), 0.0, places=6)
        self.assertAlmostEqual(metrics._norm_ppf(0.01), -2.326348, places=4)

    def test_rejects_out_of_range(self):
        for p in (0.0, 1.0, -0.1, 1.1):
            with self.assertRaises(ValueError):
                metrics._norm_ppf(p)


class TestDeflatedSharpe(unittest.TestCase):
    def test_none_for_tiny_samples(self):
        self.assertIsNone(metrics.deflated_sharpe(None, 1, 100))
        self.assertIsNone(metrics.deflated_sharpe(1.0, 1, 2))

    def test_probability_between_zero_and_one(self):
        value = metrics.deflated_sharpe(0.4, n_trials=1, n_observations=200)
        self.assertIsNotNone(value)
        self.assertGreater(value, 0.0)
        self.assertLess(value, 1.0)

    def test_more_trials_lower_the_score(self):
        one = metrics.deflated_sharpe(0.3, n_trials=1, n_observations=300)
        many = metrics.deflated_sharpe(0.3, n_trials=50, n_observations=300)
        self.assertGreater(one, many)

    def test_higher_sharpe_scores_higher(self):
        low = metrics.deflated_sharpe(0.1, n_trials=5, n_observations=300)
        high = metrics.deflated_sharpe(0.5, n_trials=5, n_observations=300)
        self.assertGreater(high, low)


class TestSummary(unittest.TestCase):
    def test_small_sample_is_not_a_verdict(self):
        summary = metrics.summarise([2.0, -1.0, 1.5] * 5)
        self.assertEqual(summary.trades, 15)
        self.assertIn("ยังสรุปไม่ได้", summary.verdict)

    def test_thirty_winning_trades_pass_the_first_gate(self):
        summary = metrics.summarise([2.0, -1.0] * 15)
        self.assertEqual(summary.trades, 30)
        self.assertIn("ผ่านเกณฑ์ขั้นต้น", summary.verdict)

    def test_losing_system_does_not_pass(self):
        summary = metrics.summarise([1.0, -1.5] * 15)
        self.assertIn("ยังไม่ผ่าน", summary.verdict)

    def test_dict_keys_are_stable(self):
        keys = set(metrics.summarise([1.0, -1.0] * 15).as_dict())
        self.assertEqual(
            keys,
            {
                "trades", "wins", "losses", "win_rate", "expectancy_r", "profit_factor",
                "total_r", "max_drawdown_r", "max_losing_streak", "sharpe",
                "deflated_sharpe", "verdict",
            },
        )


if __name__ == "__main__":
    unittest.main()
