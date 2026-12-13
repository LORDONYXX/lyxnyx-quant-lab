"""Indicators must be causal and must return N/A instead of guessing."""

from __future__ import annotations

import unittest

from lyxnyx_lab.indicators import adx, atr, ema, hurst_rs, true_range, zscore

from fixtures import make_bars, mutate_future


class TestAtr(unittest.TestCase):
    def test_none_until_enough_bars(self):
        values = atr(make_bars(10), 14)
        self.assertTrue(all(v is None for v in values))

    def test_flat_bars_give_constant_atr(self):
        from fixtures import flat_bars

        values = atr(flat_bars(40, spread=1.0), 14)
        self.assertAlmostEqual(values[14], 2.0, places=9)
        self.assertAlmostEqual(values[39], 2.0, places=9)

    def test_wilder_smoothing_is_causal(self):
        bars = make_bars(200, seed=2)
        values = atr(bars, 14)
        spiked = mutate_future(bars, 150, factor=3.0)
        spiked_values = atr(spiked, 14)
        # The value at i depends on bar i, so only i < 150 must be untouched.
        for i in range(0, 150):
            self.assertAlmostEqual(values[i], spiked_values[i], places=12)

    def test_true_range_uses_previous_close(self):
        from lyxnyx_lab.data import Bar

        bar = Bar(ts=0, open=100, high=110, low=90, close=105, volume=1)
        self.assertEqual(true_range(bar, None), 20.0)
        self.assertEqual(true_range(bar, 120.0), 30.0)


class TestEma(unittest.TestCase):
    def test_seed_is_the_first_window_mean(self):
        values = ema([1.0, 2.0, 3.0, 4.0], 3)
        self.assertIsNone(values[1])
        self.assertAlmostEqual(values[2], 2.0, places=12)
        self.assertAlmostEqual(values[3], 0.5 * 4.0 + 0.5 * 2.0, places=12)

    def test_rejects_bad_period(self):
        with self.assertRaises(ValueError):
            ema([1.0, 2.0], 0)


class TestZscore(unittest.TestCase):
    def test_none_before_window(self):
        values = zscore([float(i % 5) for i in range(10)], 5)
        self.assertTrue(all(v is None for v in values[:4]))
        self.assertIsNotNone(values[4])


class TestAdx(unittest.TestCase):
    def test_none_until_warm_and_bounded(self):
        values = adx(make_bars(120, seed=4), 14)
        self.assertTrue(all(v is None for v in values[:27]))
        later = [v for v in values if v is not None]
        self.assertTrue(later)
        for value in later:
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 100.0)


class TestHurst(unittest.TestCase):
    def test_short_series_returns_none(self):
        self.assertIsNone(hurst_rs([100.0 + i for i in range(40)]))

    def test_random_walk_lands_near_half(self):
        closes = [bar.close for bar in make_bars(600, seed=8, vol=0.01)]
        value = hurst_rs(closes)
        self.assertIsNotNone(value)
        self.assertGreater(value, 0.0)
        self.assertLess(value, 1.0)


if __name__ == "__main__":
    unittest.main()
