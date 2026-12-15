"""Walk-forward splits: contiguous, purged, embargoed, never overlapping."""

from __future__ import annotations

import itertools
import unittest

from fixtures import make_bars

from lyxnyx_lab.strategies import EmaCrossStrategy
from lyxnyx_lab.walkforward import Split, all_r, purged_splits, walk_forward


class TestSplits(unittest.TestCase):
    def test_contiguous_test_blocks_cover_the_tail(self):
        splits = purged_splits(300, n_folds=4, label_horizon=1, embargo=2)
        self.assertEqual(len(splits), 4)
        tests = [(s.test_start, s.test_end) for s in splits]
        self.assertEqual(tests, [(60, 120), (120, 180), (180, 240), (240, 300)])
        for earlier, later in itertools.pairwise(splits):
            self.assertEqual(earlier.test_end, later.test_start)

    def test_train_window_is_purged_and_embargoed(self):
        splits = purged_splits(300, n_folds=4, label_horizon=5, embargo=3)
        for split in splits:
            self.assertLessEqual(split.train_end, split.test_start - 5 - 3)
            self.assertEqual(split.train_start, 0)

    def test_all_windows_are_non_empty(self):
        for split in purged_splits(200, n_folds=3, label_horizon=1, embargo=1, min_train=10):
            self.assertGreater(split.train_end - split.train_start, 0)
            self.assertGreater(split.test_end - split.test_start, 0)

    def test_too_few_samples_returns_nothing(self):
        self.assertEqual(purged_splits(40, n_folds=4, min_train=40), [])

    def test_rejects_impossible_split(self):
        with self.assertRaises(ValueError):
            Split(train_start=0, train_end=100, test_start=50, test_end=60)
        with self.assertRaises(ValueError):
            Split(train_start=-1, train_end=10, test_start=10, test_end=20)

    def test_rejects_bad_arguments(self):
        with self.assertRaises(ValueError):
            purged_splits(100, n_folds=0)
        with self.assertRaises(ValueError):
            purged_splits(100, n_folds=4, embargo=-1)


class TestWalkForward(unittest.TestCase):
    def test_factory_receives_only_training_bars(self):
        bars = make_bars(400, seed=6)
        seen: list[int] = []

        def factory(train):
            seen.append(len(train))
            return EmaCrossStrategy(fast=6, slow=18)

        folds = walk_forward(factory, bars, n_folds=3, label_horizon=2, embargo=1)
        expected = [f.split.train_end - f.split.train_start for f in folds]
        self.assertEqual(seen, expected)
        self.assertTrue(all(length < len(bars) for length in seen))

    def test_each_fold_tests_on_its_own_block(self):
        bars = make_bars(300, seed=7)
        folds = walk_forward(lambda train: EmaCrossStrategy(fast=5, slow=15), bars, n_folds=3)
        self.assertEqual(len(folds), 3)
        for fold in folds:
            block = bars[fold.split.test_start : fold.split.test_end]
            for trade in fold.result.trades:
                self.assertGreaterEqual(trade.entry_index, 0)
                self.assertLess(trade.exit_index, len(block))

    def test_aggregation_keeps_every_trade(self):
        bars = make_bars(360, seed=8)
        folds = walk_forward(lambda train: EmaCrossStrategy(fast=5, slow=15), bars, n_folds=3)
        total = sum(len(fold.result.trades) for fold in folds)
        self.assertEqual(total, len(all_r(folds)))


if __name__ == "__main__":
    unittest.main()
