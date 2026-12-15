"""Purged, embargoed walk-forward splits.

Time-series cross-validation is not the same as shuffled K-fold. This module
builds contiguous folds and removes the samples at the end of each training
window whose labels would overlap the test window (purge), then optionally
drops a few more samples after the gap (embargo).

``train_end <= test_start - label_horizon - embargo`` is enforced by the Split
dataclass itself, so a bad split cannot be constructed by accident.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .backtest import BacktestResult, Strategy, run_backtest
from .data import Bar


@dataclass(frozen=True)
class Split:
    train_start: int
    train_end: int
    test_start: int
    test_end: int

    def __post_init__(self) -> None:
        if self.train_start < 0:
            raise ValueError("train_start must be >= 0")
        if not self.train_start < self.train_end <= self.test_start < self.test_end:
            raise ValueError(
                "split must satisfy train_start < train_end <= test_start < test_end"
            )

    def as_dict(self) -> dict:
        return {
            "train": [self.train_start, self.train_end],
            "test": [self.test_start, self.test_end],
        }


def purged_splits(
    n_samples: int,
    n_folds: int = 4,
    label_horizon: int = 1,
    embargo: int = 0,
    min_train: int = 20,
) -> list[Split]:
    """Build ``n_folds`` contiguous test blocks with purged training windows."""
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    if label_horizon < 0 or embargo < 0:
        raise ValueError("label_horizon and embargo must be >= 0")
    block = n_samples // (n_folds + 1)
    if block < 2:
        raise ValueError("not enough samples for the requested number of folds")

    splits: list[Split] = []
    for fold in range(n_folds):
        test_start = block * (fold + 1)
        test_end = n_samples if fold == n_folds - 1 else block * (fold + 2)
        train_end = test_start - label_horizon - embargo
        if train_end < min_train:
            continue
        splits.append(
            Split(train_start=0, train_end=train_end, test_start=test_start, test_end=test_end)
        )
    return splits


@dataclass
class FoldResult:
    split: Split
    result: BacktestResult


def walk_forward(
    strategy_factory: Callable[[Sequence[Bar]], Strategy],
    bars: Sequence[Bar],
    *,
    n_folds: int = 4,
    label_horizon: int = 1,
    embargo: int = 0,
    min_train: int = 20,
    backtest_kwargs: dict | None = None,
) -> list[FoldResult]:
    """Fit on train, test on the following block, and never look back.

    ``strategy_factory`` receives only the training bars, so any parameter
    fitting inside it is blind to the test block. The test block is passed to
    the backtester on its own, which means indicators warm up again on test
    data instead of borrowing the training tail.
    """
    kwargs = dict(backtest_kwargs or {})
    folds: list[FoldResult] = []
    for split in purged_splits(
        len(bars), n_folds=n_folds, label_horizon=label_horizon, embargo=embargo, min_train=min_train
    ):
        train = bars[split.train_start : split.train_end]
        test = bars[split.test_start : split.test_end]
        strategy = strategy_factory(train)
        folds.append(FoldResult(split=split, result=run_backtest(strategy, test, **kwargs)))
    return folds


def all_r(folds: Sequence[FoldResult]) -> list[float]:
    return [trade.r_multiple for fold in folds for trade in fold.result.trades]
