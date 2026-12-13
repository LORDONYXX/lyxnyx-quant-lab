"""LYXNYX quant lab — a small, dependency-free research kit."""

from .backtest import BacktestResult, Costs, Trade, run_backtest
from .data import Bar, DataUnavailable, load_csv, save_csv
from .metrics import Summary, summarise
from .walkforward import FoldResult, Split, purged_splits, walk_forward

__all__ = [
    "BacktestResult",
    "Bar",
    "Costs",
    "DataUnavailable",
    "FoldResult",
    "Split",
    "Summary",
    "Trade",
    "load_csv",
    "purged_splits",
    "run_backtest",
    "save_csv",
    "summarise",
    "walk_forward",
]

__version__ = "1.0.0"
