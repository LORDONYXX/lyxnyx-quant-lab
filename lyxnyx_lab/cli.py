"""Command line entry point.

Examples
--------
    python -m lyxnyx_lab.cli --demo
    python -m lyxnyx_lab.cli --demo --walk-forward
    python -m lyxnyx_lab.cli --symbol BTCUSDT --interval 1d --limit 500
    python -m lyxnyx_lab.cli --csv data/BTCUSDT-1d.csv --json

Every output states where the data came from (DEMO / LIVE / MANUAL) so a
synthetic run can never be mistaken for a real result.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone

from .backtest import Costs, run_backtest
from .data import Bar, DataUnavailable, load_csv
from .metrics import summarise
from .strategies import EmaCrossStrategy
from .walkforward import all_r, walk_forward


def synthetic_bars(n: int = 500, seed: int = 7, start: float = 100.0) -> list[Bar]:
    """Deterministic random walk. Same seed → same bars, on every machine."""
    rng = random.Random(seed)
    price = start
    bars: list[Bar] = []
    t0 = 1_700_000_000_000
    for i in range(n):
        open_ = price
        close = open_ * (1.0 + 0.0002 + rng.gauss(0.0, 0.012))
        high = max(open_, close) * (1.0 + abs(rng.gauss(0.0, 0.004)))
        low = min(open_, close) * (1.0 - abs(rng.gauss(0.0, 0.004)))
        bars.append(
            Bar(
                ts=t0 + i * 86_400_000,
                open=round(open_, 4),
                high=round(high, 4),
                low=round(low, 4),
                close=round(close, 4),
                volume=round(abs(rng.gauss(1000.0, 200.0)), 2),
            )
        )
        price = close
    return bars


def _fmt(value: float | None, digits: int = 3) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def _load(args: argparse.Namespace) -> tuple[list[Bar], str]:
    if args.csv:
        return load_csv(args.csv), f"MANUAL csv={args.csv}"
    if args.symbol:
        from .data import fetch_with_fallback

        bars, market = fetch_with_fallback(
            args.symbol, interval=args.interval, limit=args.limit
        )
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
        return bars, f"LIVE binance-{market} {stamp}"
    return synthetic_bars(args.demo_bars, seed=args.seed), "DEMO synthetic random walk"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lyxnyx_lab.cli",
        description="Run the reference EMA-cross strategy through the engine.",
    )
    parser.add_argument("--symbol", help="Binance symbol, e.g. BTCUSDT")
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--csv", help="load bars from a CSV written by save_csv")
    parser.add_argument("--demo", action="store_true", help="force the synthetic dataset")
    parser.add_argument("--demo-bars", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--fast", type=int, default=10)
    parser.add_argument("--slow", type=int, default=30)
    parser.add_argument("--sl-atr", type=float, default=1.5)
    parser.add_argument("--tp-r", type=float, default=2.0)
    parser.add_argument("--max-bars", type=int, default=20)
    parser.add_argument("--commission-bps", type=float, default=4.0)
    parser.add_argument("--slippage-bps", type=float, default=1.0)
    parser.add_argument("--walk-forward", action="store_true")
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--label-horizon", type=int, default=1)
    parser.add_argument("--embargo", type=int, default=0)
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        bars, source = _load(args)
    except DataUnavailable as exc:
        print(f"data unavailable: {exc}", file=sys.stderr)
        return 1

    costs = Costs(commission_bps=args.commission_bps, slippage_bps=args.slippage_bps)
    strategy = EmaCrossStrategy(fast=args.fast, slow=args.slow)
    result = run_backtest(
        strategy,
        bars,
        sl_atr=args.sl_atr,
        tp_r=args.tp_r,
        max_bars=args.max_bars,
        costs=costs,
    )
    summary = summarise([t.r_multiple for t in result.trades], n_trials=1)

    payload: dict = {
        "source": source,
        "bars": len(bars),
        "strategy": f"ema-cross {args.fast}/{args.slow}",
        "params": result.params,
        "summary": summary.as_dict(),
    }

    if args.walk_forward:
        folds = walk_forward(
            lambda train: EmaCrossStrategy(fast=args.fast, slow=args.slow),
            bars,
            n_folds=args.folds,
            label_horizon=args.label_horizon,
            embargo=args.embargo,
            backtest_kwargs={
                "sl_atr": args.sl_atr,
                "tp_r": args.tp_r,
                "max_bars": args.max_bars,
                "costs": costs,
            },
        )
        payload["walk_forward"] = [
            {
                "split": fold.split.as_dict(),
                "trades": len(fold.result.trades),
                "total_r": fold.result.total_r,
            }
            for fold in folds
        ]
        payload["walk_forward_total_r"] = sum(
            fold.result.total_r for fold in folds
        )
        payload["walk_forward_all_trades"] = len(all_r(folds))

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(f"source      {source}")
    print(f"bars        {len(bars)}")
    print(f"strategy    {payload['strategy']}  SL {args.sl_atr}xATR  TP {args.tp_r}R  max {args.max_bars} bars")
    print(f"trades      {summary.trades}")
    print(f"win rate    {_fmt(summary.win_rate * 100 if summary.win_rate is not None else None, 1)}%")
    print(f"expectancy  {_fmt(summary.expectancy_r)} R")
    print(f"profit      {_fmt(summary.profit_factor, 2)}x")
    print(f"total       {_fmt(summary.total_r)} R")
    print(f"max DD      {_fmt(summary.max_drawdown_r)} R")
    print(f"losing run  {summary.max_losing_streak}")
    print(f"sharpe      {_fmt(summary.sharpe, 3)} (per trade)")
    print(f"DSR         {_fmt(summary.deflated_sharpe, 3)}")
    print(f"verdict     {summary.verdict}")

    if args.walk_forward:
        print("\nwalk-forward (purged)")
        for row in payload["walk_forward"]:
            print(
                f"  train {row['split']['train'][0]:>4}-{row['split']['train'][1]:<4} "
                f"test {row['split']['test'][0]:>4}-{row['split']['test'][1]:<4} "
                f"trades {row['trades']:>3}  total {row['total_r']:+.2f} R"
            )
        print(f"  combined {payload['walk_forward_all_trades']} trades  {payload['walk_forward_total_r']:+.2f} R")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
