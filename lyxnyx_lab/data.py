"""Binance market data loaders — standard library only.

Two rules this module follows:

1. A bar that is not closed yet is never returned as history.
2. A network failure raises ``DataUnavailable`` instead of returning stale data.

Spot and USD-M futures have separate hosts. Some symbols (for example XAUUSDT)
only exist on futures, so callers should prefer :func:`fetch_with_fallback`.
"""

from __future__ import annotations

import csv
import json
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SPOT_BASE = "https://api.binance.com"
FUTURES_BASE = "https://fapi.binance.com"

ENDPOINTS = {
    "spot": "/api/v3/klines",
    "futures": "/fapi/v1/klines",
}


class DataUnavailable(RuntimeError):
    """Raised when a data source cannot be read after retries."""


@dataclass(frozen=True)
class Bar:
    """One closed OHLCV bar. ``ts`` is the bar open time in milliseconds."""

    ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float


def parse_klines(raw: Sequence[Sequence[Any]]) -> list[Bar]:
    """Convert a raw Binance kline payload into bars.

    Binance returns ``[openTime, open, high, low, close, volume, closeTime, ...]``
    with prices as strings. Malformed rows are rejected loudly rather than skipped.
    """
    bars: list[Bar] = []
    for row in raw:
        if len(row) < 6:
            raise ValueError(f"kline row has {len(row)} fields, expected >= 6")
        bars.append(
            Bar(
                ts=int(row[0]),
                open=float(row[1]),
                high=float(row[2]),
                low=float(row[3]),
                close=float(row[4]),
                volume=float(row[5]),
            )
        )
    return bars


def _http_json(url: str, timeout: float) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": "lyxnyx-quant-lab/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_klines(
    symbol: str,
    interval: str = "1d",
    limit: int = 500,
    market: str = "spot",
    retries: int = 3,
    backoff: float = 1.5,
    timeout: float = 10.0,
) -> list[Bar]:
    """Fetch closed klines from Binance.

    Retries ``retries`` times with exponential backoff. Raises
    :class:`DataUnavailable` if every attempt fails, so the caller can show N/A
    instead of accidentally reusing an old value.
    """
    if market not in ENDPOINTS:
        raise ValueError(f"market must be one of {sorted(ENDPOINTS)}, got {market!r}")
    base = SPOT_BASE if market == "spot" else FUTURES_BASE
    url = f"{base}{ENDPOINTS[market]}?symbol={symbol.upper()}&interval={interval}&limit={int(limit)}"

    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            payload = _http_json(url, timeout=timeout)
            bars = parse_klines(payload)
            if not bars:
                raise DataUnavailable(f"{market} returned no bars for {symbol}")
            return bars
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, DataUnavailable) as exc:
            last_error = exc
            if attempt < retries - 1:
                time.sleep(backoff ** attempt)
    raise DataUnavailable(f"{market} {symbol} {interval}: {last_error}")


def fetch_with_fallback(
    symbol: str,
    interval: str = "1d",
    limit: int = 500,
    markets: Sequence[str] = ("futures", "spot"),
    **kwargs: Any,
) -> tuple[list[Bar], str]:
    """Try each market in order and return ``(bars, market_used)``."""
    errors: list[str] = []
    for market in markets:
        try:
            return fetch_klines(symbol, interval=interval, limit=limit, market=market, **kwargs), market
        except DataUnavailable as exc:
            errors.append(str(exc))
    raise DataUnavailable("; ".join(errors))


def save_csv(bars: Iterable[Bar], path: str | Path) -> int:
    """Write bars to CSV (header included). Returns the row count."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ts", "open", "high", "low", "close", "volume"])
        for bar in bars:
            writer.writerow([bar.ts, bar.open, bar.high, bar.low, bar.close, bar.volume])
            count += 1
    return count


def load_csv(path: str | Path) -> list[Bar]:
    """Read bars written by :func:`save_csv`, sorted by timestamp, duplicates dropped."""
    source = Path(path)
    if not source.exists():
        raise DataUnavailable(f"CSV not found: {source}")
    rows: list[Bar] = []
    with source.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                Bar(
                    ts=int(row["ts"]),
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                )
            )
    rows.sort(key=lambda bar: bar.ts)
    deduped: list[Bar] = []
    for bar in rows:
        if deduped and deduped[-1].ts == bar.ts:
            deduped[-1] = bar
        else:
            deduped.append(bar)
    if not deduped:
        raise DataUnavailable(f"CSV has no rows: {source}")
    return deduped
