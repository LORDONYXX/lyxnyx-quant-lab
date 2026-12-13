"""Data layer: parsing, CSV round trip, retry/fallback, refusal to be stale."""

from __future__ import annotations

import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from lyxnyx_lab import data
from lyxnyx_lab.data import Bar, DataUnavailable, fetch_with_fallback, load_csv, parse_klines, save_csv

SAMPLE = [
    [1_700_000_000_000, "100.0", "110.0", "90.0", "105.0", "12.5", 1_700_003_599_999, "0", 5, "0", "0", "0"],
    [1_700_003_600_000, "105.0", "107.0", "101.0", "102.5", "8.0", 1_700_007_199_999, "0", 3, "0", "0", "0"],
]


class TestParsing(unittest.TestCase):
    def test_parse_klines_converts_strings_to_floats(self):
        bars = parse_klines(SAMPLE)
        self.assertEqual(len(bars), 2)
        self.assertIsInstance(bars[0], Bar)
        self.assertEqual(bars[0].ts, 1_700_000_000_000)
        self.assertAlmostEqual(bars[0].high, 110.0)
        self.assertAlmostEqual(bars[1].close, 102.5)

    def test_short_row_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_klines([[1, "1", "2"]])


class TestCsv(unittest.TestCase):
    def test_round_trip(self):
        bars = parse_klines(SAMPLE)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "bars.csv"
            self.assertEqual(save_csv(bars, path), 2)
            loaded = load_csv(path)
        self.assertEqual([(b.ts, b.close) for b in loaded], [(b.ts, b.close) for b in bars])

    def test_load_sorts_and_dedupes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bars.csv"
            path.write_text(
                "ts,open,high,low,close,volume\n"
                "2000,2,3,1,2.5,1\n"
                "1000,1,2,0.5,1.5,1\n"
                "2000,2,4,1,3.5,1\n",
                encoding="utf-8",
            )
            loaded = load_csv(path)
        self.assertEqual([b.ts for b in loaded], [1000, 2000])
        self.assertAlmostEqual(loaded[1].close, 3.5)

    def test_missing_file_raises(self):
        with self.assertRaises(DataUnavailable):
            load_csv("does/not/exist.csv")


class TestNetwork(unittest.TestCase):
    def test_retries_then_raises_data_unavailable(self):
        with mock.patch.object(data, "_http_json", side_effect=urllib.error.URLError("down")) as mocked:
            with self.assertRaises(DataUnavailable):
                data.fetch_klines("BTCUSDT", retries=1)
        self.assertEqual(mocked.call_count, 1)

    def test_empty_payload_is_not_accepted(self):
        with mock.patch.object(data, "_http_json", return_value=[]):
            with self.assertRaises(DataUnavailable):
                data.fetch_klines("BTCUSDT", retries=1)

    def test_fallback_uses_futures_then_spot(self):
        calls: list[str] = []

        def fake(url, timeout):
            calls.append(url)
            if "fapi.binance.com" in url:
                raise urllib.error.HTTPError(url, 400, "bad symbol", None, None)
            return SAMPLE

        with mock.patch.object(data, "_http_json", side_effect=fake):
            bars, market = fetch_with_fallback("XAUUSDT", retries=1)

        self.assertEqual(market, "spot")
        self.assertEqual(len(bars), 2)
        self.assertIn("fapi.binance.com", calls[0])
        self.assertIn("api.binance.com", calls[1])

    def test_unknown_market_is_rejected(self):
        with self.assertRaises(ValueError):
            data.fetch_klines("BTCUSDT", market="margin")

    def test_url_contains_symbol_interval_limit(self):
        captured: list[str] = []

        def fake(url, timeout):
            captured.append(url)
            return SAMPLE

        with mock.patch.object(data, "_http_json", side_effect=fake):
            data.fetch_klines("btcusdt", interval="4h", limit=50, market="futures")
        self.assertIn("symbol=BTCUSDT", captured[0])
        self.assertIn("interval=4h", captured[0])
        self.assertIn("limit=50", captured[0])


if __name__ == "__main__":
    unittest.main()
