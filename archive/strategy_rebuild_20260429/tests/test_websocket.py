# -*- coding: utf-8 -*-
"""Tests for DataFetcher WebSocket functionality (no real WS connection)."""

import pytest
import json

pytestmark = pytest.mark.unit
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from live_trading.core.config import BotConfig
from live_trading.core.data_fetcher import DataFetcher


@pytest.fixture
def config():
    return BotConfig(
        symbol="SOL/USDT",
        timeframe="15m",
        ws_url="wss://fstream.binance.com/ws",
    )


@pytest.fixture
def fetcher(config):
    exchange = MagicMock()
    exchange.fetch_ohlcv = MagicMock(return_value=[])
    return DataFetcher(exchange, config)


# ============================================================
# Stream name construction
# ============================================================


class TestStreamName:
    """_build_stream_name constructs correct Binance WS stream."""

    def test_sol_usdt_15m(self, fetcher):
        stream = fetcher._build_stream_name()
        assert "solusdt" in stream.lower()
        assert "15m" in stream.lower()
        assert "kline" in stream.lower()

    def test_btc_usdt_1h(self):
        cfg = BotConfig(symbol="BTC/USDT", timeframe="1h")
        f = DataFetcher(MagicMock(), cfg)
        stream = f._build_stream_name()
        assert "btcusdt" in stream.lower()
        assert "1h" in stream.lower()

    def test_linear_symbol_suffix_is_stripped(self):
        cfg = BotConfig(symbol="SOL/USDT:USDT", timeframe="15m")
        f = DataFetcher(MagicMock(), cfg)
        stream = f._build_stream_name()
        assert stream == "solusdt@kline_15m"


# ============================================================
# WebSocket URL construction
# ============================================================


class TestWSUrl:
    """_build_ws_url handles various base URL formats."""

    def test_ws_base_url(self, fetcher):
        url = fetcher._build_ws_url()
        assert url.startswith("wss://")
        assert "solusdt" in url.lower()

    def test_stream_base_url(self):
        cfg = BotConfig(
            symbol="ETH/USDT",
            ws_url="wss://fstream.binance.com/stream",
        )
        f = DataFetcher(MagicMock(), cfg)
        url = f._build_ws_url()
        assert "streams=" in url

    def test_ws_suffix_url(self):
        cfg = BotConfig(
            symbol="SOL/USDT",
            ws_url="wss://fstream.binance.com/ws",
            market_context_enabled=False,
        )
        f = DataFetcher(MagicMock(), cfg)
        url = f._build_ws_url()
        assert "/ws/" in url

    def test_ws_url_strips_linear_suffix(self):
        cfg = BotConfig(
            symbol="BTC/USDT:USDT",
            timeframe="1h",
            ws_url="wss://fstream.binance.com/ws",
            market_context_enabled=False,
        )
        f = DataFetcher(MagicMock(), cfg)
        url = f._build_ws_url()
        assert url == "wss://fstream.binance.com/ws/btcusdt@kline_1h"

    def test_market_context_uses_combined_streams(self):
        cfg = BotConfig(
            symbol="SOL/USDT",
            timeframe="15m",
            ws_url="wss://fstream.binance.com/ws",
            market_context_enabled=True,
            market_context_depth_levels=5,
            market_context_depth_interval_ms=100,
        )
        f = DataFetcher(MagicMock(), cfg)
        url = f._build_ws_url()
        assert url.startswith("wss://fstream.binance.com/stream?streams=")
        assert "solusdt@kline_15m" in url
        assert "solusdt@aggTrade" in url
        assert "solusdt@depth5@100ms" in url


# ============================================================
# WS message handling
# ============================================================


class TestHandleWSMessage:
    """_handle_ws_message parses Binance kline payloads."""

    def _make_kline_msg(self, ts_ms: int = 1700000000000) -> str:
        return json.dumps(
            {
                "data": {
                    "k": {
                        "t": ts_ms,
                        "o": "100.0",
                        "h": "101.0",
                        "l": "99.0",
                        "c": "100.5",
                        "v": "1000.0",
                    }
                }
            }
        )

    def test_valid_message_creates_candle(self, fetcher):
        msg = self._make_kline_msg()
        fetcher._handle_ws_message(msg)
        assert fetcher.candles is not None
        assert len(fetcher.candles) == 1
        assert fetcher.candles.iloc[0]["close"] == 100.5

    def test_updates_existing_candle(self, fetcher):
        ts = 1700000000000
        fetcher._handle_ws_message(self._make_kline_msg(ts))
        # Same timestamp, different close
        msg = json.dumps(
            {
                "data": {
                    "k": {
                        "t": ts,
                        "o": "100.0",
                        "h": "102.0",
                        "l": "98.0",
                        "c": "101.5",
                        "v": "2000.0",
                    }
                }
            }
        )
        fetcher._handle_ws_message(msg)
        assert len(fetcher.candles) == 1
        assert fetcher.candles.iloc[0]["close"] == 101.5

    def test_invalid_json_ignored(self, fetcher):
        fetcher._handle_ws_message("not json")
        assert fetcher.candles is None

    def test_missing_kline_key_ignored(self, fetcher):
        fetcher._handle_ws_message(json.dumps({"data": {"x": "no kline"}}))
        assert fetcher.candles is None

    def test_multiple_candles_sorted(self, fetcher):
        fetcher._handle_ws_message(self._make_kline_msg(1700000060000))
        fetcher._handle_ws_message(self._make_kline_msg(1700000000000))
        assert len(fetcher.candles) == 2
        # Should be sorted by timestamp
        assert fetcher.candles.index[0] < fetcher.candles.index[1]

    def test_ws_update_preserves_existing_taker_buy_volume(self, fetcher):
        ts = pd.Timestamp("2026-03-03 04:15:00")
        fetcher.candles = pd.DataFrame(
            {
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [100.5],
                "volume": [1000.0],
                "taker_buy_volume": [620.0],
            },
            index=[ts],
        )

        msg = json.dumps(
            {
                "data": {
                    "k": {
                        "t": int(ts.timestamp() * 1000),
                        "o": "100.0",
                        "h": "101.2",
                        "l": "98.8",
                        "c": "100.2",
                        "v": "1200.0",
                    }
                }
            }
        )
        fetcher._handle_ws_message(msg)
        assert fetcher.candles.loc[ts, "taker_buy_volume"] == 620.0

    def test_ws_message_uses_taker_buy_volume_when_present(self, fetcher):
        ts = 1700000000000
        msg = json.dumps(
            {
                "data": {
                    "k": {
                        "t": ts,
                        "o": "100.0",
                        "h": "101.0",
                        "l": "99.0",
                        "c": "100.5",
                        "v": "1000.0",
                        "V": "555.5",
                    }
                }
            }
        )
        fetcher._handle_ws_message(msg)
        assert "taker_buy_volume" in fetcher.candles.columns
        assert fetcher.candles.iloc[0]["taker_buy_volume"] == pytest.approx(555.5)

    def test_agg_trade_message_updates_market_context(self, fetcher):
        msg = json.dumps(
            {
                "stream": "solusdt@aggTrade",
                "data": {"e": "aggTrade", "p": "100", "q": "2", "m": False},
            }
        )
        fetcher._handle_ws_message(msg)
        snap = fetcher.get_market_context()
        assert snap.last_price == 100.0
        assert snap.delta_1m == pytest.approx(2.0)

    def test_depth_message_updates_market_context(self, fetcher):
        msg = json.dumps(
            {
                "stream": "solusdt@depth5@100ms",
                "data": {
                    "bids": [["99.9", "10"]],
                    "asks": [["100.1", "5"]],
                },
            }
        )
        fetcher._handle_ws_message(msg)
        snap = fetcher.get_market_context()
        assert snap.order_book_imbalance == pytest.approx(1 / 3)
        assert snap.spread_bps == pytest.approx(20.0)


# ============================================================
# Recent data check
# ============================================================


class TestRecentWSData:
    """has_recent_ws_data checks freshness of WS data."""

    def test_no_data_returns_false(self, fetcher):
        assert not fetcher.has_recent_ws_data()

    def test_fresh_data_returns_true(self, fetcher):
        fetcher._last_ws_event = datetime.now(timezone.utc)
        assert fetcher.has_recent_ws_data(max_age_seconds=60)

    def test_stale_data_returns_false(self, fetcher):
        fetcher._last_ws_event = datetime.now(timezone.utc) - timedelta(seconds=120)
        assert not fetcher.has_recent_ws_data(max_age_seconds=60)


# ============================================================
# Max candle limit
# ============================================================


class TestMaxCandles:
    """DataFetcher trims candles to MAX_KEEP_CANDLES."""

    def test_candles_trimmed(self, fetcher):
        # Set a small limit for testing
        fetcher.MAX_KEEP_CANDLES = 5
        for i in range(10):
            ts = 1700000000000 + (i * 60000)
            msg = json.dumps(
                {
                    "data": {
                        "k": {
                            "t": ts,
                            "o": "100.0",
                            "h": "101.0",
                            "l": "99.0",
                            "c": str(100.0 + i),
                            "v": "100.0",
                        }
                    }
                }
            )
            fetcher._handle_ws_message(msg)
        assert len(fetcher.candles) == 5
