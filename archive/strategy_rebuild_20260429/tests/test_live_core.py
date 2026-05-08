# -*- coding: utf-8 -*-
"""
Unit tests for live trading bot core modules.
Tests: RiskEngine, DataFetcher (mock), Telegram, OrderExecutor, Position immutability,
       ExitEngine conditions.
"""

import pytest

pytestmark = pytest.mark.integration
import asyncio
from unittest.mock import MagicMock, patch, AsyncMock
from datetime import datetime, timedelta
from dataclasses import replace, FrozenInstanceError
from pathlib import Path
import pandas as pd

# Import core modules
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


# =========================================================================
# POSITION IMMUTABILITY
# =========================================================================
class TestPositionImmutability:
    """Verify Position is truly frozen."""

    def _make_position(self, **overrides):
        from live_trading.core.models import Position

        defaults = dict(
            side="buy",
            entry_price=100.0,
            size=1.0,
            stop_loss=95.0,
            take_profit=110.0,
            entry_time=datetime.now(),
        )
        defaults.update(overrides)
        return Position(**defaults)

    def test_position_is_frozen(self):
        pos = self._make_position()
        with pytest.raises(FrozenInstanceError):
            pos.stop_loss = 90.0

    def test_position_replace_creates_new(self):
        pos = self._make_position(stop_loss=95.0)
        new_pos = replace(pos, stop_loss=90.0)
        assert pos.stop_loss == 95.0  # original unchanged
        assert new_pos.stop_loss == 90.0
        assert pos is not new_pos

    def test_position_replace_preserves_other_fields(self):
        pos = self._make_position(side="buy", entry_price=100.0, breakeven_done=False)
        new_pos = replace(pos, breakeven_done=True)
        assert new_pos.side == "buy"
        assert new_pos.entry_price == 100.0
        assert new_pos.breakeven_done is True


# =========================================================================
# RISK ENGINE
# =========================================================================
class TestRiskEngine:
    """Test RiskEngine: ATH tracking, daily reset, PnL recording."""

    @pytest.fixture
    def risk_engine(self):
        from live_trading.core.risk_engine import RiskEngine
        from live_trading.core.config import BotConfig

        config = BotConfig()
        engine = RiskEngine(config, state_file=Path(".pytest_bot_state.json"))
        engine.highest_balance = 100.0
        engine._save_state = MagicMock()  # Don't write to disk
        return engine

    def test_reset_daily_preserves_ath(self, risk_engine):
        """CRITICAL: reset_daily must NOT reset highest_balance."""
        risk_engine.highest_balance = 150.0
        risk_engine.reset_daily(100.0)
        assert risk_engine.highest_balance == 150.0  # ATH preserved
        assert risk_engine.daily_pnl == 0.0
        assert risk_engine.daily_trades == 0

    def test_reset_daily_updates_ath_if_higher(self, risk_engine):
        risk_engine.highest_balance = 100.0
        risk_engine.reset_daily(120.0)
        assert risk_engine.highest_balance == 120.0

    def test_record_pnl_win(self, risk_engine):
        risk_engine.record_pnl(5.0)
        assert risk_engine.daily_pnl == 5.0
        assert risk_engine.daily_trades == 1
        assert risk_engine.consecutive_losses == 0

    def test_record_pnl_loss(self, risk_engine):
        risk_engine.record_pnl(-3.0)
        assert risk_engine.daily_pnl == -3.0
        assert risk_engine.consecutive_losses == 1

    def test_consecutive_losses_reset_on_win(self, risk_engine):
        risk_engine.record_pnl(-1.0)
        risk_engine.record_pnl(-1.0)
        assert risk_engine.consecutive_losses == 2
        risk_engine.record_pnl(5.0)
        assert risk_engine.consecutive_losses == 0

    def test_exposure_cap_blocks_open(self, risk_engine):
        risk_engine.config.max_positions = 3
        risk_engine.config.max_total_exposure_pct = 0.5
        risk_engine.config.max_long_exposure_pct = 0.5
        risk_engine.replace_exposure_snapshot({})

        allowed, reason = risk_engine.can_open_exposure(
            "SOL/USDT", "buy", requested_notional=600.0, equity=100.0
        )
        assert allowed is False
        assert "Total exposure" in reason

    def test_side_exposure_cap_blocks_long_side(self, risk_engine):
        risk_engine.config.max_positions = 3
        risk_engine.config.max_total_exposure_pct = 1.0
        risk_engine.config.max_long_exposure_pct = 0.2
        risk_engine.replace_exposure_snapshot({})

        allowed, reason = risk_engine.can_open_exposure(
            "SOL/USDT", "buy", requested_notional=250.0, equity=100.0
        )
        assert allowed is False
        assert "Side exposure" in reason

    def test_register_open_close_exposure_updates_position_count(self, risk_engine):
        risk_engine.replace_exposure_snapshot({})
        risk_engine.register_open_exposure("SOL/USDT", "buy", 20.0)
        assert risk_engine._open_positions == 1

        risk_engine.register_close_exposure("SOL/USDT", "buy", 20.0)
        assert risk_engine._open_positions == 0


# =========================================================================
# DATA FETCHER
# =========================================================================
class TestDataFetcher:
    """Test DataFetcher retry logic with mocked exchange."""

    @pytest.fixture
    def fetcher(self):
        from live_trading.core.data_fetcher import DataFetcher
        from live_trading.core.config import BotConfig

        exchange = MagicMock()
        exchange.fetch_ohlcv = AsyncMock()
        config = BotConfig()
        return DataFetcher(exchange, config)

    def test_fetch_candles_success(self, fetcher):
        fetcher.exchange.fapiPublicGetKlines = AsyncMock(
            side_effect=Exception("raw unavailable")
        )
        fetcher.exchange.fetch_ohlcv.return_value = [
            [1000000, 100.0, 105.0, 95.0, 102.0, 500.0],
            [1001000, 102.0, 108.0, 100.0, 106.0, 600.0],
        ]
        df = asyncio.run(fetcher.fetch_candles(limit=2))
        assert len(df) == 2
        assert "close" in df.columns
        assert df["close"].iloc[-1] == 106.0

    def test_fetch_candles_creates_new_df(self, fetcher):
        """Verify no inplace mutation — each call returns a fresh df."""
        fetcher.exchange.fapiPublicGetKlines = AsyncMock(
            side_effect=Exception("raw unavailable")
        )
        fetcher.exchange.fetch_ohlcv.return_value = [
            [1000000, 100.0, 105.0, 95.0, 102.0, 500.0],
        ]
        df1 = asyncio.run(fetcher.fetch_candles(limit=1))
        df2 = asyncio.run(fetcher.fetch_candles(limit=1))
        assert df1 is not df2

    @patch("asyncio.sleep", new_callable=AsyncMock)
    def test_fetch_candles_retries_on_network_error(self, mock_sleep, fetcher):
        import ccxt.pro as ccxt

        fetcher.exchange.fapiPublicGetKlines = AsyncMock(
            side_effect=Exception("raw unavailable")
        )
        fetcher.exchange.fetch_ohlcv.side_effect = [
            ccxt.NetworkError("timeout"),
            [[1000000, 100.0, 105.0, 95.0, 102.0, 500.0]],
        ]
        df = asyncio.run(fetcher.fetch_candles(limit=1))
        assert len(df) == 1
        assert fetcher.exchange.fetch_ohlcv.call_count == 2
        mock_sleep.assert_called_once()

    @patch("asyncio.sleep", new_callable=AsyncMock)
    def test_fetch_candles_raises_after_max_retries(self, mock_sleep, fetcher):
        import ccxt.pro as ccxt

        fetcher.exchange.fapiPublicGetKlines = AsyncMock(
            side_effect=Exception("raw unavailable")
        )
        fetcher.exchange.fetch_ohlcv.side_effect = ccxt.NetworkError("timeout")
        with pytest.raises(ccxt.NetworkError):
            asyncio.run(fetcher.fetch_candles(limit=1))
        assert fetcher.exchange.fetch_ohlcv.call_count == 3  # MAX_RETRIES

    def test_fetch_candles_uses_raw_klines_with_normalized_symbol(self, fetcher):
        fetcher.config.symbol = "SOL/USDT:USDT"
        fetcher.exchange.fapiPublicGetKlines = AsyncMock(
            return_value=[
                [
                    1000000,
                    "100.0",
                    "105.0",
                    "95.0",
                    "102.0",
                    "500.0",
                    0,
                    0,
                    0,
                    "320.0",
                    0,
                    0,
                ],
                [
                    1001000,
                    "102.0",
                    "108.0",
                    "100.0",
                    "106.0",
                    "600.0",
                    0,
                    0,
                    0,
                    "410.0",
                    0,
                    0,
                ],
            ]
        )
        fetcher.exchange.fetch_ohlcv = AsyncMock()

        df = asyncio.run(fetcher.fetch_candles(limit=2))

        assert len(df) == 2
        assert "taker_buy_volume" in df.columns
        assert df["taker_buy_volume"].iloc[-1] == 410.0
        params = fetcher.exchange.fapiPublicGetKlines.call_args.args[0]
        assert params["symbol"] == "SOLUSDT"
        assert fetcher.exchange.fetch_ohlcv.call_count == 0

    def test_get_last_price_empty(self, fetcher):
        assert fetcher.get_last_price() == 0.0

    def test_get_last_candle_time_empty(self, fetcher):
        assert fetcher.get_last_candle_time() is None

    def test_incremental_fetch_uses_timeframe_delta(self, fetcher):
        fetcher.config.timeframe = "1h"
        idx = pd.date_range("2026-01-01", periods=2, freq="1h")
        fetcher.candles = pd.DataFrame(
            {
                "open": [100.0, 101.0],
                "high": [101.0, 102.0],
                "low": [99.0, 100.0],
                "close": [100.5, 101.5],
                "volume": [10.0, 11.0],
            },
            index=idx,
        )

        fetcher.exchange.fetch_ohlcv.return_value = [
            [int(idx[0].timestamp() * 1000), 100.0, 101.0, 99.0, 100.5, 10.0],
            [int(idx[1].timestamp() * 1000), 101.0, 102.0, 100.0, 101.5, 11.0],
        ]
        asyncio.run(fetcher.fetch_candles_incremental(limit=2))

        kwargs = fetcher.exchange.fetch_ohlcv.call_args.kwargs
        expected_since = int((idx[-1] - pd.Timedelta(hours=1)).timestamp() * 1000)
        assert kwargs.get("since") == expected_since

    def test_build_ws_url_uses_symbol_and_timeframe(self, fetcher):
        fetcher.config.symbol = "SOL/USDT"
        fetcher.config.timeframe = "15m"
        fetcher.config.ws_url = "wss://fstream.binance.com/ws"
        fetcher.config.market_context_enabled = False
        assert (
            fetcher._build_ws_url() == "wss://fstream.binance.com/ws/solusdt@kline_15m"
        )

    def test_bot_exposure_snapshot_normalizes_linear_symbol_suffix(self):
        from live_trading.core.bot import LiveTradingBot
        from live_trading.core.config import BotConfig

        bot = LiveTradingBot(
            api_key="", api_secret="", config=BotConfig(symbol="SOL/USDT:USDT")
        )
        snapshot = bot._build_exposure_snapshot(
            [
                {
                    "symbol": "SOL/USDT:USDT",
                    "side": "long",
                    "contracts": 2,
                    "markPrice": 100.0,
                },
                {
                    "symbol": "SOLUSDT",
                    "side": "short",
                    "contracts": 1,
                    "markPrice": 105.0,
                },
            ]
        )

        assert snapshot["SOLUSDT"]["long"] == 200.0
        assert snapshot["SOLUSDT"]["short"] == 105.0

    def test_data_fetcher_status_contains_health_fields(self, fetcher):
        status = fetcher.get_status()
        assert "use_websocket" in status
        assert "ws_recent" in status
        assert "candle_count" in status
        assert "analysis_candle_count" in status
        assert "skew_events" in status

    def test_get_analysis_candles_drops_open_bar(self, fetcher):
        now = pd.Timestamp.utcnow().tz_localize(None)
        curr_open = now.floor("15min")
        prev_open = curr_open - pd.Timedelta(minutes=15)

        fetcher.candles = pd.DataFrame(
            {
                "open": [100.0, 101.0],
                "high": [101.0, 102.0],
                "low": [99.0, 100.0],
                "close": [100.5, 101.5],
                "volume": [10.0, 11.0],
            },
            index=[prev_open, curr_open],
        )

        df = fetcher.get_analysis_candles(min_bars=1, closed_only=True)
        assert df is not None
        assert len(df) == 1
        assert df.index[-1] == prev_open

    def test_merge_overlap_records_skew_event(self, fetcher):
        ts = pd.Timestamp("2026-01-01 00:00:00")
        fetcher.candles = pd.DataFrame(
            {
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [100.0],
                "volume": [10.0],
            },
            index=[ts],
        )
        incoming = pd.DataFrame(
            {
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [101.0],
                "volume": [10.0],
            },
            index=[ts],
        )

        fetcher._merge_candles(incoming)
        status = fetcher.get_status()
        assert status["skew_events"] >= 1
        assert status["max_skew_bps"] >= fetcher.SKEW_ALERT_BPS

    def test_is_skew_safe_blocks_recent_high_skew(self, fetcher):
        fetcher._last_skew_ts = pd.Timestamp.utcnow().tz_localize(None)
        fetcher._last_skew_bps = 9.5
        ok, msg = fetcher.is_skew_safe(max_bps=5.0, max_age_seconds=1800)
        assert ok is False
        assert "recent_skew" in msg

    def test_is_skew_safe_allows_old_skew(self, fetcher):
        fetcher._last_skew_ts = pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(
            hours=2
        )
        fetcher._last_skew_bps = 9.5
        ok, msg = fetcher.is_skew_safe(max_bps=5.0, max_age_seconds=1800)
        assert ok is True
        assert msg == "ok"


# =========================================================================
# TELEGRAM
# =========================================================================
class TestTelegramNotifier:
    """Test Telegram message sending and retry logic."""

    @pytest.fixture
    def notifier(self):
        from live_trading.core.telegram import TelegramNotifier

        return TelegramNotifier("test_token", "test_chat_id")

    def test_disabled_when_no_token(self):
        from live_trading.core.telegram import TelegramNotifier

        n = TelegramNotifier("", "")
        assert n.enabled is False

    def test_enabled_when_token_provided(self, notifier):
        assert notifier.enabled is True

    @patch("requests.post")
    def test_send_sync_success(self, mock_post, notifier):
        mock_post.return_value = MagicMock(status_code=200)
        result = notifier._send_sync("test message", retries=1)
        assert result is True
        mock_post.assert_called_once()

    @patch("requests.post")
    def test_send_sync_retries_on_failure(self, mock_post, notifier):
        mock_post.return_value = MagicMock(status_code=500)
        result = notifier._send_sync("test", retries=3)
        assert result is False
        assert mock_post.call_count == 3


# =========================================================================
# ORDER EXECUTOR
# =========================================================================
class TestOrderExecutor:
    """Test order execution in dry-run mode."""

    @pytest.fixture
    def executor(self):
        from live_trading.core.order_executor import OrderExecutor
        from live_trading.core.config import BotConfig

        config = BotConfig(dry_run=True)
        exchange = MagicMock()
        exchange.fetch_ticker = AsyncMock(return_value={"last": 100.0})
        return OrderExecutor(exchange, config)

    def test_dry_run_market_order(self, executor):
        result = asyncio.run(executor.place_market_order("buy", 1.0))
        assert result is not None
        assert result["dry_run"] is True
        assert "DRY_" in result["id"]

    def test_dry_run_sl_order(self, executor):
        sl_id = asyncio.run(executor.place_sl_order("sell", 1.0, 95.0))
        assert sl_id is not None
        assert "DRY_" in sl_id

    def test_dry_run_tp_order(self, executor):
        tp_id = asyncio.run(executor.place_tp_order("sell", 1.0, 110.0))
        assert tp_id is not None
        assert "DRY_" in tp_id

    def test_dry_run_cancel(self, executor):
        result = asyncio.run(executor.cancel_order("DRY_123"))
        assert result is True

    def test_unique_dry_ids(self, executor):
        id1 = asyncio.run(executor.place_sl_order("sell", 1.0, 95.0))
        id2 = asyncio.run(executor.place_sl_order("sell", 1.0, 95.0))
        assert id1 != id2

    def test_verified_fill_promotes_average_price(self):
        from live_trading.core.order_executor import OrderExecutor
        from live_trading.core.config import BotConfig

        exchange = MagicMock()
        exchange.create_market_order = AsyncMock(
            return_value={"id": "M1", "average": 0.0, "status": "closed"}
        )
        exchange.fetch_order = AsyncMock(
            return_value={"id": "M1", "average": 101.25, "status": "closed"}
        )
        executor = OrderExecutor(exchange, BotConfig(dry_run=False))

        order = asyncio.run(
            executor.place_market_order("buy", 1.0, expected_price=100.0)
        )

        assert order is not None
        assert order["average"] == pytest.approx(101.25)
        assert order["verified_price"] == pytest.approx(101.25)

    def test_close_position_market_sets_reduce_only(self):
        from live_trading.core.order_executor import OrderExecutor
        from live_trading.core.config import BotConfig

        exchange = MagicMock()
        exchange.create_market_order = AsyncMock(
            return_value={"id": "M2", "average": 100.0, "status": "closed"}
        )
        executor = OrderExecutor(exchange, BotConfig(dry_run=False))

        order = asyncio.run(
            executor.close_position_market("sell", 0.5, expected_price=100.0)
        )

        assert order is not None
        assert (
            exchange.create_market_order.call_args.kwargs["params"]["reduceOnly"]
            is True
        )


# =========================================================================
# POSITION MANAGER
# =========================================================================
class TestPositionManager:
    """Test PositionManager with frozen Position."""

    @pytest.fixture
    def pm(self):
        from live_trading.core.position import PositionManager

        return PositionManager()

    def test_no_position_initially(self, pm):
        assert pm.has_position() is False
        assert pm.position is None

    def test_open_position(self, pm):
        pm.open_position("buy", 100.0, 1.0, 95.0, 110.0, datetime.now())
        assert pm.has_position() is True
        assert pm.position.side == "buy"

    def test_set_order_ids_creates_new_position(self, pm):
        pm.open_position("buy", 100.0, 1.0, 95.0, 110.0, datetime.now())
        old_pos = pm.position
        pm.set_order_ids("SL_123", "TP_456")
        assert pm.position.sl_order_id == "SL_123"
        assert pm.position is not old_pos  # New object created

    def test_update_position(self, pm):
        pm.open_position("buy", 100.0, 1.0, 95.0, 110.0, datetime.now())
        new_pos = replace(pm.position, breakeven_done=True)
        pm.update_position(new_pos)
        assert pm.position.breakeven_done is True

    def test_close_position(self, pm):
        pm.open_position("buy", 100.0, 1.0, 95.0, 110.0, datetime.now())
        returned = pm.close_position()
        assert returned is not None
        assert pm.has_position() is False


# =========================================================================
# METRICS EXPORTER
# =========================================================================
class TestMetricsExporter:
    """Test MetricsExporter JSON output."""

    def test_export_creates_file(self, tmp_path):
        from live_trading.core.metrics import MetricsExporter

        metrics_path = tmp_path / "metrics.json"
        exporter = MetricsExporter(path=metrics_path)
        exporter.export(
            balance=100.0,
            position=None,
            stats={"trades": 0},
            risk_state={"daily_pnl": 0.0},
            config_summary={"symbol": "SOL/USDT"},
        )
        assert metrics_path.exists()
        import json

        data = json.loads(metrics_path.read_text())
        assert data["balance"] == 100.0
        assert data["has_position"] is False

    def test_build_position_dict_none(self):
        from live_trading.core.metrics import MetricsExporter

        exporter = MetricsExporter()
        assert exporter.build_position_dict(None) is None

    def test_build_position_dict(self):
        from live_trading.core.metrics import MetricsExporter
        from live_trading.core.models import Position

        exporter = MetricsExporter()
        pos = Position(
            side="buy",
            entry_price=100.0,
            size=1.0,
            stop_loss=95.0,
            take_profit=110.0,
            entry_time=datetime.now(),
        )
        result = exporter.build_position_dict(pos)
        assert result["side"] == "buy"
        assert result["entry_price"] == 100.0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
