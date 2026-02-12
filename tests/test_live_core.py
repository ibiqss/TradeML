# -*- coding: utf-8 -*-
"""
Unit tests for live trading bot core modules.
Tests: RiskEngine, DataFetcher (mock), Telegram, OrderExecutor, Position immutability,
       ExitEngine conditions.
"""
import pytest
from unittest.mock import MagicMock, patch, AsyncMock
from datetime import datetime, timedelta
from dataclasses import replace, FrozenInstanceError
from pathlib import Path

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
            side="buy", entry_price=100.0, size=1.0,
            stop_loss=95.0, take_profit=110.0,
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
        engine = RiskEngine(config)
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


# =========================================================================
# DATA FETCHER
# =========================================================================
class TestDataFetcher:
    """Test DataFetcher retry logic with mocked exchange."""
    
    @pytest.fixture
    def fetcher(self):
        from live_trading.core.data_fetcher import DataFetcher
        from live_trading.core.config import BotConfig
        import ccxt
        exchange = MagicMock()
        config = BotConfig()
        return DataFetcher(exchange, config)
    
    def test_fetch_candles_success(self, fetcher):
        fetcher.exchange.fetch_ohlcv.return_value = [
            [1000000, 100.0, 105.0, 95.0, 102.0, 500.0],
            [1001000, 102.0, 108.0, 100.0, 106.0, 600.0],
        ]
        df = fetcher.fetch_candles(limit=2)
        assert len(df) == 2
        assert 'close' in df.columns
        assert df['close'].iloc[-1] == 106.0
    
    def test_fetch_candles_creates_new_df(self, fetcher):
        """Verify no inplace mutation — each call returns a fresh df."""
        fetcher.exchange.fetch_ohlcv.return_value = [
            [1000000, 100.0, 105.0, 95.0, 102.0, 500.0],
        ]
        df1 = fetcher.fetch_candles(limit=1)
        df2 = fetcher.fetch_candles(limit=1)
        assert df1 is not df2
    
    @patch('time.sleep')
    def test_fetch_candles_retries_on_network_error(self, mock_sleep, fetcher):
        import ccxt
        fetcher.exchange.fetch_ohlcv.side_effect = [
            ccxt.NetworkError("timeout"),
            [[1000000, 100.0, 105.0, 95.0, 102.0, 500.0]],
        ]
        df = fetcher.fetch_candles(limit=1)
        assert len(df) == 1
        assert fetcher.exchange.fetch_ohlcv.call_count == 2
        mock_sleep.assert_called_once()
    
    @patch('time.sleep')
    def test_fetch_candles_raises_after_max_retries(self, mock_sleep, fetcher):
        import ccxt
        fetcher.exchange.fetch_ohlcv.side_effect = ccxt.NetworkError("timeout")
        with pytest.raises(ccxt.NetworkError):
            fetcher.fetch_candles(limit=1)
        assert fetcher.exchange.fetch_ohlcv.call_count == 3  # MAX_RETRIES
    
    def test_get_last_price_empty(self, fetcher):
        assert fetcher.get_last_price() == 0.0
    
    def test_get_last_candle_time_empty(self, fetcher):
        assert fetcher.get_last_candle_time() is None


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
    
    @patch('requests.post')
    def test_send_sync_success(self, mock_post, notifier):
        mock_post.return_value = MagicMock(status_code=200)
        result = notifier._send_sync("test message", retries=1)
        assert result is True
        mock_post.assert_called_once()
    
    @patch('requests.post')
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
        exchange.fetch_ticker.return_value = {'last': 100.0}
        return OrderExecutor(exchange, config)
    
    def test_dry_run_market_order(self, executor):
        result = executor.place_market_order("buy", 1.0)
        assert result is not None
        assert result['dry_run'] is True
        assert 'DRY_' in result['id']
    
    def test_dry_run_sl_order(self, executor):
        sl_id = executor.place_sl_order("sell", 1.0, 95.0)
        assert sl_id is not None
        assert 'DRY_' in sl_id
    
    def test_dry_run_tp_order(self, executor):
        tp_id = executor.place_tp_order("sell", 1.0, 110.0)
        assert tp_id is not None
        assert 'DRY_' in tp_id
    
    def test_dry_run_cancel(self, executor):
        result = executor.cancel_order("DRY_123")
        assert result is True
    
    def test_unique_dry_ids(self, executor):
        id1 = executor.place_sl_order("sell", 1.0, 95.0)
        id2 = executor.place_sl_order("sell", 1.0, 95.0)
        assert id1 != id2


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
        assert data['balance'] == 100.0
        assert data['has_position'] is False
    
    def test_build_position_dict_none(self):
        from live_trading.core.metrics import MetricsExporter
        exporter = MetricsExporter()
        assert exporter.build_position_dict(None) is None
    
    def test_build_position_dict(self):
        from live_trading.core.metrics import MetricsExporter
        from live_trading.core.models import Position
        exporter = MetricsExporter()
        pos = Position(
            side="buy", entry_price=100.0, size=1.0,
            stop_loss=95.0, take_profit=110.0,
            entry_time=datetime.now(),
        )
        result = exporter.build_position_dict(pos)
        assert result['side'] == "buy"
        assert result['entry_price'] == 100.0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
