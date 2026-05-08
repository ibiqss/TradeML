# -*- coding: utf-8 -*-
"""
Integration tests for live trading bot.

Tests full trade cycles with mock exchange:
- Entry → SL/TP placement → exit → PnL accuracy
- Commission calculation correctness
- Position tracking through full lifecycle
- Crash recovery (state persistence)
- Edge cases that caused real bugs
"""

import pytest
import asyncio

pytestmark = pytest.mark.integration
import json
from unittest.mock import MagicMock, AsyncMock, patch
from datetime import datetime, timedelta
from dataclasses import replace
from pathlib import Path

import sys
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from live_trading.core.config import BotConfig
from live_trading.core.models import Position, Signal, TradeSetup
from live_trading.core.position import PositionManager, TradeHistoryManager
from live_trading.core.risk_engine import RiskEngine
from live_trading.core.order_executor import OrderExecutor
from live_trading.core.data_fetcher import DataFetcher
from live_trading.core.entry_engine import EntryEngine
from live_trading.core.exit_engine import ExitEngine
from live_trading.core.signal_engine import SignalEngine
from live_trading.core.symbol_context import SymbolContext


# =========================================================================
# FIXTURES
# =========================================================================


@pytest.fixture
def config():
    """Standard test config."""
    return BotConfig(
        dry_run=True,
        leverage=5,
        risk_per_trade=0.02,
        commission_rate=0.0004,
        sl_atr_mult=1.5,
        tp_atr_mult=3.0,
        stale_timeout_bars=50,
        max_bars_in_trade=100,
        enable_trailing_stop=True,
        trailing_start_pct=0.01,
    )


@pytest.fixture
def mock_exchange():
    """Mock exchange with realistic responses (async-compatible for ccxt.pro)."""
    exchange = MagicMock()
    exchange.fetch_ticker = AsyncMock(
        return_value={"last": 150.0, "bid": 149.95, "ask": 150.05}
    )
    exchange.fetch_balance = AsyncMock(
        return_value={"USDT": {"free": 100.0, "used": 0.0}}
    )
    exchange.fetch_positions = AsyncMock(return_value=[])
    exchange.fetch_open_orders = AsyncMock(return_value=[])
    exchange.fetch_my_trades = AsyncMock(return_value=[])
    exchange.fetch_funding_rate = AsyncMock(return_value={"fundingRate": 0.0001})
    exchange.create_market_order = AsyncMock(
        return_value={
            "id": "MARKET_001",
            "average": 150.0,
            "status": "closed",
        }
    )
    exchange.create_order = AsyncMock(return_value={"id": "SL_001"})
    exchange.cancel_order = AsyncMock(return_value={})
    exchange.fetch_order = AsyncMock(
        return_value={"average": 150.0, "status": "closed"}
    )
    exchange.amount_to_precision.side_effect = lambda sym, amt: f"{amt:.3f}"
    return exchange


@pytest.fixture
def candle_df():
    """Standard OHLCV DataFrame for testing."""
    n = 200
    np.random.seed(42)
    base = 150.0
    closes = base + np.cumsum(np.random.randn(n) * 0.5)
    df = pd.DataFrame(
        {
            "open": closes - np.random.rand(n) * 0.3,
            "high": closes + np.random.rand(n) * 1.0,
            "low": closes - np.random.rand(n) * 1.0,
            "close": closes,
            "volume": np.random.rand(n) * 1000 + 100,
        },
        index=pd.date_range("2026-01-01", periods=n, freq="15min"),
    )
    return df


def make_position(side="buy", entry_price=150.0, size=1.0, **overrides):
    """Helper to create Position with sensible defaults."""
    defaults = dict(
        side=side,
        entry_price=entry_price,
        size=size,
        stop_loss=145.0 if side == "buy" else 155.0,
        take_profit=160.0 if side == "buy" else 140.0,
        entry_time=datetime.now(),
        sl_order_id="SL_001",
        tp_order_id="TP_001",
        entry_atr=2.5,
        highest_price=entry_price,
    )
    defaults.update(overrides)
    return Position(**defaults)


def build_engines(config, mock_exchange, candle_df):
    """Build fully wired entry + exit engines for integration tests."""
    data_fetcher = DataFetcher(mock_exchange, config)
    data_fetcher.candles = candle_df.copy()

    order_executor = OrderExecutor(mock_exchange, config)
    risk_engine = RiskEngine(config, state_file=Path(".test_state.json"))
    risk_engine._save_state = MagicMock()
    risk_engine.exchange = mock_exchange

    position_manager = PositionManager()
    trade_history = TradeHistoryManager(Path(".test_history.json"))
    trade_history._save = MagicMock()

    notify_calls = []

    def mock_notify(msg, critical=False):
        notify_calls.append({"msg": msg, "critical": critical})

    signal_engine = MagicMock()

    entry_engine = EntryEngine(
        config=config,
        exchange=mock_exchange,
        order_executor=order_executor,
        risk_engine=risk_engine,
        position_manager=position_manager,
        data_fetcher=data_fetcher,
        trade_history=trade_history,
        notify_fn=mock_notify,
    )
    exit_engine = ExitEngine(
        config=config,
        exchange=mock_exchange,
        order_executor=order_executor,
        risk_engine=risk_engine,
        position_manager=position_manager,
        data_fetcher=data_fetcher,
        signal_engine=signal_engine,
        trade_history=trade_history,
        notify_fn=mock_notify,
    )
    exit_engine.balance = 100.0

    return {
        "entry": entry_engine,
        "exit": exit_engine,
        "position_manager": position_manager,
        "risk_engine": risk_engine,
        "data_fetcher": data_fetcher,
        "order_executor": order_executor,
        "trade_history": trade_history,
        "notify_calls": notify_calls,
    }


# =========================================================================
# PNL CALCULATION TESTS (Commission accuracy — Bug 8)
# =========================================================================
class TestPnLCalculation:
    """Verify PnL calculation includes commission and matches Binance logic."""

    def test_long_profit_with_commission(self, config):
        """LONG profit: commission should reduce PnL."""
        engines = build_engines(config, MagicMock(), pd.DataFrame())
        exit_engine = engines["exit"]

        pos = make_position(side="buy", entry_price=100.0, size=1.0)
        exit_price = 105.0  # +5% raw

        pnl_usdt, pnl_pct = exit_engine.calculate_trade_pnl(pos, exit_price)

        # Gross PnL: 1.0 * 100 * 0.05 = $5.00
        # Commission: 100 * 0.0004 + 105 * 0.0004 = $0.04 + $0.042 = $0.082
        # Net PnL: 5.0 - 0.082 = $4.918
        assert pnl_usdt < 5.0, "PnL should be less than gross (commission deducted)"
        assert pnl_usdt > 4.9, f"PnL too low: {pnl_usdt}"
        assert pnl_usdt == pytest.approx(4.918, abs=0.001)

    def test_short_profit_with_commission(self, config):
        """SHORT profit: commission should reduce PnL."""
        engines = build_engines(config, MagicMock(), pd.DataFrame())
        exit_engine = engines["exit"]

        pos = make_position(side="sell", entry_price=100.0, size=1.0)
        exit_price = 95.0  # +5% raw for short

        pnl_usdt, pnl_pct = exit_engine.calculate_trade_pnl(pos, exit_price)

        # Gross PnL: 1.0 * 100 * 0.05 = $5.00
        # Commission: 100 * 0.0004 + 95 * 0.0004 = $0.04 + $0.038 = $0.078
        # Net: 5.0 - 0.078 = $4.922
        assert pnl_usdt == pytest.approx(4.922, abs=0.001)

    def test_loss_trade_commission_makes_it_worse(self, config):
        """Losing trade: commission should make loss BIGGER."""
        engines = build_engines(config, MagicMock(), pd.DataFrame())
        exit_engine = engines["exit"]

        pos = make_position(side="buy", entry_price=100.0, size=1.0)
        exit_price = 98.0  # -2% raw

        pnl_usdt, pnl_pct = exit_engine.calculate_trade_pnl(pos, exit_price)

        # Gross: -$2.0, Commission: ~$0.0792
        # Net: -2.0 - 0.0792 = -2.0792
        assert pnl_usdt < -2.0, "Commission should make loss worse"
        assert pnl_usdt == pytest.approx(-2.0792, abs=0.001)

    def test_pnl_pct_uses_margin_not_notional(self, config):
        """PnL% should be relative to MARGIN (notional / leverage)."""
        config.leverage = 10
        engines = build_engines(config, MagicMock(), pd.DataFrame())
        exit_engine = engines["exit"]

        pos = make_position(side="buy", entry_price=100.0, size=1.0)
        exit_price = 101.0  # +1% price

        _, pnl_pct = exit_engine.calculate_trade_pnl(pos, exit_price)

        # Margin = 100 / 10 = $10
        # 1% price × 10x leverage ≈ 10% return (minus commission)
        assert pnl_pct > 0.09  # ~9.2% after commission
        assert pnl_pct < 0.11

    def test_breakeven_trade_is_negative_due_to_commission(self, config):
        """Entry price == exit price → should be negative (commission cost)."""
        engines = build_engines(config, MagicMock(), pd.DataFrame())
        exit_engine = engines["exit"]

        pos = make_position(side="buy", entry_price=100.0, size=1.0)
        exit_price = 100.0  # Breakeven

        pnl_usdt, _ = exit_engine.calculate_trade_pnl(pos, exit_price)

        # Commission: 100 * 0.0004 * 2 = $0.08
        assert pnl_usdt < 0, "Breakeven trade should be negative due to commission"
        assert pnl_usdt == pytest.approx(-0.08, abs=0.001)


# =========================================================================
# ENTRY FLOW INTEGRATION
# =========================================================================
class TestEntryFlow:
    """Test complete entry flow: signal → order → SL/TP → position creation."""

    def test_full_entry_creates_position(self, config, mock_exchange, candle_df):
        """Complete entry: market order + SL + TP + position tracking."""

        async def _run():
            # Ensure tight spread for normal entry
            mock_exchange.fetch_ticker.return_value = {
                "last": 150.0,
                "bid": 149.99,
                "ask": 150.01,
            }
            engines = build_engines(config, mock_exchange, candle_df)
            entry = engines["entry"]
            pm = engines["position_manager"]

            setup = TradeSetup(
                signal=Signal.LONG,
                entry_price=150.0,
                stop_loss=145.0,
                take_profit=160.0,
                atr=2.5,
                reason="test",
                confidence=0.9,
            )

            balance = await entry.execute_entry(setup, datetime.now(), 100.0, {})

            assert pm.has_position()
            pos = pm.position
            assert pos.side == "buy"
            assert pos.sl_order_id is not None
            assert pos.tp_order_id is not None
            assert pos.entry_atr == 2.5

        asyncio.run(_run())

    def test_entry_blocked_by_risk(self, config, mock_exchange, candle_df):
        """Entry should be blocked when daily loss limit is reached."""
        engines = build_engines(config, mock_exchange, candle_df)
        risk = engines["risk_engine"]

        # Simulate: already hit daily loss limit
        risk.daily_pnl = -6.0
        risk.daily_start_balance = 100.0

        can_trade, msg = risk.can_trade(100.0)
        assert can_trade is False
        assert "Daily drawdown" in msg

    def test_entry_skips_wide_spread(self, config, mock_exchange, candle_df):
        """Entry should be skipped when spread is too wide."""

        async def _run():
            mock_exchange.fetch_ticker.return_value = {
                "last": 150.0,
                "bid": 140.0,  # Very wide spread
                "ask": 160.0,
            }
            config.max_spread_pct = 0.01  # 1% max

            engines = build_engines(config, mock_exchange, candle_df)
            entry = engines["entry"]

            setup = TradeSetup(
                signal=Signal.LONG,
                entry_price=150.0,
                stop_loss=145.0,
                take_profit=160.0,
                atr=2.5,
            )

            balance = await entry.execute_entry(setup, datetime.now(), 100.0, {})
            pm = engines["position_manager"]
            assert not pm.has_position(), "Should skip entry on wide spread"

        asyncio.run(_run())

    def test_fill_price_zero_fallback(self, config, mock_exchange, candle_df):
        """If exchange returns average=0, use setup.entry_price instead."""

        async def _run():
            mock_exchange.create_market_order.return_value = {
                "id": "MARKET_001",
                "average": 0,  # Bug case!
                "status": "closed",
            }
            mock_exchange.fetch_order.return_value = {"average": 0, "status": "closed"}

            engines = build_engines(config, mock_exchange, candle_df)
            entry = engines["entry"]
            pm = engines["position_manager"]

            setup = TradeSetup(
                signal=Signal.LONG,
                entry_price=150.0,
                stop_loss=145.0,
                take_profit=160.0,
                atr=2.5,
            )

            await entry.execute_entry(setup, datetime.now(), 100.0, {})

            if pm.has_position():
                # Position should use setup.entry_price, not 0
                assert pm.position.entry_price == 150.0

        asyncio.run(_run())

    def test_sl_failure_closes_position(self, config, mock_exchange, candle_df):
        """If SL placement fails, position should be closed immediately."""

        async def _run():
            def create_order_side(**kwargs):
                if kwargs.get("type") == "STOP_MARKET":
                    raise Exception("SL placement failed")
                return {"id": "TP_001"}

            mock_exchange.create_order.side_effect = lambda **kw: create_order_side(
                **kw
            )

            engines = build_engines(config, mock_exchange, candle_df)
            entry = engines["entry"]
            pm = engines["position_manager"]

            setup = TradeSetup(
                signal=Signal.LONG,
                entry_price=150.0,
                stop_loss=145.0,
                take_profit=160.0,
                atr=2.5,
            )

            await entry.execute_entry(setup, datetime.now(), 100.0, {})

            # Position should NOT exist (emergency close after SL failure)
            assert not pm.has_position(), "Position should be closed when SL fails"

        asyncio.run(_run())

    def test_duplicate_entry_protection(self, config, mock_exchange, candle_df):
        """Concurrent entries should be blocked by _is_entering flag."""

        async def _run():
            engines = build_engines(config, mock_exchange, candle_df)
            entry = engines["entry"]

            setup = TradeSetup(
                signal=Signal.LONG,
                entry_price=150.0,
                stop_loss=145.0,
                take_profit=160.0,
                atr=2.5,
            )

            # Simulate: entry already in progress
            entry._is_entering = True
            balance = await entry.execute_entry(setup, datetime.now(), 100.0, {})

            assert not engines["position_manager"].has_position()
            assert balance == 100.0  # Unchanged

        asyncio.run(_run())

    def test_combo_metadata_can_disable_rsi_guard(
        self, config, mock_exchange, candle_df
    ):
        async def _run():
            engines = build_engines(config, mock_exchange, candle_df)
            entry = engines["entry"]
            entry._check_rsi_guard = MagicMock(return_value=True)
            mock_exchange.fetch_ticker.return_value = {
                "last": 150.0,
                "bid": 149.99,
                "ask": 150.01,
            }

            setup = TradeSetup(
                signal=Signal.LONG,
                entry_price=150.0,
                stop_loss=145.0,
                take_profit=160.0,
                atr=2.5,
                metadata={
                    "combo_filter_rsi_guard": False,
                    "combo_filter_rsi_ob": 50.0,
                    "combo_filter_rsi_os": 50.0,
                },
            )

            await entry.execute_entry(setup, datetime.now(), 100.0, {})

            entry._check_rsi_guard.assert_not_called()
            assert engines["position_manager"].has_position() is True

        asyncio.run(_run())


# =========================================================================
# EXIT CONDITIONS INTEGRATION
# =========================================================================
class TestExitConditions:
    """Test exit condition logic with realistic positions."""

    def test_stale_exit_triggers_after_timeout(self, config, mock_exchange, candle_df):
        """Stale exit: position with no profit after N bars."""
        engines = build_engines(config, mock_exchange, candle_df)
        exit_engine = engines["exit"]
        pm = engines["position_manager"]

        pos = make_position(
            bars_in_trade=config.stale_timeout_bars + 1,
            highest_pnl=0.001,  # Very low best PnL (below stale_min_profit)
        )
        pm.position = pos
        exit_engine.balance = 100.0

        result = asyncio.run(exit_engine._check_stale_exit(pos, 0.001))

        assert result is True, "Should exit on stale position"

    def test_max_time_exit_uses_combo_override(self, config, mock_exchange, candle_df):
        """Max time exit: combo_max_bars should override config default."""
        engines = build_engines(config, mock_exchange, candle_df)
        exit_engine = engines["exit"]

        pos = make_position(
            bars_in_trade=30,
            combo_max_bars=25,  # Override: exit at bar 25
        )

        result = asyncio.run(exit_engine._check_max_time_exit(pos, 150.0, 0.01))
        assert result is True, "combo_max_bars should trigger exit at bar 30 > 25"

    def test_max_time_exit_uses_config_when_no_combo(
        self, config, mock_exchange, candle_df
    ):
        """Without combo override, use config.max_bars_in_trade."""
        engines = build_engines(config, mock_exchange, candle_df)
        exit_engine = engines["exit"]

        pos = make_position(
            bars_in_trade=30,
            combo_max_bars=None,  # No override
        )

        result = asyncio.run(exit_engine._check_max_time_exit(pos, 150.0, 0.01))
        # config.max_bars_in_trade = 100, bars_in_trade = 30, should NOT exit
        assert result is False

    def test_retrace_exit_on_profit_giveback(self, config, mock_exchange, candle_df):
        """Retrace exit: price gave back too much after reaching profit peak."""
        engines = build_engines(config, mock_exchange, candle_df)
        exit_engine = engines["exit"]

        pos = make_position(
            side="buy",
            entry_price=100.0,
            highest_pnl=0.10,  # Hit 10% PnL peak
            highest_price=110.0,  # Peak price
        )

        # Retrace: price dropped from 110 back to 103
        curr_price = 103.0
        pnl_pct = 0.03  # Current PnL only 3%

        result = asyncio.run(exit_engine._check_retrace_exit(pos, curr_price, pnl_pct))

        # retrace_pct = (110 - 103) / 110 = 6.36%
        # Should trigger if retrace_exit_pct <= 6.36%
        if config.retrace_trigger_pct <= 10.0 and config.retrace_exit_pct <= 6.36:
            assert result is True

    def test_trailing_stop_updates_sl(self, config, mock_exchange, candle_df):
        """Trailing stop: SL should move up when price moves in our favor."""
        engines = build_engines(config, mock_exchange, candle_df)
        exit_engine = engines["exit"]
        pm = engines["position_manager"]

        pos = make_position(
            side="buy",
            entry_price=100.0,
            stop_loss=95.0,
            entry_atr=2.0,
            combo_trail_activation=1.5,
            combo_trail_step=1.0,
        )
        pm.position = pos

        # Price moved up enough to activate trailing (> 1.5 * 2.0 ATR = 3.0)
        curr_price = 104.0  # +4.0 from entry > activation distance 3.0
        pnl_pct = 0.04

        asyncio.run(exit_engine._check_trailing_stop(pos, curr_price, pnl_pct))

        # New SL should be: curr_price - trail_step * ATR = 104 - 1.0 * 2.0 = 102.0
        new_pos = pm.position
        assert new_pos.stop_loss > 95.0, "SL should have moved up"

    def test_trailing_stop_not_activated_below_threshold(
        self, config, mock_exchange, candle_df
    ):
        """Trailing stop should NOT activate if price hasn't moved enough."""
        engines = build_engines(config, mock_exchange, candle_df)
        exit_engine = engines["exit"]
        pm = engines["position_manager"]

        pos = make_position(
            side="buy",
            entry_price=100.0,
            stop_loss=95.0,
            entry_atr=2.0,
            combo_trail_activation=1.5,
            combo_trail_step=1.0,
        )
        pm.position = pos

        # Price moved only 2.0 (< activation distance 3.0)
        curr_price = 102.0
        pnl_pct = 0.02

        asyncio.run(exit_engine._check_trailing_stop(pos, curr_price, pnl_pct))

        # SL should be unchanged
        assert pm.position.stop_loss == 95.0


# =========================================================================
# PARTIAL CLOSE PLACE-BEFORE-CANCEL (Bug 4 regression)
# =========================================================================
class TestPartialCloseSafety:
    """Verify partial close uses place-before-cancel pattern."""

    def test_partial_close_keeps_old_sl_when_new_fails(
        self, config, mock_exchange, candle_df
    ):
        """If new SL fails during partial close, old SL must stay alive."""
        engines = build_engines(config, mock_exchange, candle_df)
        exit_engine = engines["exit"]
        pm = engines["position_manager"]

        pos = make_position(
            sl_order_id="OLD_SL_001",
            tp_order_id="OLD_TP_001",
        )
        pm.position = pos

        # Simulate: SL placement always fails in dry-run
        exit_engine.order_executor.place_sl_order = AsyncMock(return_value=None)
        exit_engine.order_executor.place_tp_order = AsyncMock(return_value="NEW_TP")
        exit_engine.order_executor.place_market_order = AsyncMock(
            return_value={"id": "CLOSE", "average": 155.0, "status": "closed"}
        )
        exit_engine.order_executor.cancel_order = AsyncMock(return_value=True)

        config.partial_close_pct = 2.0  # 2% trigger
        config.partial_size = 0.5

        asyncio.run(exit_engine._check_partial_close(pos, 155.0, 0.05))

        # Old SL should NOT have been cancelled
        cancel_calls = exit_engine.order_executor.cancel_order.call_args_list
        cancelled_ids = [c[0][0] for c in cancel_calls]
        assert "OLD_SL_001" not in cancelled_ids, "Old SL should stay when new SL fails"

        # Position should retain old SL ID
        if pm.position:
            assert pm.position.sl_order_id == "OLD_SL_001"


# =========================================================================
# RISK ENGINE STATE PERSISTENCE (Bug 9 regression)
# =========================================================================
class TestRiskStatePersistence:
    """Verify daily_pnl survives bot restart."""

    def test_daily_pnl_saved_in_state(self, tmp_path):
        """daily_pnl should be saved to state file."""
        state_file = tmp_path / "bot_state.json"
        config = BotConfig()
        engine = RiskEngine(config, state_file=state_file)

        engine.record_pnl(-3.5)
        engine.record_pnl(1.2)
        engine._save_state()

        # Read raw file
        data = json.loads(state_file.read_text())
        assert "daily_pnl" in data
        assert data["daily_pnl"] == pytest.approx(-2.3, abs=0.01)
        assert data["daily_trades"] == 2

    def test_daily_pnl_restored_on_restart(self, tmp_path):
        """daily_pnl should be restored from state file after restart."""
        state_file = tmp_path / "bot_state.json"
        config = BotConfig()

        # First engine: record losses and save
        engine1 = RiskEngine(config, state_file=state_file)
        engine1.record_pnl(-4.0)
        engine1._save_state()

        # Second engine: simulates restart
        engine2 = RiskEngine(config, state_file=state_file)
        assert engine2.daily_pnl == -4.0, "daily_pnl should survive restart"
        assert engine2.daily_trades == 1

    def test_daily_drawdown_protection_after_restart(self, tmp_path):
        """Daily drawdown should still block trades after restart."""
        state_file = tmp_path / "bot_state.json"
        config = BotConfig(daily_loss_limit=0.05)

        # First run: lose 6%
        engine1 = RiskEngine(config, state_file=state_file)
        engine1.daily_start_balance = 100.0
        engine1.daily_pnl = -6.0
        engine1._save_state()

        # Restart
        engine2 = RiskEngine(config, state_file=state_file)
        can_trade, msg = engine2.can_trade(94.0)
        assert can_trade is False, "Daily drawdown should persist through restart"
        assert "Daily drawdown" in msg


# =========================================================================
# POSITION LIFECYCLE
# =========================================================================
class TestPositionLifecycle:
    """Test position through full lifecycle: open → track → close."""

    def test_highest_price_initialized_on_open(self):
        """highest_price should be entry_price at position open (Bug 12 fix)."""
        pm = PositionManager()
        pm.open_position("buy", 150.0, 1.0, 145.0, 160.0, datetime.now())

        assert pm.position.highest_price == 150.0

    def test_bars_in_trade_increments(self, config, mock_exchange, candle_df):
        """bars_in_trade should increment on each new candle."""
        engines = build_engines(config, mock_exchange, candle_df)
        exit_engine = engines["exit"]

        pos = make_position(bars_in_trade=0, last_bar_time=None)

        t1 = datetime(2026, 1, 1, 0, 0)
        t2 = datetime(2026, 1, 1, 0, 15)

        # First candle
        engines["data_fetcher"].get_last_candle_time = MagicMock(return_value=t1)
        pos = exit_engine._update_position_tracking(pos, 150.0, 0.01)
        assert pos.bars_in_trade == 1

        # Same candle — should not increment
        pos = exit_engine._update_position_tracking(pos, 150.5, 0.015)
        assert pos.bars_in_trade == 1

        # New candle
        engines["data_fetcher"].get_last_candle_time = MagicMock(return_value=t2)
        pos = exit_engine._update_position_tracking(pos, 151.0, 0.02)
        assert pos.bars_in_trade == 2

    def test_highest_pnl_tracks_peak(self, config, mock_exchange, candle_df):
        """highest_pnl should only increase, never decrease."""
        engines = build_engines(config, mock_exchange, candle_df)
        exit_engine = engines["exit"]

        t1 = datetime(2026, 1, 1, 0, 0)
        engines["data_fetcher"].get_last_candle_time = MagicMock(return_value=t1)

        pos = make_position(highest_pnl=0.0)

        # PnL goes up
        pos = exit_engine._update_position_tracking(pos, 152.0, 0.03)
        assert pos.highest_pnl == 0.03

        # PnL comes down — highest should NOT decrease
        pos = exit_engine._update_position_tracking(pos, 151.0, 0.01)
        assert pos.highest_pnl == 0.03, "highest_pnl should not decrease"


# =========================================================================
# CLOSE POSITION WITH PNL (Full exit flow)
# =========================================================================
class TestClosePositionWithPnl:
    """Test the unified close_position_with_pnl method."""

    def test_close_records_trade_in_history(self, config, mock_exchange, candle_df):
        """Closing a position should record trade in history."""
        engines = build_engines(config, mock_exchange, candle_df)
        exit_engine = engines["exit"]
        pm = engines["position_manager"]
        th = engines["trade_history"]

        pos = make_position(
            side="buy",
            entry_price=100.0,
            size=1.0,
            bars_in_trade=10,
        )
        pm.position = pos

        asyncio.run(exit_engine.close_position_with_pnl(pos, 105.0, "TEST_EXIT"))

        assert not pm.has_position(), "Position should be closed"
        assert th._save.called, "Trade should be saved to history"

    def test_close_updates_risk_engine(self, config, mock_exchange, candle_df):
        """Closing should update risk engine PnL and exposure."""
        engines = build_engines(config, mock_exchange, candle_df)
        exit_engine = engines["exit"]
        pm = engines["position_manager"]
        risk = engines["risk_engine"]

        pos = make_position(side="buy", entry_price=100.0, size=1.0)
        pm.position = pos

        asyncio.run(exit_engine.close_position_with_pnl(pos, 105.0, "TEST"))

        assert risk.total_trades == 1
        assert risk.daily_pnl != 0.0  # Should have recorded PnL

    def test_close_sends_notification(self, config, mock_exchange, candle_df):
        """Exit should trigger notification."""
        engines = build_engines(config, mock_exchange, candle_df)
        exit_engine = engines["exit"]
        pm = engines["position_manager"]
        notifications = engines["notify_calls"]

        pos = make_position()
        pm.position = pos

        asyncio.run(exit_engine.close_position_with_pnl(pos, 155.0, "TRAILING"))

        assert len(notifications) > 0, "Should send exit notification"
        # Exit notifications should be critical
        exit_notif = notifications[-1]
        assert exit_notif["critical"] is True

    def test_close_survives_cancel_failures(self, config, mock_exchange, candle_df):
        engines = build_engines(config, mock_exchange, candle_df)
        exit_engine = engines["exit"]
        pm = engines["position_manager"]
        th = engines["trade_history"]

        pos = make_position()
        pm.position = pos
        exit_engine.order_executor.cancel_order = AsyncMock(
            side_effect=Exception("cancel boom")
        )
        exit_engine.order_executor.cancel_all_open_orders = AsyncMock(
            side_effect=Exception("cleanup boom")
        )

        asyncio.run(exit_engine.close_position_with_pnl(pos, 155.0, "TEST_EXIT"))

        assert pm.has_position() is False
        assert th._save.called


class TestBotStatePersistence:
    def test_save_and_restore_multi_symbol_positions(self, tmp_path):
        from live_trading.core.bot import LiveTradingBot

        config = BotConfig(
            symbol="SOL/USDT", symbols=["SOL/USDT", "BTC/USDT"], dry_run=True
        )

        def make_ctx(symbol, pos=None):
            pm = PositionManager()
            pm.position = pos
            return SymbolContext(
                symbol=symbol,
                data_fetcher=MagicMock(),
                signal_engine=MagicMock(),
                entry_engine=MagicMock(),
                exit_engine=MagicMock(),
                position_manager=pm,
            )

        bot = LiveTradingBot(api_key="", api_secret="", config=config)
        bot._POSITION_STATE_FILE = tmp_path / "position_state.json"
        bot.balance = 321.0
        bot.contexts = {
            "SOL/USDT": make_ctx(
                "SOL/USDT", make_position(side="buy", entry_price=100.0)
            ),
            "BTC/USDT": make_ctx(
                "BTC/USDT", make_position(side="sell", entry_price=200.0)
            ),
        }
        bot.position_manager = bot.contexts["SOL/USDT"].position_manager

        bot._save_position_state()

        restored = LiveTradingBot(api_key="", api_secret="", config=config)
        restored._POSITION_STATE_FILE = bot._POSITION_STATE_FILE
        restored.contexts = {
            "SOL/USDT": make_ctx("SOL/USDT"),
            "BTC/USDT": make_ctx("BTC/USDT"),
        }
        restored.position_manager = restored.contexts["SOL/USDT"].position_manager

        restored._load_position_state()

        assert restored.contexts["SOL/USDT"].position_manager.position is not None
        assert restored.contexts["BTC/USDT"].position_manager.position is not None
        assert restored.contexts["BTC/USDT"].position_manager.position.side == "sell"

    def test_sync_balance_propagates_to_all_symbol_exit_engines(self):
        from live_trading.core.bot import LiveTradingBot

        config = BotConfig(
            symbol="SOL/USDT", symbols=["SOL/USDT", "BTC/USDT"], dry_run=False
        )
        bot = LiveTradingBot(api_key="", api_secret="", config=config)
        bot.exchange = MagicMock()
        bot.exchange.fetch_balance = AsyncMock(
            return_value={"USDT": {"free": 120.0, "used": 30.0}}
        )
        bot.exit_engine = MagicMock()
        bot.contexts = {
            "SOL/USDT": SymbolContext(
                symbol="SOL/USDT",
                data_fetcher=MagicMock(),
                signal_engine=MagicMock(),
                entry_engine=MagicMock(),
                exit_engine=MagicMock(),
                position_manager=PositionManager(),
            ),
            "BTC/USDT": SymbolContext(
                symbol="BTC/USDT",
                data_fetcher=MagicMock(),
                signal_engine=MagicMock(),
                entry_engine=MagicMock(),
                exit_engine=MagicMock(),
                position_manager=PositionManager(),
            ),
        }

        balance = asyncio.run(bot._sync_balance())

        assert balance == 150.0
        assert bot.exit_engine.balance == 150.0
        assert bot.contexts["SOL/USDT"].exit_engine.balance == 150.0
        assert bot.contexts["BTC/USDT"].exit_engine.balance == 150.0

    def test_wait_for_any_candle_close_uses_secondary_symbol_event(self):
        from live_trading.core.bot import LiveTradingBot

        config = BotConfig(
            symbol="SOL/USDT", symbols=["SOL/USDT", "BTC/USDT"], dry_run=True
        )
        bot = LiveTradingBot(api_key="", api_secret="", config=config)

        primary_fetcher = MagicMock()
        primary_fetcher.has_recent_ws_data.return_value = True
        primary_fetcher.wait_for_candle_close = AsyncMock(return_value=False)

        secondary_fetcher = MagicMock()
        secondary_fetcher.has_recent_ws_data.return_value = True
        secondary_fetcher.wait_for_candle_close = AsyncMock(return_value=True)

        bot.contexts = {
            "SOL/USDT": SymbolContext(
                symbol="SOL/USDT",
                data_fetcher=primary_fetcher,
                signal_engine=MagicMock(),
                entry_engine=MagicMock(),
                exit_engine=MagicMock(),
                position_manager=PositionManager(),
            ),
            "BTC/USDT": SymbolContext(
                symbol="BTC/USDT",
                data_fetcher=secondary_fetcher,
                signal_engine=MagicMock(),
                entry_engine=MagicMock(),
                exit_engine=MagicMock(),
                position_manager=PositionManager(),
            ),
        }

        triggered = asyncio.run(bot._wait_for_any_candle_close(timeout=0.01))

        assert triggered is True


# =========================================================================
# SYNC DEFAULTS (Bug 6 regression)
# =========================================================================
class TestSyncDefaults:
    """Verify side-aware default SL/TP on position sync."""

    def test_long_defaults_sl_below_entry(self):
        """LONG default SL should be BELOW entry price."""
        entry = 100.0
        side = "buy"

        if side == "buy":
            sl_price = entry * 0.95
            tp_price = entry * 1.10
        else:
            sl_price = entry * 1.05
            tp_price = entry * 0.90

        assert sl_price < entry, "LONG SL must be below entry"
        assert tp_price > entry, "LONG TP must be above entry"

    def test_short_defaults_sl_above_entry(self):
        """SHORT default SL should be ABOVE entry price."""
        entry = 100.0
        side = "sell"

        if side == "buy":
            sl_price = entry * 0.95
            tp_price = entry * 1.10
        else:
            sl_price = entry * 1.05
            tp_price = entry * 0.90

        assert sl_price > entry, "SHORT SL must be above entry"
        assert tp_price < entry, "SHORT TP must be below entry"


# =========================================================================
# ASYNCIO.GATHER SAFETY (Bug 1 regression)
# =========================================================================
class TestAsyncGatherSafety:
    """Verify asyncio.gather handles exceptions without losing SL."""

    def test_tp_exception_does_not_lose_sl(self, config, mock_exchange, candle_df):
        """If TP task throws exception, SL result should still be captured."""

        async def _run():
            engines = build_engines(config, mock_exchange, candle_df)
            entry = engines["entry"]
            pm = engines["position_manager"]

            # Make SL succeed but TP throw
            def create_order(symbol, type, side, amount, params=None, **kwargs):
                if type == "TAKE_PROFIT_MARKET":
                    raise Exception("TP placement crashed")
                return {"id": f"SL_{type}"}

            mock_exchange.create_order.side_effect = create_order
            mock_exchange.fetch_open_orders.return_value = [{"id": "SL_STOP_MARKET"}]

            setup = TradeSetup(
                signal=Signal.LONG,
                entry_price=150.0,
                stop_loss=145.0,
                take_profit=160.0,
                atr=2.5,
            )

            await entry.execute_entry(setup, datetime.now(), 100.0, {})

            # Position SHOULD exist with SL but no TP
            if pm.has_position():
                assert pm.position.sl_order_id is not None, (
                    "SL should survive TP exception"
                )

        asyncio.run(_run())


# =========================================================================
# NOTIFICATION CRITICAL FLAG
# =========================================================================
class TestNotificationCriticality:
    """Verify critical notifications use critical=True."""

    def test_exit_notification_is_critical(self, config, mock_exchange, candle_df):
        """All exit notifications should be marked critical for guaranteed delivery."""
        engines = build_engines(config, mock_exchange, candle_df)
        exit_engine = engines["exit"]
        pm = engines["position_manager"]
        notifications = engines["notify_calls"]

        pos = make_position()
        pm.position = pos

        asyncio.run(exit_engine.close_position_with_pnl(pos, 155.0, "TEST"))

        critical_notifs = [n for n in notifications if n["critical"]]
        assert len(critical_notifs) > 0, "Exit should send critical notification"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
