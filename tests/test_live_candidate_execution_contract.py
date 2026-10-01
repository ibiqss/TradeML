import asyncio
from dataclasses import replace
from datetime import datetime

import pandas as pd
import pytest

from live_trading.core.config import BotConfig
from live_trading.core.entry_engine import EntryEngine
from live_trading.core.exit_engine import ExitEngine
from live_trading.core.models import Position, Signal, TradeSetup
from live_trading.core.position import PositionManager
from live_trading.core.risk_engine import RiskEngine
from live_trading.core.signal_engine import SignalEngine
from live_trading.strategies import LiveRiskCandidateStrategy, build_strategy


class FakeExchange:
    def amount_to_precision(self, _symbol, amount):
        return f"{amount:.6f}"


class FakeOrders:
    def __init__(self):
        self.sl = []
        self.tp = []

    async def place_market_order(self, _side, _size, expected_price):
        return {"id": "entry", "average": expected_price}

    @staticmethod
    def get_fill_price(order, fallback):
        return float(order.get("average", fallback))

    async def place_sl_order(self, side, size, price):
        self.sl.append((side, size, price))
        return "sl"

    async def place_tp_order(self, side, size, price):
        self.tp.append((side, size, price))
        return "tp"

    async def cancel_order(self, _order_id):
        return True

    async def close_position_market(self, _side, _size, expected_price=0.0):
        return {"id": "close", "average": expected_price}


class FakeData:
    candles = pd.DataFrame({"volume": [100.0] * 20})

    def get_last_price(self):
        return 100.0


def _eth_setup() -> TradeSetup:
    return TradeSetup(
        signal=Signal.LONG,
        entry_price=100.0,
        stop_loss=93.5,
        take_profit=1000.0,
        atr=1.0,
        metadata={
            "frozen_execution_contract": "live_risk_v1",
            "catastrophic_stop_pct": 0.065,
            "frozen_has_take_profit": False,
            "exit_bars": 32,
            "combo_max_bars": 32,
        },
    )


@pytest.mark.parametrize(
    ("setup", "reason"),
    [
        (replace(_eth_setup(), signal=Signal.NONE), "invalid_signal"),
        (replace(_eth_setup(), entry_price=float("nan")), "non_finite_numeric"),
        (replace(_eth_setup(), stop_loss=101.0), "invalid_long_stop"),
        (replace(_eth_setup(), confidence=1.1), "confidence_out_of_range"),
    ],
)
def test_entry_setup_validation_fails_closed(setup, reason):
    assert EntryEngine._validate_setup(setup) == reason


def _btc_frame(rows: int = 230) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=rows, freq="h")
    frame = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 1000.0,
            "atr": 2.0,
            "spot_perp_flow_ready": False,
            "perp_agg_delta_ratio": 0.0,
            "spot_agg_delta_ratio": 0.0,
            "premium_z96": 0.5,
            "close_location": 0.5,
            "mid20": 105.0,
            "low20_prev": 90.0,
        },
        index=idx,
    )
    condition_idx = rows - 1 - 4
    frame.iloc[condition_idx, frame.columns.get_loc("spot_perp_flow_ready")] = True
    frame.iloc[condition_idx, frame.columns.get_loc("perp_agg_delta_ratio")] = -0.15
    frame.iloc[condition_idx, frame.columns.get_loc("spot_agg_delta_ratio")] = -0.01
    frame.iloc[condition_idx, frame.columns.get_loc("premium_z96")] = -0.25
    frame.iloc[condition_idx, frame.columns.get_loc("close_location")] = 0.55
    return frame


def test_live_candidate_router_requires_explicit_operator_flag():
    cfg = BotConfig()
    with pytest.raises(RuntimeError):
        build_strategy("live_risk_candidate_v1", cfg)

    cfg.research_live_execution_enabled = True
    strategy = build_strategy("live_risk_candidate_v1", cfg)
    assert isinstance(strategy, LiveRiskCandidateStrategy)


def test_live_candidate_signal_engine_preserves_btc_structural_exit_contract():
    cfg = BotConfig()
    cfg.symbol = "BTC/USDT"
    cfg.strategy_mode = "live_risk_candidate_v1"
    cfg.research_live_execution_enabled = True
    engine = SignalEngine(cfg)

    setup = engine.analyze(_btc_frame())

    assert setup is not None
    assert setup.stop_loss == pytest.approx(90.0)
    assert setup.take_profit == pytest.approx(105.0)
    assert setup.metadata["frozen_execution_contract"] == "live_risk_v1"
    assert setup.metadata["frozen_has_take_profit"] is True
    assert setup.metadata["combo_max_bars"] == 48


def test_entry_engine_keeps_frozen_eth_stop_and_skips_synthetic_tp(tmp_path):
    cfg = BotConfig()
    cfg.symbol = "ETH/USDT"
    cfg.dry_run = True
    cfg.leverage = 4
    cfg.risk_per_trade = 0.005
    cfg.min_notional = 5.0
    orders = FakeOrders()
    positions = PositionManager()
    risk = RiskEngine(cfg, state_file=tmp_path / "risk.json")
    risk.exchange = FakeExchange()
    engine = EntryEngine(cfg, FakeExchange(), orders, risk, positions, FakeData())
    engine.check_spread = lambda: _true_async()
    engine.check_funding_rate = lambda _side: _true_async()
    engine._check_loss_streak = lambda: True
    engine._check_combo_entry_filters = lambda _setup: False
    engine._check_market_context_gate = lambda _setup: (False, "ok")

    asyncio.run(engine.execute_entry(_eth_setup(), datetime(2026, 1, 1), 100.0, {}))

    pos = positions.position
    assert pos is not None
    assert pos.execution_contract == "live_risk_v1"
    assert pos.stop_loss == pytest.approx(93.5)
    assert pos.combo_max_bars == 32
    assert pos.frozen_has_take_profit is False
    assert orders.sl[0][2] == pytest.approx(93.5)
    assert orders.tp == []


def test_entry_engine_keeps_frozen_btc_stop_and_target(tmp_path):
    cfg = BotConfig()
    cfg.symbol = "BTC/USDT"
    cfg.dry_run = True
    cfg.leverage = 5
    cfg.risk_per_trade = 0.005
    cfg.min_notional = 5.0
    orders = FakeOrders()
    positions = PositionManager()
    risk = RiskEngine(cfg, state_file=tmp_path / "risk.json")
    risk.exchange = FakeExchange()
    engine = EntryEngine(cfg, FakeExchange(), orders, risk, positions, FakeData())
    engine.check_spread = lambda: _true_async()
    engine.check_funding_rate = lambda _side: _true_async()
    engine._check_loss_streak = lambda: True
    engine._check_combo_entry_filters = lambda _setup: False
    engine._check_market_context_gate = lambda _setup: (False, "ok")
    setup = TradeSetup(
        signal=Signal.LONG,
        entry_price=100.0,
        stop_loss=90.0,
        take_profit=105.0,
        atr=1.0,
        metadata={
            "frozen_execution_contract": "live_risk_v1",
            "stop_price": 90.0,
            "target_price": 105.0,
            "frozen_has_take_profit": True,
            "exit_bars": 48,
        },
    )

    asyncio.run(engine.execute_entry(setup, datetime(2026, 1, 1), 1_000.0, {}))

    assert positions.position is not None
    assert positions.position.stop_loss == pytest.approx(90.0)
    assert positions.position.take_profit == pytest.approx(105.0)
    assert positions.position.frozen_has_take_profit is True
    assert orders.sl[0][2] == pytest.approx(90.0)
    assert orders.tp[0][2] == pytest.approx(105.0)


def test_live_frozen_candidate_blocks_without_exact_liquidation_brackets(tmp_path):
    cfg = BotConfig()
    cfg.symbol = "BTC/USDT"
    cfg.leverage = 5
    cfg.dry_run = False
    cfg.risk_per_trade = 0.005
    orders = FakeOrders()
    positions = PositionManager()
    risk = RiskEngine(cfg, state_file=tmp_path / "risk.json")
    exchange = FakeExchange()
    risk.exchange = exchange
    engine = EntryEngine(cfg, exchange, orders, risk, positions, FakeData())
    engine.check_spread = lambda: _true_async()
    engine.check_funding_rate = lambda _side: _true_async()
    engine._check_loss_streak = lambda: True
    engine._check_combo_entry_filters = lambda _setup: False
    engine._check_market_context_gate = lambda _setup: (False, "ok")
    setup = TradeSetup(
        signal=Signal.LONG,
        entry_price=100.0,
        stop_loss=90.0,
        take_profit=105.0,
        atr=1.0,
        metadata={
            "frozen_execution_contract": "live_risk_v1",
            "stop_price": 90.0,
            "target_price": 105.0,
            "frozen_has_take_profit": True,
        },
    )

    # Stay above the frozen candidate's live minimum-equity gate so this test
    # reaches the independent exact-maintenance-bracket guard.
    asyncio.run(engine.execute_entry(setup, datetime(2026, 1, 1), 1_000.0, {}))

    assert positions.position is None
    assert orders.sl == []
    assert orders.tp == []


def test_live_frozen_candidate_blocks_below_minimum_live_equity(tmp_path):
    cfg = BotConfig()
    cfg.symbol = "BTC/USDT"
    cfg.leverage = 5
    cfg.dry_run = False
    cfg.risk_per_trade = 0.005
    cfg.research_live_min_equity_usdt = 130.0
    orders = FakeOrders()
    positions = PositionManager()
    risk = RiskEngine(cfg, state_file=tmp_path / "risk.json")
    exchange = FakeExchange()
    risk.exchange = exchange
    engine = EntryEngine(cfg, exchange, orders, risk, positions, FakeData())
    engine.check_spread = lambda: _true_async()
    engine.check_funding_rate = lambda _side: _true_async()
    engine._check_loss_streak = lambda: True
    engine._check_combo_entry_filters = lambda _setup: False
    engine._check_market_context_gate = lambda _setup: (False, "ok")
    setup = TradeSetup(
        signal=Signal.LONG,
        entry_price=100.0,
        stop_loss=90.0,
        take_profit=105.0,
        atr=1.0,
        metadata={
            "frozen_execution_contract": "live_risk_v1",
            "stop_price": 90.0,
            "target_price": 105.0,
            "frozen_has_take_profit": True,
        },
    )

    asyncio.run(engine.execute_entry(setup, datetime(2026, 1, 1), 129.99, {}))

    assert positions.position is None
    assert orders.sl == []
    assert orders.tp == []


def test_frozen_candidate_blocks_min_notional_when_it_breaks_risk_budget(tmp_path):
    cfg = BotConfig()
    cfg.symbol = "ETH/USDT"
    cfg.dry_run = True
    cfg.leverage = 4
    cfg.risk_per_trade = 0.005
    cfg.min_notional = 5.0
    orders = FakeOrders()
    positions = PositionManager()
    risk = RiskEngine(cfg, state_file=tmp_path / "risk.json")
    risk.exchange = FakeExchange()
    engine = EntryEngine(cfg, FakeExchange(), orders, risk, positions, FakeData())
    engine.check_spread = lambda: _true_async()
    engine.check_funding_rate = lambda _side: _true_async()
    engine._check_loss_streak = lambda: True
    engine._check_combo_entry_filters = lambda _setup: False
    engine._check_market_context_gate = lambda _setup: (False, "ok")

    asyncio.run(engine.execute_entry(_eth_setup(), datetime(2026, 1, 1), 1.0, {}))

    assert positions.position is None
    assert orders.sl == []
    assert orders.tp == []


async def _true_async():
    return True


def test_frozen_exit_contract_runs_only_fixed_time_management_checks():
    cfg = BotConfig()
    engine = object.__new__(ExitEngine)
    engine.config = cfg
    calls = []

    async def max_time(*_args):
        calls.append("max_time")
        return False

    async def forbidden(*_args):
        calls.append("forbidden")
        return True

    engine._check_max_time_exit = max_time
    engine._check_stale_exit = forbidden
    engine._check_retrace_exit = forbidden
    engine._check_signal_reversal = forbidden
    engine._check_vol_dryup_exit = forbidden
    engine._check_mom_fade_exit = forbidden
    engine._check_partial_close = forbidden
    pos = Position(
        side="buy",
        entry_price=100.0,
        size=1.0,
        stop_loss=90.0,
        take_profit=1_000.0,
        entry_time=datetime(2026, 1, 1),
        execution_contract="live_risk_v1",
    )

    assert asyncio.run(engine._run_exit_checks(pos, 101.0, 0.01)) is False
    assert calls == ["max_time"]
