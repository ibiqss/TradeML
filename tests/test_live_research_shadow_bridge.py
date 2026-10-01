# -*- coding: utf-8 -*-

import json

import pandas as pd
import pytest

from live_trading.core.config import BotConfig
from live_trading.core.liquidation_guard import evaluate_liquidation_buffer, liquidation_distance_bps
from live_trading.core.liquidation_guard import (
    evaluate_liquidation_buffer_with_brackets,
    fetch_binance_leverage_brackets,
    maintenance_rate_from_brackets,
)
from live_trading.core.research_paper import ResearchPaperBroker
from live_trading.core.risk_engine import RiskEngine
from live_trading.core.signal_engine import SignalEngine
from live_trading.core.symbol_context import create_symbol_config
from live_trading.core.research_context import add_open_interest_context
from live_trading.strategies import (
    LeveragedRotationShadowStrategy,
    NoTradeStrategy,
    RegimeShadowCandidateStrategy,
    StrategyDecision,
    build_strategy,
)


def _sol_shadow_frame(rows: int = 230) -> pd.DataFrame:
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
            "spot_perp_large_spread_z96": 0.0,
            "close_location": 0.5,
            "taker_buy_ratio": 0.5,
        },
        index=idx,
    )
    condition_idx = rows - 1 - 8
    frame.iloc[condition_idx, frame.columns.get_loc("spot_perp_flow_ready")] = True
    frame.iloc[condition_idx, frame.columns.get_loc("spot_perp_large_spread_z96")] = 1.5
    frame.iloc[condition_idx, frame.columns.get_loc("close_location")] = 0.55
    frame.iloc[condition_idx, frame.columns.get_loc("taker_buy_ratio")] = 0.50
    return frame


def _btc_shadow_frame(rows: int = 230) -> pd.DataFrame:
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


def test_no_trade_strategy_never_emits_executable_signal():
    strategy = NoTradeStrategy(BotConfig())
    decision = strategy.analyze(_sol_shadow_frame())

    assert decision.signal is None
    assert decision.metadata["execution_allowed"] is False


def test_5m_registry_dispatch_evaluates_both_high_vol_sleeves(monkeypatch):
    cfg = BotConfig(timeframe="5m")
    cfg.research_paper_components = [
        RegimeShadowCandidateStrategy.HIGH_VOL_SHORT_SWEEP,
        RegimeShadowCandidateStrategy.HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM,
    ]
    strategy = RegimeShadowCandidateStrategy(cfg)
    called: list[str] = []

    def _decision(component: str, signal: str | None = None) -> StrategyDecision:
        called.append(component)
        return StrategyDecision(
            signal=signal,
            reason=f"test_{component}",
            metadata={"component": component, "shadow_only": True},
        )

    monkeypatch.setattr(
        strategy,
        "_high_vol_short_sweep",
        lambda _frame: _decision(strategy.HIGH_VOL_SHORT_SWEEP, "SHORT"),
    )
    monkeypatch.setattr(
        strategy,
        "_high_vol_long_impulse_pullback_reclaim",
        lambda _frame: _decision(strategy.HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM),
    )
    frame = pd.DataFrame({"close": 100.0}, index=pd.date_range("2026-01-01", periods=220, freq="5min"))

    decisions = strategy.analyze_candidates(frame)

    assert set(decisions) == {
        strategy.HIGH_VOL_SHORT_SWEEP,
        strategy.HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM,
    }
    assert set(called) == set(decisions)
    assert decisions[strategy.HIGH_VOL_SHORT_SWEEP].signal == "SHORT"


def test_leveraged_rotation_shadow_requires_research_context_columns():
    cfg = BotConfig()
    cfg.symbol = "SOL/USDT"
    strategy = LeveragedRotationShadowStrategy(cfg)
    frame = _sol_shadow_frame().drop(columns=["spot_perp_large_spread_z96"])

    decision = strategy.analyze(frame)

    assert decision.signal is None
    assert decision.reason == "missing_research_context"
    assert "spot_perp_large_spread_z96" in decision.metadata["missing_columns"]


def test_leveraged_rotation_shadow_emits_sol_long_when_frozen_delay_condition_matches():
    cfg = BotConfig()
    cfg.symbol = "SOL/USDT"
    strategy = LeveragedRotationShadowStrategy(cfg)

    decision = strategy.analyze(_sol_shadow_frame())

    assert decision.signal == "LONG"
    assert decision.metadata["shadow_only"] is True
    assert decision.metadata["execution_allowed"] is False
    assert decision.metadata["exit_bars"] == 48
    assert "spot_large_spread_extreme_long" in decision.metadata["component"]


def test_leveraged_rotation_shadow_emits_btc_long_when_frozen_delay_condition_matches():
    cfg = BotConfig()
    cfg.symbol = "BTC/USDT"
    strategy = LeveragedRotationShadowStrategy(cfg)

    decision = strategy.analyze(_btc_shadow_frame())

    assert decision.signal == "LONG"
    assert decision.metadata["shadow_only"] is True
    assert decision.metadata["execution_allowed"] is False
    assert decision.metadata["exit_bars"] == 48
    assert "spot_flat_perp_panic_long" in decision.metadata["component"]


def test_signal_engine_runs_shadow_without_returning_trade_setup():
    cfg = BotConfig()
    cfg.symbol = "SOL/USDT"
    cfg.strategy_mode = "no_trade"
    cfg.ml_shadow_mode = True
    cfg.ml_shadow_strategy = "leveraged_rotation_shadow"
    engine = SignalEngine(cfg)

    setup = engine.analyze(_sol_shadow_frame())

    assert setup is None
    assert engine.last_primary_decision["signal"] is None
    assert engine.last_shadow_decision["signal"] == "LONG"
    assert engine.last_shadow_report["diverged"] is True


def test_shadow_strategy_cannot_be_primary():
    cfg = BotConfig()
    cfg.strategy_mode = "leveraged_rotation_shadow"

    with pytest.raises(RuntimeError):
        build_strategy("leveraged_rotation_shadow", cfg)


def test_research_overlay_state_persists_and_scales_after_loss(tmp_path):
    cfg = BotConfig()
    cfg.research_overlay_enabled = True
    cfg.research_overlay_loss_trigger_pct = -5.0
    cfg.research_overlay_cooldown_trades = 5
    cfg.research_overlay_cooldown_scale = 0.25
    cfg.research_symbol_leverage = {"SOLUSDT": 4, "ETHUSDT": 5}
    state = tmp_path / "risk_state.json"

    risk = RiskEngine(cfg, state_file=state)
    assert risk.research_symbol_leverage("SOL/USDT") == 4
    assert risk.research_overlay_scale() == 1.0
    assert risk.record_research_overlay_result(-5.1) is True
    assert risk.research_overlay_scale() == 0.25
    assert risk.consume_research_overlay_trade() == 0.25

    reloaded = RiskEngine(cfg, state_file=state)
    assert reloaded.research_overlay_remaining_trades == 4
    assert reloaded.research_overlay_scale() == 0.25
    assert json.loads(state.read_text())["research_overlay_remaining_trades"] == 4


def test_symbol_config_uses_research_symbol_leverage():
    cfg = BotConfig()
    cfg.leverage = 5
    cfg.research_symbol_leverage = {"SOLUSDT": 4, "ETHUSDT": 5}

    sol = create_symbol_config(cfg, "SOL/USDT")
    eth = create_symbol_config(cfg, "ETH/USDT")

    assert sol.leverage == 4
    assert eth.leverage == 5


def test_project_config_defaults_to_no_trade_and_shadow_off():
    cfg = BotConfig.from_project_config()

    assert cfg.timeframe == "1h"
    assert cfg.strategy_mode == "no_trade"
    # The retired leveraged-rotation path is never enabled by a bare bot
    # start. Shadow observation must be an explicit --shadow-paper opt-in.
    assert cfg.ml_shadow_mode is False
    assert cfg.ml_shadow_strategy == ""
    assert cfg.research_overlay_enabled is False
    assert cfg.research_paper_enabled is False
    assert cfg.research_paper_candidate_id == ""
    assert cfg.research_paper_risk_sizing_enabled is False
    assert cfg.research_paper_wallet_utilization == pytest.approx(0.85)
    assert cfg.research_paper_catastrophic_stop_pct == pytest.approx(0.065)
    assert cfg.research_paper_components == []
    assert cfg.research_warmup_bars == 220
    assert cfg.research_symbol_leverage is None
    assert cfg.research_live_execution_enabled is False


def test_open_interest_context_combines_metrics_history_with_compact_tail(tmp_path):
    idx = pd.date_range("2026-01-01", periods=8, freq="5min")
    frame = pd.DataFrame({"close": 100.0}, index=idx)
    # The compact file covers only the live tail; metrics uses create_time and
    # must backfill the earlier research rows without a forward-filled gap.
    compact_idx = pd.date_range("2026-01-01 00:30", periods=2, freq="5min")
    pd.DataFrame(
        {"timestamp": compact_idx, "sum_open_interest_value": [110.0, 111.0]}
    ).to_parquet(tmp_path / "SOLUSDT_open_interest_5m.parquet", index=False)
    metrics_idx = pd.date_range("2026-01-01", periods=8, freq="5min")
    pd.DataFrame(
        {"create_time": metrics_idx, "sum_open_interest_value": range(100, 108)}
    ).to_parquet(tmp_path / "SOLUSDT_metrics_5m.parquet", index=False)

    enriched = add_open_interest_context(frame, "SOL", timeframe="5m", futures_dir=tmp_path)

    assert enriched["open_interest_ready"].all()
    assert enriched.loc[idx[0], "oi_level"] == pytest.approx(100.0)
    assert enriched.loc[idx[6], "oi_level"] == pytest.approx(110.0)


def test_liquidation_guard_blocks_live_without_exact_exchange_model():
    result = evaluate_liquidation_buffer(
        leverage=4,
        expected_adverse_bps=700,
        min_buffer_pct=50,
        exact_exchange_model=False,
        require_exact_for_live=True,
    )

    assert result.allowed is False
    assert result.reason == "exact_exchange_liquidation_model_missing"
    assert result.buffer_pct > 0
    assert liquidation_distance_bps(4) > liquidation_distance_bps(5)


def test_liquidation_guard_allows_when_exact_model_and_buffer_pass():
    result = evaluate_liquidation_buffer(
        leverage=4,
        expected_adverse_bps=700,
        min_buffer_pct=50,
        exact_exchange_model=True,
        require_exact_for_live=True,
    )

    assert result.allowed is True
    assert result.reason == "ok"


def test_liquidation_guard_uses_exchange_bracket_maintenance_rate():
    brackets = [
        {"notionalFloor": 0, "notionalCap": 5000, "maintMarginRatio": 0.004},
        {"notionalFloor": 5000, "notionalCap": 25000, "maintMarginRatio": 0.01},
    ]

    assert maintenance_rate_from_brackets(7000, brackets) == 0.01
    result = evaluate_liquidation_buffer_with_brackets(
        leverage=5,
        expected_adverse_bps=500,
        min_buffer_pct=50,
        position_notional=7000,
        brackets=brackets,
    )

    assert result.exact_exchange_model is True
    assert result.allowed is True


def test_fetch_binance_leverage_brackets_from_raw_ccxt_endpoint():
    class FakeExchange:
        async def fapiPrivateGetLeverageBracket(self, params):
            assert params == {"symbol": "SOLUSDT"}
            return [
                {
                    "symbol": "SOLUSDT",
                    "brackets": [
                        {"notionalFloor": 0, "notionalCap": 5000, "maintMarginRatio": 0.004}
                    ],
                }
            ]

    import asyncio

    brackets = asyncio.run(fetch_binance_leverage_brackets(FakeExchange(), "SOL/USDT"))

    assert brackets[0]["maintMarginRatio"] == 0.004


def test_research_paper_broker_queues_fills_closes_and_updates_cooldown(tmp_path):
    cfg = BotConfig()
    cfg.research_overlay_enabled = True
    cfg.research_overlay_loss_trigger_pct = -5.0
    cfg.research_overlay_cooldown_trades = 5
    cfg.research_overlay_cooldown_scale = 0.25
    cfg.research_symbol_leverage = {"SOLUSDT": 4}
    cfg.research_paper_components = ["test_component"]
    risk = RiskEngine(cfg, state_file=tmp_path / "risk_state.json")
    broker = ResearchPaperBroker(tmp_path, risk)

    idx = pd.date_range("2026-01-01", periods=3, freq="h")
    frame0 = pd.DataFrame({"open": [100.0], "close": [100.0]}, index=[idx[0]])
    shadow = {
        "signal": "LONG",
        "metadata": {
            "shadow_only": True,
            "component": "test_component",
            "exit_bars": 1,
        },
    }

    queued = broker.process("SOL/USDT", idx[0], frame0, shadow)
    assert queued[0]["event_type"] == "research_paper_signal_queued"
    assert broker.state["pending"] is not None

    frame1 = pd.DataFrame({"open": [100.0], "close": [90.0]}, index=[idx[1]])
    filled = broker.process("SOL/USDT", idx[1], frame1, None)
    event_types = [event["event_type"] for event in filled]
    assert "research_paper_entry" in event_types
    assert broker.state["open"]["entry_price"] == 100.0

    frame2 = pd.DataFrame({"open": [90.0], "close": [90.0]}, index=[idx[2]])
    closed = broker.process("SOL/USDT", idx[2], frame2, None)
    exit_event = next(event for event in closed if event["event_type"] == "research_paper_exit")

    assert exit_event["pnl_pct"] == pytest.approx(-40.0)
    assert exit_event["cooldown_triggered"] is True
    assert risk.research_overlay_remaining_trades == 5
    assert broker.state["open"] is None
    assert len(broker.state["trades"]) == 1


def test_research_paper_broker_never_fills_or_advances_position_with_other_symbol_bar(tmp_path):
    cfg = BotConfig()
    cfg.research_overlay_enabled = True
    cfg.research_symbol_leverage = {"BTCUSDT": 5, "ETHUSDT": 5}
    cfg.research_paper_components = ["btc_component"]
    risk = RiskEngine(cfg, state_file=tmp_path / "risk_state.json")
    broker = ResearchPaperBroker(tmp_path, risk)

    idx = pd.date_range("2026-01-01", periods=4, freq="h")
    btc_signal_bar = pd.DataFrame({"open": [100.0], "close": [100.0]}, index=[idx[0]])
    shadow = {
        "signal": "SHORT",
        "metadata": {
            "shadow_only": True,
            "component": "btc_component",
            "exit_bars": 1,
        },
    }
    broker.process("BTC/USDT", idx[0], btc_signal_bar, shadow)

    eth_next_bar = pd.DataFrame({"open": [2_000.0], "close": [2_100.0]}, index=[idx[1]])
    assert broker.process("ETH/USDT", idx[1], eth_next_bar, None) == []
    assert broker.state["pending"] is not None
    assert broker.state["open"] is None

    btc_entry_bar = pd.DataFrame({"open": [101.0], "close": [99.0]}, index=[idx[1]])
    filled = broker.process("BTC/USDT", idx[1], btc_entry_bar, None)
    assert [event["event_type"] for event in filled] == ["research_paper_entry"]
    assert broker.state["open"]["entry_price"] == 101.0

    eth_exit_bar = pd.DataFrame({"open": [2_100.0], "close": [2_200.0]}, index=[idx[2]])
    assert broker.process("ETH/USDT", idx[2], eth_exit_bar, None) == []
    assert broker.state["open"]["bars_held"] == 0
    assert broker.state["open"]["symbol"] == "BTC/USDT"

    btc_exit_bar = pd.DataFrame({"open": [99.0], "close": [90.0]}, index=[idx[2]])
    closed = broker.process("BTC/USDT", idx[2], btc_exit_bar, None)
    assert [event["event_type"] for event in closed] == ["research_paper_exit"]
    assert broker.state["open"] is None
    assert broker.state["trades"][0]["exit_price"] == 90.0


def test_research_paper_broker_keeps_same_symbol_cross_sleeve_lifecycles_independent(tmp_path):
    cfg = BotConfig()
    cfg.research_overlay_enabled = True
    cfg.research_paper_components = ["sideways_long", "high_vol_short"]
    risk = RiskEngine(cfg, state_file=tmp_path / "risk_state.json")
    broker = ResearchPaperBroker(tmp_path, risk)

    idx = pd.date_range("2026-01-01", periods=3, freq="h")
    bar = pd.DataFrame({"open": [100.0], "close": [100.0]}, index=[idx[0]])
    first = broker.process(
        "ETH/USDT",
        idx[0],
        bar,
        {"signal": "LONG", "metadata": {"shadow_only": True, "component": "sideways_long", "exit_bars": 4}},
    )
    assert first[0]["event_type"] == "research_paper_signal_queued"

    # Different sleeves may use different clocks and must not silently block
    # each other.  Aggregate exposure caps are a separate portfolio concern.
    second = broker.process(
        "ETH/USDT",
        idx[1],
        pd.DataFrame({"open": [100.0], "close": [100.0]}, index=[idx[1]]),
        {"signal": "SHORT", "metadata": {"shadow_only": True, "component": "high_vol_short", "exit_bars": 4}},
    )
    assert any(item.get("event_type") == "research_paper_signal_queued" for item in second)
    assert set(broker.state["lifecycles"]) == {
        "ETHUSDT::sideways_long",
        "ETHUSDT::high_vol_short",
    }


def test_research_paper_broker_applies_research_costs_and_intrabar_stop(tmp_path):
    cfg = BotConfig()
    cfg.research_overlay_enabled = True
    cfg.research_symbol_leverage = {"BTCUSDT": 5}
    cfg.research_paper_components = ["btc_stop_component"]
    risk = RiskEngine(cfg, state_file=tmp_path / "risk_state.json")
    broker = ResearchPaperBroker(tmp_path, risk)

    idx = pd.date_range("2026-01-01", periods=2, freq="h")
    signal_bar = pd.DataFrame(
        {"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0]},
        index=[idx[0]],
    )
    shadow = {
        "signal": "LONG",
        "metadata": {
            "shadow_only": True,
            "component": "btc_stop_component",
            "exit_bars": 48,
            "exit_model": "mid20_stop_low20_or_fixed",
            "stop_price": 95.0,
            "target_price": 110.0,
            "fee_bps_round_trip": 10.0,
            "slippage_bps_per_side": 5.0,
            "execution_stress_bps": 20.0,
        },
    }
    broker.process("BTC/USDT", idx[0], signal_bar, shadow)

    entry_bar = pd.DataFrame(
        {"open": [100.0], "high": [101.0], "low": [94.0], "close": [96.0]},
        index=[idx[1]],
    )
    events = broker.process("BTC/USDT", idx[1], entry_bar, None)
    entry = next(event for event in events if event["event_type"] == "research_paper_entry")
    closed = next(event for event in events if event["event_type"] == "research_paper_exit")

    assert entry["entry_price"] == pytest.approx(100.05)
    assert closed["exit_reason"] == "SL"
    assert closed["exit_price"] == pytest.approx(94.9525)
    expected_net = (94.9525 / 100.05 - 1.0) - 30.0 / 10000.0
    assert closed["pnl_pct"] == pytest.approx(expected_net * 5.0 * 100.0)


def test_research_paper_broker_risk_sizes_from_stop_distance(tmp_path):
    cfg = BotConfig()
    cfg.risk_per_trade = 0.005
    cfg.research_paper_risk_sizing_enabled = True
    cfg.research_paper_wallet_utilization = 0.85
    cfg.research_paper_candidate_id = "risk_v1"
    cfg.research_symbol_leverage = {"ETHUSDT": 4}
    cfg.research_paper_components = ["eth_component"]
    risk = RiskEngine(cfg, state_file=tmp_path / "risk_state.json")
    broker = ResearchPaperBroker(tmp_path, risk)

    idx = pd.date_range("2026-01-01", periods=3, freq="h")
    signal_bar = pd.DataFrame(
        {"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0]},
        index=[idx[0]],
    )
    shadow = {
        "signal": "LONG",
        "metadata": {
            "shadow_only": True,
            "component": "eth_component",
            "exit_bars": 1,
            "catastrophic_stop_pct": 0.10,
        },
    }
    broker.process("ETH/USDT", idx[0], signal_bar, shadow)
    entry_bar = pd.DataFrame(
        {"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0]},
        index=[idx[1]],
    )
    entry = broker.process("ETH/USDT", idx[1], entry_bar, None)[0]

    assert entry["candidate_id"] == "risk_v1"
    assert entry["stop_price"] == pytest.approx(90.0)
    assert entry["stop_pct"] == pytest.approx(0.10)
    assert entry["notional_multiple"] == pytest.approx(0.005 / 0.104)

    exit_bar = pd.DataFrame(
        {"open": [110.0], "high": [111.0], "low": [109.0], "close": [110.0]},
        index=[idx[2]],
    )
    closed = broker.process("ETH/USDT", idx[2], exit_bar, None)[0]
    assert closed["pnl_pct"] == pytest.approx((0.005 / 0.104) * 10.0)


def test_research_paper_broker_blocks_risk_sized_fill_without_stop(tmp_path):
    cfg = BotConfig()
    cfg.research_paper_risk_sizing_enabled = True
    cfg.research_symbol_leverage = {"BTCUSDT": 5}
    cfg.research_paper_components = ["missing_stop"]
    risk = RiskEngine(cfg, state_file=tmp_path / "risk_state.json")
    broker = ResearchPaperBroker(tmp_path, risk)
    idx = pd.date_range("2026-01-01", periods=2, freq="h")
    bar = pd.DataFrame({"open": [100.0], "close": [100.0]}, index=[idx[0]])
    broker.process(
        "BTC/USDT",
        idx[0],
        bar,
        {"signal": "LONG", "metadata": {"shadow_only": True, "component": "missing_stop"}},
    )
    next_bar = pd.DataFrame({"open": [100.0], "close": [100.0]}, index=[idx[1]])
    events = broker.process("BTC/USDT", idx[1], next_bar, None)

    assert events[0]["reason"] == "missing_stop_for_risk_sizing"
    assert broker.state["open"] is None


def test_btc_shadow_decision_carries_frozen_exit_contract():
    cfg = BotConfig()
    cfg.symbol = "BTC/USDT"
    strategy = LeveragedRotationShadowStrategy(cfg)
    frame = _btc_shadow_frame(rows=230)
    frame["mid20"] = 105.0
    frame["low20_prev"] = 90.0
    idx = len(frame) - 1 - 4
    frame.iloc[idx, frame.columns.get_loc("spot_perp_flow_ready")] = True
    frame.iloc[idx, frame.columns.get_loc("perp_agg_delta_ratio")] = -0.20
    frame.iloc[idx, frame.columns.get_loc("spot_agg_delta_ratio")] = 0.0
    frame.iloc[idx, frame.columns.get_loc("premium_z96")] = -1.0
    frame.iloc[idx, frame.columns.get_loc("close_location")] = 0.70

    decision = strategy.analyze(frame)

    assert decision.signal == "LONG"
    assert decision.metadata["exit_model"] == "mid20_stop_low20_or_fixed"
    assert decision.metadata["target_price"] == 105.0
    assert decision.metadata["stop_price"] == 90.0
    assert decision.metadata["fee_bps_round_trip"] == 10.0
    assert decision.metadata["slippage_bps_per_side"] == 5.0
    assert decision.metadata["execution_stress_bps"] == 20.0


def test_eth_frozen_component_carries_catastrophic_stop_contract():
    cfg = BotConfig()
    cfg.symbol = "ETH/USDT"
    cfg.research_paper_catastrophic_stop_pct = 0.065
    strategy = LeveragedRotationShadowStrategy(cfg)
    frame = _sol_shadow_frame(rows=230).rename(
        columns={"spot_perp_large_spread_z96": "premium_z96"}
    )
    frame["premium_delta4"] = 0.0
    frame["ema21_reclaim"] = False
    idx = len(frame) - 1 - 6
    frame.iloc[idx, frame.columns.get_loc("premium_z96")] = -2.0
    frame.iloc[idx, frame.columns.get_loc("premium_delta4")] = 0.1
    frame.iloc[idx, frame.columns.get_loc("close_location")] = 0.60
    frame.iloc[idx, frame.columns.get_loc("taker_buy_ratio")] = 0.50

    decision = strategy.analyze(frame)

    assert decision.signal == "LONG"
    assert decision.metadata["component"] == "context::premium_discount_reclaim_long::d6::x32::fixed"
    assert decision.metadata["catastrophic_stop_pct"] == pytest.approx(0.065)
