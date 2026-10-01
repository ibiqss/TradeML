import json

import pandas as pd
import pytest

from live_trading.core.config import BotConfig
from live_trading.core.decision_ledger import DecisionLedger
from live_trading.core.research_paper import ResearchPaperBroker
from live_trading.core.risk_engine import RiskEngine
from live_trading.live_botv2 import configure_shadow_paper


def _broker(tmp_path):
    config = BotConfig()
    config.research_overlay_enabled = True
    config.research_symbol_leverage = {"SOLUSDT": 1}
    config.research_paper_components = ["persistent_component"]
    risk = RiskEngine(config, state_file=tmp_path / "risk_state.json")
    return ResearchPaperBroker(tmp_path, risk, project_root=tmp_path)


def _bar(timestamp, price=100.0):
    return pd.DataFrame(
        {"open": [price], "high": [price + 1], "low": [price - 1], "close": [price]},
        index=[pd.Timestamp(timestamp)],
    )


def _shadow():
    return {
        "signal": "LONG",
        "metadata": {
            "shadow_only": True,
            "component": "persistent_component",
            "candidate_id": "PERSISTENT_CANDIDATE",
            "exit_bars": 3,
        },
    }


def test_paper_state_survives_new_broker_instance(tmp_path):
    first = _broker(tmp_path)
    first.process("SOL/USDT", "2026-08-12T00:00:00+00:00", _bar("2026-08-12T00:00:00+00:00"), _shadow())
    assert first.state["pending"] is not None

    second = _broker(tmp_path)
    assert second.state["pending"]["candidate_id"] == "PERSISTENT_CANDIDATE"
    assert (tmp_path / "research_paper_state.json").exists()


def test_paper_signal_uses_analyzed_closed_bar_not_open_candle_clock(tmp_path):
    broker = _broker(tmp_path)
    broker.process(
        "SOL/USDT",
        "2026-08-12T01:00:00+00:00",
        _bar("2026-08-12T00:00:00+00:00"),
        _shadow(),
    )
    assert pd.Timestamp(broker.state["pending"]["signal_time"]) == pd.Timestamp(
        "2026-08-12T00:00:00+00:00"
    )
    events = broker.process(
        "SOL/USDT",
        "2026-08-12T02:00:00+00:00",
        _bar("2026-08-12T01:00:00+00:00"),
        None,
    )
    entry = next(event for event in events if event["event_type"] == "research_paper_entry")
    assert pd.Timestamp(entry["entry_time"]) == pd.Timestamp("2026-08-12T01:00:00+00:00")


def test_restart_compatibility_open_copy_is_not_double_counted(tmp_path):
    state = {
        "pending": None,
        "open": {
            "symbol": "SOL/USDT",
            "component": "persistent_component",
            "candidate_id": "PERSISTENT_CANDIDATE",
            "signal_time": "2026-08-12T00:00:00+00:00",
            "entry_time": "2026-08-12T01:00:00+00:00",
            "unrealized_pnl_pct": 1.0,
            "unrealized_pnl_usdt": 1.0,
        },
        "lifecycles": {
            "SOLUSDT::persistent_component": {
                "symbol": "SOL/USDT",
                "open": {
                    "symbol": "SOL/USDT",
                    "component": "persistent_component",
                    "candidate_id": "PERSISTENT_CANDIDATE",
                    "signal_time": "2026-08-12T00:00:00+00:00",
                    "entry_time": "2026-08-12T01:00:00+00:00",
                    "unrealized_pnl_pct": 1.0,
                    "unrealized_pnl_usdt": 1.0,
                },
            }
        },
        "trades": [],
    }
    (tmp_path / "research_paper_state.json").write_text(json.dumps(state), encoding="utf-8")
    broker = _broker(tmp_path)
    assert broker.state["portfolio"]["open_positions"] == 1
    assert broker.state["portfolio"]["unrealized_pnl_usdt"] == 1.0


def test_corrupt_json_export_recovers_latest_committed_sqlite_state(tmp_path):
    broker = _broker(tmp_path)
    broker.process("SOL/USDT", "2026-08-12T00:00:00+00:00", _bar("2026-08-12T00:00:00+00:00"), _shadow())
    broker.process("SOL/USDT", "2026-08-12T01:00:00+00:00", _bar("2026-08-12T01:00:00+00:00"), None)
    path = tmp_path / "research_paper_state.json"
    backup = path.with_suffix(path.suffix + ".bak")
    assert backup.exists()
    path.write_text("{truncated", encoding="utf-8")

    restored = _broker(tmp_path)
    assert restored.state["pending"] is None
    assert restored.state["open"] is not None
    assert restored.state["open"]["entry_time"] == "2026-08-12T01:00:00+00:00"


def test_decision_ledger_append_is_restart_readable(tmp_path):
    ledger = DecisionLedger(tmp_path)
    ledger.append("signal_decision", {"symbol": "SOL/USDT", "decision_state": "signal_none"})
    ledger.append("research_paper_signal_queued", {"symbol": "SOL/USDT", "side": "LONG"})

    restarted = DecisionLedger(tmp_path)
    rows = restarted.load_recent()
    assert [row["event_type"] for row in rows] == ["signal_decision", "research_paper_signal_queued"]
    assert all(json.dumps(row, ensure_ascii=False) for row in rows)


def test_shadow_contract_forces_dry_run_even_when_live_mode_was_inherited():
    config = BotConfig(dry_run=False)
    configure_shadow_paper(config)
    assert config.dry_run is True
    assert config.exchange_environment == "paper"
    assert config.strategy_mode == "no_trade"
    assert config.research_paper_enabled is True
    # The reset is intentional: no archived strategy may silently restart.
    assert config.research_paper_components == []
    assert config.symbols in (None, [])


def test_registry_backed_broker_loads_bundle_lineage_for_each_component(tmp_path):
    from tests.shadow_bundle_fixture import make_bundle
    candidates = []
    components = set()
    for name in ("SYNTHETIC_A", "SYNTHETIC_B"):
        path, bundle = make_bundle(tmp_path / name, name)
        components.add(bundle["component"])
        candidates.append(dict(candidate_id=name, candidate_version="test_v1",
            status="SHADOW_OBSERVATION_ALLOWED", paper_component=bundle["component"], shadow_bundle=str(path)))
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps(dict(candidates=candidates)), encoding="utf-8")
    config = BotConfig()
    config.research_paper_enabled = True
    config.research_paper_components = sorted(components)
    config.research_paper_registry_path = str(registry)
    broker = ResearchPaperBroker(
        tmp_path,
        RiskEngine(config, state_file=tmp_path / "risk_state.json"),
        project_root=tmp_path,
    )

    assert set(broker.bundles_by_component) == components, broker.bundle_load_error
    run = broker.runtime_store.get_run()
    assert run is not None
    assert run["candidate_id"] == "SHADOW_PAPER_REGISTRY"
    assert run["bundle_id"].startswith("registry:")


def test_restart_catch_up_fills_and_closes_missed_paper_trade(tmp_path):
    first = _broker(tmp_path)
    first.process("SOL/USDT", "2026-08-12T00:00:00+00:00", _bar("2026-08-12T00:00:00+00:00"), {**_shadow(), "metadata": {**_shadow()["metadata"], "exit_bars": 1}})

    restarted = _broker(tmp_path)
    frame = pd.concat([
        _bar("2026-08-12T00:00:00+00:00", 100.0),
        _bar("2026-08-12T01:00:00+00:00", 101.0),
        _bar("2026-08-12T02:00:00+00:00", 102.0),
        _bar("2026-08-12T03:00:00+00:00", 103.0),
    ])
    events = restarted.catch_up("SOL/USDT", frame)
    assert events[0]["event_type"] == "research_paper_recovery"
    assert events[0]["bars_replayed"] == 2
    assert any(event["event_type"] == "research_paper_entry" for event in events)
    assert any(event["event_type"] == "research_paper_exit" for event in events)
    assert restarted.state["open"] is None
    assert len(restarted.state["trades"]) == 1
    assert restarted.last_processed_candle("SOL/USDT").startswith("2026-08-12T02:00:00")


def test_fresh_shadow_runtime_initializes_at_current_bar_without_warmup_replay(tmp_path):
    broker = _broker(tmp_path)
    frame = pd.concat([
        _bar("2026-08-12T00:00:00+00:00"),
        _bar("2026-08-12T01:00:00+00:00"),
        _bar("2026-08-12T02:00:00+00:00"),
    ])

    events = broker.catch_up("SOL/USDT", frame)

    assert events[0]["status"] == "INITIALIZED_CURRENT"
    assert events[0]["bars_replayed"] == 0
    assert broker.state["trades"] == []
    assert broker.state["last_processed"]["SOLUSDT"].startswith("2026-08-12T01:00:00")


def test_open_at_pause_blocks_new_processing_until_reconciled(tmp_path):
    state_path = tmp_path / "research_paper_state.json"
    state_path.write_text(json.dumps({
        "pending": None,
        "open": {"symbol": "ETH/USDT", "side": "SHORT", "component": "legacy"},
        "open_status": "OPEN_AT_PAUSE",
        "reconciliation_status": "RECONCILIATION_REQUIRED",
        "trades": [],
    }), encoding="utf-8")
    broker = _broker(tmp_path)
    events = broker.process("ETH/USDT", "2026-08-12T00:00:00+00:00", _bar("2026-08-12T00:00:00+00:00"), _shadow())
    assert events[0]["reason"] == "reconciliation_required"


def test_restart_catch_up_does_not_replay_latest_signal_twice(tmp_path):
    first = _broker(tmp_path)
    first.process("SOL/USDT", "2026-08-12T00:00:00+00:00", _bar("2026-08-12T00:00:00+00:00"), _shadow())
    restarted = _broker(tmp_path)
    frame = pd.concat([_bar("2026-08-12T00:00:00+00:00"), _bar("2026-08-12T01:00:00+00:00")])
    recovery = restarted.catch_up("SOL/USDT", frame)
    assert recovery[0]["bars_replayed"] == 0
    assert restarted.last_processed_candle("SOL/USDT").startswith("2026-08-12T00:00:00")
    assert restarted.process("SOL/USDT", "2026-08-12T01:00:00+00:00", _bar("2026-08-12T01:00:00+00:00"), _shadow())


def test_recovery_frames_are_prefixes_and_leave_latest_for_signal_path(tmp_path):
    first = _broker(tmp_path)
    first.process("SOL/USDT", "2026-08-12T00:00:00+00:00", _bar("2026-08-12T00:00:00+00:00"), _shadow())
    restarted = _broker(tmp_path)
    frame = pd.concat([_bar("2026-08-12T00:00:00+00:00"), _bar("2026-08-12T01:00:00+00:00"), _bar("2026-08-12T02:00:00+00:00")])
    rows = restarted.recovery_frames("SOL/USDT", frame)
    assert [stamp.strftime("%H:%M") for stamp, _ in rows] == ["01:00"]
    assert len(rows[0][1]) == 2
    assert rows[0][1].index[-1].strftime("%H:%M") == "01:00"


def test_legacy_state_with_open_position_can_be_anchored_without_warmup_replay(tmp_path):
    state_path = tmp_path / "research_paper_state.json"
    state_path.write_text(
        json.dumps({
            "pending": None,
            "open": {"symbol": "SOL/USDT", "entry_time": "2026-08-12T01:00:00"},
            "trades": [],
        }),
        encoding="utf-8",
    )
    broker = _broker(tmp_path)
    assert broker.last_processed_candle("SOL/USDT") is None
    assert broker.bootstrap_checkpoint("SOL/USDT", "2026-08-12T01:00:00") is True
    assert broker.last_processed_candle("SOL/USDT").startswith("2026-08-12T01:00:00")
    assert broker.bootstrap_checkpoint("SOL/USDT", "2026-08-12T02:00:00") is False


def test_restart_catch_up_blocks_on_missing_closed_candle(tmp_path):
    first = _broker(tmp_path)
    first.process("SOL/USDT", "2026-08-12T00:00:00+00:00", _bar("2026-08-12T00:00:00+00:00"), _shadow())
    restarted = _broker(tmp_path)
    frame = pd.concat([
        _bar("2026-08-12T00:00:00+00:00"),
        _bar("2026-08-12T02:00:00+00:00"),
    ])
    events = restarted.catch_up("SOL/USDT", frame)
    assert events[0]["status"] == "INCOMPLETE_RECOVERY"
    assert restarted.recovery_ready() is False
    assert restarted.last_processed_candle("SOL/USDT").startswith("2026-08-12T00:00:00")


def test_restart_catch_up_blocks_on_internal_candle_gap(tmp_path):
    first = _broker(tmp_path)
    first.process("SOL/USDT", "2026-08-12T00:00:00+00:00", _bar("2026-08-12T00:00:00+00:00"), _shadow())
    restarted = _broker(tmp_path)
    frame = pd.concat([
        _bar("2026-08-12T00:00:00+00:00"),
        _bar("2026-08-12T01:00:00+00:00"),
        _bar("2026-08-12T03:00:00+00:00"),
        _bar("2026-08-12T04:00:00+00:00"),
    ])
    events = restarted.catch_up("SOL/USDT", frame)
    assert events[0]["status"] == "INCOMPLETE_RECOVERY"
    assert events[0]["reason"] == "candle_gap"
    assert events[0]["expected_next_candle"].startswith("2026-08-12T02:00:00")
    assert restarted.recovery_ready() is False


def test_symbol_lifecycles_are_isolated_by_component(tmp_path):
    config = BotConfig()
    config.research_overlay_enabled = True
    config.research_symbol_leverage = {"SOLUSDT": 1}
    config.research_paper_components = ["sleeve_a", "sleeve_b"]
    broker = ResearchPaperBroker(tmp_path, RiskEngine(config, state_file=tmp_path / "risk_state.json"))
    first = {**_shadow(), "metadata": {**_shadow()["metadata"], "component": "sleeve_a", "candidate_id": "A"}}
    second = {**_shadow(), "metadata": {**_shadow()["metadata"], "component": "sleeve_b", "candidate_id": "B"}}
    broker.process("SOL/USDT", "2026-08-12T00:00:00+00:00", _bar("2026-08-12T00:00:00+00:00"), first)
    broker.process("SOL/USDT", "2026-08-12T00:00:00+00:00", _bar("2026-08-12T00:00:00+00:00"), second)
    assert set(broker.state["lifecycles"]) == {"SOLUSDT::sleeve_a", "SOLUSDT::sleeve_b"}
    assert broker.state["lifecycles"]["SOLUSDT::sleeve_a"]["pending"]["candidate_id"] == "A"
    assert broker.state["lifecycles"]["SOLUSDT::sleeve_b"]["pending"]["candidate_id"] == "B"


def test_broker_processes_coincident_component_decisions_in_one_candle(tmp_path):
    config = BotConfig()
    config.research_overlay_enabled = True
    config.research_symbol_leverage = {"SOLUSDT": 1}
    config.research_paper_components = ["sleeve_a", "sleeve_b"]
    broker = ResearchPaperBroker(tmp_path, RiskEngine(config, state_file=tmp_path / "risk_state.json"))
    decisions = [
        {"signal": "LONG", "metadata": {"shadow_only": True, "component": "sleeve_a", "candidate_id": "A", "exit_bars": 3}},
        {"signal": "SHORT", "metadata": {"shadow_only": True, "component": "sleeve_b", "candidate_id": "B", "exit_bars": 3}},
    ]

    events = broker.process("SOL/USDT", "2026-08-12T00:00:00+00:00", _bar("2026-08-12T00:00:00+00:00"), decisions)

    assert {event["event_type"] for event in events} == {"research_paper_signal_queued"}
    assert broker.state["lifecycles"]["SOLUSDT::sleeve_a"]["pending"]["candidate_id"] == "A"
    assert broker.state["lifecycles"]["SOLUSDT::sleeve_b"]["pending"]["candidate_id"] == "B"


def test_symbol_lifecycles_each_advance_and_exit_after_coincident_signals(tmp_path):
    config = BotConfig()
    config.research_overlay_enabled = True
    config.research_symbol_leverage = {"SOLUSDT": 1}
    config.research_paper_components = ["sleeve_a", "sleeve_b"]
    broker = ResearchPaperBroker(tmp_path, RiskEngine(config, state_file=tmp_path / "risk_state.json"))
    first = {**_shadow(), "metadata": {**_shadow()["metadata"], "component": "sleeve_a", "candidate_id": "A", "exit_bars": 3}}
    second = {**_shadow(), "metadata": {**_shadow()["metadata"], "component": "sleeve_b", "candidate_id": "B", "exit_bars": 3}}
    broker.process("SOL/USDT", "2026-08-12T00:00:00+00:00", _bar("2026-08-12T00:00:00+00:00"), first)
    broker.process("SOL/USDT", "2026-08-12T00:00:00+00:00", _bar("2026-08-12T00:00:00+00:00"), second)

    # The next bar must fill both independent pending states, not only the
    # compatibility view belonging to the first sleeve.
    broker.process("SOL/USDT", "2026-08-12T01:00:00+00:00", _bar("2026-08-12T01:00:00+00:00"), None)
    assert all(item["open"] is not None for item in broker.state["lifecycles"].values())
    assert {item["open"]["candidate_id"] for item in broker.state["lifecycles"].values()} == {"A", "B"}

    broker.process("SOL/USDT", "2026-08-12T02:00:00+00:00", _bar("2026-08-12T02:00:00+00:00"), None)
    broker.process("SOL/USDT", "2026-08-12T03:00:00+00:00", _bar("2026-08-12T03:00:00+00:00"), None)
    closed = broker.process("SOL/USDT", "2026-08-12T04:00:00+00:00", _bar("2026-08-12T04:00:00+00:00"), None)
    assert [event["event_type"] for event in closed] == ["research_paper_exit", "research_paper_exit"]
    assert len(broker.state["trades"]) == 2


def test_required_context_missing_blocks_bundle_signal(tmp_path):
    config = BotConfig()
    config.research_overlay_enabled = True
    config.research_symbol_leverage = {"SOLUSDT": 1}
    config.research_paper_components = ["persistent_component"]
    config.research_paper_bundle_path = str(tmp_path / "bundle.json")
    (tmp_path / "bundle.json").write_text(json.dumps({
        "bundle_id": "b", "run_id": "r", "candidate_id": "c", "candidate_version": "v1",
        "blueprint_hash": "bp", "artifact_manifest_hash": "am",
        "execution_profile": {
            "profile_id": "p", "timeframe": "1h", "horizon_bars": 2,
            "entry_rule": "signal_N_to_next_candle_N_plus_1_open",
            "exit_index_rule": "entry_index_plus_horizon_minus_1",
            "pnl_units": "gross_return_bps_net_return_bps_wallet_pnl_usdt",
        }, "symbols": ["SOL/USDT"],
        "sleeve": "s", "component": "persistent_component", "side": "LONG", "timeframe": "1h",
        "parity_scenario_id": "s:base:canonical", "validation_status": "PASS",
        "strategy_parameters": {
            "entry_policy": {"signal_source": "test", "entry_rule": "next_open", "timeframe": "1h"},
            "exit_policy": {"type": "fixed_plus_protection", "max_horizon_bars": 2, "stop_policy": "atr", "target_policy": "none", "stop_atr_mult": 2.0, "target_rr": 0.0, "time_stop_bars": 2, "same_bar_priority": "stop_before_target"},
            "risk_policy": {"sizing_mode": "fixed_notional", "leverage": 1, "max_loss_pct": 5, "max_symbol_exposure": 1, "max_sleeve_exposure": 1},
            "portfolio_policy": {"max_positions_per_symbol": 1, "reentry_cooldown_bars": 1, "conflict_policy": "one_position_per_symbol"},
            "data_policy": {"required_context": ["oi", "funding"], "stale_policy": "block", "gap_policy": "block"},
            "execution_policy": {"fee_bps_per_side": 5, "slippage_bps_per_side": 5, "scenario": "base", "live_execution_enabled": False},
        },
        "required_context": ["oi", "funding"], "live_execution_enabled": False,
        "live_eligibility": "LIVE_INELIGIBLE", "status": "SHADOW_OBSERVATION_ALLOWED",
    }), encoding="utf-8")
    broker = ResearchPaperBroker(tmp_path, RiskEngine(config, state_file=tmp_path / "risk_state.json"))
    events = broker.process("SOL/USDT", "2026-08-12T00:00:00+00:00", _bar("2026-08-12T00:00:00+00:00"), _shadow())
    assert events[0]["reason"] == "invalid_shadow_bundle"


def test_structural_plus_time_stop_uses_closed_reference_level_and_hard_guard(tmp_path):
    config = BotConfig()
    config.research_overlay_enabled = True
    config.research_symbol_leverage = {"SOLUSDT": 10}
    config.research_paper_components = ["structural_component"]
    broker = ResearchPaperBroker(tmp_path, RiskEngine(config, state_file=tmp_path / "risk_state.json"))
    idx = pd.date_range("2026-08-20", periods=2, freq="h", tz="UTC")
    signal = pd.DataFrame({"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0]}, index=[idx[0]])
    broker.process("SOL/USDT", idx[0], signal, {"signal": "LONG", "metadata": {
        "shadow_only": True, "component": "structural_component", "exit_bars": 48,
        "stop_policy": "structural_plus_time", "structural_level": "low20_prev",
        "structural_buffer_atr": 0.25, "structural_trigger": "intrabar", "catastrophic_stop_pct": 0.073,
        "signal_atr": 4.0, "signal_low20_prev": 98.0,
    }})
    events = broker.process("SOL/USDT", idx[1], pd.DataFrame({"open": [100.0], "high": [101.0], "low": [96.0], "close": [97.0]}, index=[idx[1]]), None)
    entry = next(item for item in events if item["event_type"] == "research_paper_entry")
    exit_event = next(item for item in events if item["event_type"] == "research_paper_exit")
    assert entry["structural_stop_price"] == pytest.approx(97.0)
    assert entry["catastrophic_guard_price"] < entry["structural_stop_price"]
    assert exit_event["exit_reason"] == "STRUCTURAL_STOP"


def test_structural_close_confirmation_and_time_failure_fill_next_open(tmp_path):
    config = BotConfig()
    config.research_overlay_enabled = True
    config.research_symbol_leverage = {"ETHUSDT": 1}
    config.research_paper_components = ["structural_time_component"]
    broker = ResearchPaperBroker(tmp_path, RiskEngine(config, state_file=tmp_path / "risk_state.json"))
    idx = pd.date_range("2026-08-20", periods=5, freq="h", tz="UTC")
    meta = {
        "shadow_only": True, "component": "structural_time_component", "exit_bars": 48,
        "stop_policy": "structural_plus_time", "structural_level": "low20_prev", "structural_buffer_atr": 0.0,
        "structural_trigger": "close1", "signal_atr": 1.0, "signal_low20_prev": 90.0,
        "time_arm_bars": 1, "time_confirm_bars": 2, "time_persistence_bars": 1,
        "time_arm_threshold_bps": 0.0, "time_confirm_threshold_bps": -50.0, "time_mode": "flow_neg",
    }
    broker.process("ETH/USDT", idx[0], pd.DataFrame({"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0]}, index=[idx[0]]), {"signal": "LONG", "metadata": meta})
    broker.process("ETH/USDT", idx[1], pd.DataFrame({"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0], "flow_delta": [0.0], "ema24": [99.0]}, index=[idx[1]]), None)
    assert broker.process("ETH/USDT", idx[2], pd.DataFrame({"open": [99.0], "high": [99.0], "low": [97.0], "close": [98.0], "flow_delta": [-0.1], "ema24": [99.0]}, index=[idx[2]]), None) == []
    assert broker.process("ETH/USDT", idx[3], pd.DataFrame({"open": [98.0], "high": [99.0], "low": [96.0], "close": [97.0], "flow_delta": [-0.1], "ema24": [99.0]}, index=[idx[3]]), None) == []
    events = broker.process("ETH/USDT", idx[4], pd.DataFrame({"open": [97.0], "high": [98.0], "low": [96.0], "close": [97.0], "flow_delta": [-0.1], "ema24": [99.0]}, index=[idx[4]]), None)
    exit_event = next(item for item in events if item["event_type"] == "research_paper_exit")
    assert exit_event["exit_reason"] == "TIME_THESIS_CONFIRM"
    assert exit_event["raw_exit_price"] == pytest.approx(97.0)
