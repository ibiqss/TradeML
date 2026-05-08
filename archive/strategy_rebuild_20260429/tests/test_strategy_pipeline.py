# -*- coding: utf-8 -*-
"""Tests for strategy routing and shadow-mode behavior."""

import pytest
import json
import os

pytestmark = pytest.mark.integration
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from live_trading.core.config import BotConfig
from live_trading.core.decision_ledger import (
    DecisionLedger,
    summarize_runtime_artifacts,
)
from live_trading.core.models import Signal
from live_trading.core.signal_engine import SignalEngine
from live_trading.core.strategy_builder import StrategyRulesLoader
from live_trading.strategies.base import StrategyDecision
from live_trading.strategies.factory import build_strategy
from live_trading.strategies.indicator_combo import IndicatorComboStrategy
import live_trading.strategies.indicator_combo as indicator_combo_module
from ml.signal_screener import SignalReport, _aggregate_summaries
from analysis.replay_runtime_session import replay_runtime
from analysis.scoring import get_pipeline_execution_defaults
from scripts.promote_strategy import _validate_candidate
from scripts.finalize_graduation import main as finalize_graduation_main
from strategy.active_strategy import active_pointer_path, strategy_file_candidates


def _dummy_df(rows: int = 220) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=rows, freq="15min")
    return pd.DataFrame(
        {
            "open": [100.0] * rows,
            "high": [101.0] * rows,
            "low": [99.0] * rows,
            "close": [100.5] * rows,
            "volume": [10.0] * rows,
        },
        index=idx,
    )


def test_factory_builds_indicator_combo_strategy():
    """Factory should return IndicatorComboStrategy by default."""
    config = BotConfig(strategy_mode="indicator_combo")
    strategy = build_strategy("indicator_combo", config)
    assert strategy.name == "indicator_combo"
    assert isinstance(strategy, IndicatorComboStrategy)


def test_signal_engine_uses_primary_strategy_and_records_shadow():
    config = BotConfig(
        strategy_mode="ml_rules", ml_shadow_mode=True, ml_shadow_strategy="ml_rules"
    )
    engine = SignalEngine(config)

    primary = MagicMock()
    primary.name = "ml_rules"
    primary.analyze.return_value = StrategyDecision(
        signal="LONG", atr=1.0, confidence=0.92, reason="PRIMARY"
    )
    shadow = MagicMock()
    shadow.name = "ml_rules"
    shadow.analyze.return_value = StrategyDecision(
        signal="LONG", atr=1.2, confidence=0.61, reason="SHADOW"
    )

    engine.primary_strategy = primary
    engine.shadow_strategy = shadow

    setup = engine.analyze(_dummy_df())
    assert setup is not None
    assert setup.signal == Signal.LONG
    assert setup.confidence == 0.92
    assert engine.shadow_stats["samples"] == 1
    assert engine.shadow_stats["agreements"] == 1


def test_signal_engine_shadow_only_does_not_open_trade():
    config = BotConfig(
        strategy_mode="ml_rules", ml_shadow_mode=True, ml_shadow_strategy="ml_rules"
    )
    engine = SignalEngine(config)

    primary = MagicMock()
    primary.name = "ml_rules"
    primary.analyze.return_value = None
    shadow = MagicMock()
    shadow.name = "ml_rules"
    shadow.analyze.return_value = StrategyDecision(
        signal="SHORT", atr=1.1, confidence=0.77, reason="SHADOW"
    )

    engine.primary_strategy = primary
    engine.shadow_strategy = shadow

    setup = engine.analyze(_dummy_df())
    assert setup is None
    assert engine.shadow_stats["samples"] == 1
    assert engine.shadow_stats["shadow_only"] == 1


def test_signal_engine_records_shadow_divergence_details():
    config = BotConfig(
        strategy_mode="indicator_combo", ml_shadow_mode=True, ml_shadow_strategy="combo"
    )
    engine = SignalEngine(config)

    primary = MagicMock()
    primary.name = "indicator_combo"
    primary.analyze.return_value = StrategyDecision(
        signal="LONG", atr=1.0, confidence=0.9, reason="PRIMARY"
    )
    shadow = MagicMock()
    shadow.name = "shadow_combo"
    shadow.analyze.return_value = StrategyDecision(
        signal="SHORT", atr=1.2, confidence=0.4, reason="SHADOW"
    )
    engine.primary_strategy = primary
    engine.shadow_strategy = shadow

    setup = engine.analyze(_dummy_df())

    assert setup is not None
    assert engine.last_shadow_report["diverged"] is True
    assert engine.last_shadow_report["reason"] == "signal_mismatch"
    assert engine.shadow_stats["signal_mismatches"] == 1


def test_signal_engine_invalid_signal_does_not_default_to_short():
    config = BotConfig(strategy_mode="indicator_combo", ml_shadow_mode=False)
    engine = SignalEngine(config)

    primary = MagicMock()
    primary.name = "indicator_combo"
    primary.analyze.return_value = StrategyDecision(
        signal="HOLD", atr=1.0, confidence=0.99, reason="INVALID"
    )
    engine.primary_strategy = primary

    setup = engine.analyze(_dummy_df())
    assert setup is None


def test_rules_loader_accepts_indicator_combo_schema(tmp_path):
    payload = {
        "strategy_type": "indicator_combo",
        "combo": {
            "trend": "ema",
            "momentum": "rsi",
            "volatility": "wae",
            "trend_period": 200,
            "momentum_period": 14,
            "momentum_threshold": 35.0,
            "volatility_threshold": 25.0,
            "use_volume": True,
            "volume_mult": 1.5,
            "sl_atr_mult": 2.0,
            "tp_atr_mult": 2.5,
            "max_bars": 21,
        },
        "meta": {"pipeline": "indicator_discoverer"},
    }
    rules_path = tmp_path / "active.json"
    rules_path.write_text(json.dumps(payload), encoding="utf-8")

    config = BotConfig(strategy_rules_path=str(rules_path))
    loader = StrategyRulesLoader(config)
    rules = loader.load()
    status = loader.get_status()

    assert rules is not None
    assert status["loaded"] is True
    assert status["strategy_type"] == "indicator_combo"


def test_rules_loader_active_policy_skips_candidate_when_active_missing(tmp_path):
    payload = {
        "strategy_type": "indicator_combo",
        "combo": {
            "trend": "ema",
            "momentum": "rsi",
            "volatility": "wae",
            "trend_period": 120,
            "momentum_period": 14,
            "momentum_threshold": 35.0,
            "volatility_threshold": 22.0,
            "use_volume": False,
            "volume_mult": 1.3,
            "sl_atr_mult": 2.0,
            "tp_atr_mult": 2.1,
            "max_bars": 21,
        },
    }
    candidate_path = tmp_path / "strategy_candidate.json"
    candidate_path.write_text(json.dumps(payload), encoding="utf-8")

    config = BotConfig(
        strategy_rules_path=str(candidate_path), strategy_require_active=True
    )
    loader = StrategyRulesLoader(config)
    with patch.object(loader, "_project_root", return_value=tmp_path):
        rules = loader.load()
    status = loader.get_status()

    assert rules is None
    assert status["loaded"] is False
    assert status["active_required"] is True


def test_rules_loader_can_read_candidate_when_active_policy_disabled(tmp_path):
    payload = {
        "strategy_type": "indicator_combo",
        "combo": {
            "trend": "ema",
            "momentum": "rsi",
            "volatility": "wae",
            "trend_period": 120,
            "momentum_period": 14,
            "momentum_threshold": 35.0,
            "volatility_threshold": 22.0,
            "use_volume": False,
            "volume_mult": 1.3,
            "sl_atr_mult": 2.0,
            "tp_atr_mult": 2.1,
            "max_bars": 21,
        },
    }
    candidate_path = tmp_path / "strategy_candidate.json"
    candidate_path.write_text(json.dumps(payload), encoding="utf-8")

    config = BotConfig(
        strategy_rules_path=str(candidate_path),
        strategy_require_active=False,
    )
    loader = StrategyRulesLoader(config)
    rules = loader.load()

    assert rules is not None


def test_indicator_combo_strategy_respects_active_policy_path(tmp_path):
    candidate_path = tmp_path / "strategy_candidate.json"
    config = BotConfig(
        strategy_mode="indicator_combo",
        strategy_rules_path=str(candidate_path),
        strategy_require_active=True,
    )
    strategy = IndicatorComboStrategy(config)
    assert strategy._combo_path.name == "active.json"


def test_indicator_combo_strategy_does_not_fallback_to_legacy_when_active_required(
    tmp_path, monkeypatch
):
    active_dir = tmp_path / "strategies" / "active"
    active_dir.mkdir(parents=True)

    legacy_payload = {
        "strategy_type": "indicator_combo",
        "combo": {"signal_trigger": "fvg", "hard_stop_loss_atr": 2.0},
    }
    (tmp_path / "strategies" / "active.json").write_text(
        json.dumps(legacy_payload), encoding="utf-8"
    )

    monkeypatch.setattr(indicator_combo_module, "_PROJECT_ROOT", tmp_path)

    config = BotConfig(
        strategy_mode="indicator_combo",
        strategy_rules_path="strategies/active/active.json",
        strategy_require_active=True,
    )
    strategy = IndicatorComboStrategy(config)

    assert strategy._load_combo() is None


def test_strategy_file_candidates_require_active_uses_canonical_pointer(tmp_path):
    configured = tmp_path / "analysis" / "strategy_candidate.json"
    candidates = strategy_file_candidates(
        root=tmp_path,
        configured_path=configured,
        require_active=True,
    )

    assert candidates == [active_pointer_path(tmp_path)]


def test_signal_summary_uses_edge_and_quality_fields():
    reports = [
        SignalReport("fvg", 14, "any", 10, 3, 13, 12.5, -5.0, 12.5),
        SignalReport("fvg", 21, "trending", 6, 1, 7, 8.0, -1.0, 8.0),
    ]

    summaries = _aggregate_summaries(reports)

    assert len(summaries) == 1
    summary = summaries[0]
    assert summary.signal_name == "fvg"
    assert summary.dominant_side == "long"
    assert summary.dominant_edge_bps > 0
    assert summary.quality_score > 0
    assert summary.role_recommendation == "confirmation"
    assert summary.quarantine is True


def test_signal_role_profile_marks_choppiness_filter_only():
    from ml.indicator_signals import get_signal_profile

    profile = get_signal_profile("choppiness")

    assert profile["allowed_roles"] == ["filter"]
    assert profile["primary_priority"] == 0


def test_combo_generation_uses_filter_only_signal_as_filter_not_primary():
    from ml.combo_builder import generate_combos
    from ml.signal_screener import SignalSummary

    corr = pd.DataFrame(
        [
            [1.0, 0.2, 0.1],
            [0.2, 1.0, 0.1],
            [0.1, 0.1, 1.0],
        ],
        index=["keltner_breakout", "squeeze_momentum", "choppiness"],
        columns=["keltner_breakout", "squeeze_momentum", "choppiness"],
    )
    viable = [
        SignalSummary(
            signal_name="keltner_breakout",
            best_period=10,
            best_regime="volatile",
            max_events=30,
            avg_events=30.0,
            total_events_any=56,
            viable=True,
            dominant_edge_bps=50.0,
            quality_score=10.0,
            signal_class="core",
            edge_confidence=1.0,
            profile_family="breakout",
            min_required_total_events=25,
            min_required_side_events=10,
            allowed_roles=("primary", "confirmation"),
            role_recommendation="primary",
        ),
        SignalSummary(
            signal_name="squeeze_momentum",
            best_period=21,
            best_regime="trending",
            max_events=30,
            avg_events=30.0,
            total_events_any=50,
            viable=True,
            dominant_edge_bps=20.0,
            quality_score=5.0,
            signal_class="core",
            edge_confidence=0.8,
            profile_family="momentum",
            min_required_total_events=20,
            min_required_side_events=8,
            allowed_roles=("confirmation", "filter"),
            role_recommendation="confirmation",
        ),
        SignalSummary(
            signal_name="choppiness",
            best_period=14,
            best_regime="ranging",
            max_events=14,
            avg_events=14.0,
            total_events_any=23,
            viable=True,
            dominant_edge_bps=30.0,
            quality_score=6.0,
            signal_class="core",
            edge_confidence=1.0,
            profile_family="regime",
            min_required_total_events=10,
            min_required_side_events=4,
            allowed_roles=("filter",),
            role_recommendation="filter",
        ),
    ]

    combos = generate_combos(
        viable, corr, min_primary_events=5, min_confirm_avg_events=3
    )

    assert combos
    assert all(combo["signal_trigger"] != "choppiness" for combo in combos)
    assert any("choppiness" in combo.get("filter_triggers", []) for combo in combos)


def test_filter_triggers_change_combo_signal_output():
    import ml.indicator_signals as indicator_signals
    from ml.indicator_signals import compute_combo_signals

    idx = pd.date_range("2026-01-01", periods=10, freq="15min")
    df = pd.DataFrame(
        {
            "open": [100.0] * 10,
            "high": [101.0] * 10,
            "low": [99.0] * 10,
            "close": [100.0] * 10,
            "volume": [10.0] * 10,
        },
        index=idx,
    )

    def fake_dispatch(trigger, _df, **_kwargs):
        long_sig = pd.Series(False, index=_df.index)
        short_sig = pd.Series(False, index=_df.index)
        if trigger == "bollinger_reversion":
            long_sig.iloc[5] = True
        elif trigger == "squeeze_momentum":
            long_sig.iloc[4] = True
        elif trigger == "choppiness":
            long_sig.iloc[8] = True
        return long_sig, short_sig

    base_combo = {
        "signal_trigger": "bollinger_reversion",
        "signal_period": 14,
        "extra_triggers": ["squeeze_momentum"],
        "extra_periods": [21],
        "confirm_window": 2,
    }
    filtered_combo = {
        **base_combo,
        "filter_triggers": ["choppiness"],
        "filter_periods": [14],
    }

    with patch.object(indicator_signals, "_dispatch_signal", side_effect=fake_dispatch):
        base = compute_combo_signals(df, base_combo)
        filtered = compute_combo_signals(df, filtered_combo)

    assert not base.equals(filtered)


def test_combo_candidate_supports_filters_and_evidence_metrics():
    from ml.combo_builder import ComboCandidate

    candidate = ComboCandidate(
        primary="keltner_breakout",
        confirmations=("squeeze_momentum",),
        regime="trending",
        primary_period=10,
        confirm_periods=(21,),
        sharpe=1.2,
        total_pnl_pct=12.0,
        win_rate=55.0,
        max_drawdown=8.0,
        profit_factor=1.4,
        total_trades=18,
        score=0.25,
        correlation_avg=0.2,
        filters=("choppiness",),
        filter_periods=(14,),
        active_bucket_count=3,
        active_bucket_ratio=0.75,
        pnl_concentration_top1=0.22,
        pnl_concentration_top3=0.51,
    )

    assert candidate.filters == ("choppiness",)
    assert candidate.active_bucket_count == 3


def test_signal_summary_carries_role_metadata():
    reports = [SignalReport("choppiness", 14, "ranging", 9, 5, 14, 4.0, 76.0, 76.0)]
    summary = _aggregate_summaries(reports)[0]

    assert summary.allowed_roles == ("filter",)
    assert summary.role_recommendation == "filter"


def test_pipeline_manifest_params_accept_window_controls(tmp_path):
    import ml.strategy_pipeline as strategy_pipeline

    captured = {}

    def fake_screen(df):
        captured["bars"] = len(df)
        raise SystemExit

    with patch.object(strategy_pipeline, "ROOT", tmp_path):
        data_dir = tmp_path / "data" / "historical"
        data_dir.mkdir(parents=True)
        idx = pd.date_range("2025-01-01", periods=3000, freq="15min")
        pd.DataFrame(
            {
                "timestamp": idx,
                "open": 1.0,
                "high": 1.1,
                "low": 0.9,
                "close": 1.0,
                "volume": 10.0,
            }
        ).to_csv(data_dir / "SOLUSDT_15m.csv", index=False)

        with patch("ml.signal_screener.screen_all_signals", side_effect=fake_screen):
            with pytest.raises(SystemExit):
                strategy_pipeline.run_pipeline(
                    symbol="SOL",
                    run_dir=tmp_path / "analysis" / "pipeline_runs" / "test",
                    lookback_bars=2500,
                )

        manifest = json.loads(
            (
                tmp_path / "analysis" / "pipeline_runs" / "test" / "manifest.json"
            ).read_text(encoding="utf-8")
        )
        assert manifest["params"]["lookback_bars"] == 2500
        assert manifest["data"]["bars"] == 2500


def test_promote_validation_requires_pipeline_artifacts(tmp_path):
    candidate = tmp_path / "candidate.json"
    candidate.write_text(
        json.dumps(
            {
                "strategy_type": "indicator_combo",
                "combo": {"signal_trigger": "fvg"},
                "meta": {},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit):
        _validate_candidate(tmp_path, candidate, allow_unproven_live=True)


def test_promote_validation_accepts_ready_candidate(tmp_path):
    run_dir = tmp_path / "analysis" / "pipeline_runs" / "run1"
    run_dir.mkdir(parents=True)
    (run_dir / "deploy_gate_report.json").write_text(
        json.dumps({"go_candidate": True}), encoding="utf-8"
    )
    (run_dir / "validation_report.json").write_text(
        json.dumps({"verdict": "PASS ✅"}), encoding="utf-8"
    )
    (run_dir / "graduation_report.json").write_text(
        json.dumps({"promotion_ready": True}), encoding="utf-8"
    )
    candidate = tmp_path / "candidate.json"
    candidate.write_text(
        json.dumps(
            {
                "strategy_type": "indicator_combo",
                "combo": {"signal_trigger": "fvg"},
                "meta": {
                    "deploy_gate_report": "analysis/pipeline_runs/run1/deploy_gate_report.json",
                    "validation_report": "analysis/pipeline_runs/run1/validation_report.json",
                    "graduation_report": "analysis/pipeline_runs/run1/graduation_report.json",
                },
            }
        ),
        encoding="utf-8",
    )

    payload = _validate_candidate(tmp_path, candidate, allow_unproven_live=True)
    assert payload["combo"]["signal_trigger"] == "fvg"


def test_promote_validation_requires_passing_live_reports(tmp_path):
    run_dir = tmp_path / "analysis" / "pipeline_runs" / "run1"
    run_dir.mkdir(parents=True)
    (run_dir / "deploy_gate_report.json").write_text(
        json.dumps({"go_candidate": True}), encoding="utf-8"
    )
    (run_dir / "validation_report.json").write_text(
        json.dumps({"verdict": "PASS ✅"}), encoding="utf-8"
    )
    (run_dir / "graduation_report.json").write_text(
        json.dumps({"promotion_ready": True}), encoding="utf-8"
    )
    (run_dir / "shadow_report.json").write_text(
        json.dumps({"status": "WARN"}), encoding="utf-8"
    )
    (run_dir / "parity_report.json").write_text(
        json.dumps({"status": "PASS"}), encoding="utf-8"
    )
    candidate = tmp_path / "candidate.json"
    candidate.write_text(
        json.dumps(
            {
                "strategy_type": "indicator_combo",
                "combo": {"signal_trigger": "fvg"},
                "meta": {
                    "deploy_gate_report": "analysis/pipeline_runs/run1/deploy_gate_report.json",
                    "validation_report": "analysis/pipeline_runs/run1/validation_report.json",
                    "graduation_report": "analysis/pipeline_runs/run1/graduation_report.json",
                    "shadow_report": "analysis/pipeline_runs/run1/shadow_report.json",
                    "parity_report": "analysis/pipeline_runs/run1/parity_report.json",
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit):
        _validate_candidate(tmp_path, candidate, allow_unproven_live=False)


def test_decision_ledger_runtime_summary(tmp_path):
    runtime_dir = tmp_path / "logs" / "runtime"
    ledger = DecisionLedger(runtime_dir)
    ledger.append(
        "signal_decision",
        {
            "decision_state": "setup_ready",
            "shadow": {"diverged": True},
        },
    )
    ledger.append(
        "entry_executed",
        {
            "symbol": "SOL/USDT",
            "entry_delta_bps": 12.5,
        },
    )
    ledger.append(
        "exit_closed",
        {
            "symbol": "SOL/USDT",
            "exit_delta_bps": -18.0,
        },
    )
    (runtime_dir / "trade_history.json").write_text(
        json.dumps({"trades": [{"pnl_pct": 1.25}]}), encoding="utf-8"
    )

    summary = summarize_runtime_artifacts(runtime_dir)

    assert summary["ledger"]["signals"] == 1
    assert summary["ledger"]["entries"] == 1
    assert summary["parity"]["live_trade_count"] == 1
    assert summary["parity"]["avg_entry_delta_bps"] == 12.5
    assert summary["parity"]["avg_exit_delta_bps"] == -18.0


def test_pipeline_execution_defaults_cap_live_feedback():
    defaults = get_pipeline_execution_defaults(stress=False)
    stress_defaults = get_pipeline_execution_defaults(stress=True)

    assert defaults["slippage"] <= 0.001
    assert defaults["spread_bps"] <= 3.0
    assert stress_defaults["slippage"] >= defaults["slippage"]
    assert stress_defaults["spread_bps"] >= defaults["spread_bps"]


def test_finalize_graduation_writes_live_artifacts(tmp_path, monkeypatch):
    run_dir = tmp_path / "analysis" / "pipeline_runs" / "run1"
    run_dir.mkdir(parents=True)
    candidate = tmp_path / "candidate.json"
    candidate.write_text(
        json.dumps(
            {
                "strategy_type": "indicator_combo",
                "combo": {"signal_trigger": "fvg"},
                "meta": {"run_id": "run1", "promotion_ready": True},
            }
        ),
        encoding="utf-8",
    )
    runtime_dir = tmp_path / "logs" / "runtime"
    ledger = DecisionLedger(runtime_dir)
    ledger.append(
        "signal_decision", {"shadow": {"diverged": False, "confidence_gap": 0.1}}
    )
    ledger.append("entry_executed", {"symbol": "SOL/USDT"})
    (runtime_dir / "trade_history.json").write_text(
        json.dumps({"trades": [{"pnl_pct": 1.5}]}), encoding="utf-8"
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "finalize_graduation.py",
            str(candidate),
            "--runtime-dir",
            str(runtime_dir),
        ],
    )
    with patch("scripts.finalize_graduation.ROOT", tmp_path):
        finalize_graduation_main()

    updated = json.loads(candidate.read_text(encoding="utf-8"))
    assert "shadow_report" in updated["meta"]
    assert "parity_report" in updated["meta"]


def test_replay_runtime_uses_saved_snapshot(tmp_path):
    strategy_path = tmp_path / "strategy.json"
    strategy_path.write_text(
        json.dumps(
            {
                "strategy_type": "indicator_combo",
                "combo": {
                    "signal_trigger": "fvg",
                    "hard_stop_loss_atr": 2.0,
                    "tp_atr_mult": 3.0,
                },
            }
        ),
        encoding="utf-8",
    )
    runtime_dir = tmp_path / "runtime"
    snapshot_dir = runtime_dir / "replay_snapshots"
    snapshot_dir.mkdir(parents=True)
    idx = pd.date_range("2026-01-01", periods=220, freq="15min", tz="UTC")
    rows = [
        {
            "timestamp": ts.isoformat(),
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.2,
            "volume": 10.0,
        }
        for ts in idx
    ]
    (snapshot_dir / "SOLUSDT_20260101T000000Z.json").write_text(
        json.dumps({"rows": rows}), encoding="utf-8"
    )
    (runtime_dir / "decision_ledger.jsonl").write_text(
        json.dumps(
            {
                "event_type": "signal_decision",
                "symbol": "SOL/USDT",
                "candle_time": idx[-1].isoformat(),
                "decision_state": "signal_none",
                "replay_snapshot": "replay_snapshots/SOLUSDT_20260101T000000Z.json",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    report = replay_runtime(runtime_dir, strategy_path, symbol="SOL/USDT")

    assert report["replayed"] == 1
    assert report["divergences"] in {0, 1}
