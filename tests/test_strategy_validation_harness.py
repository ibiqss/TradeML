# -*- coding: utf-8 -*-

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.validation_harness import (  # noqa: E402
    build_compression_frame,
    build_session_range_frame,
    derive_validation_metrics,
    evaluate_execution_scenario_matrix,
    generate_blueprint_signals,
    generate_premium_breakout_acceptance_downtrend_short_signals,
    generate_session_range_signals,
    generate_volatility_compression_signals,
    run_external_backtest,
    summarize_trades,
    validate_blueprint_execution,
)
from analysis.strategy_factory.validation_harness import _ensure_index, build_random_controls
from analysis.strategy_factory.workbench_1h import build_report  # noqa: E402


def _feature_frame(rows: int = 260) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=rows, freq="1h", tz="UTC")
    close = np.full(rows, 100.0)
    open_ = np.full(rows, 100.0)
    high = np.full(rows, 101.0)
    low = np.full(rows, 99.0)
    frame = pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.full(rows, 1000.0),
            "atr": np.full(rows, 1.0),
            "atr_14": np.full(rows, 1.0),
            "ema_50_slope_12_pct": np.zeros(rows),
            "atr_pct_rank_200": np.full(rows, 0.35),
            "range_expansion_ratio": np.full(rows, 1.0),
            "rvol_20": np.full(rows, 0.9),
            "delta_ratio": np.zeros(rows),
            "trend_regime_bucket": ["range"] * rows,
            "rvol_bucket": ["normal"] * rows,
            "atr_regime_bucket": ["normal"] * rows,
            "close_location_pct": np.full(rows, 0.5),
            "vwap_z_96": np.zeros(rows),
            "sell_absorption_score": np.full(rows, 0.0),
            "buy_absorption_score": np.full(rows, 0.0),
            "premium_available": np.full(rows, True),
            "premium_basis_bps": np.zeros(rows),
            "breakout_down_20": np.full(rows, False),
            "breakout_up_20": np.full(rows, False),
        },
        index=index,
    )
    return frame


def _complete_blueprint(blueprint_id: str = "session_range_reversion_limit") -> dict:
    return {
        "id": blueprint_id,
        "name": blueprint_id,
        "mechanism_id": blueprint_id,
        "market_mechanism": "mechanism",
        "setup": {"context": "setup"},
        "trigger": {"type": "trigger"},
        "confirmation": {"required": ["context"]},
        "invalidation": {"conditions": ["invalid"]},
        "exit_model": {"type": "exit"},
        "risk_model": {"risk": "small"},
        "validation_gates": {"gate_set": "standard_1h_v1"},
    }


def _diagnostics_report(path: Path, mechanism_id: str, action: str = "BLUEPRINT_READY") -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": "mechanism_diagnostics_v1",
                "report": "test",
                "symbol": "SOL",
                "timeframe": "1h",
                "research_only": True,
                "live_promotion": False,
                "strategy_candidate_generation": False,
                "diagnostics": [{"mechanism_id": mechanism_id, "next_action": action}],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_session_range_frame_uses_prior_levels_causally():
    frame = _feature_frame()
    frame.iloc[-1, frame.columns.get_loc("high")] = 150.0

    out = build_session_range_frame(frame)

    assert out["range_high_96"].iloc[-1] < 150.0


def test_feature_index_is_not_silently_sorted_or_deduplicated():
    frame = _feature_frame(4).iloc[[1, 0, 2, 3]]

    with pytest.raises(ValueError, match="chronologically sorted"):
        _ensure_index(frame)


def test_random_controls_do_not_overwrite_one_side_with_another():
    frame = _feature_frame(3)
    signals = pd.Series(["LONG", "SHORT", None], index=frame.index)

    controls = build_random_controls(frame, signals, runs=1, seed=42)

    assert controls["random_000"].dropna().tolist() == ["LONG"]


def test_session_range_signals_bullish_reclaim():
    frame = _feature_frame()
    frame.iloc[-1, frame.columns.get_loc("open")] = 98.8
    frame.iloc[-1, frame.columns.get_loc("high")] = 99.7
    frame.iloc[-1, frame.columns.get_loc("low")] = 98.5
    frame.iloc[-1, frame.columns.get_loc("close")] = 99.4
    frame.iloc[-1, frame.columns.get_loc("close_location_pct")] = 0.75
    frame.iloc[-1, frame.columns.get_loc("vwap_z_96")] = -1.0
    frame.iloc[-1, frame.columns.get_loc("sell_absorption_score")] = 0.2

    signals = generate_session_range_signals(frame)

    assert signals.dropna().iloc[-1] == "LONG"


def test_session_range_signals_bearish_reject():
    frame = _feature_frame()
    frame.iloc[-1, frame.columns.get_loc("open")] = 101.2
    frame.iloc[-1, frame.columns.get_loc("high")] = 101.5
    frame.iloc[-1, frame.columns.get_loc("low")] = 100.3
    frame.iloc[-1, frame.columns.get_loc("close")] = 100.6
    frame.iloc[-1, frame.columns.get_loc("close_location_pct")] = 0.25
    frame.iloc[-1, frame.columns.get_loc("vwap_z_96")] = 1.0
    frame.iloc[-1, frame.columns.get_loc("buy_absorption_score")] = 0.2

    signals = generate_session_range_signals(frame)

    assert signals.dropna().iloc[-1] == "SHORT"


def test_compression_frame_uses_prior_box_causally():
    frame = _feature_frame()
    frame.iloc[-1, frame.columns.get_loc("high")] = 150.0

    out = build_compression_frame(frame)

    assert out["compression_box_high_32"].iloc[-1] < 150.0


def test_volatility_compression_release_long_signal():
    frame = _feature_frame()
    frame["atr_pct_rank_200"] = 0.20
    frame["range_expansion_ratio"] = 0.80
    frame["rvol_20"] = 0.80
    frame.iloc[-1, frame.columns.get_loc("open")] = 100.8
    frame.iloc[-1, frame.columns.get_loc("high")] = 102.2
    frame.iloc[-1, frame.columns.get_loc("low")] = 100.6
    frame.iloc[-1, frame.columns.get_loc("close")] = 101.8
    frame.iloc[-1, frame.columns.get_loc("close_location_pct")] = 0.75
    frame.iloc[-1, frame.columns.get_loc("range_expansion_ratio")] = 1.40
    frame.iloc[-1, frame.columns.get_loc("rvol_20")] = 1.40
    frame.iloc[-1, frame.columns.get_loc("delta_ratio")] = 0.10

    signals = generate_volatility_compression_signals(frame)

    assert signals.dropna().iloc[-1] == "LONG"


def test_volatility_compression_release_short_signal():
    frame = _feature_frame()
    frame["atr_pct_rank_200"] = 0.20
    frame["range_expansion_ratio"] = 0.80
    frame["rvol_20"] = 0.80
    frame.iloc[-1, frame.columns.get_loc("open")] = 99.2
    frame.iloc[-1, frame.columns.get_loc("high")] = 99.4
    frame.iloc[-1, frame.columns.get_loc("low")] = 97.8
    frame.iloc[-1, frame.columns.get_loc("close")] = 98.2
    frame.iloc[-1, frame.columns.get_loc("close_location_pct")] = 0.25
    frame.iloc[-1, frame.columns.get_loc("range_expansion_ratio")] = 1.40
    frame.iloc[-1, frame.columns.get_loc("rvol_20")] = 1.40
    frame.iloc[-1, frame.columns.get_loc("delta_ratio")] = -0.10

    signals = generate_volatility_compression_signals(frame)

    assert signals.dropna().iloc[-1] == "SHORT"


def test_unknown_blueprint_stays_blocked_without_adapter():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        report_path = _diagnostics_report(Path(tmp) / "diagnostics.json", "btc_sol_lag_reaction")
        result = validate_blueprint_execution(
            _complete_blueprint("btc_sol_lag_reaction"),
            _feature_frame(),
            random_runs=0,
            diagnostics_report_path=report_path,
        )

    assert result["status"] == "BLOCKED"
    assert result["reason"] == "NO_EXECUTABLE_ADAPTER_FOR_BLUEPRINT"


def test_premium_breakout_downtrend_short_signal_is_supported():
    frame = _feature_frame()
    frame["trend_regime_bucket"] = "downtrend"
    frame.iloc[-1, frame.columns.get_loc("breakout_down_20")] = True
    frame.iloc[-1, frame.columns.get_loc("premium_basis_bps")] = -2.0
    frame.iloc[-5, frame.columns.get_loc("premium_basis_bps")] = -1.0
    frame.iloc[-1, frame.columns.get_loc("close_location_pct")] = 0.25

    signals = generate_premium_breakout_acceptance_downtrend_short_signals(frame)

    assert signals.dropna().iloc[-1] == "SHORT"


def test_premium_breakout_followthrough_signal_delays_one_bar():
    frame = _feature_frame()
    frame["trend_regime_bucket"] = "downtrend"
    frame.iloc[-2, frame.columns.get_loc("breakout_down_20")] = True
    frame.iloc[-2, frame.columns.get_loc("premium_basis_bps")] = -2.0
    frame.iloc[-6, frame.columns.get_loc("premium_basis_bps")] = -1.0
    frame.iloc[-2, frame.columns.get_loc("close_location_pct")] = 0.25

    signals = generate_premium_breakout_acceptance_downtrend_short_signals(frame, delay_bars=1)

    assert signals.dropna().index[-1] == frame.index.tz_convert("UTC").tz_localize(None)[-1]
    assert signals.dropna().iloc[-1] == "SHORT"


def test_validation_harness_blocks_without_mechanism_review():
    result = validate_blueprint_execution(
        _complete_blueprint("session_range_reversion_limit"),
        _feature_frame(),
        random_runs=0,
    )

    assert result["status"] == "BLOCKED"
    assert result["reason"] == "BLOCKED_NO_MECHANISM_REVIEW"


def test_external_backtest_contract_accepts_blueprint_signals():
    frame = _feature_frame()
    frame.iloc[-4, frame.columns.get_loc("open")] = 98.8
    frame.iloc[-4, frame.columns.get_loc("high")] = 99.7
    frame.iloc[-4, frame.columns.get_loc("low")] = 98.5
    frame.iloc[-4, frame.columns.get_loc("close")] = 99.4
    frame.iloc[-4, frame.columns.get_loc("close_location_pct")] = 0.75
    frame.iloc[-4, frame.columns.get_loc("vwap_z_96")] = -1.0
    frame.iloc[-4, frame.columns.get_loc("sell_absorption_score")] = 0.2
    signals = generate_blueprint_signals(frame, _complete_blueprint())

    result, trades = run_external_backtest(frame, signals)

    assert "total_trades" in result or "error" in result
    assert isinstance(trades, pd.DataFrame)


def test_execution_scenario_matrix_reports_required_scenarios():
    frame = _feature_frame()
    frame.iloc[-4, frame.columns.get_loc("open")] = 98.8
    frame.iloc[-4, frame.columns.get_loc("high")] = 99.7
    frame.iloc[-4, frame.columns.get_loc("low")] = 98.5
    frame.iloc[-4, frame.columns.get_loc("close")] = 99.4
    frame.iloc[-4, frame.columns.get_loc("close_location_pct")] = 0.75
    frame.iloc[-4, frame.columns.get_loc("vwap_z_96")] = -1.0
    frame.iloc[-4, frame.columns.get_loc("sell_absorption_score")] = 0.2
    signals = generate_blueprint_signals(frame, _complete_blueprint())

    matrix = evaluate_execution_scenario_matrix(frame, signals)

    names = {row["scenario"] for row in matrix["rows"]}
    assert {"base", "stress_costs", "latency_1bar", "tp_requires_through_5bps"} <= names
    assert matrix["scenario_count"] == 3
    assert matrix["status"] in {"PASS", "FAIL"}


def test_volatility_blueprint_is_supported_by_execution_adapter():
    frame = _feature_frame()
    frame["atr_pct_rank_200"] = 0.20
    frame["range_expansion_ratio"] = 0.80
    frame["rvol_20"] = 0.80
    frame.iloc[-4, frame.columns.get_loc("open")] = 100.8
    frame.iloc[-4, frame.columns.get_loc("high")] = 102.2
    frame.iloc[-4, frame.columns.get_loc("low")] = 100.6
    frame.iloc[-4, frame.columns.get_loc("close")] = 101.8
    frame.iloc[-4, frame.columns.get_loc("close_location_pct")] = 0.75
    frame.iloc[-4, frame.columns.get_loc("range_expansion_ratio")] = 1.40
    frame.iloc[-4, frame.columns.get_loc("rvol_20")] = 1.40
    frame.iloc[-4, frame.columns.get_loc("delta_ratio")] = 0.10

    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        report_path = _diagnostics_report(Path(tmp) / "diagnostics.json", "volatility_compression_expansion")
        result = validate_blueprint_execution(
            _complete_blueprint("volatility_compression_expansion"),
            frame,
            random_runs=0,
            diagnostics_report_path=report_path,
        )

    assert result["status"] == "EVALUATED"
    assert result["reason"] == "VALIDATION_METRICS_PRODUCED"


def test_validation_harness_allows_regime_conditional_gate_for_supported_blueprint():
    frame = _feature_frame()
    frame["trend_regime_bucket"] = "downtrend"
    frame.iloc[-4, frame.columns.get_loc("breakout_down_20")] = True
    frame.iloc[-4, frame.columns.get_loc("premium_basis_bps")] = -2.0
    frame.iloc[-8, frame.columns.get_loc("premium_basis_bps")] = -1.0
    frame.iloc[-4, frame.columns.get_loc("close_location_pct")] = 0.25

    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        report_path = _diagnostics_report(
            Path(tmp) / "diagnostics.json",
            "premium_breakout_acceptance",
            action="REGIME_CONDITIONAL",
        )
        result = validate_blueprint_execution(
            {
                **_complete_blueprint("premium_breakout_acceptance_downtrend_short"),
                "mechanism_id": "premium_breakout_acceptance",
            },
            frame,
            random_runs=0,
            diagnostics_report_path=report_path,
        )

    assert result["status"] == "EVALUATED"
    assert result["reason"] == "VALIDATION_METRICS_PRODUCED"


def test_derive_validation_metrics_has_workbench_contract_fields():
    trades = pd.DataFrame(
        [
            {
                "entry_time": pd.Timestamp("2026-01-01 00:00", tz="UTC"),
                "exit_time": pd.Timestamp("2026-01-01 01:00", tz="UTC"),
                "pnl": 2.0,
                "reason": "TP",
            },
            {
                "entry_time": pd.Timestamp("2026-05-01 00:00", tz="UTC"),
                "exit_time": pd.Timestamp("2026-05-01 01:00", tz="UTC"),
                "pnl": -1.0,
                "reason": "SL",
            },
        ]
    )

    metrics = derive_validation_metrics(
        {"max_drawdown": 5.0},
        trades,
        {"max_drawdown": 6.0},
        trades,
        {"pnl_p90": -5.0, "profit_factor_p50": 0.1},
    )

    assert metrics["closed_trades"] == 2
    assert metrics["profit_factor"] == pytest.approx(2.0)
    assert "holdout_pnl_pct" in metrics
    assert "shifted_random_control_lift" in metrics
    assert "backtest_ledger_audit_pass" in metrics
    assert "walk_forward_pass" in metrics
    assert "monte_carlo_pass" in metrics


def test_control_lift_requires_both_shifted_and_random_controls():
    trades = pd.DataFrame(
        [{
            "entry_time": pd.Timestamp("2026-01-01 00:00", tz="UTC"),
            "exit_time": pd.Timestamp("2026-01-01 01:00", tz="UTC"),
            "pnl": 2.0,
            "reason": "TP",
        }]
    )

    metrics = derive_validation_metrics(
        {"max_drawdown": 1.0},
        trades,
        {"max_drawdown": 1.0},
        trades,
        {"control_count": 0, "pnl_p90": 0.0, "profit_factor_p50": 0.0},
    )

    assert metrics["shifted_random_control_lift"] is False


def test_recent_window_uses_explicit_data_as_of_not_last_trade():
    trades = pd.DataFrame(
        [{
            "entry_time": pd.Timestamp("2026-01-01 00:00", tz="UTC"),
            "exit_time": pd.Timestamp("2026-01-01 01:00", tz="UTC"),
            "pnl": 2.0,
            "reason": "TP",
        }]
    )

    metrics = derive_validation_metrics(
        {"max_drawdown": 1.0},
        trades,
        {"max_drawdown": 1.0},
        trades,
        {"control_count": 1, "shifted_control_count": 1, "random_control_count": 1, "pnl_p90": 0.0, "profit_factor_p50": 0.0},
        as_of=pd.Timestamp("2026-06-01 00:00", tz="UTC"),
    )

    assert metrics["recent_120d_pnl_pct"] == 0.0


def test_summarize_trades_does_not_count_partial_rows_as_closed_trades():
    trades = pd.DataFrame(
        [
            {
                "entry_time": pd.Timestamp("2026-01-01 00:00", tz="UTC"),
                "exit_time": pd.Timestamp("2026-01-01 00:30", tz="UTC"),
                "pnl": 0.5,
                "reason": "PARTIAL",
            },
            {
                "entry_time": pd.Timestamp("2026-01-01 00:00", tz="UTC"),
                "exit_time": pd.Timestamp("2026-01-01 01:00", tz="UTC"),
                "pnl": 1.0,
                "reason": "TP",
            },
        ]
    )

    summary = summarize_trades(trades)

    assert summary["trade_events"] == 2
    assert summary["closed_trades"] == 1
    assert summary["pnl_pct"] == pytest.approx(1.5)


def test_summarize_trades_aggregates_partial_and_final_by_position():
    trades = pd.DataFrame(
        [
            {
                "entry_time": pd.Timestamp("2026-01-01 00:00", tz="UTC"),
                "exit_time": pd.Timestamp("2026-01-01 00:30", tz="UTC"),
                "entry_bar_index": 10,
                "pnl": 2.0,
                "reason": "PARTIAL",
            },
            {
                "entry_time": pd.Timestamp("2026-01-01 00:00", tz="UTC"),
                "exit_time": pd.Timestamp("2026-01-01 01:00", tz="UTC"),
                "entry_bar_index": 10,
                "pnl": -3.0,
                "reason": "SL",
            },
            {
                "entry_time": pd.Timestamp("2026-01-01 02:00", tz="UTC"),
                "exit_time": pd.Timestamp("2026-01-01 03:00", tz="UTC"),
                "entry_bar_index": 20,
                "pnl": 4.0,
                "reason": "TP",
            },
        ]
    )

    summary = summarize_trades(trades)

    assert summary["trade_events"] == 3
    assert summary["closed_trades"] == 2
    assert summary["wins"] == 1
    assert summary["losses"] == 1
    assert summary["pnl_pct"] == pytest.approx(3.0)


def test_summarize_trades_does_not_promote_partial_only_position_to_closed():
    trades = pd.DataFrame(
        [{
            "entry_time": pd.Timestamp("2026-01-01 00:00", tz="UTC"),
            "exit_time": pd.Timestamp("2026-01-01 00:30", tz="UTC"),
            "entry_bar_index": 10,
            "pnl": 2.0,
            "reason": "PARTIAL",
        }]
    )

    summary = summarize_trades(trades)

    assert summary["trade_events"] == 1
    assert summary["closed_trades"] == 0
    assert summary["wins"] == 0


def test_workbench_can_read_validation_report_metrics():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp_path = Path(tmp)
        blueprint_dir = tmp_path / "blueprints"
        metrics_dir = tmp_path / "reports"
        blueprint_dir.mkdir()
        metrics_dir.mkdir()
        (blueprint_dir / "session_range_reversion_limit.json").write_text(
            json.dumps(_complete_blueprint()),
            encoding="utf-8",
        )
        (metrics_dir / "session_range_reversion_limit_validation_report.json").write_text(
            json.dumps(
                {
                    "schema_version": "strategy_blueprint_validation_v1",
                    "report": "test",
                    "symbol": "SOL",
                    "timeframe": "1h",
                    "research_only": True,
                    "live_promotion": False,
                    "strategy_candidate_generation": False,
                    "blueprint": {
                        "id": "session_range_reversion_limit",
                        "mechanism_id": "session_range_reversion_limit",
                    },
                    "execution": {
                        "validation_metrics": {
                            "closed_trades": 120,
                            "profit_factor": 1.3,
                            "recent_120d_pnl_pct": 2.0,
                            "holdout_pnl_pct": 1.0,
                            "stress_pnl_pct": 1.0,
                            "shifted_random_control_lift": True,
                            "backtest_ledger_audit_pass": True,
                            "stress_backtest_ledger_audit_pass": True,
                            "walk_forward_pass": True,
                            "monte_carlo_pass": True,
                            "scenario_stress_pass": True,
                            "max_drawdown_pct": 10.0,
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        diagnostics = _diagnostics_report(
            tmp_path / "diagnostics.json",
            "session_range_reversion_limit",
        )

        report = build_report("SOL", blueprint_dir, metrics_dir, diagnostics)

    row = report["evaluations"][0]
    assert row["validation_metrics_source"] == "validation_report"
    assert row["decision"] == "RESEARCH_MORE"
