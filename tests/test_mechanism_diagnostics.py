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

from analysis.strategy_factory.mechanism import NextAction  # noqa: E402
from analysis.strategy_factory.mechanism_diagnostics import (  # noqa: E402
    build_btc_sol_lag_events,
    build_funding_extreme_reversion_events,
    build_large_buy_exhaustion_reject_events,
    build_large_flow_breakout_acceptance_events,
    build_large_flow_breakout_trap_reversal_delayed_events,
    build_large_sell_absorption_reclaim_events,
    build_premium_breakout_acceptance_events,
    build_premium_dislocation_snapback_events,
    build_premium_price_divergence_reversal_events,
    build_perp_pressure_failed_acceptance_unwind_events,
    build_sol_btc_eth_residual_reversion_events,
    build_report,
    classify_diagnostics,
    evaluate_mechanism_diagnostics,
    forward_event_rows,
    matched_null_summary,
    shifted_control_summary,
    summarize_forward_rows,
)


def _frames(rows: int = 120):
    index = pd.date_range("2026-01-01", periods=rows, freq="1h", tz="UTC")
    sol = pd.DataFrame(
        {
            "open": np.full(rows, 100.0),
            "high": np.full(rows, 101.0),
            "low": np.full(rows, 99.0),
            "close": np.full(rows, 100.0),
            "volume": np.full(rows, 1000.0),
            "atr_regime_bucket": ["normal"] * rows,
            "trend_regime_bucket": ["range"] * rows,
        },
        index=index,
    )
    btc = pd.DataFrame(
        {
            "open": np.full(rows, 100.0),
            "high": np.full(rows, 101.0),
            "low": np.full(rows, 99.0),
            "close": np.full(rows, 100.0),
            "volume": np.full(rows, 1000.0),
        },
        index=index,
    )
    return sol, btc


def test_btc_sol_lag_event_long():
    sol, btc = _frames()
    btc.iloc[-1, btc.columns.get_loc("close")] = 101.0
    sol.iloc[-1, sol.columns.get_loc("close")] = 100.2

    events = build_btc_sol_lag_events(sol, btc, btc_impulse_bps=50)

    assert events.dropna().iloc[-1] == "LONG"


def test_funding_extreme_reversion_event_long():
    sol, _ = _frames()
    sol["funding_extreme_bucket"] = "neutral"
    sol["funding_rate"] = 0.0
    sol["close_location_pct"] = 0.5
    sol["delta_ratio"] = 0.0
    sol.iloc[-1, sol.columns.get_loc("funding_extreme_bucket")] = "negative_extreme"
    sol.iloc[-1, sol.columns.get_loc("funding_rate")] = -0.0008

    events = build_funding_extreme_reversion_events(sol)

    assert events.dropna().iloc[-1] == "LONG"


def test_premium_dislocation_snapback_event_short():
    sol, _ = _frames()
    sol["premium_pressure_bucket"] = "neutral"
    sol["premium_basis_z_96"] = 0.0
    sol["close_location_pct"] = 0.5
    sol["delta_ratio"] = 0.0
    loc = sol.index[-1]
    sol.loc[loc, "premium_pressure_bucket"] = "positive_extreme"
    sol.loc[loc, "premium_basis_z_96"] = 1.8
    sol.loc[loc, "close_location_pct"] = 0.2

    events = build_premium_dislocation_snapback_events(sol)

    assert events.dropna().iloc[-1] == "SHORT"


def test_premium_breakout_acceptance_event_long():
    sol, _ = _frames()
    sol["premium_basis_bps"] = 0.0
    sol["breakout_up_20"] = False
    sol["breakout_down_20"] = False
    sol["close_location_pct"] = 0.5
    loc = sol.index[-1]
    sol.loc[sol.index[-5], "premium_basis_bps"] = 0.0
    sol.loc[loc, "premium_basis_bps"] = 1.0
    sol.loc[loc, "breakout_up_20"] = True
    sol.loc[loc, "close_location_pct"] = 0.8

    events = build_premium_breakout_acceptance_events(sol)

    assert events.dropna().iloc[-1] == "LONG"


def test_premium_price_divergence_reversal_event_long():
    sol, _ = _frames()
    sol["premium_basis_bps"] = 0.0
    sol["close_location_pct"] = 0.5
    loc = sol.index[-1]
    sol.loc[sol.index[-5], "close"] = 101.0
    sol.loc[loc, "close"] = 100.0
    sol.loc[sol.index[-5], "premium_basis_bps"] = 0.0
    sol.loc[loc, "premium_basis_bps"] = 1.0

    events = build_premium_price_divergence_reversal_events(sol)

    assert events.dropna().iloc[-1] == "LONG"


def _perp_pressure_frame(rows: int = 80) -> pd.DataFrame:
    sol, _ = _frames(rows)
    sol["perp_pressure_context_ready"] = True
    sol["premium_available"] = True
    sol["premium_basis_bps"] = 0.0
    sol["premium_basis_z_96"] = 0.0
    sol["mark_index_basis_bps"] = 0.0
    sol["mark_index_basis_z_96"] = 0.0
    sol["upper_wick_to_range"] = 0.0
    sol["lower_wick_to_range"] = 0.0
    sol["close_location_pct"] = 0.5
    sol["delta_ratio"] = 0.0
    sol["participation_score"] = 1.0
    return sol


def test_perp_pressure_failed_acceptance_unwind_event_short():
    sol = _perp_pressure_frame()
    loc = sol.index[-1]
    sol.loc[sol.index[-3], "premium_basis_bps"] = 2.0
    sol.loc[sol.index[-3], "mark_index_basis_bps"] = 1.0
    sol.loc[loc, "premium_basis_bps"] = 1.7
    sol.loc[loc, "premium_basis_z_96"] = 1.8
    sol.loc[loc, "mark_index_basis_bps"] = 0.8
    sol.loc[loc, "mark_index_basis_z_96"] = 1.0
    sol.loc[loc, "high"] = 102.0
    sol.loc[loc, "close"] = 100.8
    sol.loc[loc, "close_location_pct"] = 0.30
    sol.loc[loc, "upper_wick_to_range"] = 0.45
    sol.loc[loc, "delta_ratio"] = -0.02

    events = build_perp_pressure_failed_acceptance_unwind_events(sol)

    assert events.dropna().iloc[-1] == "SHORT"


def test_perp_pressure_failed_acceptance_unwind_event_long():
    sol = _perp_pressure_frame()
    loc = sol.index[-1]
    sol.loc[sol.index[-3], "premium_basis_bps"] = -2.0
    sol.loc[sol.index[-3], "mark_index_basis_bps"] = -1.0
    sol.loc[loc, "premium_basis_bps"] = -1.7
    sol.loc[loc, "premium_basis_z_96"] = -1.8
    sol.loc[loc, "mark_index_basis_bps"] = -0.8
    sol.loc[loc, "mark_index_basis_z_96"] = -1.0
    sol.loc[loc, "low"] = 98.0
    sol.loc[loc, "close"] = 99.2
    sol.loc[loc, "close_location_pct"] = 0.70
    sol.loc[loc, "lower_wick_to_range"] = 0.45
    sol.loc[loc, "delta_ratio"] = 0.02

    events = build_perp_pressure_failed_acceptance_unwind_events(sol)

    assert events.dropna().iloc[-1] == "LONG"


def test_perp_pressure_failed_acceptance_requires_context_ready():
    sol = _perp_pressure_frame()
    loc = sol.index[-1]
    sol.loc[sol.index[-3], "premium_basis_bps"] = 2.0
    sol.loc[sol.index[-3], "mark_index_basis_bps"] = 1.0
    sol.loc[loc, "perp_pressure_context_ready"] = False
    sol.loc[loc, "premium_basis_bps"] = 1.7
    sol.loc[loc, "premium_basis_z_96"] = 1.8
    sol.loc[loc, "mark_index_basis_bps"] = 0.8
    sol.loc[loc, "mark_index_basis_z_96"] = 1.0
    sol.loc[loc, "high"] = 102.0
    sol.loc[loc, "close"] = 100.8
    sol.loc[loc, "close_location_pct"] = 0.30
    sol.loc[loc, "upper_wick_to_range"] = 0.45
    sol.loc[loc, "delta_ratio"] = -0.02

    events = build_perp_pressure_failed_acceptance_unwind_events(sol)

    assert events.dropna().empty


def test_perp_pressure_failed_acceptance_blocks_extreme_vol():
    sol = _perp_pressure_frame()
    loc = sol.index[-1]
    sol.loc[loc, "atr_regime_bucket"] = "extreme"
    sol.loc[sol.index[-3], "premium_basis_bps"] = 2.0
    sol.loc[sol.index[-3], "mark_index_basis_bps"] = 1.0
    sol.loc[loc, "premium_basis_bps"] = 1.7
    sol.loc[loc, "premium_basis_z_96"] = 1.8
    sol.loc[loc, "mark_index_basis_bps"] = 0.8
    sol.loc[loc, "mark_index_basis_z_96"] = 1.0
    sol.loc[loc, "high"] = 102.0
    sol.loc[loc, "close"] = 100.8
    sol.loc[loc, "close_location_pct"] = 0.30
    sol.loc[loc, "upper_wick_to_range"] = 0.45
    sol.loc[loc, "delta_ratio"] = -0.02

    events = build_perp_pressure_failed_acceptance_unwind_events(sol)

    assert events.dropna().empty


def test_perp_pressure_failed_acceptance_no_event_without_pressure_release():
    sol = _perp_pressure_frame()
    loc = sol.index[-1]
    sol.loc[sol.index[-3], "premium_basis_bps"] = 1.0
    sol.loc[sol.index[-3], "mark_index_basis_bps"] = 0.5
    sol.loc[loc, "premium_basis_bps"] = 1.7
    sol.loc[loc, "premium_basis_z_96"] = 1.8
    sol.loc[loc, "mark_index_basis_bps"] = 0.8
    sol.loc[loc, "mark_index_basis_z_96"] = 1.0
    sol.loc[loc, "high"] = 102.0
    sol.loc[loc, "close"] = 100.8
    sol.loc[loc, "close_location_pct"] = 0.30
    sol.loc[loc, "upper_wick_to_range"] = 0.45
    sol.loc[loc, "delta_ratio"] = -0.02

    events = build_perp_pressure_failed_acceptance_unwind_events(sol)

    assert events.dropna().empty


def _microstructure_frame(rows: int = 80) -> pd.DataFrame:
    sol, _ = _frames(rows)
    sol["micro_large_flow_context_ready"] = True
    sol["micro_large_trade_share_10k"] = 0.20
    sol["micro_large_delta_ratio_10k"] = 0.0
    sol["micro_large_delta_ratio_50k"] = 0.0
    sol["micro_max_trade_quote_z_96"] = 0.0
    sol["close_location_pct"] = 0.5
    sol["rvol_20"] = 1.0
    sol["breakout_up_20"] = False
    sol["breakout_down_20"] = False
    sol["breakout_participation_score"] = 1.0
    sol["range_expansion_ratio"] = 1.0
    return sol


def test_large_sell_absorption_reclaim_event_long():
    sol = _microstructure_frame()
    loc = sol.index[-1]
    sol.loc[loc, "low"] = 98.0
    sol.loc[loc, "close"] = 99.5
    sol.loc[loc, "close_location_pct"] = 0.70
    sol.loc[loc, "micro_large_delta_ratio_10k"] = -0.18
    sol.loc[loc, "micro_large_delta_ratio_50k"] = -0.04

    events = build_large_sell_absorption_reclaim_events(sol)

    assert events.dropna().iloc[-1] == "LONG"


def test_large_buy_exhaustion_reject_event_short():
    sol = _microstructure_frame()
    loc = sol.index[-1]
    sol.loc[loc, "high"] = 102.0
    sol.loc[loc, "close"] = 100.5
    sol.loc[loc, "close_location_pct"] = 0.30
    sol.loc[loc, "micro_large_delta_ratio_10k"] = 0.18
    sol.loc[loc, "micro_large_delta_ratio_50k"] = 0.04

    events = build_large_buy_exhaustion_reject_events(sol)

    assert events.dropna().iloc[-1] == "SHORT"


def test_large_flow_breakout_acceptance_event_long_and_short():
    long_frame = _microstructure_frame()
    loc = long_frame.index[-1]
    long_frame.loc[loc, "breakout_up_20"] = True
    long_frame.loc[loc, "close_location_pct"] = 0.75
    long_frame.loc[loc, "micro_large_delta_ratio_10k"] = 0.18

    short_frame = _microstructure_frame()
    loc = short_frame.index[-1]
    short_frame.loc[loc, "breakout_down_20"] = True
    short_frame.loc[loc, "close_location_pct"] = 0.25
    short_frame.loc[loc, "micro_large_delta_ratio_10k"] = -0.18

    long_events = build_large_flow_breakout_acceptance_events(long_frame)
    short_events = build_large_flow_breakout_acceptance_events(short_frame)

    assert long_events.dropna().iloc[-1] == "LONG"
    assert short_events.dropna().iloc[-1] == "SHORT"


def test_large_flow_breakout_acceptance_missing_required_features_does_not_default_pass():
    sol = _microstructure_frame()
    sol = sol.drop(columns=["breakout_participation_score"])
    loc = sol.index[-1]
    sol.loc[loc, "breakout_up_20"] = True
    sol.loc[loc, "close_location_pct"] = 0.75
    sol.loc[loc, "micro_large_delta_ratio_10k"] = 0.18

    events = build_large_flow_breakout_acceptance_events(sol)

    assert events.dropna().empty


def test_large_flow_breakout_trap_reversal_delayed_flips_next_bar():
    sol = _microstructure_frame()
    loc = sol.index[-3]
    sol.loc[loc, "breakout_up_20"] = True
    sol.loc[loc, "close_location_pct"] = 0.75
    sol.loc[loc, "micro_large_delta_ratio_10k"] = 0.18

    events = build_large_flow_breakout_trap_reversal_delayed_events(sol)

    assert events.dropna().index[-1] == sol.index[-2].tz_convert("UTC").tz_localize(None)
    assert events.dropna().iloc[-1] == "SHORT"


def test_microstructure_events_block_extreme_volatility():
    sol = _microstructure_frame()
    loc = sol.index[-1]
    sol.loc[loc, "atr_regime_bucket"] = "extreme"
    sol.loc[loc, "low"] = 98.0
    sol.loc[loc, "close"] = 99.5
    sol.loc[loc, "close_location_pct"] = 0.70
    sol.loc[loc, "micro_large_delta_ratio_10k"] = -0.18
    sol.loc[loc, "micro_large_delta_ratio_50k"] = -0.04

    events = build_large_sell_absorption_reclaim_events(sol)

    assert events.dropna().empty


def test_microstructure_events_require_context_ready():
    sol = _microstructure_frame()
    loc = sol.index[-1]
    sol.loc[loc, "micro_large_flow_context_ready"] = False
    sol.loc[loc, "low"] = 98.0
    sol.loc[loc, "close"] = 99.5
    sol.loc[loc, "close_location_pct"] = 0.70
    sol.loc[loc, "micro_large_delta_ratio_10k"] = -0.18
    sol.loc[loc, "micro_large_delta_ratio_50k"] = -0.04

    events = build_large_sell_absorption_reclaim_events(sol)

    assert events.dropna().empty


def test_residual_reversion_event_long():
    rows = 220
    index = pd.date_range("2026-01-01", periods=rows, freq="1h", tz="UTC")
    trend = np.linspace(0, 0.08, rows)
    btc_close = 100 * np.exp(trend + 0.002 * np.sin(np.arange(rows) / 7))
    eth_close = 80 * np.exp(trend * 1.1 + 0.002 * np.cos(np.arange(rows) / 8))
    alpha = np.zeros(rows)
    alpha[-30] = -0.08
    alpha[-29] = -0.065
    alpha[-28] = -0.055
    sol_close = 50 * np.exp(0.6 * np.log(btc_close / 100) + 0.4 * np.log(eth_close / 80) + alpha)

    def frame(close):
        return pd.DataFrame(
            {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": 1000.0},
            index=index,
        )

    sol = frame(sol_close)
    sol["atr_regime_bucket"] = "normal"
    sol["close_location_pct"] = 0.60

    events = build_sol_btc_eth_residual_reversion_events(
        sol,
        frame(btc_close),
        frame(eth_close),
        beta_window=48,
        z_window=48,
    )

    assert "LONG" in set(events.dropna())


def test_forward_rows_directional_short():
    sol, _ = _frames()
    ts = sol.index[-10]
    events = pd.Series(index=sol.index, dtype=object)
    events.loc[ts] = "SHORT"
    loc = sol.index.get_loc(ts)
    sol.iloc[loc + 1, sol.columns.get_loc("open")] = 100.0
    sol.iloc[loc + 5, sol.columns.get_loc("close")] = 98.0
    sol.iloc[loc + 1 : loc + 6, sol.columns.get_loc("low")] = 97.5

    rows = forward_event_rows(sol, events, horizons=(4,), cost_bps=0.0)

    assert rows["forward_bps_4"].iloc[0] > 0
    assert rows["mfe_bps_4"].iloc[0] > 0


def test_classify_blueprint_ready():
    action, reason = classify_diagnostics(
        {"sample_size": 100, "mean_forward_bps": 12, "hit_rate": 0.56, "mfe_mae_ratio": 1.2},
        {"mean_forward_bps_p90": 5},
    )

    assert action == NextAction.BLUEPRINT_READY
    assert reason == "GLOBAL_FORWARD_EDGE_BEATS_NULL"


def test_classify_blocks_overly_broad_events_from_blueprint_ready():
    action, reason = classify_diagnostics(
        {"sample_size": 1200, "mean_forward_bps": 50, "hit_rate": 0.70, "mfe_mae_ratio": 2.0},
        {"mean_forward_bps_p90": 5},
    )

    assert action == NextAction.MECHANISM_RANDOM_LIKE
    assert reason == "EVENT_DEFINITION_TOO_BROAD_FOR_BLUEPRINT"


def test_classify_insufficient_sample_needs_data():
    action, reason = classify_diagnostics(
        {"sample_size": 7, "mean_forward_bps": 500, "hit_rate": 1.0, "mfe_mae_ratio": 5.0},
        {"mean_forward_bps_p90": 5},
    )

    assert action == NextAction.NEEDS_DATA
    assert reason == "INSUFFICIENT_SAMPLE_FOR_MECHANISM_DIAGNOSTICS"


def test_classify_regime_conditional():
    action, reason = classify_diagnostics(
        {"sample_size": 100, "mean_forward_bps": 1, "hit_rate": 0.50, "mfe_mae_ratio": 1.0},
        {"mean_forward_bps_p90": 5},
        {"range": {"sample_size": 50, "mean_forward_bps": 8, "hit_rate": 0.57, "mfe_mae_ratio": 1.2}},
    )

    assert action == NextAction.REGIME_CONDITIONAL
    assert reason.startswith("REGIME_EDGE")


def test_classify_random_like():
    action, reason = classify_diagnostics(
        {"sample_size": 100, "mean_forward_bps": -2, "hit_rate": 0.45, "mfe_mae_ratio": 0.8},
        {"mean_forward_bps_p90": 5},
    )

    assert action == NextAction.MECHANISM_RANDOM_LIKE
    assert reason == "FORWARD_BEHAVIOR_DID_NOT_BEAT_NULL"


def test_shifted_controls_preserve_count():
    sol, _ = _frames(rows=180)
    events = pd.Series(index=sol.index, dtype=object)
    events.iloc[40] = "LONG"
    events.iloc[80] = "SHORT"

    controls = shifted_control_summary(sol, events, shifts=(1, 2))

    assert controls["shifts"]["1"]["sample_size"] == 2
    assert controls["shifts"]["2"]["sample_size"] == 2


def test_matched_null_summary_is_deterministic():
    sol, _ = _frames(rows=180)
    sol["trend_regime_bucket"] = ["range"] * 90 + ["uptrend"] * 90
    sol["atr_regime_bucket"] = ["low"] * 60 + ["normal"] * 120
    events = pd.Series(index=sol.index, dtype=object)
    events.iloc[50] = "LONG"
    events.iloc[120] = "SHORT"

    first = matched_null_summary(sol, events, runs=10, seed=7)
    second = matched_null_summary(sol, events, runs=10, seed=7)

    assert first == second
    assert first["runs"] == 10


def test_build_report_skips_without_review_request():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp_path = Path(tmp)
        mechanism_dir = tmp_path / "mechanisms"
        mechanism_dir.mkdir()
        (mechanism_dir / "one.json").write_text(
            json.dumps(
                {
                    "id": "one",
                    "family": "x",
                    "market_mechanism": "x",
                    "why_edge_should_exist": "x",
                    "trapped_actor": "x",
                    "pressure_source": "x",
                    "observable_pressure": "x",
                    "observable_pressure_features": ["x"],
                    "release_trigger": "x",
                    "release_trigger_features": ["x"],
                    "our_trade": "x",
                    "why_now": "x",
                    "autopsy_plan": {
                        "primary_failure_questions": ["x"],
                        "allowed_breakdowns": ["side"],
                        "timing_sensitive": True,
                        "refinement_requires_new_review": True,
                    },
                    "required_data": ["SOL_1H_OHLCV"],
                    "observable_event": {"type": "x"},
                    "expected_forward_behavior": {"x": "x"},
                    "eligible_regimes": ["x"],
                    "falsification_tests": ["x"],
                    "kill_criteria": {"x": "x"},
                    "promotion_criteria": {"x": "x"},
                    "research_budget": {"x": 1},
                }
            ),
            encoding="utf-8",
        )
        review = tmp_path / "review.json"
        review.write_text(
            json.dumps(
                {
                    "schema_version": "mechanism_review_v1",
                    "report": "test",
                    "symbol": "SOL",
                    "timeframe": "1h",
                    "research_only": True,
                    "live_promotion": False,
                    "strategy_candidate_generation": False,
                    "reviews": [{"mechanism_id": "one", "next_action": "NEEDS_DATA"}],
                }
            ),
            encoding="utf-8",
        )
        report = build_report(
            symbol="SOL",
            data_dir=ROOT / "data" / "historical",
            mechanism_dir=mechanism_dir,
            review_report_path=review,
            null_runs=1,
        )

    assert report["diagnostics"][0]["status"] == "SKIPPED"
    assert report["research_only"] is True
    assert report["strategy_candidate_generation"] is False
