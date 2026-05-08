# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.decision_stack import build_decision_frame, build_report, summarize_decision_frame  # noqa: E402
from analysis.feature_layer import build_feature_frame  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


def _base_feature_row(**overrides):
    row = {
        "open": 99.5,
        "high": 101.0,
        "low": 99.0,
        "close": 100.5,
        "ema_200": 99.0,
        "ema_50_slope_12_pct": 0.10,
        "trend_regime_bucket": "uptrend",
        "vwap_z_96": 0.20,
        "close_location_pct": 0.70,
        "breakout_up_20": False,
        "breakout_down_20": False,
        "breakout_participation_score": 0.0,
        "fake_breakout_up_score": 0.0,
        "fake_breakout_down_score": 0.0,
        "delta_ratio": 0.12,
        "taker_buy_ratio": 0.56,
        "participation_score": 1.20,
        "bearish_cvd_divergence": False,
        "bullish_cvd_divergence": False,
        "buy_absorption_score": 0.0,
        "sell_absorption_score": 0.0,
        "atr_pct_rank_200": 0.50,
        "atr_regime_bucket": "normal",
        "range_expansion_ratio": 1.0,
        "rvol_20": 1.0,
    }
    row.update(overrides)
    return row


def _features(rows=None) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=len(rows or [None]), freq="15min")
    payload = [_base_feature_row(**(row or {})) for row in (rows or [None])]
    return pd.DataFrame(payload, index=idx).rename_axis("timestamp")


def _single_side(decisions: pd.DataFrame, side: str) -> pd.Series:
    return decisions.loc[decisions["side"] == side].iloc[0]


def test_timestamp_index_and_timestamp_column_inputs_match():
    indexed = _features([{}, {"close_location_pct": 0.35, "delta_ratio": -0.10, "taker_buy_ratio": 0.44}])
    with_column = indexed.reset_index()

    from_index = build_decision_frame(indexed)
    from_column = build_decision_frame(with_column)

    pd.testing.assert_frame_equal(from_index, from_column)


def test_every_timestamp_gets_long_and_short_rows():
    decisions = build_decision_frame(_features([{}, {}, {}]))

    assert len(decisions) == 6
    assert decisions.groupby("timestamp")["side"].apply(set).eq({"LONG", "SHORT"}).all()


def test_gate_order_sets_first_failed_gate_as_blocked_by():
    decisions = build_decision_frame(
        _features(
            [
                {"trend_regime_bucket": "range", "close": 98.0, "ema_200": 100.0, "ema_50_slope_12_pct": 0.10},
                {"vwap_z_96": 1.50},
                {"close_location_pct": 0.50},
                {"delta_ratio": -0.10, "taker_buy_ratio": 0.44},
            ]
        )
    )

    long_rows = decisions.loc[decisions["side"] == "LONG"].reset_index(drop=True)
    assert long_rows.loc[0, "blocked_by"] == "regime"
    assert long_rows.loc[1, "blocked_by"] == "location"
    assert long_rows.loc[2, "blocked_by"] == "trigger"
    assert long_rows.loc[3, "blocked_by"] == "flow"


def test_trap_veto_blocks_otherwise_valid_entry():
    decisions = build_decision_frame(_features([{"bearish_cvd_divergence": True}]))
    long_row = _single_side(decisions, "LONG")

    assert bool(long_row["trap_veto"]) is True
    assert bool(long_row["entry_allowed"]) is False
    assert long_row["blocked_by"] == "trap"


def test_long_and_short_flow_rules_are_direction_aware():
    decisions = build_decision_frame(
        _features(
            [
                {},
                {
                    "close": 99.0,
                    "ema_200": 100.0,
                    "ema_50_slope_12_pct": -0.10,
                    "trend_regime_bucket": "downtrend",
                    "close_location_pct": 0.30,
                    "delta_ratio": -0.12,
                    "taker_buy_ratio": 0.44,
                },
            ]
        )
    )

    first = decisions.loc[decisions["timestamp"] == decisions["timestamp"].iloc[0]]
    second = decisions.loc[decisions["timestamp"] == decisions["timestamp"].iloc[2]]
    assert bool(first.loc[first["side"] == "LONG", "flow_ok"].iloc[0]) is True
    assert bool(first.loc[first["side"] == "SHORT", "flow_ok"].iloc[0]) is False
    assert bool(second.loc[second["side"] == "LONG", "flow_ok"].iloc[0]) is False
    assert bool(second.loc[second["side"] == "SHORT", "flow_ok"].iloc[0]) is True


def test_expected_trigger_types_are_generated():
    decisions = build_decision_frame(
        _features(
            [
                {"close_location_pct": 0.70},
                {"breakout_up_20": True, "breakout_participation_score": 1.10, "close_location_pct": 0.50},
                {"fake_breakout_down_score": 1.0, "close_location_pct": 0.70},
            ]
        )
    )

    long_rows = decisions.loc[decisions["side"] == "LONG"].reset_index(drop=True)
    assert long_rows.loc[0, "trigger_type"] == "trend_pullback_reaction"
    assert long_rows.loc[1, "trigger_type"] == "breakout_continuation"
    assert long_rows.loc[2, "trigger_type"] == "failed_breakout_reversal"


def test_risk_blocks_extreme_volatility():
    decisions = build_decision_frame(_features([{"atr_regime_bucket": "extreme"}]))
    long_row = _single_side(decisions, "LONG")

    assert bool(long_row["risk_ok"]) is False
    assert bool(long_row["entry_allowed"]) is False
    assert long_row["blocked_by"] == "risk"


def test_summary_does_not_emit_global_score():
    decisions = build_decision_frame(_features([{}, {}]))
    summary = summarize_decision_frame(decisions)

    assert "global_score" not in summary
    assert "score" not in summary
    assert summary["entry_allowed"] >= 0


def test_report_is_research_only_and_does_not_generate_strategy_artifacts():
    report = build_report("SOL", Path("data/historical"))

    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["contract"]["candidate_file"] is False
    assert "global_score" not in report["summary"]


def test_real_sol_feature_to_decision_smoke():
    raw = load_historical_ohlcv("SOL", Path("data/historical"), index=True)
    features = build_feature_frame(raw)
    decisions = build_decision_frame(features)

    assert not decisions.empty
    assert len(decisions) == len(features) * 2
    assert {"LONG", "SHORT"} == set(decisions["side"].unique())
