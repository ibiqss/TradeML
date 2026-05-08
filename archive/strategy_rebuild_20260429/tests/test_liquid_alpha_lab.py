# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import analysis.liquid_alpha_lab as lab  # noqa: E402


def _frame(n: int = 140) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    close = np.linspace(100.0, 115.0, n)
    out = pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.full(n, 100.0),
            "taker_buy_ratio": np.full(n, 0.60),
            "participation_score": np.full(n, 1.8),
            "close_location_pct": np.full(n, 0.70),
            "atr_14": np.full(n, 1.0),
            "hurst_regime": "trend",
        },
        index=idx,
    )
    return out


def test_hurst_exponent_marks_linear_trend_as_trending():
    values = np.linspace(100.0, 150.0, 120)

    assert lab.hurst_exponent(values) > 0.55


def test_trigger_after_setup_fires_only_after_matching_setup():
    idx = pd.date_range("2026-01-01", periods=10, freq="15min")
    setup = pd.Series(np.nan, index=idx, dtype=object)
    trigger = pd.Series(np.nan, index=idx, dtype=object)
    setup.iloc[3] = "LONG"
    trigger.iloc[5] = "LONG"
    trigger.iloc[6] = "SHORT"

    signals = lab._trigger_after_setup(setup, trigger, max_bars_after_setup=4)

    assert signals.iloc[5] == "LONG"
    assert pd.isna(signals.iloc[6])


def test_flow_guard_blocks_weak_participation_and_wrong_taker_side():
    features = _frame(6)
    signals = pd.Series(["LONG", "SHORT", "LONG", "SHORT", np.nan, "LONG"], index=features.index, dtype=object)
    features.iloc[0, features.columns.get_loc("taker_buy_ratio")] = 0.50
    features.iloc[1, features.columns.get_loc("taker_buy_ratio")] = 0.50
    features.iloc[2, features.columns.get_loc("participation_score")] = 1.0
    features.iloc[3, features.columns.get_loc("taker_buy_ratio")] = 0.40

    guarded = lab._flow_guard(features, signals)

    assert pd.isna(guarded.iloc[0])
    assert pd.isna(guarded.iloc[1])
    assert pd.isna(guarded.iloc[2])
    assert guarded.iloc[3] == "SHORT"
    assert guarded.iloc[5] == "LONG"


def test_event_rows_use_wick_atr_stop_and_r_multiples():
    df = _frame(80)[["open", "high", "low", "close", "volume"]].copy()
    features = _frame(80)
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[10] = "LONG"
    df.iloc[11, df.columns.get_loc("open")] = 100.0
    df.iloc[12:20, df.columns.get_loc("high")] = 104.0
    df.iloc[0:11, df.columns.get_loc("low")] = 98.0

    events = lab._event_rows(df, features, signals, atr_buffer=0.0, lookback=12, target_r=1.5)

    assert len(events) == 1
    assert events.iloc[0]["stop_price"] == pytest.approx(98.0)
    assert events.iloc[0]["risk_bps"] == pytest.approx(200.0)
    assert events.iloc[0]["mfe_r_16"] >= 1.5
    assert events.iloc[0]["hit_1.5r_before_stop_16"] is True


def test_evaluate_liquid_alpha_rejects_small_sample():
    df = _frame(120)[["open", "high", "low", "close", "volume"]].copy()
    features = _frame(120)
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[[20, 40, 60]] = "LONG"

    out = lab.evaluate_liquid_alpha(df, features, signals)

    assert out["decision"] == "REJECT_INSUFFICIENT_SAMPLE"
    assert out["full"]["sample"] == 3


def test_path_quality_flags_cliff_edge_when_winners_nearly_stop_first():
    events = pd.DataFrame(
        {
            "side": ["LONG"] * 4,
            "mae_r_48": [0.9, 0.95, 1.1, 0.2],
            "mfe_r_48": [1.5, 1.6, 0.3, 1.8],
            "outcome_r_48": [1.5, 1.5, -1.0, 1.5],
            "hit_1.5r_before_stop_48": [True, True, False, True],
        }
    )

    out = lab.analyze_path_quality(events)

    assert out["decision"] == "CLIFF_EDGE_PATH"
    assert out["winner_near_stop_rate"] > 35.0


def test_monte_carlo_is_seed_deterministic_and_reports_drawdown():
    events = pd.DataFrame({"stress_outcome_r_48": [1.0, -0.5, 1.5, -1.0, 0.8, 0.4]})

    a = lab.run_monte_carlo_on_events(events, n_sims=50, seed=7)
    b = lab.run_monte_carlo_on_events(events, n_sims=50, seed=7)

    assert a == b
    assert "p95_max_drawdown_pct" in a
    assert a["simulations"] == 50


def test_random_walk_p_value_detects_obvious_positive_edge():
    events = pd.DataFrame({"outcome_r_48": np.full(100, 1.0)})

    out = lab.random_walk_p_value(events, n_sims=500, seed=11)

    assert out["decision"] == "SIGNIFICANT"
    assert out["p_value"] < 0.05


def test_walk_forward_flags_retention_collapse():
    idx = pd.date_range("2026-01-01", periods=120, freq="15min")
    events = pd.DataFrame(
        {
            "signal_time": idx,
            "side": "LONG",
            "outcome_r_48": [1.0] * 80 + [-1.0] * 40,
            "stress_outcome_r_48": [1.0] * 80 + [-1.0] * 40,
            "mfe_r_48": [1.5] * 120,
            "mae_r_48": [0.5] * 120,
            "hit_1.5r_before_stop_48": [True] * 80 + [False] * 40,
        }
    )

    out = lab.analyze_walk_forward(events, windows=6)

    assert out["decision"] == "OVERFIT_RISK"


def test_build_report_is_research_only(monkeypatch):
    df = _frame(140)[["open", "high", "low", "close", "volume"]].copy()
    features = _frame(140)
    features["prev_day_high"] = 120.0
    features["prev_day_low"] = 95.0
    features["prev_day_mid"] = 107.5
    features["prior_session_high"] = 119.0
    features["prior_session_low"] = 96.0
    features["session_high_so_far"] = 118.0
    features["session_low_so_far"] = 97.0
    features["last_swing_high"] = 117.0
    features["last_swing_low"] = 98.0
    for col in [
        "distance_to_prev_day_high_pct",
        "distance_to_prev_day_low_pct",
        "distance_to_prior_session_high_pct",
        "distance_to_prior_session_low_pct",
        "distance_to_session_high_pct",
        "distance_to_session_low_pct",
        "distance_to_last_swing_high_pct",
        "distance_to_last_swing_low_pct",
        "nearest_liquidity_distance_pct",
    ]:
        features[col] = 0.1
    features["nearest_liquidity_side"] = "low"
    features["nearest_liquidity_level_type"] = "prev_day_low"
    features["near_liquidity_level"] = True
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[[20, 40, 60]] = "LONG"

    monkeypatch.setattr(lab, "load_historical_ohlcv", lambda *args, **kwargs: df)
    monkeypatch.setattr(lab, "build_liquid_alpha_frame", lambda *args, **kwargs: features)
    monkeypatch.setattr(lab, "generate_liquid_alpha_signals", lambda *args, **kwargs: signals)

    report = lab.build_report("SOL", "data/historical")

    assert report["schema_version"] == "liquid_alpha_lab_v1"
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["legacy_combo_scope"] is False
    assert "walk_forward" in report["evaluation"]
    assert "monte_carlo" in report["evaluation"]
    assert "statistical_significance" in report["evaluation"]
