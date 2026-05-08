# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import analysis.exit_harvest_lab as eh  # noqa: E402


def _df(n: int = 80) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    close = np.linspace(100.0, 110.0, n)
    return pd.DataFrame({"open": close, "high": close + 1.0, "low": close - 1.0, "close": close, "volume": 100.0}, index=idx)


def _features(index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame({"close_location_pct": np.linspace(0, 1, len(index)), "delta_ratio": np.linspace(-0.4, 0.1, len(index))}, index=index)


def test_collect_target_signals_only_returns_trend_pullback_family(monkeypatch):
    df = _df()
    features = _features(df.index)
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[[10, 20]] = "SHORT"

    monkeypatch.setattr(eh, "load_historical_ohlcv", lambda *args, **kwargs: df)
    monkeypatch.setattr(eh, "_load_references", lambda *args, **kwargs: {})
    monkeypatch.setattr(eh, "build_task_indicator_frame", lambda *args, **kwargs: features)
    monkeypatch.setattr(eh, "add_mtf_context", lambda f, base: f)
    monkeypatch.setattr(eh, "generate_rule_signals", lambda *args, **kwargs: signals)
    monkeypatch.setattr(eh, "apply_mtf_gate", lambda signals, features, mode: signals)

    out = eh.collect_target_signals("SOL", "data/historical")

    assert set(out["signal_sets"]) == {
        "validation_rule::trend_pullback_short_weak_close",
        "mtf::trend_pullback_short_weak_close::baseline_15m",
        "mtf::trend_pullback_short_weak_close::mtf_1h_soft",
        "mtf::trend_pullback_short_weak_close::mtf_4h_soft",
        "mtf::trend_pullback_short_weak_close::mtf_1h4h_alignment",
    }


def test_exit_profile_builder_has_expected_profiles_and_fixed_bars():
    profiles = eh.build_exit_profiles()

    assert {
        "baseline_trend_runner",
        "fixed_4bar",
        "fixed_8bar",
        "fixed_16bar",
        "fast_tp_tight_sl",
        "fast_escape",
        "trail_after_1atr",
        "partial_then_trail",
        "stale_if_no_mfe",
        "wide_sl_fast_time",
    }.issubset(profiles)
    assert profiles["fixed_4bar"]["max_bars"] == 4
    assert profiles["fixed_8bar"]["max_bars"] == 8
    assert profiles["fixed_16bar"]["max_bars"] == 16


def test_mfe_timing_is_directional_for_long_and_short():
    idx = pd.date_range("2026-01-01", periods=12, freq="15min")
    df = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 100.0}, index=idx)
    df.loc[idx[2:5], "high"] = [103.0, 106.0, 104.0]
    df.loc[idx[2:5], "low"] = [99.0, 98.0, 97.0]
    df.loc[idx[7:10], "high"] = [101.0, 102.0, 101.0]
    df.loc[idx[7:10], "low"] = [96.0, 95.0, 97.0]
    signals = pd.Series(np.nan, index=idx, dtype=object)
    signals.loc[idx[1]] = "LONG"
    signals.loc[idx[6]] = "SHORT"

    out = eh.analyze_mfe_timing(df, signals, horizons=(2,))

    assert out["sample"] == 2
    assert out["horizons"]["2"]["avg_mfe_bps"] > out["horizons"]["2"]["avg_mae_bps"]
    assert out["favorable_before_adverse_rate"] >= 50.0


def test_exit_profile_change_does_not_change_signal_count(monkeypatch):
    df = _df(100)
    features = _features(df.index)
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[::10] = "SHORT"
    signal_sets = {"target": {"signals": signals, "mode": "baseline_15m"}}
    profiles = {"baseline_trend_runner": {"max_bars": 72}, "fixed_4bar": {"max_bars": 4}}

    monkeypatch.setattr(eh, "_summary", lambda df, features, signals, params, **kwargs: {"total_trades": int(signals.notna().sum()), "profit_factor": 1.0, "total_pnl_pct": 0.0, "reason_counts": {}})
    monkeypatch.setattr(eh, "_window_results", lambda *args, **kwargs: [{"window": 1, "total_pnl_pct": 0.0}])
    monkeypatch.setattr(eh, "analyze_mfe_timing", lambda *args, **kwargs: {"horizons": {"16": {"mfe_mae_ratio": 1.2}}})

    result = eh.evaluate_exit_profiles(df, features, signal_sets, profiles, windows=1, holdout_ratio=0.25)
    counts = [row["signals"]["total"] for row in result["signal_results"][0]["profile_results"]]

    assert counts == [signals.notna().sum(), signals.notna().sum()]


def test_validation_slice_uses_tail_holdout(monkeypatch):
    df = _df(100)
    seen = {}
    signals = pd.Series("SHORT", index=df.index, dtype=object)

    def fake_summary(slice_df, features, slice_signals, params, **kwargs):
        seen.setdefault("first_validation_ts", slice_df.index[0])
        return {"total_trades": int(slice_signals.notna().sum()), "profit_factor": 1.0, "total_pnl_pct": 0.0, "reason_counts": {}}

    monkeypatch.setattr(eh, "_summary", fake_summary)
    monkeypatch.setattr(eh, "_window_results", lambda *args, **kwargs: [{"window": 1, "total_pnl_pct": 0.0}])
    monkeypatch.setattr(eh, "analyze_mfe_timing", lambda *args, **kwargs: {"horizons": {"16": {"mfe_mae_ratio": 1.2}}})

    eh.evaluate_exit_profiles(df, _features(df.index), {"target": {"signals": signals}}, eh.build_exit_profiles(), windows=1, holdout_ratio=0.30)

    assert seen["first_validation_ts"] == df.index[70]


def test_walk_forward_helper_is_deterministic_and_non_empty(monkeypatch):
    df = _df(24)
    features = _features(df.index)
    signals = pd.Series("SHORT", index=df.index, dtype=object)
    monkeypatch.setattr(eh, "_summary", lambda *args, **kwargs: {"total_trades": 1, "profit_factor": 1.0, "total_pnl_pct": 0.0})

    rows = eh._window_results(df, features, signals, {"max_bars": 4}, windows=3)

    assert [row["window"] for row in rows] == [1, 2, 3]
    assert all(row["start"] <= row["end"] for row in rows)


def test_classify_exit_result_labels_core_outcomes():
    baseline = {"validation": {"profit_factor": 0.8, "total_pnl_pct": -2.0, "total_trades": 40}}
    good = {
        "profile": "fixed_8bar",
        "validation": {"profit_factor": 1.1, "total_pnl_pct": 1.0, "total_trades": 40, "reason_counts": {}},
        "stress_validation": {"profit_factor": 1.02},
    }
    assert eh.classify_exit_result(good, baseline) == "EXIT_CAN_HARVEST"

    time_decay = {**good, "validation": {"profit_factor": 0.95, "total_pnl_pct": -0.5, "total_trades": 40, "reason_counts": {}}}
    assert eh.classify_exit_result(time_decay, baseline) == "TIME_DECAY_PROBLEM"

    stop_problem = {
        "profile": "fast_tp_tight_sl",
        "validation": {"profit_factor": 0.6, "total_pnl_pct": -3.0, "total_trades": 40, "reason_counts": {"SL": 25}},
        "stress_validation": {"profit_factor": 0.5},
        "mfe_timing": {"horizons": {"16": {"mfe_mae_ratio": 1.3}}},
    }
    assert eh.classify_exit_result(stop_problem, baseline) == "STOP_GEOMETRY_PROBLEM"

    dead = {
        "profile": "fast_escape",
        "validation": {"profit_factor": 0.7, "total_pnl_pct": -3.0, "total_trades": 40, "reason_counts": {}},
        "stress_validation": {"profit_factor": 0.6},
        "mfe_timing": {"horizons": {"16": {"mfe_mae_ratio": 0.9}}},
    }
    assert eh.classify_exit_result(dead, baseline) == "ENTRY_ONLY_NOT_TRADABLE"


def test_stress_result_can_block_pass():
    baseline = {"validation": {"profit_factor": 0.8, "total_pnl_pct": -2.0, "total_trades": 40}}
    stressed = {
        "profile": "fixed_8bar",
        "validation": {"profit_factor": 1.1, "total_pnl_pct": 1.0, "total_trades": 40, "reason_counts": {}},
        "stress_validation": {"profit_factor": 0.9},
    }

    assert eh.classify_exit_result(stressed, baseline) == "TIME_DECAY_PROBLEM"


def test_build_report_is_research_only(monkeypatch):
    df = _df(80)
    features = _features(df.index)
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[::8] = "SHORT"
    monkeypatch.setattr(eh, "collect_target_signals", lambda *args, **kwargs: {"df": df, "features": features, "signal_sets": {"target": {"signals": signals, "mode": "baseline_15m"}}})
    monkeypatch.setattr(eh, "evaluate_exit_profiles", lambda *args, **kwargs: {"signal_results": [{"signal_family": "target", "best_profile": "fixed_8bar", "best_decision": "TIME_DECAY_PROBLEM", "profile_results": []}]})

    report = eh.build_report("SOL", "data/historical", windows=2)

    assert report["schema_version"] == "exit_harvest_lab_v1"
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
