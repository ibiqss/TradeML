# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.probes import signal_invalidation_audit as lab  # noqa: E402


def _ohlcv(n: int = 140) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    close = np.linspace(100.0, 114.0, n)
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(n, 100.0),
        },
        index=idx,
    )


def _features(index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "atr_14": np.full(len(index), 1.0),
            "hurst_regime": ["trend"] * len(index),
            "market_type": ["trend_down"] * len(index),
            "volatility_bucket": ["extreme"] * len(index),
            "mtf_trend_alignment": ["bearish"] * len(index),
            "session_label": ["us" if i % 2 else "asia" for i in range(len(index))],
        },
        index=index,
    )


def _signals(index: pd.Index) -> pd.Series:
    out = pd.Series(np.nan, index=index, dtype=object)
    out.iloc[[10, 20]] = "LONG"
    out.iloc[[30, 40, 50]] = "SHORT"
    return out


def test_collect_target_signal_sets_builds_s4_and_s4b(monkeypatch):
    df = _ohlcv()
    features = _features(df.index)
    base = pd.Series(np.nan, index=df.index, dtype=object)
    s4 = _signals(df.index)

    monkeypatch.setattr(lab, "collect_probe_signals", lambda *args, **kwargs: {"df": df, "features": features, "base_signals": base})
    monkeypatch.setattr(lab, "apply_probe_variant", lambda *args, **kwargs: s4)

    out = lab.collect_target_signal_sets("SOL", "data/historical")

    assert set(out["signals"]) == {"S4_hurst_trend", "S4B_hurst_trend_short_only"}
    assert out["signals"]["S4_hurst_trend"].notna().sum() == 5
    assert set(out["signals"]["S4B_hurst_trend_short_only"].dropna().unique()) == {"SHORT"}


def test_shifted_controls_preserve_count_until_boundary_and_drop_overflow():
    idx = pd.date_range("2026-01-01", periods=12, freq="15min")
    signals = pd.Series(np.nan, index=idx, dtype=object)
    signals.iloc[[2, 10]] = "SHORT"

    controls = lab.build_shifted_controls(signals, shifts=(1, 4))

    assert controls["shift_plus_1"].notna().sum() == 2
    assert controls["shift_plus_4"].notna().sum() == 1
    assert controls["shift_plus_1"].iloc[3] == "SHORT"


def test_random_in_regime_samples_inside_same_bucket_and_reports_fallback():
    df = _ohlcv(90)
    features = _features(df.index)
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[[10, 20, 30]] = "SHORT"

    controls = lab.build_matched_random_controls(features, signals, runs=2, seed=3)
    run = controls["random_in_regime"]["runs"][0]
    picked = run["signals"].dropna().index

    assert len(picked) == 3
    assert set(picked).isdisjoint(set(signals.dropna().index))
    assert all(features.loc[picked, "hurst_regime"].eq("trend"))
    assert sum(run["fallback_levels"].values()) == 3


def test_sparse_bucket_fallback_reaches_session_level():
    idx = pd.date_range("2026-01-01", periods=80, freq="15min")
    features = _features(idx)
    features.loc[idx[10], "market_type"] = "unique_market_type"
    signals = pd.Series(np.nan, index=idx, dtype=object)
    signals.loc[idx[10]] = "SHORT"

    controls = lab.build_matched_random_controls(features, signals, runs=1, seed=7)
    levels = controls["random_in_regime"]["runs"][0]["fallback_levels"]

    assert any(key.startswith("level_") for key in levels)
    assert not levels.get("no_match")


def test_fixed_horizon_returns_are_side_aware():
    df = _ohlcv(80)
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[10] = "LONG"
    signals.iloc[20] = "SHORT"

    out = lab.analyze_fixed_horizon_returns(df, signals, horizons=(4,))

    assert out["4"]["sample"] == 2
    assert out["4"]["long_avg_return_bps"] > 0
    assert out["4"]["short_avg_return_bps"] < 0


def test_classify_timing_edge_when_base_beats_controls():
    result = {
        "base_metrics": {
            "summary": {"sample": 100, "stress_expectancy_r": 0.30},
            "walk_forward": {"decision": "PASS", "final_retention": 0.80},
        },
        "lift_vs_controls": {"beats_shifted_p90": True, "beats_matched_random_p90": True, "beats_matched_random_p50": True},
        "fixed_horizon_forward": {"16": {"avg_return_bps": 5.0}},
    }

    assert lab.classify_identity(result) == "TIMING_EDGE"


def test_classify_regime_only_when_shifted_control_is_better():
    result = {
        "base_metrics": {
            "summary": {"sample": 100, "stress_expectancy_r": 0.12},
            "walk_forward": {"decision": "FAIL", "final_retention": 0.10},
        },
        "lift_vs_controls": {"beats_shifted_p90": False, "beats_matched_random_p90": False, "beats_matched_random_p50": True},
        "fixed_horizon_forward": {"16": {"avg_return_bps": 3.0}},
    }

    assert lab.classify_identity(result) == "REGIME_ONLY_EDGE"


def test_classify_invalidated_when_stress_is_negative():
    result = {
        "base_metrics": {"summary": {"sample": 100, "stress_expectancy_r": -0.01}, "walk_forward": {}},
        "lift_vs_controls": {"beats_matched_random_p50": True},
        "fixed_horizon_forward": {"16": {"avg_return_bps": 3.0}},
    }

    assert lab.classify_identity(result) == "INVALIDATED"


def test_build_report_is_research_only(monkeypatch):
    df = _ohlcv()
    features = _features(df.index)
    s4 = _signals(df.index)
    s4b = s4.copy()
    s4b.loc[s4b != "SHORT"] = np.nan

    monkeypatch.setattr(lab, "collect_target_signal_sets", lambda *args, **kwargs: {"df": df, "features": features, "signals": {lab.S4_NAME: s4, lab.S4B_NAME: s4b}})
    report = lab.build_report("SOL", "data/historical", null_runs=2)

    assert report["schema_version"] == "signal_invalidation_audit_v1"
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["contract"]["candidate_file"] is False
