# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.probes import s4b_short_only_deep_test as lab  # noqa: E402


def _events(n: int = 100, value: float = 0.30) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    return pd.DataFrame(
        {
            "signal_time": idx,
            "side": "SHORT",
            "risk_bps": np.full(n, 120.0),
            "outcome_r_48": np.full(n, value),
            "stress_outcome_r_48": np.full(n, value - 0.05),
            "mfe_r_48": np.full(n, 1.2),
            "mae_r_48": np.full(n, 0.45),
            "hit_1.5r_before_stop_48": [False] * n,
            "session_label": "us",
            "market_type": "trend_down",
            "volatility_bucket": "extreme",
            "mtf_trend_alignment": "bearish",
            "nearest_liquidity_side": "high",
            "nearest_liquidity_level_type": "prev_day_high",
            "hurst_bucket": "trend_mid",
            "range_expansion_bucket": "normal",
            "rvol_bucket": "active",
            "risk_bucket": "normal",
            "cluster_bucket": "single",
        }
    )


def _ohlcv(n: int = 160) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    close = np.linspace(120.0, 100.0, n)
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
            "session_label": "us",
            "market_type": "trend_down",
            "volatility_bucket": "extreme",
            "mtf_trend_alignment": "bearish",
            "nearest_liquidity_side": "high",
            "nearest_liquidity_level_type": "prev_day_high",
            "hurst_96": np.full(len(index), 0.62),
            "range_expansion_ratio": np.full(len(index), 1.4),
            "rvol_20": np.full(len(index), 1.8),
        },
        index=index,
    )


def test_block_bootstrap_score_is_seed_deterministic():
    events = _events(50)

    a = lab.block_bootstrap_score(events, n_sims=60, seed=7)
    b = lab.block_bootstrap_score(events, n_sims=60, seed=7)

    assert a == b
    assert a["sample"] == 50
    assert "p5_total_r" in a


def test_timing_specificity_fails_when_shifted_control_matches_base():
    base = {"stress_expectancy_r": 0.20}
    controls = [{"summary": {"stress_expectancy_r": 0.18}}]

    out = lab.timing_specificity(base, controls)

    assert out["decision"] == "FAIL"
    assert out["control_to_base_ratio"] >= 0.75


def test_final_decision_controlled_retest_when_all_gates_pass():
    metrics = {
        "summary": {"sample": 100, "stress_expectancy_r": 0.12},
        "statistical_significance": {"decision": "SIGNIFICANT"},
        "timing_specificity": {"decision": "PASS"},
        "cliff_edge": {"decision": "PASS"},
        "monte_carlo": {"decision": "PASS"},
        "block_bootstrap": {"decision": "PASS"},
        "walk_forward": {"decision": "PASS"},
    }

    assert lab.final_decision(metrics) == "CONTROLLED_RETEST"


def test_collect_s4b_events_keeps_only_short(monkeypatch):
    df = _ohlcv()
    features = _features(df.index)
    base = pd.Series(np.nan, index=df.index, dtype=object)
    s4 = pd.Series(np.nan, index=df.index, dtype=object)
    s4.iloc[[20, 30]] = "LONG"
    s4.iloc[[40, 50]] = "SHORT"

    monkeypatch.setattr(lab, "collect_probe_signals", lambda *args, **kwargs: {"df": df, "features": features, "base_signals": base})
    monkeypatch.setattr(lab, "apply_probe_variant", lambda *args, **kwargs: s4)

    out = lab.collect_s4b_events("SOL", "data/historical")

    assert out["signals"].notna().sum() == 2
    assert set(out["signals"].dropna().unique()) == {"SHORT"}


def test_shifted_negative_controls_preserve_short_count_and_shift(monkeypatch):
    df = _ohlcv(120)
    features = _features(df.index)
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[[20, 40, 60]] = "SHORT"

    controls = lab.shifted_signal_negative_controls(df, features, signals, shifts=(1,))

    assert controls[0]["shift_bars"] == 1
    assert controls[0]["signals"] == 3
    assert controls[0]["summary"]["side_counts"] == {"SHORT": 3}


def test_build_report_is_research_only(monkeypatch):
    df = _ohlcv()
    features = _features(df.index)
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[20:120:10] = "SHORT"
    events = _events(90)

    monkeypatch.setattr(lab, "collect_s4b_events", lambda *args, **kwargs: {"df": df, "features": features, "signals": signals, "events": events})
    report = lab.build_report("SOL", "data/historical", mc_sims=20, block_sims=20)

    assert report["schema_version"] == "s4b_short_only_deep_test_v1"
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["contract"]["candidate_file"] is False
    assert report["signals"]["short"] == report["signals"]["total"]
