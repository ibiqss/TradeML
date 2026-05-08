# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis import probe_robustness_envelope as env  # noqa: E402
from analysis import robustness_metrics as metrics  # noqa: E402


def _events(n: int = 100) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    out = pd.DataFrame(
        {
            "signal_time": idx,
            "side": ["SHORT" if i % 2 else "LONG" for i in range(n)],
            "risk_bps": np.full(n, 140.0),
            "outcome_r_48": [1.0, -0.5, 1.2, -0.4] * (n // 4) + [1.0] * (n % 4),
            "stress_outcome_r_48": [0.8, -0.6, 1.0, -0.5] * (n // 4) + [0.8] * (n % 4),
            "mfe_r_48": np.full(n, 1.4),
            "mae_r_48": np.full(n, 0.6),
            "hit_1.5r_before_stop_48": [False] * n,
            "session_label": ["asia", "europe", "us", "late_us"] * (n // 4) + ["asia"] * (n % 4),
            "market_type": "trend_up",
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
    return out


def _features(index: pd.Index) -> pd.DataFrame:
    f = pd.DataFrame(index=index)
    f["session_label"] = "us"
    f["market_type"] = "trend_up"
    f["volatility_bucket"] = "extreme"
    f["mtf_trend_alignment"] = "bearish"
    f["nearest_liquidity_side"] = "high"
    f["nearest_liquidity_level_type"] = "prev_day_high"
    f["hurst_96"] = 0.62
    f["range_expansion_ratio"] = 1.4
    f["rvol_20"] = 1.8
    return f


def test_monte_carlo_ruin_score_is_seed_deterministic():
    events = _events(40)

    a = metrics.monte_carlo_ruin_score(events, n_sims=50, seed=12)
    b = metrics.monte_carlo_ruin_score(events, n_sims=50, seed=12)

    assert a == b
    assert "p95_max_drawdown_pct" in a


def test_cliff_edge_score_rejects_stop_adjacent_paths():
    events = _events(40)
    events["mae_r_48"] = 1.2

    out = metrics.cliff_edge_score(events)

    assert out["decision"] == "FAIL"
    assert out["p75_mae_r"] >= 1.0


def test_parameter_neighborhood_requires_positive_worst_decile():
    rows = [{"sample": 100, "stress_expectancy_r": value} for value in [0.1, 0.2, -0.1, 0.15]]

    out = metrics.parameter_neighborhood_score(rows)

    assert out["decision"] == "FAIL"
    assert out["worst_decile_stress_expectancy_r"] < 0


def test_enrich_events_adds_buckets_and_clusters():
    events = _events(8)[["signal_time", "side", "risk_bps", "outcome_r_48", "stress_outcome_r_48", "mfe_r_48", "mae_r_48"]].copy()
    features = _features(pd.to_datetime(events["signal_time"]))

    out = env.enrich_events(events, features)

    assert "hurst_bucket" in out.columns
    assert "risk_bucket" in out.columns
    assert "cluster_bucket" in out.columns


def test_bucket_attribution_reports_toxicity():
    events = _events(40)
    events.loc[events["session_label"] == "late_us", "stress_outcome_r_48"] = -1.0

    out = env.bucket_attribution(events)

    assert "session_label" in out
    assert out["session_label"][0]["toxicity_score"] >= out["session_label"][-1]["toxicity_score"]


def test_classify_veto_result_controlled_retest():
    summary = {"sample": 100, "stress_expectancy_r": 0.1}
    cliff = {"decision": "PASS"}
    mc = {"decision": "PASS"}
    wf = {"decision": "PASS"}
    significance = {"decision": "SIGNIFICANT"}

    assert env.classify_veto_result(summary, cliff, mc, wf, significance) == "CONTROLLED_RETEST"


def test_build_report_is_research_only(monkeypatch):
    idx = pd.date_range("2026-01-01", periods=120, freq="15min")
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 100.0}, index=idx)
    features = _features(idx)
    signals = pd.Series(np.nan, index=idx, dtype=object)
    signals.iloc[10:110:5] = "SHORT"
    events = _events(20)

    monkeypatch.setattr(env, "collect_s4_events", lambda *args, **kwargs: {"df": df, "features": features, "signals": signals, "events": events})
    report = env.build_report("SOL", "data/historical", mc_sims=10, p_sims=10)

    assert report["schema_version"] == "probe_robustness_envelope_v1"
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["contract"]["candidate_file"] is False
