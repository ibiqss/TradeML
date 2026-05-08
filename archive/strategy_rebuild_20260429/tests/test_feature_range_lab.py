# -*- coding: utf-8 -*-

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import analysis.feature_range_lab as fr  # noqa: E402
from analysis.failure_scorecard import build_failure_scorecard  # noqa: E402


def _samples() -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=24, freq="15min")
    rows = []
    for i, ts in enumerate(idx):
        rows.append(
            {
                "trigger": "synthetic_trigger",
                "entry_time": str(ts),
                "exit_time": str(ts + pd.Timedelta(minutes=45)),
                "side": "LONG" if i % 2 == 0 else "SHORT",
                "pnl": 10.0 if i < 8 else -8.0 if i < 16 else 2.0,
                "reason": "TP" if i < 8 else "SL",
                "mae_pct": 0.3 + i * 0.01,
                "mfe_pct": 0.8 + i * 0.01,
                "mae_atr": 0.5,
                "mfe_atr": 1.2,
                "holding_bars": 3,
                "market_type": "range",
                "volatility_bucket": "normal",
                "delta_ratio": float(i),
                "taker_buy_ratio": 0.4 + i * 0.01,
                "participation_score": 0.8 + i * 0.05,
                "rvol_20": 0.7 + i * 0.08,
                "atr_pct_rank_200": i / 24,
                "vwap_z_96": -2.0 + i * 0.2,
                "price_vs_vwap_96_pct": -1.0 + i * 0.1,
                "close_location_pct": min(0.99, 0.2 + i * 0.03),
            }
        )
    return pd.DataFrame(rows)


def test_collect_entry_samples_returns_expected_columns(monkeypatch):
    idx = pd.date_range("2026-01-01", periods=12, freq="15min")
    df = pd.DataFrame(
        {
            "open": np.linspace(100, 101, len(idx)),
            "high": np.linspace(101, 102, len(idx)),
            "low": np.linspace(99, 100, len(idx)),
            "close": np.linspace(100, 101, len(idx)),
            "volume": np.full(len(idx), 100.0),
        },
        index=idx,
    )
    features = df.copy()
    features["market_type"] = "range"
    features["volatility_bucket"] = "normal"
    for col in fr.FEATURES_TO_ANALYZE:
        features[col] = np.linspace(0.1, 1.0, len(idx))
    trades = pd.DataFrame(
        [
            {
                "entry_time": idx[3],
                "exit_time": idx[5],
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": 101.0,
                "size": 1.0,
                "pnl": 1.0,
                "reason": "TP",
            }
        ]
    )
    enriched = trades.copy()
    enriched["mae_pct"] = 0.2
    enriched["mfe_pct"] = 1.2
    enriched["mae_atr"] = 0.4
    enriched["mfe_atr"] = 2.0
    enriched["holding_bars"] = 2

    monkeypatch.setattr(fr, "TASK_SPECS", [SimpleNamespace(name="synthetic_trigger")])
    monkeypatch.setattr(fr, "load_historical_ohlcv", lambda *args, **kwargs: df)
    monkeypatch.setattr(fr, "_load_references", lambda *args, **kwargs: {})
    monkeypatch.setattr(fr, "build_task_indicator_frame", lambda *args, **kwargs: features)
    monkeypatch.setattr(fr, "generate_task_signals", lambda *args, **kwargs: pd.Series("LONG", index=idx))
    monkeypatch.setattr(fr, "_run_backtest", lambda *args, **kwargs: {"trades": trades})
    monkeypatch.setattr(fr, "enrich_trades_with_context", lambda *args, **kwargs: enriched)

    samples = fr.collect_entry_samples(task_report_path="missing.json")

    assert {"trigger", "entry_time", "side", "pnl", "mae_pct", "mfe_pct", "market_type", "volatility_bucket"}.issubset(samples.columns)
    assert set(fr.FEATURES_TO_ANALYZE).issubset(samples.columns)
    assert samples.iloc[0]["trigger"] == "synthetic_trigger"


def test_quantile_bins_are_deterministic():
    report = fr.analyze_feature_ranges(_samples(), bins=3, min_trades=2)
    delta = next(item for item in report["triggers"][0]["features"] if item["feature"] == "delta_ratio")
    ranges = delta["ranges"]

    assert len(ranges) == 3
    assert [row["value_min"] for row in ranges] == sorted(row["value_min"] for row in ranges)


def test_noisy_promising_and_avoid_decisions_are_emitted():
    normal = fr.analyze_feature_ranges(_samples(), bins=3, min_trades=4)
    delta = next(item for item in normal["triggers"][0]["features"] if item["feature"] == "delta_ratio")
    decisions = {row["decision"] for row in delta["ranges"]}

    assert "PROMISING_RANGE" in decisions
    assert "AVOID_RANGE" in decisions

    noisy = fr.analyze_feature_ranges(_samples(), bins=3, min_trades=99)
    noisy_delta = next(item for item in noisy["triggers"][0]["features"] if item["feature"] == "delta_ratio")
    assert {row["decision"] for row in noisy_delta["ranges"]} == {"NOISY"}


def test_long_short_split_is_reported_separately():
    report = fr.analyze_feature_ranges(_samples(), bins=3, min_trades=2)
    delta = next(item for item in report["triggers"][0]["features"] if item["feature"] == "delta_ratio")

    assert set(delta["side_specific_ranges"]) == {"LONG", "SHORT"}
    assert delta["side_specific_ranges"]["LONG"]["ranges"]
    assert delta["side_specific_ranges"]["SHORT"]["ranges"]


def test_lookahead_smoke_last_sample_change_does_not_change_past_bins():
    samples = _samples()
    baseline = fr.analyze_feature_ranges(samples.iloc[:-1], bins=3, min_trades=2)
    changed = samples.copy()
    changed.loc[changed.index[-1], "delta_ratio"] = 999.0
    changed.loc[changed.index[-1], "pnl"] = -999.0
    after = fr.analyze_feature_ranges(changed.iloc[:-1], bins=3, min_trades=2)

    assert baseline["triggers"][0]["features"][0]["ranges"] == after["triggers"][0]["features"][0]["ranges"]


def test_failure_scorecard_without_range_report_still_works():
    report = build_failure_scorecard(
        {
            "report": "SOL_TASK_INDICATOR_LAB_V1",
            "symbol": "SOL",
            "timeframe": "15m",
            "data": {"bars": 1000},
            "hypotheses": [
                {
                    "name": "synthetic_trigger",
                    "decision": "REJECT",
                    "final_signals": {"total": 10},
                    "best_exit_profile": "baseline",
                    "exit_profiles": [{"profile": "baseline", "summary": {"total_trades": 10, "profit_factor": 0.5, "total_pnl_pct": -5.0}}],
                    "layer_effects": [],
                }
            ],
        }
    )

    assert report["range_report"]["report"] is None
    assert report["playbook"][0]["range_opportunities"] == []


def test_failure_scorecard_adds_range_opportunities_when_available():
    task_report = {
        "report": "SOL_TASK_INDICATOR_LAB_V1",
        "symbol": "SOL",
        "timeframe": "15m",
        "data": {"bars": 1000},
        "hypotheses": [
            {
                "name": "synthetic_trigger",
                "decision": "REJECT",
                "final_signals": {"total": 10},
                "best_exit_profile": "baseline",
                "exit_profiles": [{"profile": "baseline", "summary": {"total_trades": 10, "profit_factor": 0.5, "total_pnl_pct": -5.0}}],
                "layer_effects": [],
            }
        ],
    }
    range_report = {
        "report": "SOL_FEATURE_RANGE_DISCOVERY_V1",
        "samples": {"rows": 10},
        "triggers": [
            {
                "trigger": "synthetic_trigger",
                "suggested_filters": [{"filter": "delta_ratio in [0.1, 0.2]", "feature": "delta_ratio", "profit_factor": 1.2, "pnl": 10, "trades": 20}],
                "suggested_vetoes": [{"veto": "rvol_20 in [3.0, 4.0]", "feature": "rvol_20", "profit_factor": 0.4, "pnl": -20, "trades": 20}],
            }
        ],
    }

    report = build_failure_scorecard(task_report, range_report)

    assert report["range_report"]["report"] == "SOL_FEATURE_RANGE_DISCOVERY_V1"
    assert {item["type"] for item in report["playbook"][0]["range_opportunities"]} == {"FILTER_RESEARCH", "VETO_RESEARCH"}
