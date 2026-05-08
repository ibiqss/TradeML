# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.flow_hypothesis_lab import (  # noqa: E402
    FLOW_HYPOTHESES,
    build_report,
    classify_hypothesis,
    generate_flow_signals,
    write_playbook,
)
from analysis.feature_layer import build_feature_frame  # noqa: E402


def _base_features(n: int = 120) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    frame = pd.DataFrame(index=idx)
    frame["buy_pressure_z_96"] = 0.0
    frame["sell_pressure_z_96"] = 0.0
    frame["participation_score"] = 1.0
    frame["close_location_pct"] = 0.5
    frame["delta_ratio"] = 0.0
    frame["buy_absorption_score"] = 0.0
    frame["sell_absorption_score"] = 0.0
    frame["upper_wick_to_range"] = 0.0
    frame["lower_wick_to_range"] = 0.0
    frame["breakout_up_20"] = False
    frame["breakout_down_20"] = False
    frame["breakout_participation_score"] = 0.0
    frame["fake_breakout_up_score"] = 0.0
    frame["fake_breakout_down_score"] = 0.0
    frame["bearish_cvd_divergence"] = False
    frame["bullish_cvd_divergence"] = False
    frame["flow_strength_z_96"] = 0.0
    frame["vwap_z_96"] = 0.0
    frame["participation_bucket"] = "normal"
    frame["flow_strength_bucket"] = "weak"
    frame["buy_absorption_bucket"] = "none"
    frame["sell_absorption_bucket"] = "none"
    frame["breakout_quality_bucket"] = "none"
    frame["cvd_divergence_bucket"] = "none"
    return frame


def _spec(name: str):
    return next(spec for spec in FLOW_HYPOTHESES if spec.name == name)


def test_flow_hypotheses_generate_expected_signal_directions():
    features = _base_features()
    target = features.index[-1]

    features.loc[target, ["buy_pressure_z_96", "participation_score", "close_location_pct", "delta_ratio"]] = [2.0, 1.5, 0.8, 0.2]
    assert generate_flow_signals(features, _spec("aggressive_buy_continuation")).loc[target] == "LONG"

    features = _base_features()
    features.loc[target, ["sell_pressure_z_96", "participation_score", "close_location_pct", "delta_ratio"]] = [2.0, 1.5, 0.2, -0.2]
    assert generate_flow_signals(features, _spec("aggressive_sell_continuation")).loc[target] == "SHORT"

    features = _base_features()
    features.loc[target, ["buy_absorption_score", "buy_pressure_z_96", "upper_wick_to_range", "close_location_pct"]] = [1.0, 1.5, 0.5, 0.3]
    assert generate_flow_signals(features, _spec("aggressive_buy_absorption")).loc[target] == "SHORT"

    features = _base_features()
    features.loc[target, ["sell_absorption_score", "sell_pressure_z_96", "lower_wick_to_range", "close_location_pct"]] = [1.0, 1.5, 0.5, 0.7]
    assert generate_flow_signals(features, _spec("aggressive_sell_absorption")).loc[target] == "LONG"


def test_breakout_divergence_and_crowded_fade_signals():
    features = _base_features()
    target = features.index[-1]

    features.loc[target, ["breakout_up_20", "breakout_participation_score", "participation_score", "delta_ratio", "close_location_pct"]] = [True, 0.5, 1.5, 0.2, 0.8]
    assert generate_flow_signals(features, _spec("participation_breakout")).loc[target] == "LONG"

    features = _base_features()
    features.loc[target, ["fake_breakout_down_score", "breakout_down_20", "participation_score", "close_location_pct"]] = [1.0, True, 0.8, 0.7]
    assert generate_flow_signals(features, _spec("fake_breakout_reversal")).loc[target] == "LONG"

    features = _base_features()
    features.loc[target, ["bearish_cvd_divergence", "close_location_pct"]] = [True, 0.4]
    assert generate_flow_signals(features, _spec("cvd_divergence_reversal")).loc[target] == "SHORT"

    features = _base_features()
    features.loc[target, ["flow_strength_z_96", "vwap_z_96", "delta_ratio"]] = [2.5, 2.5, 0.3]
    assert generate_flow_signals(features, _spec("crowded_momentum_fade")).loc[target] == "SHORT"


def test_classify_hypothesis_uses_pf_drawdown_and_window_consistency():
    full = {"total_trades": 100, "profit_factor": 1.2, "max_drawdown": 10.0}
    windows = [{"profit_factor": 1.1}, {"profit_factor": 1.2}, {"profit_factor": 1.3}, {"profit_factor": 1.4}]
    assert classify_hypothesis(full, windows) == "CANDIDATE_SEED"

    full = {"total_trades": 50, "profit_factor": 1.05, "max_drawdown": 12.0}
    windows = [{"profit_factor": 1.1}, {"profit_factor": 1.0}, {"profit_factor": 1.2}]
    assert classify_hypothesis(full, windows) == "RESEARCH_MORE"

    assert classify_hypothesis({"error": "not_enough_signals"}, []) == "REJECT"


def test_build_report_and_playbook_shape(tmp_path):
    csv_path = tmp_path / "SOLUSDT_15m.csv"
    idx = pd.date_range("2026-01-01", periods=300, freq="15min")
    close = np.linspace(100.0, 120.0, len(idx))
    volume = np.linspace(100.0, 200.0, len(idx))
    taker_ratio = 0.55 + np.sin(np.arange(len(idx)) / 8.0) * 0.08
    df = pd.DataFrame(
        {
            "timestamp": idx,
            "open": close - 0.1,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": volume,
            "quote_volume": volume * close,
            "num_trades": np.linspace(50, 100, len(idx)),
            "taker_buy_volume": volume * taker_ratio,
            "taker_buy_quote_volume": volume * close * taker_ratio,
        }
    )
    # Smoke the feature layer on the fixture before running the report.
    assert build_feature_frame(df)["participation_score"].notna().any()
    df.to_csv(csv_path, index=False)

    report = build_report("SOL", tmp_path, windows=2)
    playbook_path = tmp_path / "playbook.md"
    write_playbook(report, playbook_path)

    assert report["report"] == "SOL_FLOW_HYPOTHESIS_LAB_V1"
    assert report["schema_version"] == "flow_hypothesis_lab_v1"
    assert report["feature_readiness"]["status"] == "PASS"
    assert {h["name"] for h in report["hypotheses"]} == {s.name for s in FLOW_HYPOTHESES}
    assert set(report["decision_counts"]).issubset({"REJECT", "RESEARCH_MORE", "CANDIDATE_SEED"})
    assert "SOL Flow Playbook v1" in playbook_path.read_text(encoding="utf-8")
