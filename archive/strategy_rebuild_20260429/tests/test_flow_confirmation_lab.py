# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.flow_confirmation_lab import (  # noqa: E402
    CONFIRMATION_HYPOTHESES,
    build_report,
    classify_confirmation,
    generate_confirmation_signals,
)
from analysis.feature_layer import build_feature_frame  # noqa: E402


def _features(n: int = 260) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    frame = pd.DataFrame(index=idx)
    frame["open"] = 100.0
    frame["high"] = 101.0
    frame["low"] = 99.0
    frame["close"] = 100.5
    frame["vwap_96"] = 100.0
    frame["ema_50"] = 100.0
    frame["ema_200"] = 98.0
    frame["trend_regime_bucket"] = "uptrend"
    frame["participation_score"] = 1.0
    frame["delta_ratio"] = 0.0
    frame["close_location_pct"] = 0.5
    frame["vwap_z_96"] = 0.0
    frame["breakout_up_20"] = False
    frame["breakout_down_20"] = False
    frame["breakout_participation_score"] = 0.0
    frame["sell_absorption_score"] = 0.0
    frame["buy_absorption_score"] = 0.0
    frame["price_vs_ema_200_pct"] = 1.0
    return frame


def _spec(name: str):
    return next(spec for spec in CONFIRMATION_HYPOTHESES if spec.name == name)


def test_flow_confirmation_uses_structure_before_flow():
    features = _features()
    target = features.index[-1]
    features.loc[target, ["participation_score", "delta_ratio", "close_location_pct"]] = [1.5, 0.2, 0.8]
    features.loc[target, ["low", "open", "close"]] = [99.8, 100.0, 100.6]

    signals = generate_confirmation_signals(features, _spec("trend_pullback_buy_flow_confirmed"))
    assert signals.loc[target] == "LONG"

    features.loc[target, "trend_regime_bucket"] = "downtrend"
    signals = generate_confirmation_signals(features, _spec("trend_pullback_buy_flow_confirmed"))
    assert pd.isna(signals.loc[target])


def test_vwap_and_breakout_confirmation_directions():
    features = _features()
    target = features.index[-1]
    prev = features.index[-2]
    features.loc[prev, ["close", "vwap_96"]] = [99.5, 100.0]
    features.loc[target, ["close", "open", "participation_score", "delta_ratio", "close_location_pct"]] = [100.8, 100.1, 1.3, 0.2, 0.8]
    assert generate_confirmation_signals(features, _spec("vwap_reclaim_buy_flow_confirmed")).loc[target] == "LONG"

    features = _features()
    features["trend_regime_bucket"] = "range"
    features.loc[target, ["breakout_up_20", "breakout_participation_score", "participation_score", "delta_ratio", "close_location_pct"]] = [True, 0.3, 1.5, 0.2, 0.8]
    assert generate_confirmation_signals(features, _spec("breakout_buy_participation_confirmed")).loc[target] == "LONG"


def test_classify_confirmation_is_selective():
    full = {"total_trades": 120, "profit_factor": 1.25, "max_drawdown": 10.0, "win_rate": 42.0}
    windows = [{"profit_factor": 1.1}, {"profit_factor": 1.2}, {"profit_factor": 1.3}, {"profit_factor": 1.4}]
    assert classify_confirmation(full, windows) == "CANDIDATE_SEED"

    overtrading = {"total_trades": 1200, "profit_factor": 1.3, "max_drawdown": 10.0, "win_rate": 45.0}
    assert classify_confirmation(overtrading, windows) == "REJECT"


def test_build_report_shape(tmp_path):
    csv_path = tmp_path / "SOLUSDT_15m.csv"
    idx = pd.date_range("2026-01-01", periods=320, freq="15min")
    close = np.linspace(100.0, 115.0, len(idx))
    volume = np.linspace(100.0, 180.0, len(idx))
    df = pd.DataFrame(
        {
            "timestamp": idx,
            "open": close - 0.2,
            "high": close + 0.6,
            "low": close - 0.6,
            "close": close,
            "volume": volume,
            "quote_volume": volume * close,
            "num_trades": np.linspace(50, 100, len(idx)),
            "taker_buy_volume": volume * 0.58,
            "taker_buy_quote_volume": volume * close * 0.58,
        }
    )
    assert build_feature_frame(df)["trend_regime_bucket"].notna().any()
    df.to_csv(csv_path, index=False)

    report = build_report("SOL", tmp_path, windows=2)
    assert report["schema_version"] == "flow_confirmation_lab_v1"
    assert report["feature_readiness"]["status"] == "PASS"
    assert {item["name"] for item in report["hypotheses"]} == {spec.name for spec in CONFIRMATION_HYPOTHESES}
