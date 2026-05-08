# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.probes.decision_stack_refinement_lab import build_refinement_variants  # noqa: E402


def _feature_rows() -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=4, freq="15min")
    return pd.DataFrame(
        {
            "open": [100, 100, 100, 100],
            "high": [101, 101, 101, 101],
            "low": [99, 99, 99, 99],
            "close": [99.5, 100.5, 99.5, 100.5],
            "ema_200": [100, 100, 100, 100],
            "ema_50_slope_12_pct": [-0.1, 0.1, -0.1, 0.1],
            "trend_regime_bucket": ["downtrend", "uptrend", "range", "uptrend"],
            "vwap_z_96": [-0.2, 0.2, -0.2, 0.2],
            "close_location_pct": [0.20, 0.80, 0.20, 0.80],
            "breakout_up_20": [False, False, False, False],
            "breakout_down_20": [False, False, False, False],
            "breakout_participation_score": [0.0, 0.0, 0.0, 0.0],
            "fake_breakout_up_score": [0.0, 0.0, 0.0, 0.0],
            "fake_breakout_down_score": [0.0, 0.0, 0.0, 0.0],
            "delta_ratio": [-0.12, 0.12, -0.12, 0.12],
            "taker_buy_ratio": [0.44, 0.56, 0.44, 0.56],
            "participation_score": [1.05, 1.05, 1.05, 1.8],
            "bearish_cvd_divergence": [False, False, False, False],
            "bullish_cvd_divergence": [False, False, False, False],
            "buy_absorption_score": [0.0, 0.0, 0.0, 0.0],
            "sell_absorption_score": [0.01, 0.01, 0.01, 0.01],
            "atr_pct_rank_200": [0.5, 0.5, 0.5, 0.5],
            "atr_regime_bucket": ["normal", "normal", "normal", "normal"],
            "range_expansion_ratio": [1.0, 1.0, 1.0, 1.0],
            "rvol_20": [1.0, 1.0, 1.0, 1.8],
            "rvol_96": [1.0, 1.0, 1.0, 1.8],
            "rvol_bucket": ["normal", "normal", "normal", "surge"],
            "vwap_z_bucket": ["near", "near", "near", "near"],
        },
        index=idx,
    ).rename_axis("timestamp")


def test_refinement_variants_include_autopsy_short_quality_and_baselines():
    variants = build_refinement_variants(_feature_rows())

    assert "all" in variants
    assert "short_downtrend" in variants
    assert "short_downtrend_normal_rvol" in variants
    assert "autopsy_short_quality_v1" in variants
    assert variants["autopsy_short_quality_v1"].to_dict() == {
        pd.Timestamp("2026-01-01 00:00:00"): "SHORT"
    }


def test_refinement_variants_can_remove_range_and_surge():
    variants = build_refinement_variants(_feature_rows())

    assert len(variants["all"]) == 4
    assert len(variants["no_range"]) == 3
    assert len(variants["no_surge"]) == 3
    assert len(variants["normal_rvol_only"]) == 3
