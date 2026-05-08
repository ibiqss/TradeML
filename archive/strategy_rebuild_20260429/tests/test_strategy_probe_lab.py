# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import analysis.strategy_probe_lab as lab  # noqa: E402


def _features(n: int = 80) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    close = np.linspace(100.0, 110.0, n)
    out = pd.DataFrame(
        {
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(n, 100.0),
            "volatility_bucket": "extreme",
            "atr_regime_bucket": "extreme",
            "market_type": "trend_up",
            "atr_pct_rank_200": np.full(n, 0.80),
            "range_expansion_ratio": np.full(n, 1.50),
            "rvol_20": np.full(n, 1.50),
            "near_liquidity_level": True,
            "mtf_trend_alignment": "bullish",
            "hurst_regime": "trend",
            "corr_btc_96": np.full(n, 0.60),
            "sol_vs_btc_rs_96": np.full(n, -0.01),
            "atr_14": np.full(n, 1.0),
        },
        index=idx,
    )
    return out


def test_compression_mask_detects_squeeze_and_low_range_state():
    features = _features(5)
    features["market_type"] = ["range", "squeeze", "range", "range", "range"]
    features.loc[features.index[2], ["atr_pct_rank_200", "range_expansion_ratio", "rvol_20"]] = [0.10, 0.80, 0.70]

    mask = lab._compression_mask(features)

    assert mask.iloc[0] is False or bool(mask.iloc[0]) is False
    assert bool(mask.iloc[1]) is True
    assert bool(mask.iloc[2]) is True


def test_probe_variant_never_increases_signal_count_and_compression_vetoes():
    features = _features(20)
    signals = pd.Series(np.nan, index=features.index, dtype=object)
    signals.iloc[[5, 10, 15]] = "LONG"
    features.loc[features.index[10], "market_type"] = "squeeze"

    prev = signals
    for variant in lab.PROBE_VARIANTS:
        gated = lab.apply_probe_variant(signals, features, variant)
        assert gated.notna().sum() <= prev.notna().sum() if variant != "S0_beta_raw" else True
        prev = gated
    assert pd.isna(lab.apply_probe_variant(signals, features, "S2_extreme_no_compression").iloc[10])


def test_liquidity_confirmation_accepts_near_level_or_recent_sweep(monkeypatch):
    features = _features(20)
    base = pd.Series(np.nan, index=features.index, dtype=object)
    base.iloc[10] = "LONG"
    features["near_liquidity_level"] = False
    sweep = pd.Series(np.nan, index=features.index, dtype=object)
    sweep.iloc[8] = "LONG"

    monkeypatch.setattr(lab, "detect_liquidity_sweep_reclaim", lambda *args, **kwargs: sweep)
    mask = lab._liquidity_confirmation_mask(features, base)

    assert bool(mask.iloc[10]) is True


def test_mtf_alignment_is_side_aware():
    features = _features(4)
    features["mtf_trend_alignment"] = ["bullish", "bearish", "bearish", "bullish"]
    signals = pd.Series(["LONG", "LONG", "SHORT", "SHORT"], index=features.index, dtype=object)

    mask = lab._mtf_alignment_mask(features, signals)

    assert mask.tolist() == [True, False, True, False]


def test_collect_probe_signals_builds_expected_variants(monkeypatch):
    df = _features(60)[["open", "high", "low", "close", "volume"]].copy()
    features = _features(60)
    base = pd.Series(np.nan, index=features.index, dtype=object)
    base.iloc[[10, 20, 30]] = "LONG"

    monkeypatch.setattr(lab, "load_historical_ohlcv", lambda *args, **kwargs: df)
    monkeypatch.setattr(lab, "build_probe_frame", lambda *args, **kwargs: features)
    monkeypatch.setattr(lab, "detect_btc_beta_reaction", lambda *args, **kwargs: base)

    out = lab.collect_probe_signals("SOL", "data/historical")

    assert set(out["variants"]) == set(lab.PROBE_VARIANTS)
    assert out["variants"]["S0_beta_raw"].notna().sum() == 3


def test_build_report_is_research_only(monkeypatch):
    df = _features(100)[["open", "high", "low", "close", "volume"]].copy()
    features = _features(100)
    signals = pd.Series(np.nan, index=features.index, dtype=object)
    signals.iloc[[10, 20, 30, 40, 50]] = "LONG"
    variants = {variant: signals for variant in lab.PROBE_VARIANTS}

    monkeypatch.setattr(lab, "collect_probe_signals", lambda *args, **kwargs: {"df": df, "features": features, "base_signals": signals, "variants": variants})
    monkeypatch.setattr(
        lab,
        "evaluate_probe_variants",
        lambda *args, **kwargs: [
            {
                "variant": "S0_beta_raw",
                "signals": {"total": 5, "long": 5, "short": 0},
                "signal_reduction_from_previous": 0.0,
                "full": {"expectancy_r": 0.1, "stress_expectancy_r": 0.05, "profit_factor": 1.2},
                "walk_forward": {},
                "monte_carlo": {},
                "path_quality": {},
                "statistical_significance": {},
                "decision": "RESEARCH_MORE",
            }
        ],
    )

    report = lab.build_report("SOL", "data/historical", mc_sims=5, p_sims=5)

    assert report["schema_version"] == "strategy_probe_lab_v1"
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["probe_contract"]["candidate_file"] is False
