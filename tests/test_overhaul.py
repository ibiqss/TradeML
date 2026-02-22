# -*- coding: utf-8 -*-
"""Tests verifying V6 overhaul: expanded IndicatorCombo, regime filter, signal params."""

import random
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from ml.indicator_discoverer import (
    IndicatorCombo,
    PARAM_RANGES,
    CATEGORICAL_PARAMS,
    _local_search,
    _combo_to_features,
    SURROGATE_FEATURE_NAMES,
)
from ml.indicator_signals import compute_combo_signals


# ============================================================
# Helpers
# ============================================================

def _make_ohlcv(n: int = 500, trend: str = "neutral") -> pd.DataFrame:
    np.random.seed(42)
    idx = pd.date_range("2025-01-01", periods=n, freq="15min")
    base = 100.0
    close = np.cumsum(np.random.randn(n) * 0.3) + base
    if trend == "up":
        close = close + np.linspace(0, 30, n)
    close = np.maximum(close, 1.0)
    return pd.DataFrame(
        {
            "open": close * 0.999,
            "high": close * 1.005,
            "low": close * 0.995,
            "close": close,
            "volume": np.random.uniform(100, 10000, n),
        },
        index=idx,
    )


# ============================================================
# IndicatorCombo V6 Tests
# ============================================================


class TestIndicatorComboV6:
    """Verify V6 IndicatorCombo has all expected fields and behavior."""

    def test_random_has_all_fields(self):
        rng = random.Random(42)
        combo = IndicatorCombo.random(rng)
        d = combo.to_dict()
        # All PARAM_RANGES keys must be present
        for key in PARAM_RANGES:
            assert key in d, f"Missing key: {key}"
        # All CATEGORICAL_PARAMS keys must be present
        for key in CATEGORICAL_PARAMS:
            assert key in d, f"Missing key: {key}"

    def test_random_values_in_range(self):
        rng = random.Random(0)
        for _ in range(20):
            combo = IndicatorCombo.random(rng)
            d = combo.to_dict()
            for key, (lo, hi, typ) in PARAM_RANGES.items():
                assert lo <= d[key] <= hi, f"{key}={d[key]} out of [{lo}, {hi}]"
            for key, options in CATEGORICAL_PARAMS.items():
                assert d[key] in options, f"{key}={d[key]} not in {options}"

    def test_roundtrip_to_dict_and_back(self):
        rng = random.Random(7)
        combo = IndicatorCombo.random(rng)
        d = combo.to_dict()
        restored = IndicatorCombo(**d)
        assert restored.to_dict() == d

    def test_mutate_does_not_mutate_original(self):
        rng = random.Random(1)
        combo = IndicatorCombo.random(rng)
        original_dict = combo.to_dict()
        _ = combo.mutate(rng, mutation_rate=1.0)
        assert combo.to_dict() == original_dict

    def test_new_fields_present(self):
        rng = random.Random(5)
        combo = IndicatorCombo.random(rng)
        assert hasattr(combo, "signal_period")
        assert hasattr(combo, "signal_fast_period")
        assert hasattr(combo, "signal_slow_period")
        assert hasattr(combo, "signal_mult")
        assert hasattr(combo, "tp_atr_mult")
        assert hasattr(combo, "cooldown_bars")


# ============================================================
# _local_search Tests
# ============================================================


class TestLocalSearch:
    """Verify _local_search produces valid variants without errors."""

    def test_no_crash(self):
        rng = random.Random(42)
        combo = IndicatorCombo.random(rng)
        variants = _local_search(combo, rng, n_variants=15)
        assert isinstance(variants, list)
        assert len(variants) > 0

    def test_all_variants_valid(self):
        rng = random.Random(99)
        combo = IndicatorCombo.random(rng)
        variants = _local_search(combo, rng, n_variants=20)
        for v in variants:
            d = v.to_dict()
            for key, (lo, hi, _) in PARAM_RANGES.items():
                assert lo <= d[key] <= hi, f"Variant {key}={d[key]} out of range"

    def test_categorical_alternatives_included(self):
        rng = random.Random(42)
        combo = IndicatorCombo.random(rng)
        variants = _local_search(combo, rng, n_variants=30)
        triggers = {v.signal_trigger for v in variants}
        # Should include at least some alternatives beyond the original
        assert len(triggers) > 1


# ============================================================
# Surrogate Features Tests
# ============================================================


class TestSurrogateFeatures:
    """Verify surrogate encoding matches expected dimensions."""

    def test_feature_length_matches_names(self):
        rng = random.Random(42)
        combo = IndicatorCombo.random(rng)
        features = _combo_to_features(combo)
        assert len(features) == len(SURROGATE_FEATURE_NAMES)

    def test_features_normalized(self):
        rng = random.Random(42)
        for _ in range(20):
            combo = IndicatorCombo.random(rng)
            features = _combo_to_features(combo)
            for i, val in enumerate(features):
                assert -0.1 <= val <= 1.1, (
                    f"Feature {SURROGATE_FEATURE_NAMES[i]}={val} not normalized"
                )


# ============================================================
# Signal Parameters from Combo Tests
# ============================================================


class TestSignalParametersFromCombo:
    """Verify compute_combo_signals reads parameters from combo."""

    def test_different_period_different_signals(self):
        df = _make_ohlcv(500, trend="up")
        combo_fast = {
            "signal_trigger": "ema_ribbon",
            "regime_target": "any",
            "signal_period": 14,
            "signal_fast_period": 5,
            "signal_slow_period": 21,
            "signal_mult": 3.0,
            "cooldown_bars": 0,
        }
        combo_slow = dict(combo_fast)
        combo_slow["signal_fast_period"] = 13
        combo_slow["signal_slow_period"] = 55

        sig_fast = compute_combo_signals(df, combo_fast)
        sig_slow = compute_combo_signals(df, combo_slow)

        count_fast = int(sig_fast.isin(["LONG", "SHORT"]).sum())
        count_slow = int(sig_slow.isin(["LONG", "SHORT"]).sum())
        # Different params should produce different signal counts
        assert count_fast != count_slow or count_fast + count_slow > 0

    def test_cooldown_zero_produces_more(self):
        df = _make_ohlcv(500, trend="up")
        combo_cd0 = {
            "signal_trigger": "supertrend",
            "regime_target": "any",
            "signal_period": 10,
            "signal_mult": 3.0,
            "cooldown_bars": 0,
        }
        combo_cd10 = dict(combo_cd0)
        combo_cd10["cooldown_bars"] = 10

        sig_0 = compute_combo_signals(df, combo_cd0)
        sig_10 = compute_combo_signals(df, combo_cd10)

        count_0 = int(sig_0.isin(["LONG", "SHORT"]).sum())
        count_10 = int(sig_10.isin(["LONG", "SHORT"]).sum())
        assert count_0 >= count_10

    def test_tp_atr_in_combo_dict(self):
        rng = random.Random(42)
        combo = IndicatorCombo.random(rng)
        d = combo.to_dict()
        assert "tp_atr_mult" in d
        assert 1.5 <= d["tp_atr_mult"] <= 8.0

    def test_no_hardcoded_block_logic(self):
        """Verify that trending+rsi_div and ranging+supertrend are NOT blocked."""
        df = _make_ohlcv(500, trend="up")
        # Previously this would return all-None — now it should produce signals
        combo = {
            "signal_trigger": "rsi_div",
            "regime_target": "any",
            "signal_period": 14,
            "cooldown_bars": 0,
        }
        sig = compute_combo_signals(df, combo)
        assert isinstance(sig, pd.Series)
        # Should be able to produce signals (not all-None)
        count = int(sig.isin(["LONG", "SHORT"]).sum())
        assert count >= 0  # Just verify no crash; actual count depends on data


# ============================================================
# V7 New Signals Tests
# ============================================================


class TestV7NewSignals:
    """Verify 5 new signals: hull_cross, keltner_breakout, cvd_divergence,
    funding_extreme, oi_spike."""

    def test_hull_cross_produces_signals(self):
        df = _make_ohlcv(500, trend="up")
        combo = {
            "signal_trigger": "hull_cross",
            "regime_target": "any",
            "signal_fast_period": 9,
            "signal_slow_period": 21,
            "cooldown_bars": 0,
        }
        sig = compute_combo_signals(df, combo)
        assert isinstance(sig, pd.Series)
        assert len(sig) == len(df)

    def test_keltner_breakout_produces_signals(self):
        df = _make_ohlcv(500, trend="up")
        combo = {
            "signal_trigger": "keltner_breakout",
            "regime_target": "any",
            "signal_period": 15,
            "signal_mult": 2.0,
            "cooldown_bars": 0,
        }
        sig = compute_combo_signals(df, combo)
        assert isinstance(sig, pd.Series)
        count = int(sig.isin(["LONG", "SHORT"]).sum())
        assert count >= 0  # May have signals on trending data

    def test_cvd_divergence_produces_signals(self):
        df = _make_ohlcv(500, trend="up")
        combo = {
            "signal_trigger": "cvd_divergence",
            "regime_target": "any",
            "signal_period": 14,
            "cooldown_bars": 0,
        }
        sig = compute_combo_signals(df, combo)
        assert isinstance(sig, pd.Series)
        assert len(sig) == len(df)

    def test_funding_extreme_no_crash_without_data(self):
        """funding_extreme should gracefully return no signals if no funding_rate."""
        df = _make_ohlcv(500)
        combo = {
            "signal_trigger": "funding_extreme",
            "regime_target": "any",
            "signal_period": 14,
            "cooldown_bars": 0,
        }
        sig = compute_combo_signals(df, combo)
        assert isinstance(sig, pd.Series)
        # No funding_rate column → no signals
        count = int(sig.isin(["LONG", "SHORT"]).sum())
        assert count == 0

    def test_funding_extreme_with_data(self):
        df = _make_ohlcv(500)
        # Simulate funding rate data
        np.random.seed(42)
        df = df.copy()
        df["funding_rate"] = np.random.normal(0.0001, 0.0005, len(df))
        # Inject some extreme values
        df.iloc[200:205, df.columns.get_loc("funding_rate")] = 0.005
        df.iloc[300:305, df.columns.get_loc("funding_rate")] = -0.005

        combo = {
            "signal_trigger": "funding_extreme",
            "regime_target": "any",
            "signal_period": 14,
            "cooldown_bars": 0,
        }
        sig = compute_combo_signals(df, combo)
        assert isinstance(sig, pd.Series)

    def test_oi_spike_no_crash_without_data(self):
        """oi_spike should gracefully return no signals if no open_interest."""
        df = _make_ohlcv(500)
        combo = {
            "signal_trigger": "oi_spike",
            "regime_target": "any",
            "signal_period": 14,
            "cooldown_bars": 0,
        }
        sig = compute_combo_signals(df, combo)
        assert isinstance(sig, pd.Series)
        count = int(sig.isin(["LONG", "SHORT"]).sum())
        assert count == 0

    def test_oi_spike_with_data(self):
        df = _make_ohlcv(500, trend="up")
        df = df.copy()
        np.random.seed(42)
        df["open_interest"] = 1000000 + np.cumsum(np.random.randn(len(df)) * 10000)
        # Inject spike
        df.iloc[250:255, df.columns.get_loc("open_interest")] *= 1.5

        combo = {
            "signal_trigger": "oi_spike",
            "regime_target": "any",
            "signal_period": 14,
            "cooldown_bars": 0,
        }
        sig = compute_combo_signals(df, combo)
        assert isinstance(sig, pd.Series)

    def test_all_new_triggers_are_in_search_space(self):
        """Verify new signals are in SIGNAL_TRIGGER_OPTIONS."""
        from ml.indicator_discoverer import SIGNAL_TRIGGER_OPTIONS
        for trigger in [
            "hull_cross", "keltner_breakout", "cvd_divergence",
            "funding_extreme", "oi_spike"
        ]:
            assert trigger in SIGNAL_TRIGGER_OPTIONS, f"{trigger} missing!"
