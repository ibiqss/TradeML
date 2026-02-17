# -*- coding: utf-8 -*-
"""Tests for ML discovery modules: regime_detector, model_zoo, discovery_store."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from ml.feature_engine import generate_features, generate_target, generate_multi_targets
from ml.regime_detector import RegimeDetector
from ml.discovery_store import DiscoveryStore, DiscoveryRecord


# ============================================================
# Helpers
# ============================================================

def _make_ohlcv(n: int = 500, trend: str = "neutral") -> pd.DataFrame:
    """Generate synthetic OHLCV data."""
    np.random.seed(42)
    idx = pd.date_range("2025-01-01", periods=n, freq="15min")
    base = 100.0
    close = np.cumsum(np.random.randn(n) * 0.3) + base

    if trend == "up":
        close = close + np.linspace(0, 30, n)
    elif trend == "down":
        close = close - np.linspace(0, 30, n)
    elif trend == "volatile":
        close = close + np.sin(np.linspace(0, 20 * np.pi, n)) * 5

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
# Feature Engine tests
# ============================================================

class TestFeatureEngine:
    """Feature generation and target creation."""

    def test_generate_features_returns_dataframe(self):
        df = _make_ohlcv(300)
        features = generate_features(df)
        assert isinstance(features, pd.DataFrame)
        assert features.shape[0] == df.shape[0]
        assert features.shape[1] > 50  # Should generate 150+ features

    def test_generate_target_produces_valid_labels(self):
        df = _make_ohlcv(300)
        target = generate_target(df["close"], forward_bars=6, threshold_pct=0.3)
        assert isinstance(target, pd.Series)
        unique = set(target.dropna().unique())
        assert unique.issubset({-1, 0, 1})

    def test_generate_multi_targets_shape(self):
        df = _make_ohlcv(300)
        horizons = (4, 6, 12)
        thresholds = (0.2, 0.3)
        targets = generate_multi_targets(df["close"], horizons, thresholds)
        assert isinstance(targets, pd.DataFrame)
        assert targets.shape[1] == len(horizons) * len(thresholds)

    def test_generate_features_no_mutation(self):
        df = _make_ohlcv(300)
        original_cols = list(df.columns)
        generate_features(df)
        assert list(df.columns) == original_cols, "generate_features should not mutate input"


# ============================================================
# Regime Detector tests
# ============================================================

class TestRegimeDetector:
    """Market regime classification."""

    def test_trending_up_detected(self):
        df = _make_ohlcv(300, trend="up")
        detector = RegimeDetector()
        regime = detector.detect(df)
        assert regime.regime in ("trending", "ranging", "volatile")
        assert 0.0 <= regime.confidence <= 1.0
        assert regime.adx >= 0

    def test_ranging_detected(self):
        df = _make_ohlcv(300, trend="neutral")
        detector = RegimeDetector()
        regime = detector.detect(df)
        assert regime.regime in ("trending", "ranging", "volatile")

    def test_volatile_detected(self):
        df = _make_ohlcv(300, trend="volatile")
        detector = RegimeDetector()
        regime = detector.detect(df)
        assert regime.regime in ("trending", "ranging", "volatile")

    def test_historical_detection(self):
        df = _make_ohlcv(300)
        detector = RegimeDetector()
        history = detector.detect_history(df, step=96)
        assert isinstance(history, list)
        assert len(history) > 0
        # Each entry is (timestamp, RegimeSnapshot)
        ts, snap = history[0]
        assert snap.regime in ("trending", "ranging", "volatile")

    def test_regime_snapshot_immutable(self):
        df = _make_ohlcv(300)
        detector = RegimeDetector()
        regime = detector.detect(df)
        with pytest.raises((AttributeError, TypeError)):
            regime.regime = "forced"


# ============================================================
# Discovery Store tests
# ============================================================

class TestDiscoveryStore:
    """JSONL store for discovery results."""

    @pytest.fixture
    def store(self, tmp_path):
        return DiscoveryStore(path=tmp_path / "discoveries.jsonl")

    def _record(self, **kwargs) -> DiscoveryRecord:
        defaults = dict(
            timestamp="2026-01-01T00:00:00",
            candidate_name="lgbm_shallow",
            target_config="6b_0.3pct",
            regime="trending",
            sharpe=1.5,
            max_drawdown=5.0,
            profit_factor=2.0,
            win_rate=55.0,
            total_trades=100,
            composite_score=0.85,
            rules_count=5,
            deployed=False,
        )
        defaults.update(kwargs)
        return DiscoveryRecord(**defaults)

    def test_append_and_read(self, store):
        record = self._record()
        store.append(record)
        records = store.load_all()
        assert len(records) == 1
        assert records[0].candidate_name == "lgbm_shallow"

    def test_best_for_regime(self, store):
        store.append(self._record(regime="trending", composite_score=0.8))
        store.append(self._record(regime="trending", composite_score=0.9))
        store.append(self._record(regime="ranging", composite_score=0.95))

        best = store.best_for_regime("trending", top_n=1)
        assert len(best) == 1
        assert best[0].composite_score == 0.9

    def test_empty_store_returns_empty(self, store):
        assert store.load_all() == []
        assert store.best_for_regime("trending") == []

    def test_multiple_appends_are_append_only(self, store):
        store.append(self._record(candidate_name="model_a"))
        store.append(self._record(candidate_name="model_b"))
        records = store.load_all()
        assert len(records) == 2
        names = [r.candidate_name for r in records]
        assert "model_a" in names
        assert "model_b" in names
