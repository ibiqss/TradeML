# -*- coding: utf-8 -*-
"""Tests for ML discovery modules: regime_detector, model_zoo, discovery_store."""

import json
import tempfile
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from ml.feature_engine import (
    generate_features,
    generate_target,
    generate_multi_targets,
    prepare_ohlcv,
)
from ml.regime_detector import RegimeDetector
from ml.discovery_store import DiscoveryStore, DiscoveryRecord
from ml.indicator_discoverer import IndicatorDiscoverer
from ml.indicator_discoverer import IndicatorCombo
import ml.indicator_discoverer as indicator_discoverer_module
from ml.indicator_signals import compute_combo_signals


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
        assert list(df.columns) == original_cols, (
            "generate_features should not mutate input"
        )

    def test_prepare_ohlcv_sorts_dedups_and_numeric(self):
        idx = pd.to_datetime(
            [
                "2026-01-01 00:15:00",
                "2026-01-01 00:00:00",
                "2026-01-01 00:15:00",
            ]
        )
        raw = pd.DataFrame(
            {
                "open": ["101", "100", "102"],
                "high": ["103", "102", "104"],
                "low": ["99", "98", "101"],
                "close": ["102", "101", "103"],
                "volume": ["10", "11", "12"],
            },
            index=idx,
        )
        out = prepare_ohlcv(raw)
        assert len(out) == 2
        assert out.index.is_monotonic_increasing
        assert out.iloc[-1]["close"] == 103.0

    def test_prepare_ohlcv_missing_columns_raises(self):
        raw = pd.DataFrame({"open": [1], "close": [1]})
        with pytest.raises(ValueError):
            prepare_ohlcv(raw)


class TestIndicatorSignals:
    def test_compute_combo_signals_accepts_extended_combo_keys(self):
        df = _make_ohlcv(400, trend="volatile")
        combo = {
            "trend": "ema",
            "momentum": "rsi",
            "volatility": "adx",
            "trend_period": 120,
            "momentum_period": 14,
            "momentum_threshold": 35.0,
            "volatility_threshold": 25.0,
            "use_volume": True,
            "volume_mult": 1.8,
            "entry_logic": "trend_pair_or",
            "trend_lookback": 2,
            "momentum_lookback": 4,
            "volatility_lookback": 4,
            "volume_lookback": 2,
            "cooldown_bars": 2,
        }
        sig = compute_combo_signals(df, combo)
        assert isinstance(sig, pd.Series)
        assert len(sig) == len(df)

    def test_relaxed_logic_produces_more_signals_than_strict(self):
        df = _make_ohlcv(600, trend="volatile")
        strict_combo = {
            "trend": "ema",
            "momentum": "rsi",
            "volatility": "adx",
            "trend_period": 120,
            "momentum_period": 14,
            "momentum_threshold": 35.0,
            "volatility_threshold": 25.0,
            "use_volume": True,
            "volume_mult": 1.8,
            "entry_logic": "all",
            "trend_lookback": 1,
            "momentum_lookback": 1,
            "volatility_lookback": 1,
            "volume_lookback": 1,
            "cooldown_bars": 6,
        }
        relaxed_combo = dict(strict_combo)
        relaxed_combo.update(
            {
                "entry_logic": "two_of_three",
                "momentum_lookback": 5,
                "volatility_lookback": 5,
                "volume_lookback": 3,
                "cooldown_bars": 0,
            }
        )

        strict_signals = compute_combo_signals(df, strict_combo)
        relaxed_signals = compute_combo_signals(df, relaxed_combo)

        strict_count = int(strict_signals.isin(["LONG", "SHORT"]).sum())
        relaxed_count = int(relaxed_signals.isin(["LONG", "SHORT"]).sum())
        assert relaxed_count >= strict_count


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


class TestIndicatorDiscovererGate:
    """Promotion gate unit tests for discovered strategies."""

    def test_gate_rejects_low_trade_count(self):
        discoverer = IndicatorDiscoverer(gate_min_trades=80)
        ok, reason = discoverer._passes_metric_gate(
            {
                "total_trades": 20,
                "sharpe_ratio": 2.0,
                "max_drawdown": 5.0,
                "profit_factor": 2.0,
            }
        )
        assert ok is False
        assert "trades" in reason

    def test_gate_accepts_strong_metrics(self):
        discoverer = IndicatorDiscoverer(
            gate_min_trades=50,
            gate_min_sharpe=1.0,
            gate_max_drawdown=12.0,
            gate_min_profit_factor=1.2,
        )
        ok, reason = discoverer._passes_metric_gate(
            {
                "total_trades": 120,
                "sharpe_ratio": 1.8,
                "max_drawdown": 8.0,
                "profit_factor": 1.6,
            }
        )
        assert ok is True
        assert reason == "pass"

    def test_scaled_min_trades_reduces_segment_thresholds(self):
        discoverer = IndicatorDiscoverer(
            gate_min_trades=90,
            gate_min_trades_ratio=0.75,
            gate_min_trades_floor=20,
        )

        win_req = discoverer._scaled_min_trades(
            segment_bars=3942,
            total_bars=21024,
            baseline_total_trades=205,
        )
        holdout_req = discoverer._scaled_min_trades(
            segment_bars=5256,
            total_bars=21024,
            baseline_total_trades=205,
        )

        assert win_req < discoverer.gate_min_trades
        assert holdout_req < discoverer.gate_min_trades
        assert holdout_req >= win_req

    def test_gate_reports_scaled_required_trades(self, monkeypatch):
        discoverer = IndicatorDiscoverer(
            gate_min_trades=90,
            gate_min_trades_ratio=0.75,
            gate_min_trades_floor=20,
            gate_min_sharpe=0.1,
            gate_max_drawdown=80.0,
            gate_min_profit_factor=0.5,
            gate_min_pass_rate=0.0,
            gate_min_regimes=1,
            gate_windows=2,
        )

        def _fake_backtest(*args, **kwargs):
            return {
                "total_trades": 40,
                "sharpe_ratio": 1.0,
                "max_drawdown": 10.0,
                "profit_factor": 1.3,
                "total_pnl_pct": 20.0,
            }

        monkeypatch.setattr(
            indicator_discoverer_module,
            "_run_backtest",
            _fake_backtest,
        )
        monkeypatch.setattr(
            discoverer,
            "_evaluate_sensitivity",
            lambda combo, df_ref: {"pass": True, "pass_rate": 1.0},
        )

        df = _make_ohlcv(700, trend="volatile")
        combo = IndicatorCombo.random(random.Random(11))
        gate = discoverer._evaluate_for_gate(combo, df, baseline_total_trades=205)

        assert gate["required_trades_mode"] == "scaled"
        assert gate["holdout"]["required_trades"] < discoverer.gate_min_trades
        assert all(
            int(w["required_trades"]) < discoverer.gate_min_trades
            for w in gate["windows"]
        )

    def test_gate_output_contains_regime_fields(self, monkeypatch):
        discoverer = IndicatorDiscoverer(
            gate_min_trades=10,
            gate_min_sharpe=0.1,
            gate_max_drawdown=50.0,
            gate_min_profit_factor=0.5,
            gate_min_pass_rate=0.0,
            gate_min_regimes=1,
            gate_windows=3,
            gate_min_sensitivity_pass_rate=0.0,
        )

        def _fake_backtest(*args, **kwargs):
            return {
                "total_trades": 20,
                "sharpe_ratio": 1.5,
                "max_drawdown": 8.0,
                "profit_factor": 1.4,
                "total_pnl_pct": 25.0,
            }

        monkeypatch.setattr(
            indicator_discoverer_module, "_run_backtest", _fake_backtest
        )

        df = _make_ohlcv(700, trend="volatile")
        combo = IndicatorCombo.random(random.Random(7))
        gate = discoverer._evaluate_for_gate(combo, df)

        assert "regime_summary" in gate
        assert "required_regimes" in gate
        assert "sensitivity" in gate
        assert "benchmark_pnl" in gate["holdout"]
        assert "regime" in gate["holdout"]

    def test_surrogate_select_returns_requested_count(self):
        discoverer = IndicatorDiscoverer(
            surrogate_explore_ratio=0.3,
            surrogate_novelty_weight=0.2,
        )

        class DummySurrogate:
            def __init__(self):
                feat_len = len(
                    indicator_discoverer_module._combo_to_features(
                        IndicatorCombo.random(random.Random(99))
                    )
                )
                self._X = [[0.0] * feat_len, [1.0] * feat_len]
                self._y = [0.1, 0.2]
                self.is_ready = True

            @property
            def sample_count(self):
                return len(self._y)

            def predict(self, combos):
                return np.linspace(-0.5, 0.5, len(combos))

        combos = [IndicatorCombo.random(random.Random(i)) for i in range(10)]
        selected = discoverer._surrogate_select(DummySurrogate(), combos, k=4)

        assert len(selected) == 4

    def test_load_resume_seed_combos_from_progress_latest(self, tmp_path):
        combo_payload = {
            "regime_target": "trending",
            "signal_trigger": "ema_ribbon",
            "signal_period": 14,
            "signal_fast_period": 8,
            "signal_slow_period": 34,
            "signal_mult": 3.0,
            "trailing_activation_atr": 2.0,
            "trailing_step_atr": 0.5,
            "hard_stop_loss_atr": 2.2,
            "tp_atr_mult": 2.6,
            "max_bars": 21,
            "cooldown_bars": 5,
        }
        progress_path = tmp_path / "latest.json"
        progress_path.write_text(
            json.dumps(
                {
                    "last_event": {
                        "best_ever": {"combo": combo_payload},
                        "best_generation": {"combo": combo_payload},
                    }
                }
            ),
            encoding="utf-8",
        )

        discoverer = IndicatorDiscoverer(resume_seed_path=str(progress_path))
        combos = discoverer._load_resume_seed_combos()

        assert len(combos) == 1
        assert combos[0].signal_trigger == "ema_ribbon"

    def test_load_resume_seed_combos_from_progress_jsonl_event(self, tmp_path):
        combo_payload = {
            "regime_target": "volatile",
            "signal_trigger": "supertrend",
            "signal_period": 10,
            "signal_fast_period": 9,
            "signal_slow_period": 34,
            "signal_mult": 2.5,
            "trailing_activation_atr": 3.0,
            "trailing_step_atr": 0.8,
            "hard_stop_loss_atr": 3.32,
            "tp_atr_mult": 2.91,
            "max_bars": 29,
            "cooldown_bars": 3,
        }
        progress_path = tmp_path / "run.jsonl"
        progress_path.write_text(
            json.dumps(
                {
                    "phase": "generation",
                    "best_ever": {"combo": combo_payload},
                    "best_generation": {"combo": combo_payload},
                }
            )
            + "\n",
            encoding="utf-8",
        )

        discoverer = IndicatorDiscoverer(resume_seed_path=str(progress_path))
        combos = discoverer._load_resume_seed_combos()

        assert len(combos) == 1
        assert combos[0].signal_trigger == "supertrend"

    def test_checkpoint_roundtrip_loads_state(self, tmp_path):
        checkpoint = tmp_path / "checkpoint.json"
        discoverer = IndicatorDiscoverer(
            checkpoint_path=str(checkpoint),
            auto_resume_checkpoint=True,
        )

        combo = IndicatorCombo.random(random.Random(12))
        best = indicator_discoverer_module.EvalResult(
            combo=combo,
            sharpe=1.7,
            win_rate=58.0,
            total_trades=120,
            total_pnl_pct=150.0,
            max_drawdown=18.0,
            profit_factor=1.6,
            composite_score=0.62,
        )

        surrogate = indicator_discoverer_module.SurrogateModel()
        surrogate._X = [indicator_discoverer_module._combo_to_features(combo)]
        surrogate._y = [0.62]

        discoverer._save_checkpoint(
            generation_completed=3,
            total_generations=30,
            population=[combo],
            best_ever=best,
            surrogate=surrogate,
            last_improve_gen=2,
        )

        state = discoverer._load_checkpoint_state()
        assert state is not None
        assert state["generation_completed"] == 3
        assert len(state["population"]) == 1
        assert state["best_ever"] is not None
        assert state["best_ever"].total_trades == 120
        assert len(state["surrogate_x"]) == 1

    def test_gate_respects_benchmark_requirement(self, monkeypatch):
        discoverer = IndicatorDiscoverer(
            gate_min_trades=1,
            gate_min_sharpe=0.0,
            gate_max_drawdown=99.0,
            gate_min_profit_factor=0.0,
            gate_min_pass_rate=0.0,
            gate_min_regimes=1,
            gate_windows=2,
            gate_min_sensitivity_pass_rate=0.0,
            gate_require_benchmark_outperformance=True,
        )

        def _flat_backtest(*args, **kwargs):
            return {
                "total_trades": 10,
                "sharpe_ratio": 0.5,
                "max_drawdown": 5.0,
                "profit_factor": 1.1,
                "total_pnl_pct": 0.0,
            }

        monkeypatch.setattr(
            indicator_discoverer_module, "_run_backtest", _flat_backtest
        )
        monkeypatch.setattr(
            discoverer,
            "_evaluate_sensitivity",
            lambda combo, df_ref: {"pass": True, "pass_rate": 1.0},
        )

        df = _make_ohlcv(700, trend="up")
        combo = IndicatorCombo.random(random.Random(8))
        gate = discoverer._evaluate_for_gate(combo, df)

        assert gate["promote"] is False
        assert gate["holdout"]["benchmark_ok"] is False
