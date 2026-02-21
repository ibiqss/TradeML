# -*- coding: utf-8 -*-
"""Tests for strategy routing and shadow-mode behavior."""

import json
import os
import time
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from live_trading.core.config import BotConfig
from live_trading.core.models import Signal
from live_trading.core.signal_engine import SignalEngine
from live_trading.core.strategy_builder import StrategyRulesLoader
from live_trading.strategies.base import StrategyDecision
from live_trading.strategies.factory import build_strategy
from live_trading.strategies.indicator_combo import IndicatorComboStrategy
from live_trading.strategies.ml_rules import MLRulesStrategy


def _dummy_df(rows: int = 220) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=rows, freq="15min")
    return pd.DataFrame(
        {
            "open": [100.0] * rows,
            "high": [101.0] * rows,
            "low": [99.0] * rows,
            "close": [100.5] * rows,
            "volume": [10.0] * rows,
        },
        index=idx,
    )


def test_factory_builds_indicator_combo_strategy():
    """Factory should return IndicatorComboStrategy by default."""
    config = BotConfig(strategy_mode="indicator_combo")
    strategy = build_strategy("indicator_combo", config)
    assert strategy.name == "indicator_combo"
    assert isinstance(strategy, IndicatorComboStrategy)


def test_factory_builds_ml_rules_when_explicit_mode():
    config = BotConfig(strategy_mode="ml_rules")
    strategy = build_strategy("ml_rules", config)
    assert strategy.name == "ml_rules"
    assert isinstance(strategy, MLRulesStrategy)


def test_signal_engine_uses_primary_strategy_and_records_shadow():
    config = BotConfig(
        strategy_mode="ml_rules", ml_shadow_mode=True, ml_shadow_strategy="ml_rules"
    )
    engine = SignalEngine(config)

    primary = MagicMock()
    primary.name = "ml_rules"
    primary.analyze.return_value = StrategyDecision(
        signal="LONG", atr=1.0, confidence=0.92, reason="PRIMARY"
    )
    shadow = MagicMock()
    shadow.name = "ml_rules"
    shadow.analyze.return_value = StrategyDecision(
        signal="LONG", atr=1.2, confidence=0.61, reason="SHADOW"
    )

    engine.primary_strategy = primary
    engine.shadow_strategy = shadow

    setup = engine.analyze(_dummy_df())
    assert setup is not None
    assert setup.signal == Signal.LONG
    assert setup.confidence == 0.92
    assert engine.shadow_stats["samples"] == 1
    assert engine.shadow_stats["agreements"] == 1


def test_signal_engine_shadow_only_does_not_open_trade():
    config = BotConfig(
        strategy_mode="ml_rules", ml_shadow_mode=True, ml_shadow_strategy="ml_rules"
    )
    engine = SignalEngine(config)

    primary = MagicMock()
    primary.name = "ml_rules"
    primary.analyze.return_value = None
    shadow = MagicMock()
    shadow.name = "ml_rules"
    shadow.analyze.return_value = StrategyDecision(
        signal="SHORT", atr=1.1, confidence=0.77, reason="SHADOW"
    )

    engine.primary_strategy = primary
    engine.shadow_strategy = shadow

    setup = engine.analyze(_dummy_df())
    assert setup is None
    assert engine.shadow_stats["samples"] == 1
    assert engine.shadow_stats["shadow_only"] == 1


def test_signal_engine_invalid_signal_does_not_default_to_short():
    config = BotConfig(strategy_mode="indicator_combo", ml_shadow_mode=False)
    engine = SignalEngine(config)

    primary = MagicMock()
    primary.name = "indicator_combo"
    primary.analyze.return_value = StrategyDecision(
        signal="HOLD", atr=1.0, confidence=0.99, reason="INVALID"
    )
    engine.primary_strategy = primary

    setup = engine.analyze(_dummy_df())
    assert setup is None


def test_ml_rules_strategy_hot_reloads_file(tmp_path):
    rules_path = tmp_path / "strategy_rules.json"

    def _write_rules(long_feature: str, short_feature: str):
        payload = {
            "long_rules": [{"feature": long_feature, "op": ">", "value": -1.0}],
            "short_rules": [{"feature": short_feature, "op": "<", "value": 1.0}],
            "min_rules_match": 1,
        }
        rules_path.write_text(json.dumps(payload), encoding="utf-8")
        now = time.time() + 2.0
        os.utime(rules_path, (now, now))

    _write_rules("return_1", "missing_feature")
    config = BotConfig(
        strategy_mode="ml_rules",
        strategy_rules_path=str(rules_path),
        strategy_require_active=False,
        ml_min_confidence=0.0,
    )
    strategy = MLRulesStrategy(config)

    first = strategy.analyze(_dummy_df())
    assert first is not None
    assert first.signal == "LONG"

    _write_rules("missing_feature", "return_1")
    second = strategy.analyze(_dummy_df())
    assert second is not None
    assert second.signal == "SHORT"


def test_rules_loader_accepts_indicator_combo_schema(tmp_path):
    payload = {
        "strategy_type": "indicator_combo",
        "combo": {
            "trend": "ema",
            "momentum": "rsi",
            "volatility": "wae",
            "trend_period": 200,
            "momentum_period": 14,
            "momentum_threshold": 35.0,
            "volatility_threshold": 25.0,
            "use_volume": True,
            "volume_mult": 1.5,
            "sl_atr_mult": 2.0,
            "tp_atr_mult": 2.5,
            "max_bars": 21,
        },
        "meta": {"pipeline": "indicator_discoverer"},
    }
    rules_path = tmp_path / "strategy_active.json"
    rules_path.write_text(json.dumps(payload), encoding="utf-8")

    config = BotConfig(strategy_rules_path=str(rules_path))
    loader = StrategyRulesLoader(config)
    rules = loader.load()
    status = loader.get_status()

    assert rules is not None
    assert status["loaded"] is True
    assert status["strategy_type"] == "indicator_combo"


def test_rules_loader_active_policy_skips_candidate_when_active_missing(tmp_path):
    payload = {
        "strategy_type": "indicator_combo",
        "combo": {
            "trend": "ema",
            "momentum": "rsi",
            "volatility": "wae",
            "trend_period": 120,
            "momentum_period": 14,
            "momentum_threshold": 35.0,
            "volatility_threshold": 22.0,
            "use_volume": False,
            "volume_mult": 1.3,
            "sl_atr_mult": 2.0,
            "tp_atr_mult": 2.1,
            "max_bars": 21,
        },
    }
    candidate_path = tmp_path / "strategy_candidate.json"
    candidate_path.write_text(json.dumps(payload), encoding="utf-8")

    config = BotConfig(
        strategy_rules_path=str(candidate_path), strategy_require_active=True
    )
    loader = StrategyRulesLoader(config)
    rules = loader.load()
    status = loader.get_status()

    assert rules is None
    assert status["loaded"] is False
    assert status["active_required"] is True


def test_rules_loader_can_read_candidate_when_active_policy_disabled(tmp_path):
    payload = {
        "strategy_type": "indicator_combo",
        "combo": {
            "trend": "ema",
            "momentum": "rsi",
            "volatility": "wae",
            "trend_period": 120,
            "momentum_period": 14,
            "momentum_threshold": 35.0,
            "volatility_threshold": 22.0,
            "use_volume": False,
            "volume_mult": 1.3,
            "sl_atr_mult": 2.0,
            "tp_atr_mult": 2.1,
            "max_bars": 21,
        },
    }
    candidate_path = tmp_path / "strategy_candidate.json"
    candidate_path.write_text(json.dumps(payload), encoding="utf-8")

    config = BotConfig(
        strategy_rules_path=str(candidate_path),
        strategy_require_active=False,
    )
    loader = StrategyRulesLoader(config)
    rules = loader.load()

    assert rules is not None


def test_indicator_combo_strategy_respects_active_policy_path(tmp_path):
    candidate_path = tmp_path / "strategy_candidate.json"
    config = BotConfig(
        strategy_mode="indicator_combo",
        strategy_rules_path=str(candidate_path),
        strategy_require_active=True,
    )
    strategy = IndicatorComboStrategy(config)
    assert strategy._combo_path.name == "strategy_active.json"


def test_ml_rules_strategy_respects_active_policy_path(tmp_path):
    candidate_path = tmp_path / "strategy_candidate.json"
    config = BotConfig(
        strategy_mode="ml_rules",
        strategy_rules_path=str(candidate_path),
        strategy_require_active=True,
    )
    strategy = MLRulesStrategy(config)
    assert strategy._rules_path.name == "strategy_active.json"
