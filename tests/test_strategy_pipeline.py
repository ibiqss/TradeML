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
