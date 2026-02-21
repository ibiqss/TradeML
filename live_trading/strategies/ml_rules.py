# -*- coding: utf-8 -*-
"""ML-discovered rule strategy (legacy). Prefer IndicatorComboStrategy."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional, TYPE_CHECKING

import numpy as np
import pandas as pd

from ml.feature_engine import generate_features
from strategy.indicators import calc_atr

from .base import BaseStrategy, StrategyDecision

if TYPE_CHECKING:
    from live_trading.core.config import BotConfig

logger = logging.getLogger("LiveBotV2")


class MLRulesStrategy(BaseStrategy):
    """Evaluate pre-discovered rules from analysis/strategy_rules.json."""

    name = "ml_rules"

    def __init__(self, config: "BotConfig"):
        self.config = config
        self._rules_cache: Optional[dict] = None
        self._rules_path = self._resolve_rules_path()
        self._rules_mtime: Optional[float] = None
        self._missing_warned = False

    def _resolve_rules_path(self) -> Path:
        configured = str(self.config.strategy_rules_path).strip()
        candidate = Path(configured)
        if candidate.is_absolute():
            path = candidate
        else:
            project_root = Path(__file__).resolve().parent.parent.parent
            path = project_root / configured

        if bool(getattr(self.config, "strategy_require_active", False)):
            if path.name != "strategy_active.json":
                path = path.with_name("strategy_active.json")
        return path

    def _load_rules(self) -> Optional[dict]:
        if not self._rules_path.exists():
            if not self._missing_warned:
                logger.warning(f"ML rules file not found: {self._rules_path}")
                self._missing_warned = True
            return None

        try:
            mtime = float(self._rules_path.stat().st_mtime)
        except Exception:
            mtime = None

        if (
            self._rules_cache is not None
            and self._rules_mtime is not None
            and mtime is not None
            and abs(mtime - self._rules_mtime) < 1e-9
        ):
            return self._rules_cache

        try:
            with open(self._rules_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return None
            self._rules_cache = data
            self._rules_mtime = mtime
            self._missing_warned = False
            return self._rules_cache
        except Exception as e:
            logger.warning(f"Failed to load ML rules: {e}")
            return None

    @staticmethod
    def _evaluate_rule(feature_value: float, op: str, threshold: float) -> bool:
        """Evaluate a single rule condition."""
        if np.isnan(feature_value):
            return False
        if op == ">":
            return feature_value > threshold
        elif op == "<":
            return feature_value < threshold
        elif op == ">=":
            return feature_value >= threshold
        elif op == "<=":
            return feature_value <= threshold
        return False

    @staticmethod
    def _count_matches(feature_row: dict, rules: list[dict]) -> int:
        count = 0
        for rule in rules:
            feat = rule.get("feature")
            op = rule.get("op", ">")
            threshold = rule.get("value", 0.0)
            if feat not in feature_row:
                continue
            val = feature_row[feat]
            if MLRulesStrategy._evaluate_rule(float(val), op, float(threshold)):
                count += 1
        return count

    def analyze(self, df: pd.DataFrame) -> Optional[StrategyDecision]:
        if df is None or len(df) < 150:
            return None

        rules = self._load_rules()
        if not rules:
            return None

        long_rules = rules.get("long_rules", [])
        short_rules = rules.get("short_rules", [])
        min_match = int(rules.get("min_rules_match", 3))

        if not long_rules or not short_rules:
            return None

        try:
            features = generate_features(df)
            features = features.ffill().fillna(0)
            row = features.iloc[-2]
            feature_row = row.to_dict()
        except Exception as e:
            logger.debug(f"ML feature generation skipped: {e}")
            return None

        long_matches = self._count_matches(feature_row, long_rules)
        short_matches = self._count_matches(feature_row, short_rules)
        matched = max(long_matches, short_matches)

        if long_matches >= min_match and long_matches > short_matches:
            signal = "LONG"
        elif short_matches >= min_match and short_matches > long_matches:
            signal = "SHORT"
        elif long_matches >= min_match and short_matches < min_match:
            signal = "LONG"
        elif short_matches >= min_match and long_matches < min_match:
            signal = "SHORT"
        else:
            return None

        confidence = min(1.0, matched / max(min_match, 1))
        if confidence < self.config.ml_min_confidence:
            return None

        atr = float(calc_atr(df["high"], df["low"], df["close"], 14).iloc[-2])
        if atr <= 0:
            return None

        return StrategyDecision(
            signal=signal,
            atr=atr,
            confidence=confidence,
            reason="ML_RULES",
            metadata={
                "long_matches": long_matches,
                "short_matches": short_matches,
                "required": min_match,
            },
        )
