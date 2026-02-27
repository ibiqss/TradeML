# -*- coding: utf-8 -*-
"""Strategy factory for selecting runtime strategy implementations."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from .base import BaseStrategy
from .indicator_combo import IndicatorComboStrategy

if TYPE_CHECKING:
    from live_trading.core.config import BotConfig

logger = logging.getLogger("LiveBotV2")


def build_strategy(name: str, config: "BotConfig") -> BaseStrategy:
    """Build strategy instance by configured name.

    Auto-detects strategy type from strategy_rules.json:
    - indicator_combo → IndicatorComboStrategy (default)
    - ml_rules / legacy → MLRulesStrategy
    """
    mode = str(name or "").strip().lower()
    if mode in {"indicator_combo", "combo"}:
        logger.info("Using IndicatorComboStrategy (explicit mode)")
        return IndicatorComboStrategy(config)

    # Delegate path lookup to StrategyRulesLoader (single source of truth)
    try:
        from live_trading.core.strategy_builder import StrategyRulesLoader

        loader = StrategyRulesLoader(config)
        for rules_path in loader._candidate_paths():
            if not rules_path.exists():
                continue
            with open(rules_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            strategy_type = str(data.get("strategy_type", "")).strip().lower()
            if strategy_type == "indicator_combo":
                logger.info(f"Using IndicatorComboStrategy ({rules_path.name})")
                return IndicatorComboStrategy(config)
    except Exception:
        pass

    # Default: IndicatorComboStrategy
    logger.info("Defaulting to IndicatorComboStrategy")
    return IndicatorComboStrategy(config)

