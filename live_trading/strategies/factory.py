# -*- coding: utf-8 -*-
"""Strategy factory for selecting runtime strategy implementations."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from .base import BaseStrategy
from .indicator_combo import IndicatorComboStrategy
from .ml_rules import MLRulesStrategy

if TYPE_CHECKING:
    from live_trading.core.config import BotConfig

logger = logging.getLogger("LiveBotV2")


def build_strategy(name: str, config: "BotConfig") -> BaseStrategy:
    """Build strategy instance by configured name.

    Auto-detects strategy type from strategy_rules.json:
    - indicator_combo → IndicatorComboStrategy (default)
    - ml_rules / legacy → MLRulesStrategy
    """
    # Try to detect strategy type from JSON
    try:
        rules_path = Path(config.strategy_rules_path)
        if not rules_path.is_absolute():
            rules_path = Path(__file__).resolve().parent.parent.parent / rules_path
        if rules_path.exists():
            with open(rules_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            strategy_type = data.get("strategy_type", "indicator_combo")
            if strategy_type == "indicator_combo":
                logger.info("Using IndicatorComboStrategy")
                return IndicatorComboStrategy(config)
    except Exception:
        pass

    # Default: IndicatorComboStrategy
    logger.info("Defaulting to IndicatorComboStrategy")
    return IndicatorComboStrategy(config)
