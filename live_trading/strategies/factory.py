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
    key = str(name or "").strip().lower()
    if key in {"ml", "ml_rules", "rules"}:
        logger.info("Using MLRulesStrategy (explicit mode)")
        return MLRulesStrategy(config)
    if key in {"indicator_combo", "combo"}:
        logger.info("Using IndicatorComboStrategy (explicit mode)")
        return IndicatorComboStrategy(config)

    # Try to detect strategy type from JSON
    try:
        configured = Path(str(config.strategy_rules_path).strip())
        if not configured.is_absolute():
            configured = Path(__file__).resolve().parent.parent.parent / configured

        active = configured.with_name("strategy_active.json")
        candidate = configured.with_name("strategy_candidate.json")
        legacy = configured.with_name("strategy_rules.json")

        if bool(getattr(config, "strategy_require_active", False)):
            paths = [active]
        elif configured.name == "strategy_active.json":
            paths = [configured, legacy, candidate]
        elif configured.name == "strategy_candidate.json":
            paths = [active, configured, legacy]
        else:
            paths = [active, configured, legacy, candidate]

        seen: set[str] = set()
        uniq_paths: list[Path] = []
        for p in paths:
            key = str(p)
            if key in seen:
                continue
            seen.add(key)
            uniq_paths.append(p)

        for rules_path in uniq_paths:
            if not rules_path.exists():
                continue
            with open(rules_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            strategy_type = str(data.get("strategy_type", "")).strip().lower()
            if strategy_type == "indicator_combo":
                logger.info(f"Using IndicatorComboStrategy ({rules_path.name})")
                return IndicatorComboStrategy(config)
            if strategy_type in {"ml_rules", "rules"} or (
                "long_rules" in data and "short_rules" in data
            ):
                logger.info(f"Using MLRulesStrategy ({rules_path.name})")
                return MLRulesStrategy(config)
    except Exception:
        pass

    # Default: IndicatorComboStrategy
    logger.info("Defaulting to IndicatorComboStrategy")
    return IndicatorComboStrategy(config)
