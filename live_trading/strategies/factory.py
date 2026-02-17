# -*- coding: utf-8 -*-
"""Strategy factory for selecting runtime strategy implementations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import BaseStrategy
from .ml_rules import MLRulesStrategy
from .t3_wae_ema import T3WaeEmaStrategy

if TYPE_CHECKING:
    from live_trading.core.config import BotConfig


def build_strategy(name: str, config: "BotConfig") -> BaseStrategy:
    """Build strategy instance by configured name."""
    key = str(name or "").strip().lower()
    if key in {"ml", "ml_rules", "rules"}:
        return MLRulesStrategy(config)
    return T3WaeEmaStrategy(config)
