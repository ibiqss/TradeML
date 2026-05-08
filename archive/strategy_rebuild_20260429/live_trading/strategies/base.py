# -*- coding: utf-8 -*-
"""Strategy abstractions for live signal generation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import pandas as pd


@dataclass
class StrategyDecision:
    """Normalized strategy output consumed by SignalEngine."""

    signal: Optional[str]
    atr: Optional[float]
    confidence: float = 1.0
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseStrategy(ABC):
    """Interface for strategy implementations."""

    name: str = "base"

    @abstractmethod
    def analyze(self, df: pd.DataFrame) -> Optional[StrategyDecision]:
        """Return decision for latest closed candle, or None if no signal."""
