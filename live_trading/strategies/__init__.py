# -*- coding: utf-8 -*-
"""Pluggable signal strategies for live trading."""

from .base import BaseStrategy, StrategyDecision
from .factory import build_strategy

__all__ = ["BaseStrategy", "StrategyDecision", "build_strategy"]
