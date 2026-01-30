# -*- coding: utf-8 -*-
"""
Strategy Package

Provides unified access to all trading strategies.
HTF-focused (15m, 1h) for reliable trend detection.
"""

from .base import StrategyBase, TradeSetup, TradeSignal, StrategyRegistry
from .momentum import MomentumStrategy, get_momentum_for_tf
from .mean_reversion import MeanReversionStrategy, get_mean_reversion_for_tf
from .breakout import BreakoutStrategy, get_breakout_for_tf
from .trend_following import TrendFollowingStrategy, PullbackStrategy, get_trend_following_strategy, get_pullback_strategy

__all__ = [
    # Base
    "StrategyBase",
    "TradeSetup", 
    "TradeSignal",
    "StrategyRegistry",
    # Classic Strategies (legacy, not profitable)
    "MomentumStrategy",
    "MeanReversionStrategy", 
    "BreakoutStrategy",
    # HTF Strategies (new approach)
    "TrendFollowingStrategy",
    "PullbackStrategy",
    # Factory functions
    "get_momentum_for_tf",
    "get_mean_reversion_for_tf",
    "get_breakout_for_tf",
    "get_trend_following_strategy",
    "get_pullback_strategy",
    "get_htf_strategies",
]


def get_htf_strategies() -> dict:
    """Get higher timeframe strategies (15m/1h)."""
    return {
        "trend_following": get_trend_following_strategy(),
        "pullback": get_pullback_strategy(),
    }
