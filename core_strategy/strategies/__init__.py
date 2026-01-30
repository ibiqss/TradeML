# -*- coding: utf-8 -*-
"""
Strategy Package

Provides unified access to all trading strategies.
"""

from .base import StrategyBase, TradeSetup, TradeSignal, StrategyRegistry
from .momentum import MomentumStrategy, get_momentum_for_tf
from .mean_reversion import MeanReversionStrategy, get_mean_reversion_for_tf
from .breakout import BreakoutStrategy, get_breakout_for_tf
from .scalping import ScalpingStrategy, get_scalping_strategy
from .order_flow import OrderFlowStrategy, get_order_flow_strategy
from .liquidity_grab import LiquidityGrabStrategy, get_liquidity_grab_strategy
from .volume_profile import VolumeProfileStrategy, get_volume_profile_strategy

__all__ = [
    # Base
    "StrategyBase",
    "TradeSetup", 
    "TradeSignal",
    "StrategyRegistry",
    # Old Strategies
    "MomentumStrategy",
    "MeanReversionStrategy", 
    "BreakoutStrategy",
    "ScalpingStrategy",
    # New Microstructure Strategies
    "OrderFlowStrategy",
    "LiquidityGrabStrategy",
    "VolumeProfileStrategy",
    # Factory functions
    "get_momentum_for_tf",
    "get_mean_reversion_for_tf",
    "get_breakout_for_tf",
    "get_scalping_strategy",
    "get_order_flow_strategy",
    "get_liquidity_grab_strategy",
    "get_volume_profile_strategy",
    "get_all_strategies_for_tf",
    "get_microstructure_strategies",
]


def get_microstructure_strategies() -> dict:
    """Get all microstructure-based strategies for scalping."""
    return {
        "order_flow": get_order_flow_strategy(),
        "liquidity_grab": get_liquidity_grab_strategy(),
        "volume_profile": get_volume_profile_strategy(),
    }


def get_all_strategies_for_tf(interval: str) -> dict:
    """Get all strategies optimized for a specific timeframe."""
    strategies = {
        "momentum": get_momentum_for_tf(interval),
        "mean_reversion": get_mean_reversion_for_tf(interval),
        "breakout": get_breakout_for_tf(interval),
    }
    
    # Add scalping only for 1m timeframe
    if interval == "1m":
        strategies["scalping"] = get_scalping_strategy()
    
    # Add microstructure strategies for 1m-5m
    if interval in ["1m", "3m", "5m"]:
        strategies.update(get_microstructure_strategies())
    
    return strategies
