"""
Strategy Package

Provides unified access to all trading strategies.
"""

from .base import StrategyBase, TradeSetup, TradeSignal, StrategyRegistry
from .momentum import MomentumStrategy, get_momentum_for_tf
from .mean_reversion import MeanReversionStrategy, get_mean_reversion_for_tf
from .breakout import BreakoutStrategy, get_breakout_for_tf
from .scalping import ScalpingStrategy, get_scalping_strategy

__all__ = [
    # Base
    "StrategyBase",
    "TradeSetup", 
    "TradeSignal",
    "StrategyRegistry",
    # Strategies
    "MomentumStrategy",
    "MeanReversionStrategy", 
    "BreakoutStrategy",
    "ScalpingStrategy",
    # Factory functions
    "get_momentum_for_tf",
    "get_mean_reversion_for_tf",
    "get_breakout_for_tf",
    "get_scalping_strategy",
    "get_all_strategies_for_tf",
]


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
    
    return strategies

