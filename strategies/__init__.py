"""Strategies module with dynamic strategy loading."""

from strategies.base import Strategy, StrategyConfig
from strategies.ma_crossover import MACrossoverStrategy
from strategies.rsi_strategy import RSIStrategy
from strategies.breakout import BreakoutStrategy
from strategies.multi_tf_strategy import MultiTimeframeStrategy
from strategies.optimized_ema_rsi import OptimizedEmaRsiStrategy
from strategies.ema_cross_rsi_strategy import EMACrossRSIStrategy
from strategies.vwap_strategy import VWAPMeanReversionStrategy
from strategies.bollinger_rsi_strategy import BollingerRSIStrategy
from strategies.ml_enhanced_strategy import MLEnhancedStrategy

# Strategy registry for dynamic loading
STRATEGY_REGISTRY = {
    "ma_crossover": MACrossoverStrategy,
    "rsi_strategy": RSIStrategy,
    "breakout": BreakoutStrategy,
    "multi_tf": MultiTimeframeStrategy,
    "optimized": OptimizedEmaRsiStrategy,
    # New strategies
    "ema_cross_rsi": EMACrossRSIStrategy,
    "vwap": VWAPMeanReversionStrategy,
    "bollinger_rsi": BollingerRSIStrategy,
    # ML strategies
    "ml_enhanced": MLEnhancedStrategy,
}


def get_strategy(name: str, config: StrategyConfig) -> Strategy:
    """
    Get strategy instance by name.
    
    Args:
        name: Strategy name
        config: Strategy configuration
        
    Returns:
        Strategy instance
    """
    if name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy: {name}. Available: {list(STRATEGY_REGISTRY.keys())}")
    
    return STRATEGY_REGISTRY[name](config)


__all__ = [
    "Strategy",
    "StrategyConfig",
    "MACrossoverStrategy",
    "RSIStrategy",
    "BreakoutStrategy",
    "MultiTimeframeStrategy",
    "OptimizedEmaRsiStrategy",
    "EMACrossRSIStrategy",
    "VWAPMeanReversionStrategy",
    "BollingerRSIStrategy",
    "MLEnhancedStrategy",
    "get_strategy",
    "STRATEGY_REGISTRY",
]

