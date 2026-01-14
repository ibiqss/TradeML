"""Exchange adapters module."""

from execution.adapters.binance import BinanceAdapter
from execution.adapters.bybit import BybitAdapter
from execution.adapters.bist import BISTAdapter

# Adapter registry for dynamic loading
ADAPTER_REGISTRY = {
    'binance': BinanceAdapter,
    'bybit': BybitAdapter,
    'bist': BISTAdapter,
}


def get_adapter(name: str, config: dict):
    """
    Get exchange adapter by name.
    
    Args:
        name: Exchange name
        config: Exchange configuration
        
    Returns:
        Exchange adapter instance
    """
    if name not in ADAPTER_REGISTRY:
        available = ', '.join(ADAPTER_REGISTRY.keys())
        raise ValueError(f"Unknown exchange: {name}. Available: {available}")
    
    return ADAPTER_REGISTRY[name](config)


__all__ = [
    "BinanceAdapter",
    "BybitAdapter",
    "BISTAdapter",
    "ADAPTER_REGISTRY",
    "get_adapter",
]
