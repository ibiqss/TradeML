"""
Strategy Base Class

Abstract base for all trading strategies.
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum
import pandas as pd


class TradeSignal(Enum):
    LONG = "long"
    SHORT = "short"
    NEUTRAL = "neutral"


@dataclass
class TradeSetup:
    """Trade setup with entry, stop, target details."""
    signal: TradeSignal
    entry_price: float
    stop_loss: float
    take_profit: float
    position_size: float
    confidence: float = 0.5
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    @property
    def risk_reward(self) -> float:
        """Calculate risk/reward ratio."""
        risk = abs(self.entry_price - self.stop_loss)
        reward = abs(self.take_profit - self.entry_price)
        return reward / risk if risk > 0 else 0


class StrategyBase(ABC):
    """
    Abstract base class for trading strategies.
    
    All strategies must implement:
    - generate_signal: Analyze data and return trade setup
    - get_name: Return strategy identifier
    """
    
    def __init__(self, params: Dict[str, Any] = None):
        self.params = params or {}
        self.name = self.get_name()
    
    @abstractmethod
    def generate_signal(
        self,
        df: pd.DataFrame,
        balance: float,
        symbol: str = "BTCUSDT"
    ) -> Optional[TradeSetup]:
        """
        Analyze price data and generate trade signal.
        
        Args:
            df: OHLCV DataFrame
            balance: Account balance for position sizing
            symbol: Trading symbol
            
        Returns:
            TradeSetup if signal found, None otherwise
        """
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Return strategy name."""
        pass
    
    def calculate_position_size(
        self,
        balance: float,
        entry: float,
        stop_loss: float,
        risk_percent: float = 0.025,  # 2.5% risk per trade (increased from 1%)
        max_position_pct: float = 0.5,  # Max 50% of balance per position
        leverage: int = 5  # Default 5x leverage for futures
    ) -> float:
        """Calculate position size based on risk, with leverage support."""
        risk_amount = balance * risk_percent
        price_risk = abs(entry - stop_loss)
        
        if price_risk == 0:
            return 0
        
        # Risk-based position size (with leverage)
        position_size = (risk_amount / price_risk) * leverage
        
        # Cap by max position value (prevent oversized positions)
        max_position_value = balance * max_position_pct * leverage
        max_position_size = max_position_value / entry
        
        return min(position_size, max_position_size)
    
    def get_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculate Average True Range."""
        high = df['high']
        low = df['low']
        close = df['close']
        
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        
        return tr.rolling(period).mean().iloc[-1]


class StrategyRegistry:
    """Registry for managing multiple strategies."""
    
    _strategies: Dict[str, StrategyBase] = {}
    
    @classmethod
    def register(cls, strategy: StrategyBase):
        """Register a strategy."""
        cls._strategies[strategy.get_name()] = strategy
    
    @classmethod
    def get(cls, name: str) -> Optional[StrategyBase]:
        """Get strategy by name."""
        return cls._strategies.get(name)
    
    @classmethod
    def list_all(cls) -> list:
        """List all registered strategies."""
        return list(cls._strategies.keys())
