"""
Strategy Base Module

Defines the abstract Strategy class that all trading strategies must inherit from.
Strategies have NO access to Portfolio or Execution layers - they only receive
market data and emit signals.
"""

from abc import ABC, abstractmethod
from typing import Optional, List
from dataclasses import dataclass

from core.events import StrategySignalEvent
from core.models import Bar
from core.enums import Side


@dataclass
class StrategyConfig:
    """Strategy configuration parameters."""
    name: str
    params: dict
    symbols: List[str]
    timeframe: str = "1h"


class Strategy(ABC):
    """
    Abstract base class for all trading strategies.
    
    Strategies must implement the on_bar method to process market data
    and generate trading signals. They should NOT have access to portfolio
    or execution - only emit signals that will be validated by risk management.
    """
    
    def __init__(self, config: StrategyConfig):
        """
        Initialize strategy with configuration.
        
        Args:
            config: Strategy configuration with parameters
        """
        self.config = config
        self.name = config.name
        self.params = config.params
        self.symbols = config.symbols
        self.timeframe = config.timeframe
        
        # Internal state
        self._bars: dict[str, List[Bar]] = {}
        self._is_initialized = False
        
    @property
    def lookback_period(self) -> int:
        """Required number of bars before strategy can generate signals."""
        return self.params.get('lookback_period', 1)
    
    def initialize(self) -> None:
        """
        Called once before strategy starts receiving data.
        Override to set up indicators, state, etc.
        """
        self._is_initialized = True
    
    def add_bar(self, bar: Bar) -> None:
        """
        Add a new bar to strategy's internal buffer.
        
        Args:
            bar: New market data bar
        """
        if bar.symbol not in self._bars:
            self._bars[bar.symbol] = []
        self._bars[bar.symbol].append(bar)
    
    def get_bars(self, symbol: str, count: Optional[int] = None) -> List[Bar]:
        """
        Get historical bars for a symbol.
        
        Args:
            symbol: Trading symbol
            count: Number of bars to return (None = all)
            
        Returns:
            List of bars
        """
        bars = self._bars.get(symbol, [])
        if count is not None:
            return bars[-count:]
        return bars
    
    def has_enough_data(self, symbol: str) -> bool:
        """Check if strategy has enough data to generate signals."""
        return len(self._bars.get(symbol, [])) >= self.lookback_period
    
    @abstractmethod
    def on_bar(self, bar: Bar) -> Optional[StrategySignalEvent]:
        """
        Process new bar and potentially generate a signal.
        
        This is the main method that strategies must implement.
        
        Args:
            bar: New market data bar
            
        Returns:
            StrategySignalEvent if a signal is generated, None otherwise
        """
        pass
    
    def generate_signal(
        self,
        symbol: str,
        side: Side,
        strength: float = 1.0,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        metadata: Optional[dict] = None
    ) -> StrategySignalEvent:
        """
        Helper method to create a strategy signal event.
        
        Args:
            symbol: Trading symbol
            side: BUY or SELL
            strength: Signal strength (0.0 to 1.0)
            stop_loss: Optional stop loss price
            take_profit: Optional take profit price
            metadata: Additional signal metadata
            
        Returns:
            StrategySignalEvent
        """
        return StrategySignalEvent(
            symbol=symbol,
            side=side,
            strategy_name=self.name,
            signal_strength=strength,
            stop_loss=stop_loss,
            take_profit=take_profit,
            metadata=metadata or {}
        )
    
    def reset(self) -> None:
        """Reset strategy state. Called between backtest runs."""
        self._bars.clear()
        self._is_initialized = False
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, params={self.params})"
