"""
Moving Average Crossover Strategy

A classic trend-following strategy that generates signals when a fast moving
average crosses above or below a slow moving average.
"""

from typing import Optional, List

from strategies.base import Strategy, StrategyConfig
from core.events import StrategySignalEvent
from core.models import Bar
from core.enums import Side


class MACrossoverStrategy(Strategy):
    """
    Moving Average Crossover Strategy
    
    Generates BUY signal when fast MA crosses above slow MA.
    Generates SELL signal when fast MA crosses below slow MA.
    
    Parameters:
        fast_period: Period for fast moving average (default: 10)
        slow_period: Period for slow moving average (default: 30)
        ma_type: Type of moving average - 'sma' or 'ema' (default: 'sma')
    """
    
    def __init__(self, config: StrategyConfig):
        super().__init__(config)
        self.fast_period = self.params.get('fast_period', 10)
        self.slow_period = self.params.get('slow_period', 30)
        self.ma_type = self.params.get('ma_type', 'sma')
        
        # State for crossover detection
        self._prev_fast_ma: Optional[float] = None
        self._prev_slow_ma: Optional[float] = None
    
    @property
    def lookback_period(self) -> int:
        """Need at least slow_period + 1 bars for crossover detection."""
        return self.slow_period + 1
    
    def calculate_sma(self, prices: List[float], period: int) -> Optional[float]:
        """Calculate Simple Moving Average."""
        if len(prices) < period:
            return None
        return sum(prices[-period:]) / period
    
    def calculate_ema(self, prices: List[float], period: int) -> Optional[float]:
        """Calculate Exponential Moving Average."""
        if len(prices) < period:
            return None
        
        multiplier = 2 / (period + 1)
        ema = sum(prices[:period]) / period  # Start with SMA
        
        for price in prices[period:]:
            ema = (price - ema) * multiplier + ema
        
        return ema
    
    def calculate_ma(self, prices: List[float], period: int) -> Optional[float]:
        """Calculate moving average based on ma_type setting."""
        if self.ma_type == 'ema':
            return self.calculate_ema(prices, period)
        return self.calculate_sma(prices, period)
    
    def on_bar(self, bar: Bar) -> Optional[StrategySignalEvent]:
        """
        Process new bar and check for MA crossover.
        
        Args:
            bar: New market data bar
            
        Returns:
            StrategySignalEvent on crossover, None otherwise
        """
        # Add bar to internal buffer
        self.add_bar(bar)
        
        # Check if we have enough data
        if not self.has_enough_data(bar.symbol):
            return None
        
        # Get closing prices
        bars = self.get_bars(bar.symbol)
        closes = [b.close for b in bars]
        
        # Calculate MAs
        fast_ma = self.calculate_ma(closes, self.fast_period)
        slow_ma = self.calculate_ma(closes, self.slow_period)
        
        if fast_ma is None or slow_ma is None:
            return None
        
        signal = None
        
        # Check for crossover
        if self._prev_fast_ma is not None and self._prev_slow_ma is not None:
            # Bullish crossover: fast crosses above slow
            if self._prev_fast_ma <= self._prev_slow_ma and fast_ma > slow_ma:
                signal = self.generate_signal(
                    symbol=bar.symbol,
                    side=Side.BUY,
                    strength=0.8,
                    metadata={
                        'fast_ma': fast_ma,
                        'slow_ma': slow_ma,
                        'crossover_type': 'bullish'
                    }
                )
            
            # Bearish crossover: fast crosses below slow
            elif self._prev_fast_ma >= self._prev_slow_ma and fast_ma < slow_ma:
                signal = self.generate_signal(
                    symbol=bar.symbol,
                    side=Side.SELL,
                    strength=0.8,
                    metadata={
                        'fast_ma': fast_ma,
                        'slow_ma': slow_ma,
                        'crossover_type': 'bearish'
                    }
                )
        
        # Store current values for next iteration
        self._prev_fast_ma = fast_ma
        self._prev_slow_ma = slow_ma
        
        return signal
    
    def reset(self) -> None:
        """Reset strategy state."""
        super().reset()
        self._prev_fast_ma = None
        self._prev_slow_ma = None
