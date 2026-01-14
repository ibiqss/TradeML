"""
Breakout Strategy

A momentum strategy that generates signals when price breaks out of a trading range
defined by recent highs and lows.
"""

from typing import Optional, List

from strategies.base import Strategy, StrategyConfig
from core.events import StrategySignalEvent
from core.models import Bar
from core.enums import Side


class BreakoutStrategy(Strategy):
    """
    Price Breakout Strategy
    
    Generates BUY signal when price breaks above recent high.
    Generates SELL signal when price breaks below recent low.
    
    Parameters:
        lookback_period: Period for high/low calculation (default: 20)
        confirmation_bars: Bars to wait for breakout confirmation (default: 1)
        min_range_pct: Minimum range percentage for valid breakout (default: 0.02)
    """
    
    def __init__(self, config: StrategyConfig):
        super().__init__(config)
        self._lookback = self.params.get('lookback_period', 20)
        self.confirmation_bars = self.params.get('confirmation_bars', 1)
        self.min_range_pct = self.params.get('min_range_pct', 0.02)
        
        # Track breakout state
        self._breakout_high: Optional[float] = None
        self._breakout_low: Optional[float] = None
        self._bars_since_breakout = 0
        self._pending_signal: Optional[Side] = None
    
    @property
    def lookback_period(self) -> int:
        """Need lookback + confirmation bars."""
        return self._lookback + self.confirmation_bars
    
    def calculate_range(self, bars: List[Bar]) -> tuple[float, float]:
        """
        Calculate the trading range from recent bars.
        
        Args:
            bars: List of bars to analyze
            
        Returns:
            Tuple of (range_high, range_low)
        """
        lookback_bars = bars[-self._lookback:]
        range_high = max(b.high for b in lookback_bars)
        range_low = min(b.low for b in lookback_bars)
        return range_high, range_low
    
    def is_valid_range(self, range_high: float, range_low: float) -> bool:
        """Check if the range is wide enough for a valid breakout."""
        if range_low == 0:
            return False
        range_pct = (range_high - range_low) / range_low
        return range_pct >= self.min_range_pct
    
    def on_bar(self, bar: Bar) -> Optional[StrategySignalEvent]:
        """
        Process new bar and check for breakout signals.
        
        Args:
            bar: New market data bar
            
        Returns:
            StrategySignalEvent on confirmed breakout, None otherwise
        """
        # Add bar to internal buffer
        self.add_bar(bar)
        
        # Check if we have enough data
        if not self.has_enough_data(bar.symbol):
            return None
        
        # Get recent bars (excluding current bar for range calculation)
        all_bars = self.get_bars(bar.symbol)
        range_bars = all_bars[-(self._lookback + 1):-1]
        
        if len(range_bars) < self._lookback:
            return None
        
        # Calculate range
        range_high, range_low = self.calculate_range(range_bars)
        
        # Check if range is valid
        if not self.is_valid_range(range_high, range_low):
            return None
        
        signal = None
        
        # Check for breakout
        if bar.close > range_high:
            # Bullish breakout
            breakout_strength = (bar.close - range_high) / range_high
            signal = self.generate_signal(
                symbol=bar.symbol,
                side=Side.BUY,
                strength=min(1.0, 0.5 + breakout_strength * 10),
                stop_loss=range_low,  # Stop below range
                take_profit=bar.close + (range_high - range_low),  # 1:1 R:R
                metadata={
                    'breakout_type': 'bullish',
                    'range_high': range_high,
                    'range_low': range_low,
                    'breakout_pct': breakout_strength * 100
                }
            )
        
        elif bar.close < range_low:
            # Bearish breakout
            breakout_strength = (range_low - bar.close) / range_low
            signal = self.generate_signal(
                symbol=bar.symbol,
                side=Side.SELL,
                strength=min(1.0, 0.5 + breakout_strength * 10),
                stop_loss=range_high,  # Stop above range
                take_profit=bar.close - (range_high - range_low),  # 1:1 R:R
                metadata={
                    'breakout_type': 'bearish',
                    'range_high': range_high,
                    'range_low': range_low,
                    'breakout_pct': breakout_strength * 100
                }
            )
        
        return signal
    
    def reset(self) -> None:
        """Reset strategy state."""
        super().reset()
        self._breakout_high = None
        self._breakout_low = None
        self._bars_since_breakout = 0
        self._pending_signal = None
