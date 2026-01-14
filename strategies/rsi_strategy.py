"""
RSI Strategy

A mean-reversion strategy that generates signals based on Relative Strength Index
overbought and oversold conditions.
"""

from typing import Optional, List

from strategies.base import Strategy, StrategyConfig
from core.events import StrategySignalEvent
from core.models import Bar
from core.enums import Side


class RSIStrategy(Strategy):
    """
    RSI Mean-Reversion Strategy
    
    Generates BUY signal when RSI drops below oversold level.
    Generates SELL signal when RSI rises above overbought level.
    
    Parameters:
        period: RSI calculation period (default: 14)
        overbought: Overbought threshold (default: 70)
        oversold: Oversold threshold (default: 30)
    """
    
    def __init__(self, config: StrategyConfig):
        super().__init__(config)
        self.period = self.params.get('period', 14)
        self.overbought = self.params.get('overbought', 70)
        self.oversold = self.params.get('oversold', 30)
        
        # Track previous RSI for crossover detection
        self._prev_rsi: Optional[float] = None
    
    @property
    def lookback_period(self) -> int:
        """Need period + 1 bars for RSI calculation."""
        return self.period + 1
    
    def calculate_rsi(self, prices: List[float]) -> Optional[float]:
        """
        Calculate Relative Strength Index.
        
        Args:
            prices: List of closing prices
            
        Returns:
            RSI value (0-100) or None if insufficient data
        """
        if len(prices) < self.period + 1:
            return None
        
        # Calculate price changes
        deltas = [prices[i] - prices[i-1] for i in range(1, len(prices))]
        
        # Separate gains and losses
        gains = [d if d > 0 else 0 for d in deltas]
        losses = [-d if d < 0 else 0 for d in deltas]
        
        # Calculate average gain and loss
        avg_gain = sum(gains[-self.period:]) / self.period
        avg_loss = sum(losses[-self.period:]) / self.period
        
        if avg_loss == 0:
            return 100.0
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def on_bar(self, bar: Bar) -> Optional[StrategySignalEvent]:
        """
        Process new bar and check for RSI signals.
        
        Args:
            bar: New market data bar
            
        Returns:
            StrategySignalEvent on extreme RSI, None otherwise
        """
        # Add bar to internal buffer
        self.add_bar(bar)
        
        # Check if we have enough data
        if not self.has_enough_data(bar.symbol):
            return None
        
        # Get closing prices
        bars = self.get_bars(bar.symbol)
        closes = [b.close for b in bars]
        
        # Calculate RSI
        rsi = self.calculate_rsi(closes)
        
        if rsi is None:
            return None
        
        signal = None
        
        # Generate signals on RSI crossovers
        if self._prev_rsi is not None:
            # Oversold crossover: buy signal
            if self._prev_rsi >= self.oversold and rsi < self.oversold:
                # Calculate signal strength based on how oversold
                strength = min(1.0, (self.oversold - rsi) / 30 + 0.5)
                signal = self.generate_signal(
                    symbol=bar.symbol,
                    side=Side.BUY,
                    strength=strength,
                    metadata={
                        'rsi': rsi,
                        'signal_type': 'oversold'
                    }
                )
            
            # Overbought crossover: sell signal
            elif self._prev_rsi <= self.overbought and rsi > self.overbought:
                # Calculate signal strength based on how overbought
                strength = min(1.0, (rsi - self.overbought) / 30 + 0.5)
                signal = self.generate_signal(
                    symbol=bar.symbol,
                    side=Side.SELL,
                    strength=strength,
                    metadata={
                        'rsi': rsi,
                        'signal_type': 'overbought'
                    }
                )
        
        # Store current RSI for next iteration
        self._prev_rsi = rsi
        
        return signal
    
    def reset(self) -> None:
        """Reset strategy state."""
        super().reset()
        self._prev_rsi = None
