"""
Bollinger Bands + RSI Strategy

Buy when price touches lower band and RSI oversold.
Sell when price touches upper band and RSI overbought.

Timeframe: 1m-3m
"""

from typing import Optional, List, Tuple
from dataclasses import dataclass

from strategies.base import Strategy, StrategyConfig
from core.events import StrategySignalEvent
from core.models import Bar
from core.enums import Side


@dataclass
class BollingerParams:
    """Bollinger Bands strategy parameters - GA OPTIMIZED."""
    bb_length: int = 28
    bb_std: float = 2.45
    rsi_period: int = 18
    rsi_buy_threshold: float = 28.0
    rsi_sell_threshold: float = 72.0
    take_profit_pct: float = 0.0042  # 0.42%
    stop_loss_pct: float = 0.0073   # 0.73%


class BollingerRSIStrategy(Strategy):
    """
    Bollinger Bands + RSI Strategy.
    
    Entry (BUY):
    - Price touches or closes below Lower Band
    - RSI(14) < 30
    
    Exit (SELL):
    - Price touches or closes above Upper Band
    - RSI(14) > 70
    """
    
    def __init__(self, config: StrategyConfig):
        super().__init__(config)
        
        self.params = BollingerParams(
            bb_length=config.params.get('bb_length', 20),
            bb_std=config.params.get('bb_std', 2.0),
            rsi_period=config.params.get('rsi_period', 14),
            rsi_buy_threshold=config.params.get('rsi_buy', 30.0),
            rsi_sell_threshold=config.params.get('rsi_sell', 70.0),
            take_profit_pct=config.params.get('take_profit', 0.005),
            stop_loss_pct=config.params.get('stop_loss', 0.003),
        )
        
        self._closes: dict[str, List[float]] = {}
    
    def initialize(self) -> None:
        """Initialize strategy."""
        for symbol in self.symbols:
            self._closes[symbol] = []
    
    def on_bar(self, bar: Bar) -> Optional[StrategySignalEvent]:
        """Process bar and generate signal."""
        symbol = bar.symbol
        
        if symbol not in self._closes:
            self._closes[symbol] = []
        self._closes[symbol].append(bar.close)
        
        # Keep limited history
        max_period = max(self.params.bb_length, self.params.rsi_period) + 10
        if len(self._closes[symbol]) > max_period * 2:
            self._closes[symbol] = self._closes[symbol][-max_period:]
        
        # Need enough data
        if len(self._closes[symbol]) < self.params.bb_length + 1:
            return None
        
        closes = self._closes[symbol]
        
        # Calculate Bollinger Bands
        upper, middle, lower = self._calculate_bollinger(closes)
        
        # Calculate RSI
        rsi = self._calculate_rsi(closes, self.params.rsi_period)
        
        if upper is None or rsi is None:
            return None
        
        current_price = bar.close
        
        # BUY: Price at or below lower band AND RSI oversold
        if current_price <= lower and rsi < self.params.rsi_buy_threshold:
            return StrategySignalEvent(
                symbol=symbol,
                side=Side.BUY,
                signal_strength=0.85,
                strategy_name=self.name,
                stop_loss=current_price * (1 - self.params.stop_loss_pct),
                take_profit=current_price * (1 + self.params.take_profit_pct),
            )
        
        return None
    
    def _calculate_bollinger(self, values: List[float]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """
        Calculate Bollinger Bands.
        
        Returns:
            (upper_band, middle_band, lower_band)
        """
        length = self.params.bb_length
        if len(values) < length:
            return None, None, None
        
        recent = values[-length:]
        
        # Middle band (SMA)
        middle = sum(recent) / length
        
        # Standard deviation
        variance = sum((x - middle) ** 2 for x in recent) / length
        std = variance ** 0.5
        
        # Upper and lower bands
        upper = middle + (self.params.bb_std * std)
        lower = middle - (self.params.bb_std * std)
        
        return upper, middle, lower
    
    def _calculate_rsi(self, values: List[float], period: int) -> Optional[float]:
        """Calculate RSI."""
        if len(values) < period + 1:
            return None
        
        gains = []
        losses = []
        
        for i in range(1, len(values)):
            change = values[i] - values[i - 1]
            gains.append(max(0, change))
            losses.append(max(0, -change))
        
        recent_gains = gains[-period:]
        recent_losses = losses[-period:]
        
        avg_gain = sum(recent_gains) / period
        avg_loss = sum(recent_losses) / period
        
        if avg_loss == 0:
            return 100
        
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))
    
    def reset(self) -> None:
        """Reset strategy state."""
        super().reset()
        self._closes.clear()
