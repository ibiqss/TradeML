"""
EMA Cross + RSI Filter Strategy

Classic trend-following with momentum filter.

Timeframe: 1m-5m
"""

from typing import Optional, List
from dataclasses import dataclass

from strategies.base import Strategy, StrategyConfig
from core.events import StrategySignalEvent
from core.models import Bar
from core.enums import Side


@dataclass
class EMACrossParams:
    """EMA Cross strategy parameters - GA OPTIMIZED."""
    ema_fast: int = 15
    ema_slow: int = 39
    rsi_period: int = 6
    rsi_buy_threshold: float = 41.0
    rsi_sell_threshold: float = 69.0
    take_profit_pct: float = 0.015  # 1.50%
    stop_loss_pct: float = 0.0083  # 0.83%


class EMACrossRSIStrategy(Strategy):
    """
    EMA Cross + RSI Filter Strategy.
    
    Entry (BUY):
    - EMA9 > EMA21 (uptrend)
    - RSI(7) < 40 (not overbought)
    
    Exit (SELL):
    - EMA9 < EMA21 (downtrend)
    - RSI(7) > 60 (overbought)
    """
    
    def __init__(self, config: StrategyConfig):
        super().__init__(config)
        
        self.params = EMACrossParams(
            ema_fast=config.params.get('ema_fast', 9),
            ema_slow=config.params.get('ema_slow', 21),
            rsi_period=config.params.get('rsi_period', 7),
            rsi_buy_threshold=config.params.get('rsi_buy', 40.0),
            rsi_sell_threshold=config.params.get('rsi_sell', 60.0),
            take_profit_pct=config.params.get('take_profit', 0.005),
            stop_loss_pct=config.params.get('stop_loss', 0.003),
        )
        
        self._closes: dict[str, List[float]] = {}
        self._prev_ema_cross: dict[str, bool] = {}  # Track crossover state
    
    def initialize(self) -> None:
        """Initialize strategy."""
        for symbol in self.symbols:
            self._closes[symbol] = []
            self._prev_ema_cross[symbol] = False
    
    def on_bar(self, bar: Bar) -> Optional[StrategySignalEvent]:
        """Process bar and generate signal."""
        symbol = bar.symbol
        
        if symbol not in self._closes:
            self._closes[symbol] = []
            self._prev_ema_cross[symbol] = False
        
        self._closes[symbol].append(bar.close)
        
        # Keep limited history
        max_period = max(self.params.ema_slow, self.params.rsi_period) + 10
        if len(self._closes[symbol]) > max_period * 2:
            self._closes[symbol] = self._closes[symbol][-max_period:]
        
        # Need enough data
        if len(self._closes[symbol]) < self.params.ema_slow + 2:
            return None
        
        closes = self._closes[symbol]
        
        # Calculate EMAs
        ema_fast = self._calculate_ema(closes, self.params.ema_fast)
        ema_slow = self._calculate_ema(closes, self.params.ema_slow)
        
        # Calculate previous EMAs for crossover detection
        ema_fast_prev = self._calculate_ema(closes[:-1], self.params.ema_fast)
        ema_slow_prev = self._calculate_ema(closes[:-1], self.params.ema_slow)
        
        # Calculate RSI
        rsi = self._calculate_rsi(closes, self.params.rsi_period)
        
        if ema_fast is None or ema_slow is None or rsi is None:
            return None
        if ema_fast_prev is None or ema_slow_prev is None:
            return None
        
        current_price = bar.close
        
        # Detect crossover (fast crosses above slow)
        bullish_cross = ema_fast > ema_slow and ema_fast_prev <= ema_slow_prev
        
        # BUY: Bullish crossover OR (uptrend AND RSI low)
        if bullish_cross and rsi < self.params.rsi_buy_threshold:
            return StrategySignalEvent(
                symbol=symbol,
                side=Side.BUY,
                signal_strength=0.8,
                strategy_name=self.name,
                stop_loss=current_price * (1 - self.params.stop_loss_pct),
                take_profit=current_price * (1 + self.params.take_profit_pct),
            )
        
        # Also buy on pullback in uptrend
        if ema_fast > ema_slow and rsi < self.params.rsi_buy_threshold - 10:
            return StrategySignalEvent(
                symbol=symbol,
                side=Side.BUY,
                signal_strength=0.7,
                strategy_name=self.name,
                stop_loss=current_price * (1 - self.params.stop_loss_pct),
                take_profit=current_price * (1 + self.params.take_profit_pct),
            )
        
        return None
    
    def _calculate_ema(self, values: List[float], period: int) -> Optional[float]:
        """Calculate Exponential Moving Average."""
        if len(values) < period:
            return None
        
        multiplier = 2 / (period + 1)
        ema = sum(values[:period]) / period
        
        for value in values[period:]:
            ema = (value - ema) * multiplier + ema
        
        return ema
    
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
        self._prev_ema_cross.clear()
