"""
Optimized EMA + RSI Strategy

Parameters found by Genetic Algorithm optimization:
- EMA Fast: 17
- EMA Slow: 34
- RSI Period: 6
- RSI Buy: < 42.3
- RSI Sell: > 70.1
- Take Profit: 1.48%
- Stop Loss: 1.08%

Performance (backtest):
- Win Rate: 61.5%
- Profit Factor: 3.80
- Return: 3.36% (3.5 days)
"""

from typing import Optional, List
from dataclasses import dataclass

from strategies.base import Strategy, StrategyConfig
from core.events import StrategySignalEvent
from core.models import Bar
from core.enums import Side


@dataclass
class OptimizedParams:
    """Optimized strategy parameters from GA."""
    ema_fast: int = 17
    ema_slow: int = 34
    rsi_period: int = 6
    rsi_buy_threshold: float = 42.3
    rsi_sell_threshold: float = 70.1
    take_profit_pct: float = 0.0148  # 1.48%
    stop_loss_pct: float = 0.0108   # 1.08%


class OptimizedEmaRsiStrategy(Strategy):
    """
    Optimized EMA + RSI Strategy.
    
    Entry (BUY):
    - EMA17 > EMA34 (uptrend)
    - RSI(6) < 42.3 (not overbought)
    
    Exit (SELL):
    - EMA17 < EMA34 (downtrend) OR
    - RSI(6) > 70.1 (overbought)
    
    Risk Management:
    - Take Profit: 1.48%
    - Stop Loss: 1.08%
    """
    
    def __init__(self, config: StrategyConfig):
        super().__init__(config)
        
        # Load optimized params or use defaults
        self.params = OptimizedParams(
            ema_fast=config.params.get('ema_fast', 17),
            ema_slow=config.params.get('ema_slow', 34),
            rsi_period=config.params.get('rsi_period', 6),
            rsi_buy_threshold=config.params.get('rsi_buy', 42.3),
            rsi_sell_threshold=config.params.get('rsi_sell', 70.1),
            take_profit_pct=config.params.get('take_profit', 0.0148),
            stop_loss_pct=config.params.get('stop_loss', 0.0108),
        )
        
        # Price history for indicator calculation
        self._closes: dict[str, List[float]] = {}
    
    def initialize(self) -> None:
        """Initialize strategy."""
        for symbol in self.symbols:
            self._closes[symbol] = []
    
    def on_bar(self, bar: Bar) -> Optional[StrategySignalEvent]:
        """Process new bar and generate signal if conditions met."""
        symbol = bar.symbol
        
        # Store close price
        if symbol not in self._closes:
            self._closes[symbol] = []
        self._closes[symbol].append(bar.close)
        
        # Keep limited history
        max_period = max(self.params.ema_slow, self.params.rsi_period) + 10
        if len(self._closes[symbol]) > max_period * 2:
            self._closes[symbol] = self._closes[symbol][-max_period:]
        
        # Need enough data
        if len(self._closes[symbol]) < self.params.ema_slow + 1:
            return None
        
        # Calculate indicators
        closes = self._closes[symbol]
        ema_fast = self._calculate_ema(closes, self.params.ema_fast)
        ema_slow = self._calculate_ema(closes, self.params.ema_slow)
        rsi = self._calculate_rsi(closes, self.params.rsi_period)
        
        if ema_fast is None or ema_slow is None or rsi is None:
            return None
        
        # Generate signal
        signal = self._evaluate_conditions(ema_fast, ema_slow, rsi)
        
        if signal:
            return StrategySignalEvent(
                symbol=symbol,
                side=signal,
                signal_strength=0.8,
                strategy_name=self.name,
                stop_loss=self._calculate_stop_loss(bar.close, signal),
                take_profit=self._calculate_take_profit(bar.close, signal),
            )
        
        return None
    
    def _evaluate_conditions(
        self,
        ema_fast: float,
        ema_slow: float,
        rsi: float,
    ) -> Optional[Side]:
        """Evaluate entry/exit conditions."""
        # BUY: EMA fast > slow AND RSI < threshold
        if ema_fast > ema_slow and rsi < self.params.rsi_buy_threshold:
            return Side.BUY
        
        # SELL signal is used for exit, not entry
        # (handled by risk manager or position management)
        
        return None
    
    def should_exit(
        self,
        ema_fast: float,
        ema_slow: float,
        rsi: float,
    ) -> bool:
        """Check if we should exit position."""
        # Exit: EMA fast < slow OR RSI > threshold
        return ema_fast < ema_slow or rsi > self.params.rsi_sell_threshold
    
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
        """Calculate Relative Strength Index."""
        if len(values) < period + 1:
            return None
        
        gains = []
        losses = []
        
        for i in range(1, len(values)):
            change = values[i] - values[i - 1]
            if change > 0:
                gains.append(change)
                losses.append(0)
            else:
                gains.append(0)
                losses.append(abs(change))
        
        # Use last 'period' values
        recent_gains = gains[-period:]
        recent_losses = losses[-period:]
        
        avg_gain = sum(recent_gains) / period
        avg_loss = sum(recent_losses) / period
        
        if avg_loss == 0:
            return 100
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def _calculate_stop_loss(self, price: float, side: Side) -> float:
        """Calculate stop loss price."""
        if side == Side.BUY:
            return price * (1 - self.params.stop_loss_pct)
        else:
            return price * (1 + self.params.stop_loss_pct)
    
    def _calculate_take_profit(self, price: float, side: Side) -> float:
        """Calculate take profit price."""
        if side == Side.BUY:
            return price * (1 + self.params.take_profit_pct)
        else:
            return price * (1 - self.params.take_profit_pct)
    
    def reset(self) -> None:
        """Reset strategy state."""
        super().reset()
        self._closes.clear()
