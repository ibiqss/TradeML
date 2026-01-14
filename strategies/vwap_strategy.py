"""
VWAP Mean Reversion Strategy

Buy when price is below VWAP and RSI oversold.
Sell when price is above VWAP and RSI overbought.

Timeframe: 1m-5m
"""

from typing import Optional, List
from dataclasses import dataclass

from strategies.base import Strategy, StrategyConfig
from core.events import StrategySignalEvent
from core.models import Bar
from core.enums import Side


@dataclass
class VWAPParams:
    """VWAP strategy parameters - GA OPTIMIZED."""
    rsi_period: int = 10
    rsi_buy_threshold: float = 40.0
    rsi_sell_threshold: float = 65.0
    take_profit_pct: float = 0.0081  # 0.81%
    stop_loss_pct: float = 0.0039   # 0.39%


class VWAPMeanReversionStrategy(Strategy):
    """
    VWAP Mean Reversion Strategy.
    
    Entry (BUY):
    - Close price < VWAP (price below average)
    - RSI(7) < 35 (oversold)
    
    Exit (SELL):
    - Close price > VWAP
    - RSI(7) > 65 (overbought)
    """
    
    def __init__(self, config: StrategyConfig):
        super().__init__(config)
        
        self.params = VWAPParams(
            rsi_period=config.params.get('rsi_period', 7),
            rsi_buy_threshold=config.params.get('rsi_buy', 35.0),
            rsi_sell_threshold=config.params.get('rsi_sell', 65.0),
            take_profit_pct=config.params.get('take_profit', 0.005),
            stop_loss_pct=config.params.get('stop_loss', 0.003),
        )
        
        # Data storage
        self._bars: dict[str, List[Bar]] = {}
    
    def initialize(self) -> None:
        """Initialize strategy."""
        for symbol in self.symbols:
            self._bars[symbol] = []
    
    def on_bar(self, bar: Bar) -> Optional[StrategySignalEvent]:
        """Process bar and generate signal."""
        symbol = bar.symbol
        
        if symbol not in self._bars:
            self._bars[symbol] = []
        self._bars[symbol].append(bar)
        
        # Keep limited history (1 day of 1m bars)
        if len(self._bars[symbol]) > 1500:
            self._bars[symbol] = self._bars[symbol][-1000:]
        
        # Need enough data
        if len(self._bars[symbol]) < self.params.rsi_period + 5:
            return None
        
        # Calculate VWAP
        vwap = self._calculate_vwap(self._bars[symbol])
        
        # Calculate RSI
        closes = [b.close for b in self._bars[symbol]]
        rsi = self._calculate_rsi(closes, self.params.rsi_period)
        
        if vwap is None or rsi is None:
            return None
        
        current_price = bar.close
        
        # BUY: Price below VWAP and RSI oversold
        if current_price < vwap and rsi < self.params.rsi_buy_threshold:
            return StrategySignalEvent(
                symbol=symbol,
                side=Side.BUY,
                signal_strength=0.8,
                strategy_name=self.name,
                stop_loss=current_price * (1 - self.params.stop_loss_pct),
                take_profit=current_price * (1 + self.params.take_profit_pct),
            )
        
        return None
    
    def _calculate_vwap(self, bars: List[Bar]) -> Optional[float]:
        """
        Calculate Volume Weighted Average Price.
        
        VWAP = Sum(Typical Price * Volume) / Sum(Volume)
        Typical Price = (High + Low + Close) / 3
        """
        if len(bars) < 10:
            return None
        
        total_tp_vol = 0.0
        total_vol = 0.0
        
        for bar in bars:
            typical_price = (bar.high + bar.low + bar.close) / 3
            total_tp_vol += typical_price * bar.volume
            total_vol += bar.volume
        
        if total_vol == 0:
            return None
        
        return total_tp_vol / total_vol
    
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
        self._bars.clear()
