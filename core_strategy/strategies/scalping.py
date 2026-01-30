"""
Scalping Strategy (1-minute timeframe)

Quick in-out strategy for small but frequent profits.
Targets 0.3-0.8% profit with tight stops.
"""

import pandas as pd
from typing import Optional, Dict, Any
from .base import StrategyBase, TradeSetup, TradeSignal


class ScalpingStrategy(StrategyBase):
    """
    High-Frequency Scalping Strategy.
    
    Entry: RSI extremes + Volume spike + Momentum confirmation
    Target: 0.3-0.8% quick profits
    Stop: 0.2-0.3% tight stop
    
    Optimized for 1m timeframe only.
    """
    
    DEFAULT_PARAMS = {
        "rsi_period": 14,          # More stable
        "rsi_oversold": 25,         # Stricter entry
        "rsi_overbought": 75,       # Stricter entry
        "volume_threshold": 2.0,    # Need strong volume
        "min_profit_pct": 0.008,    # 0.8% minimum (cover spread)
        "max_profit_pct": 0.015,    # 1.5% max
        "stop_loss_pct": 0.005,     # 0.5% stop (wider)
        "max_hold_bars": 10,        # Exit quickly
        "ema_fast": 5,
        "ema_slow": 13,
    }
    
    def __init__(self, params: Dict[str, Any] = None):
        merged_params = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(merged_params)
    
    def get_name(self) -> str:
        return "scalping_1m"
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 7) -> float:
        """Calculate RSI."""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        
        rs = gain / loss.replace(0, 0.0001)
        rsi = 100 - (100 / (1 + rs))
        return rsi.iloc[-1]
    
    def generate_signal(
        self,
        df: pd.DataFrame,
        balance: float,
        symbol: str = "BTCUSDT"
    ) -> Optional[TradeSetup]:
        """Generate scalping signal."""
        
        if len(df) < 30:
            return None
        
        current_price = df['close'].iloc[-1]
        
        # RSI
        rsi = self._calculate_rsi(df['close'], self.params["rsi_period"])
        
        # Volume spike
        volume_avg = df['volume'].rolling(20).mean().iloc[-1]
        volume_ratio = df['volume'].iloc[-1] / volume_avg if volume_avg > 0 else 0
        
        # EMAs for momentum
        ema_fast = df['close'].ewm(span=self.params["ema_fast"], adjust=False).mean().iloc[-1]
        ema_slow = df['close'].ewm(span=self.params["ema_slow"], adjust=False).mean().iloc[-1]
        
        # Price momentum (last 3 candles)
        price_change = (df['close'].iloc[-1] - df['close'].iloc[-4]) / df['close'].iloc[-4]
        
        signal = None
        confidence = 0.5
        
        # LONG: RSI oversold + Volume spike + Bullish momentum
        if (rsi < self.params["rsi_oversold"] and 
            volume_ratio > self.params["volume_threshold"] and
            ema_fast > ema_slow and
            price_change > 0):
            signal = TradeSignal.LONG
            confidence = min(0.85, 0.6 + (30 - rsi) / 100 + volume_ratio / 10)
        
        # SHORT: RSI overbought + Volume spike + Bearish momentum
        elif (rsi > self.params["rsi_overbought"] and 
              volume_ratio > self.params["volume_threshold"] and
              ema_fast < ema_slow and
              price_change < 0):
            signal = TradeSignal.SHORT
            confidence = min(0.85, 0.6 + (rsi - 70) / 100 + volume_ratio / 10)
        
        if signal is None:
            return None
        
        # Tight scalping levels
        if signal == TradeSignal.LONG:
            stop_loss = current_price * (1 - self.params["stop_loss_pct"])
            take_profit = current_price * (1 + self.params["min_profit_pct"] + 
                                           (self.params["max_profit_pct"] - self.params["min_profit_pct"]) * 
                                           min(1, volume_ratio / 2))
        else:
            stop_loss = current_price * (1 + self.params["stop_loss_pct"])
            take_profit = current_price * (1 - self.params["min_profit_pct"] - 
                                           (self.params["max_profit_pct"] - self.params["min_profit_pct"]) * 
                                           min(1, volume_ratio / 2))
        
        # Position size (smaller for scalping)
        position_size = self.calculate_position_size(
            balance, current_price, stop_loss,
            risk_percent=0.003,  # 0.3% risk for scalping (very conservative)
            leverage=1  # NO leverage for scalping
        )
        
        return TradeSetup(
            signal=signal,
            entry_price=current_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
            confidence=confidence,
            metadata={
                "strategy": self.get_name(),
                "rsi": rsi,
                "volume_ratio": volume_ratio,
                "ema_fast": ema_fast,
                "ema_slow": ema_slow,
                "price_momentum": price_change * 100,
            }
        )


def get_scalping_strategy() -> ScalpingStrategy:
    """Get default scalping strategy."""
    return ScalpingStrategy()
