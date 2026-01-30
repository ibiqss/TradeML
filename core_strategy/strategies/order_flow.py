# -*- coding: utf-8 -*-
"""
Order Flow Imbalance Strategy

Detects buying/selling pressure imbalance for quick scalping trades.
Optimized for 1m-5m timeframes.
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
from .base import StrategyBase, TradeSetup, TradeSignal


class OrderFlowStrategy(StrategyBase):
    """
    Order Flow Imbalance Strategy.
    
    Logic:
    - Analyze last N candles for buy/sell pressure
    - Bullish candle = close > open (buying)
    - Bearish candle = close < open (selling)
    - Strong imbalance = directional move expected
    
    Entry: 7/10 candles same direction + volume rising
    Exit: Quick TP (0.25%) or tight SL (0.15%)
    """
    
    DEFAULT_PARAMS = {
        "lookback": 10,           # Candles to analyze
        "min_imbalance": 0.7,     # 70% same direction
        "recent_candles": 3,      # Last 3 must agree
        "volume_mult": 1.3,       # Volume > 1.3x avg
        "momentum_pct": 0.001,    # 0.1% min momentum
        "tp_pct": 0.0025,         # 0.25% take profit
        "sl_pct": 0.0015,         # 0.15% stop loss
    }
    
    def __init__(self, params: Dict[str, Any] = None):
        merged_params = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(merged_params)
    
    def get_name(self) -> str:
        return "order_flow"
    
    def _get_candle_direction(self, row: pd.Series) -> int:
        """1 = bullish, -1 = bearish, 0 = doji"""
        body = row['close'] - row['open']
        body_pct = abs(body) / row['open']
        
        if body_pct < 0.0001:  # Doji
            return 0
        return 1 if body > 0 else -1
    
    def generate_signal(
        self,
        df: pd.DataFrame,
        balance: float,
        symbol: str = "BTCUSDT"
    ) -> Optional[TradeSetup]:
        """Generate signal based on order flow imbalance."""
        
        lookback = self.params["lookback"]
        if len(df) < lookback + 5:
            return None
        
        current_price = df['close'].iloc[-1]
        
        # Analyze last N candles
        recent = df.iloc[-(lookback+1):-1]  # Exclude current
        
        directions = recent.apply(self._get_candle_direction, axis=1)
        bullish_count = (directions == 1).sum()
        bearish_count = (directions == -1).sum()
        
        total = bullish_count + bearish_count
        if total == 0:
            return None
        
        bullish_ratio = bullish_count / total
        bearish_ratio = bearish_count / total
        
        # Check imbalance
        signal = None
        
        if bullish_ratio >= self.params["min_imbalance"]:
            # Check last 3 candles all bullish
            last_n = df.iloc[-self.params["recent_candles"]-1:-1]
            last_dirs = last_n.apply(self._get_candle_direction, axis=1)
            if (last_dirs == 1).all():
                signal = TradeSignal.LONG
                
        elif bearish_ratio >= self.params["min_imbalance"]:
            # Check last 3 candles all bearish
            last_n = df.iloc[-self.params["recent_candles"]-1:-1]
            last_dirs = last_n.apply(self._get_candle_direction, axis=1)
            if (last_dirs == -1).all():
                signal = TradeSignal.SHORT
        
        if signal is None:
            return None
        
        # Volume filter
        vol_avg = df['volume'].rolling(20).mean().iloc[-1]
        current_vol = df['volume'].iloc[-1]
        
        if current_vol < vol_avg * self.params["volume_mult"]:
            return None
        
        # Momentum filter
        momentum = (df['close'].iloc[-1] - df['close'].iloc[-4]) / df['close'].iloc[-4]
        
        if signal == TradeSignal.LONG and momentum < self.params["momentum_pct"]:
            return None
        if signal == TradeSignal.SHORT and momentum > -self.params["momentum_pct"]:
            return None
        
        # Calculate TP/SL
        if signal == TradeSignal.LONG:
            take_profit = current_price * (1 + self.params["tp_pct"])
            stop_loss = current_price * (1 - self.params["sl_pct"])
        else:
            take_profit = current_price * (1 - self.params["tp_pct"])
            stop_loss = current_price * (1 + self.params["sl_pct"])
        
        # Position size (very conservative for scalping)
        position_size = self.calculate_position_size(
            balance, current_price, stop_loss,
            risk_percent=0.003,  # 0.3% risk
            leverage=1
        )
        
        # Confidence based on imbalance strength
        imbalance = max(bullish_ratio, bearish_ratio)
        confidence = min(0.85, 0.5 + (imbalance - 0.7) * 2)
        
        return TradeSetup(
            signal=signal,
            entry_price=current_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
            confidence=confidence,
            metadata={
                "strategy": self.get_name(),
                "bullish_ratio": bullish_ratio,
                "bearish_ratio": bearish_ratio,
                "volume_ratio": current_vol / vol_avg,
                "momentum": momentum,
            }
        )


def get_order_flow_strategy() -> OrderFlowStrategy:
    """Get order flow strategy instance."""
    return OrderFlowStrategy()
