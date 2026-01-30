# -*- coding: utf-8 -*-
"""
Liquidity Grab Reversal Strategy

Detects stop hunts and trades the reversal.
Optimized for 1m-5m timeframes.
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
from .base import StrategyBase, TradeSetup, TradeSignal


class LiquidityGrabStrategy(StrategyBase):
    """
    Liquidity Grab + Reversal Strategy.
    
    Logic:
    - Find recent swing high/low
    - Price breaks beyond swing (stop hunt)
    - Quick reversal back inside (liquidity grab complete)
    - Enter reversal direction
    
    This exploits whale behavior: hunt stops, then move opposite.
    """
    
    DEFAULT_PARAMS = {
        "swing_lookback": 20,      # Bars for swing detection
        "grab_threshold": 0.001,   # 0.1% beyond swing
        "reversal_bars": 2,        # Max bars to reverse
        "volume_spike": 2.0,       # 2x volume on grab
        "rsi_extreme": 35,         # RSI threshold (relaxed)
        "tp_pct": 0.003,           # 0.30% take profit (OPTIMIZED)
        "sl_pct": 0.0025,          # 0.25% stop loss (OPTIMIZED)
    }
    
    def __init__(self, params: Dict[str, Any] = None):
        merged_params = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(merged_params)
    
    def get_name(self) -> str:
        return "liquidity_grab"
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> float:
        """Calculate RSI."""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        
        rs = gain / loss.replace(0, 0.0001)
        rsi = 100 - (100 / (1 + rs))
        return rsi.iloc[-1]
    
    def _find_swing_low(self, df: pd.DataFrame, lookback: int) -> float:
        """Find recent swing low."""
        return df['low'].iloc[-lookback:-1].min()
    
    def _find_swing_high(self, df: pd.DataFrame, lookback: int) -> float:
        """Find recent swing high."""
        return df['high'].iloc[-lookback:-1].max()
    
    def generate_signal(
        self,
        df: pd.DataFrame,
        balance: float,
        symbol: str = "BTCUSDT"
    ) -> Optional[TradeSetup]:
        """Generate signal based on liquidity grab reversal."""
        
        lookback = self.params["swing_lookback"]
        if len(df) < lookback + 10:
            return None
        
        current_price = df['close'].iloc[-1]
        current_low = df['low'].iloc[-1]
        current_high = df['high'].iloc[-1]
        prev_close = df['close'].iloc[-2]
        
        swing_low = self._find_swing_low(df, lookback)
        swing_high = self._find_swing_high(df, lookback)
        
        signal = None
        
        # LONG: Liquidity grab below swing low
        # Price went below swing, then closed back above
        grab_below = current_low < swing_low * (1 - self.params["grab_threshold"])
        reversed_up = current_price > swing_low
        
        if grab_below and reversed_up:
            # Check volume spike
            vol_avg = df['volume'].rolling(20).mean().iloc[-1]
            if df['volume'].iloc[-1] > vol_avg * self.params["volume_spike"]:
                # Check RSI oversold
                rsi = self._calculate_rsi(df['close'])
                if rsi < self.params["rsi_extreme"]:
                    signal = TradeSignal.LONG
        
        # SHORT: Liquidity grab above swing high
        grab_above = current_high > swing_high * (1 + self.params["grab_threshold"])
        reversed_down = current_price < swing_high
        
        if grab_above and reversed_down:
            vol_avg = df['volume'].rolling(20).mean().iloc[-1]
            if df['volume'].iloc[-1] > vol_avg * self.params["volume_spike"]:
                rsi = self._calculate_rsi(df['close'])
                if rsi > (100 - self.params["rsi_extreme"]):
                    signal = TradeSignal.SHORT
        
        if signal is None:
            return None
        
        # Calculate TP/SL
        if signal == TradeSignal.LONG:
            stop_loss = current_low * (1 - self.params["sl_pct"])
            take_profit = current_price * (1 + self.params["tp_pct"])
        else:
            stop_loss = current_high * (1 + self.params["sl_pct"])
            take_profit = current_price * (1 - self.params["tp_pct"])
        
        # Position size
        position_size = self.calculate_position_size(
            balance, current_price, stop_loss,
            risk_percent=0.004,  # 0.4% risk (slightly higher for this pattern)
            leverage=1
        )
        
        # Confidence based on volume and RSI extremity
        rsi = self._calculate_rsi(df['close'])
        vol_ratio = df['volume'].iloc[-1] / df['volume'].rolling(20).mean().iloc[-1]
        
        if signal == TradeSignal.LONG:
            rsi_strength = (self.params["rsi_extreme"] - rsi) / self.params["rsi_extreme"]
        else:
            rsi_strength = (rsi - (100 - self.params["rsi_extreme"])) / self.params["rsi_extreme"]
        
        confidence = min(0.9, 0.6 + rsi_strength * 0.2 + (vol_ratio - 2) * 0.05)
        
        return TradeSetup(
            signal=signal,
            entry_price=current_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
            confidence=confidence,
            metadata={
                "strategy": self.get_name(),
                "swing_low": swing_low,
                "swing_high": swing_high,
                "grab_type": "below" if signal == TradeSignal.LONG else "above",
                "rsi": rsi,
                "volume_ratio": vol_ratio,
            }
        )


def get_liquidity_grab_strategy() -> LiquidityGrabStrategy:
    """Get liquidity grab strategy instance."""
    return LiquidityGrabStrategy()
