# -*- coding: utf-8 -*-
"""
Volume Profile Breakout Strategy

Trades breakouts through low-volume zones where price moves fast.
Optimized for 1m-5m timeframes.
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, Tuple
from .base import StrategyBase, TradeSetup, TradeSignal


class VolumeProfileStrategy(StrategyBase):
    """
    Volume Profile Breakout Strategy.
    
    Logic:
    - Build volume profile of last N bars
    - Find low-volume price zones (gaps)
    - When price breaks into zone with strong candle
    - Expect fast move through zone
    
    Entry: Strong candle enters low-vol zone
    Exit: Price reaches high-vol zone OR time exit
    """
    
    DEFAULT_PARAMS = {
        "profile_lookback": 100,   # Bars for volume profile
        "num_zones": 20,           # Price zones to analyze
        "low_vol_threshold": 0.5,  # Below 50% avg = low volume zone
        "breakout_vol_mult": 1.5,  # 1.5x volume for breakout
        "candle_size_mult": 1.5,   # Candle body > 1.5x ATR
        "tp_pct": 0.005,           # 0.5% take profit
        "sl_pct": 0.002,           # 0.2% stop loss
    }
    
    def __init__(self, params: Dict[str, Any] = None):
        merged_params = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(merged_params)
    
    def get_name(self) -> str:
        return "volume_profile"
    
    def _build_volume_profile(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Build volume profile: price zones and their volumes."""
        
        lookback = min(self.params["profile_lookback"], len(df) - 1)
        data = df.iloc[-lookback:]
        
        price_min = data['low'].min()
        price_max = data['high'].max()
        
        num_zones = self.params["num_zones"]
        zone_edges = np.linspace(price_min, price_max, num_zones + 1)
        zone_volumes = np.zeros(num_zones)
        
        for _, row in data.iterrows():
            # Distribute volume across price range of candle
            low, high, vol = row['low'], row['high'], row['volume']
            
            for i in range(num_zones):
                zone_low, zone_high = zone_edges[i], zone_edges[i + 1]
                
                # Calculate overlap
                overlap_low = max(low, zone_low)
                overlap_high = min(high, zone_high)
                
                if overlap_high > overlap_low:
                    # Portion of candle in this zone
                    overlap_pct = (overlap_high - overlap_low) / (high - low + 0.0001)
                    zone_volumes[i] += vol * overlap_pct
        
        zone_centers = (zone_edges[:-1] + zone_edges[1:]) / 2
        return zone_centers, zone_volumes
    
    def _find_current_zone(self, price: float, zone_centers: np.ndarray) -> int:
        """Find which zone the current price is in."""
        distances = np.abs(zone_centers - price)
        return np.argmin(distances)
    
    def generate_signal(
        self,
        df: pd.DataFrame,
        balance: float,
        symbol: str = "BTCUSDT"
    ) -> Optional[TradeSetup]:
        """Generate signal based on volume profile breakout."""
        
        if len(df) < self.params["profile_lookback"] + 10:
            return None
        
        current_price = df['close'].iloc[-1]
        prev_price = df['close'].iloc[-2]
        
        # Build volume profile
        zone_centers, zone_volumes = self._build_volume_profile(df.iloc[:-1])
        
        avg_vol = zone_volumes.mean()
        low_vol_threshold = avg_vol * self.params["low_vol_threshold"]
        
        # Find zones with low volume
        low_vol_zones = np.where(zone_volumes < low_vol_threshold)[0]
        
        if len(low_vol_zones) == 0:
            return None
        
        # Check if price is entering a low-volume zone
        current_zone = self._find_current_zone(current_price, zone_centers)
        prev_zone = self._find_current_zone(prev_price, zone_centers)
        
        # Check if we just entered a low-vol zone
        entering_low_vol = (current_zone in low_vol_zones and prev_zone not in low_vol_zones)
        
        if not entering_low_vol:
            return None
        
        # Check breakout volume
        vol_avg = df['volume'].rolling(20).mean().iloc[-1]
        if df['volume'].iloc[-1] < vol_avg * self.params["breakout_vol_mult"]:
            return None
        
        # Check candle size (strong breakout)
        atr = self.get_atr(df)
        candle_body = abs(df['close'].iloc[-1] - df['open'].iloc[-1])
        
        if candle_body < atr * self.params["candle_size_mult"]:
            return None
        
        # Determine direction
        if current_price > prev_price:
            signal = TradeSignal.LONG
        else:
            signal = TradeSignal.SHORT
        
        # Calculate TP/SL
        if signal == TradeSignal.LONG:
            stop_loss = current_price * (1 - self.params["sl_pct"])
            take_profit = current_price * (1 + self.params["tp_pct"])
        else:
            stop_loss = current_price * (1 + self.params["sl_pct"])
            take_profit = current_price * (1 - self.params["tp_pct"])
        
        # Position size
        position_size = self.calculate_position_size(
            balance, current_price, stop_loss,
            risk_percent=0.005,  # 0.5% risk for volume profile
            leverage=1
        )
        
        # Confidence based on zone volume (lower = faster move expected)
        zone_vol = zone_volumes[current_zone]
        vol_ratio = 1 - (zone_vol / avg_vol)  # Higher confidence for lower vol zones
        confidence = min(0.85, 0.55 + vol_ratio * 0.3)
        
        return TradeSetup(
            signal=signal,
            entry_price=current_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
            confidence=confidence,
            metadata={
                "strategy": self.get_name(),
                "zone_index": current_zone,
                "zone_volume": zone_vol,
                "avg_zone_volume": avg_vol,
                "breakout_volume_ratio": df['volume'].iloc[-1] / vol_avg,
            }
        )


def get_volume_profile_strategy() -> VolumeProfileStrategy:
    """Get volume profile strategy instance."""
    return VolumeProfileStrategy()
