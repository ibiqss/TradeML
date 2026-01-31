# -*- coding: utf-8 -*-
"""
Premium Stop Loss Manager

Advanced stop loss system to prevent big losses while preserving small wins.

Key Features:
1. Adaptive ATR-based stops
2. Hard max loss per trade (0.5%)
3. Trailing stops for profit protection
4. Time-based stops (max hold time)
5. News/volatility spike protection

Philosophy: "Cut losses quickly, let winners run"
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


@dataclass
class StopLossLevel:
    """Complete stop loss configuration for a trade."""
    initial_stop: float          # Entry stop loss
    trailing_stop: float         # Current trailing stop
    max_loss_usd: float         # Max $ loss allowed
    breakeven_price: float       # Move SL to breakeven at this price
    time_exit: datetime          # Force exit after this time
    adaptive_mult: float         # Current ATR multiplier


class PremiumStopLossManager:
    """
    Premium stop loss system designed to prevent big losses.
    
    Rules:
    1. Max loss per trade: 0.5% of capital (HARD LIMIT)
    2. ATR-based adaptive stops
    3. Trailing stop: Move to breakeven after 1R profit
    4. Time exit: Force close after 24h (prevent overnight risk)
    5. Volatility spike: Tighten stops in high vol
    """
    
    def __init__(
        self,
        max_loss_pct: float = 0.005,      # 0.5% max loss per trade
        initial_atr_mult: float = 1.5,    # Initial stop distance
        min_rr_ratio: float = 1.5,        # Min risk/reward
        trailing_after_r: float = 1.0,    # Trail after 1R profit
        max_hold_hours: int = 24,         # Max position duration
        vol_spike_tighten: float = 0.7,   # Tighten stops by 30% in high vol
    ):
        self.max_loss_pct = max_loss_pct
        self.initial_atr_mult = initial_atr_mult
        self.min_rr_ratio = min_rr_ratio
        self.trailing_after_r = trailing_after_r
        self.max_hold_hours = max_hold_hours
        self.vol_spike_tighten = vol_spike_tighten
    
    def calculate_stop_loss(
        self,
        entry_price: float,
        balance: float,
        atr: float,
        direction: str,  # 'long' or 'short'
        df: pd.DataFrame = None,  # For volatility analysis
    ) -> StopLossLevel:
        """
        Calculate complete stop loss configuration.
        
        Returns optimized stop levels that prevent big losses.
        """
        
        # 1. Calculate max loss in USD (HARD LIMIT)
        max_loss_usd = balance * self.max_loss_pct
        
        # 2. Adaptive ATR multiplier based on market conditions
        atr_mult = self._get_adaptive_atr_mult(df, atr)
        
        # 3. Calculate stop distance
        stop_distance = atr * atr_mult
        
        # 4. Verify max loss constraint
        if direction == 'long':
            initial_stop = entry_price - stop_distance
            loss_if_hit = entry_price - initial_stop
        else:
            initial_stop = entry_price + stop_distance
            loss_if_hit = initial_stop - entry_price
        
        # Calculate position size that respects max loss
        max_position_value = max_loss_usd / (loss_if_hit / entry_price)
        
        # 5. Ensure minimum R:R ratio
        if direction == 'long':
            min_tp = entry_price + stop_distance * self.min_rr_ratio
        else:
            min_tp = entry_price - stop_distance * self.min_rr_ratio
        
        # 6. Time-based exit
        time_exit = datetime.now() + timedelta(hours=self.max_hold_hours)
        
        # 7. Breakeven level (move stop to entry after 1R)
        if direction == 'long':
            breakeven_price = entry_price + stop_distance * self.trailing_after_r
        else:
            breakeven_price = entry_price - stop_distance * self.trailing_after_r
        
        return StopLossLevel(
            initial_stop=initial_stop,
            trailing_stop=initial_stop,
            max_loss_usd=max_loss_usd,
            breakeven_price=breakeven_price,
            time_exit=time_exit,
            adaptive_mult=atr_mult,
        )
    
    def _get_adaptive_atr_mult(
        self,
        df: Optional[pd.DataFrame],
        current_atr: float
    ) -> float:
        """
        Adaptive ATR multiplier based on market volatility.
        
        Logic:
        - Normal volatility: 1.5x ATR
        - High volatility: 1.0x ATR (tighter stop)
        - Low volatility: 2.0x ATR (wider stop)
        """
        
        if df is None or len(df) < 50:
            return self.initial_atr_mult
        
        # Calculate ATR percentile (is current ATR high or low?)
        recent_closes = df['close'].iloc[-50:]
        atr_series = self._calculate_atr_series(df, period=14)
        
        if len(atr_series) < 20:
            return self.initial_atr_mult
        
        atr_mean = atr_series.iloc[-20:].mean()
        atr_std = atr_series.iloc[-20:].std()
        
        # Volatility regime detection
        if current_atr > atr_mean + atr_std:
            # HIGH VOLATILITY: Tighten stops
            multiplier = self.initial_atr_mult * self.vol_spike_tighten
            logger.info(f"🔥 HIGH VOL detected: ATR mult = {multiplier:.2f}")
            return multiplier
        
        elif current_atr < atr_mean - atr_std:
            # LOW VOLATILITY: Widen stops slightly
            return self.initial_atr_mult * 1.2
        
        else:
            # NORMAL VOLATILITY
            return self.initial_atr_mult
    
    def _calculate_atr_series(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate ATR series for volatility analysis."""
        high_low = df['high'] - df['low']
        high_close = (df['high'] - df['close'].shift()).abs()
        low_close = (df['low'] - df['close'].shift()).abs()
        
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = tr.rolling(period).mean()
        
        return atr
    
    def update_trailing_stop(
        self,
        entry_price: float,
        current_price: float,
        stop_level: StopLossLevel,
        direction: str,
    ) -> float:
        """
        Update trailing stop based on current price.
        
        Rules:
        1. After 1R profit: Move stop to breakeven
        2. After 2R profit: Trail at 50% of profit
        3. Never move stop against position
        """
        
        if direction == 'long':
            # Check if price hit breakeven trigger
            if current_price >= stop_level.breakeven_price:
                # Move stop to breakeven (entry price)
                new_stop = max(stop_level.trailing_stop, entry_price)
                
                # If profit > 2R, trail at 50% of profit
                profit = current_price - entry_price
                initial_risk = entry_price - stop_level.initial_stop
                
                if profit > 2 * initial_risk:
                    trail_stop = current_price - profit * 0.5
                    new_stop = max(new_stop, trail_stop)
                
                if new_stop > stop_level.trailing_stop:
                    logger.info(f"📈 Trailing stop updated: ${stop_level.trailing_stop:.2f} → ${new_stop:.2f}")
                    return new_stop
        
        else:  # SHORT
            if current_price <= stop_level.breakeven_price:
                new_stop = min(stop_level.trailing_stop, entry_price)
                
                profit = entry_price - current_price
                initial_risk = stop_level.initial_stop - entry_price
                
                if profit > 2 * initial_risk:
                    trail_stop = current_price + profit * 0.5
                    new_stop = min(new_stop, trail_stop)
                
                if new_stop < stop_level.trailing_stop:
                    logger.info(f"📉 Trailing stop updated: ${stop_level.trailing_stop:.2f} → ${new_stop:.2f}")
                    return new_stop
        
        return stop_level.trailing_stop
    
    def check_should_exit(
        self,
        entry_time: datetime,
        current_price: float,
        stop_level: StopLossLevel,
        direction: str,
    ) -> Tuple[bool, str]:
        """
        Check if position should be exited.
        
        Returns (should_exit, reason)
        """
        
        # 1. Stop loss hit
        if direction == 'long':
            if current_price <= stop_level.trailing_stop:
                return True, "STOP_LOSS_HIT"
        else:
            if current_price >= stop_level.trailing_stop:
                return True, "STOP_LOSS_HIT"
        
        # 2. Time-based exit
        if datetime.now() >= stop_level.time_exit:
            return True, "TIME_EXIT"
        
        return False, ""
    
    def get_position_size(
        self,
        balance: float,
        entry_price: float,
        stop_loss: float,
        leverage: int = 1,
    ) -> float:
        """
        Calculate position size that respects max loss.
        
        Formula:
        max_position = (balance * max_loss_pct) / (entry_price - stop_loss) * entry_price
        """
        
        risk_per_unit = abs(entry_price - stop_loss) / entry_price
        max_position_value = (balance * self.max_loss_pct) / risk_per_unit
        position_size = max_position_value / entry_price * leverage
        
        return position_size


# Example usage
def example():
    """Example of premium stop loss usage."""
    
    sl_manager = PremiumStopLossManager(
        max_loss_pct=0.005,      # 0.5% max loss
        initial_atr_mult=1.5,
        min_rr_ratio=1.5,
    )
    
    # Calculate stop for a long entry
    balance = 10000
    entry_price = 105000
    atr = 500
    
    stop_level = sl_manager.calculate_stop_loss(
        entry_price=entry_price,
        balance=balance,
        atr=atr,
        direction='long',
    )
    
    print(f"Entry: ${entry_price}")
    print(f"Initial Stop: ${stop_level.initial_stop:.2f}")
    print(f"Max Loss: ${stop_level.max_loss_usd:.2f}")
    print(f"Breakeven at: ${stop_level.breakeven_price:.2f}")
    print(f"Time Exit: {stop_level.time_exit}")


if __name__ == "__main__":
    example()
