"""
Momentum Strategy

EMA crossover-based momentum strategy for short timeframes.
"""

import pandas as pd
from typing import Optional, Dict, Any
from .base import StrategyBase, TradeSetup, TradeSignal


class MomentumStrategy(StrategyBase):
    """
    EMA Crossover Momentum Strategy.
    
    Signals:
    - LONG: Fast EMA crosses above Slow EMA
    - SHORT: Fast EMA crosses below Slow EMA
    
    Default params optimized for 1-5 minute timeframes.
    """
    
    DEFAULT_PARAMS = {
        "fast_period": 9,
        "slow_period": 21,
        "atr_multiplier": 2.0,  # Widened for better SL
        "risk_reward": 1.5,     # 1.5:1 R/R ratio
        "min_trend_strength": 0.001,  # 0.1% minimum EMA separation (10x stricter)
    }
    
    def __init__(self, params: Dict[str, Any] = None):
        merged_params = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(merged_params)
    
    def get_name(self) -> str:
        return "momentum_ema"
    
    def generate_signal(
        self,
        df: pd.DataFrame,
        balance: float,
        symbol: str = "BTCUSDT"
    ) -> Optional[TradeSetup]:
        """Generate signal based on EMA crossover."""
        
        if len(df) < self.params["slow_period"] + 5:
            return None
        
        # Calculate EMAs
        fast = df['close'].ewm(span=self.params["fast_period"], adjust=False).mean()
        slow = df['close'].ewm(span=self.params["slow_period"], adjust=False).mean()
        
        # Current and previous values
        fast_curr = fast.iloc[-1]
        fast_prev = fast.iloc[-2]
        slow_curr = slow.iloc[-1]
        slow_prev = slow.iloc[-2]
        
        current_price = df['close'].iloc[-1]
        atr = self.get_atr(df)
        
        # Check for momentum alignment (EMA-based, no crossover required)
        signal = None
        separation = 0.0
        
        # Bullish: fast EMA above slow EMA with sufficient separation
        if fast_curr > slow_curr:
            separation = (fast_curr - slow_curr) / current_price
            if separation >= self.params["min_trend_strength"]:
                signal = TradeSignal.LONG
        
        # Bearish: fast EMA below slow EMA with sufficient separation  
        elif fast_curr < slow_curr:
            separation = (slow_curr - fast_curr) / current_price
            if separation >= self.params["min_trend_strength"]:
                signal = TradeSignal.SHORT
        
        # No fallback - only take quality signals
        if signal is None:
            return None
        
        # PHASE C: Volatility-adaptive TP/SL
        atr_pct = (atr / current_price) * 100
        
        # Dynamic multipliers based on volatility
        if atr_pct < 0.5:  # Low volatility
            sl_multiplier = 1.5
            rr_ratio = 2.0  # Tighter targets
        elif atr_pct < 1.0:  # Medium volatility
            sl_multiplier = 2.0
            rr_ratio = 1.8
        elif atr_pct < 2.0:  # High volatility
            sl_multiplier = 2.5
            rr_ratio = 1.5  # Wider stops, take profits faster
        else:  # Extreme volatility
            sl_multiplier = 3.0
            rr_ratio = 1.2  # Very wide stops, quick exits
        
        atr_sl = atr * sl_multiplier
        atr_tp = atr_sl * rr_ratio
        
        if signal == TradeSignal.LONG:
            stop_loss = current_price - atr_sl
            take_profit = current_price + atr_tp
        else:
            stop_loss = current_price + atr_sl
            take_profit = current_price - atr_tp
        
        # Position size (conservative risk)
        position_size = self.calculate_position_size(
            balance, current_price, stop_loss,
            risk_percent=0.008,  # 0.8% risk
            leverage=1  # 1.5x max leverage
        )
        
        # Confidence based on trend strength
        trend_strength = abs(fast_curr - slow_curr) / current_price
        confidence = min(0.9, 0.5 + trend_strength * 50)  # Stricter confidence scaling
        
        return TradeSetup(
            signal=signal,
            entry_price=current_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
            confidence=confidence,
            metadata={
                "strategy": self.get_name(),
                "fast_ema": fast_curr,
                "slow_ema": slow_curr,
                "atr": atr,
                "trend_strength": trend_strength,
                "separation_pct": separation * 100,
            }
        )


# TF-specific parameter presets (10x stricter thresholds)
TF_PARAMS = {
    "1m": {"fast_period": 5, "slow_period": 13, "atr_multiplier": 2.0, "min_trend_strength": 0.0008},
    "3m": {"fast_period": 7, "slow_period": 17, "atr_multiplier": 2.0, "min_trend_strength": 0.001},
    "5m": {"fast_period": 9, "slow_period": 21, "atr_multiplier": 2.0, "min_trend_strength": 0.0012},
}


def get_momentum_for_tf(interval: str) -> MomentumStrategy:
    """Get momentum strategy optimized for specific timeframe."""
    params = TF_PARAMS.get(interval, MomentumStrategy.DEFAULT_PARAMS)
    return MomentumStrategy(params)
