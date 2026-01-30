"""
Mean Reversion Strategy

Bollinger Bands-based mean reversion for scalping.
"""

import pandas as pd
from typing import Optional, Dict, Any
from .base import StrategyBase, TradeSetup, TradeSignal


class MeanReversionStrategy(StrategyBase):
    """
    Bollinger Bands Mean Reversion Strategy.
    
    Signals:
    - LONG: Price touches lower band (%B < 0.1), expecting bounce
    - SHORT: Price touches upper band (%B > 0.9), expecting pullback
    
    Best for ranging/consolidating markets.
    """
    
    DEFAULT_PARAMS = {
        "bb_period": 20,
        "bb_std": 2.0,
        "oversold_threshold": 0.1,    # Stricter - only extreme oversold
        "overbought_threshold": 0.9,  # Stricter - only extreme overbought
        "atr_multiplier": 2.0,        # Widened for safer stops
        "risk_reward": 1.5,
    }
    
    def __init__(self, params: Dict[str, Any] = None):
        merged_params = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(merged_params)
    
    def get_name(self) -> str:
        return "mean_reversion_bb"
    
    def _calculate_bollinger(self, df: pd.DataFrame):
        """Calculate Bollinger Bands and %B."""
        close = df['close']
        period = self.params["bb_period"]
        std_mult = self.params["bb_std"]
        
        sma = close.rolling(period).mean()
        std = close.rolling(period).std()
        
        upper = sma + (std * std_mult)
        lower = sma - (std * std_mult)
        
        # %B indicator: (price - lower) / (upper - lower)
        percent_b = (close - lower) / (upper - lower)
        
        return {
            "sma": sma,
            "upper": upper,
            "lower": lower,
            "percent_b": percent_b,
            "bandwidth": (upper - lower) / sma,
        }
    
    def generate_signal(
        self,
        df: pd.DataFrame,
        balance: float,
        symbol: str = "BTCUSDT"
    ) -> Optional[TradeSetup]:
        """Generate signal based on Bollinger Band extremes."""
        
        if len(df) < self.params["bb_period"] + 5:
            return None
        
        bb = self._calculate_bollinger(df)
        
        current_price = df['close'].iloc[-1]
        percent_b = bb['percent_b'].iloc[-1]
        sma = bb['sma'].iloc[-1]
        atr = self.get_atr(df)
        
        signal = None
        
        # Oversold - expect bounce up
        if percent_b < self.params["oversold_threshold"]:
            signal = TradeSignal.LONG
        
        # Overbought - expect pullback
        elif percent_b > self.params["overbought_threshold"]:
            signal = TradeSignal.SHORT
        
        if signal is None:
            return None
        
        # Calculate SL/TP
        atr_sl = atr * self.params["atr_multiplier"]
        atr_tp = atr_sl * self.params["risk_reward"]
        
        if signal == TradeSignal.LONG:
            stop_loss = current_price - atr_sl
            # Target: SMA (mean) if above entry, else ATR-based
            if sma > current_price:
                take_profit = sma
            else:
                take_profit = current_price + atr_tp
        else:  # SHORT
            stop_loss = current_price + atr_sl
            # Target: SMA (mean) if below entry, else ATR-based
            if sma < current_price:
                take_profit = sma
            else:
                take_profit = current_price - atr_tp
        
        # Position size (conservative risk)
        position_size = self.calculate_position_size(
            balance, current_price, stop_loss,
            risk_percent=0.008,  # 0.8% risk
            leverage=1  # 1.5x max leverage
        )
        
        # Confidence based on how extreme %B is
        if signal == TradeSignal.LONG:
            extremeness = self.params["oversold_threshold"] - percent_b
        else:
            extremeness = percent_b - self.params["overbought_threshold"]
        
        confidence = min(0.85, 0.5 + extremeness * 3)
        
        return TradeSetup(
            signal=signal,
            entry_price=current_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
            confidence=confidence,
            metadata={
                "strategy": self.get_name(),
                "percent_b": percent_b,
                "sma": sma,
                "bandwidth": bb['bandwidth'].iloc[-1],
                "atr": atr,
            }
        )


# TF-specific parameter presets (stricter thresholds)
TF_PARAMS = {
    "1m": {"bb_period": 15, "bb_std": 2.0, "atr_multiplier": 2.0, "oversold_threshold": 0.1, "overbought_threshold": 0.9},
    "3m": {"bb_period": 18, "bb_std": 2.0, "atr_multiplier": 2.0, "oversold_threshold": 0.1, "overbought_threshold": 0.9},
    "5m": {"bb_period": 20, "bb_std": 2.0, "atr_multiplier": 2.0, "oversold_threshold": 0.1, "overbought_threshold": 0.9},
}


def get_mean_reversion_for_tf(interval: str) -> MeanReversionStrategy:
    """Get mean reversion strategy optimized for specific timeframe."""
    params = TF_PARAMS.get(interval, MeanReversionStrategy.DEFAULT_PARAMS)
    return MeanReversionStrategy(params)
