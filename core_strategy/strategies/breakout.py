"""
Breakout Strategy

Squeeze breakout strategy (existing logic, refactored).
"""

import pandas as pd
from typing import Optional, Dict, Any
from .base import StrategyBase, TradeSetup, TradeSignal


class BreakoutStrategy(StrategyBase):
    """
    Squeeze Breakout Strategy.
    
    Detects when Bollinger Bands are inside Keltner Channels (squeeze),
    then trades the breakout direction.
    
    Signals:
    - LONG: Squeeze releases with bullish momentum
    - SHORT: Squeeze releases with bearish momentum
    """
    
    DEFAULT_PARAMS = {
        "bb_period": 20,
        "bb_std": 2.0,
        "keltner_period": 20,
        "keltner_atr_mult": 1.5,  # Stricter squeeze detection
        "min_squeeze_bars": 3,    # Require proper squeeze buildup
        "atr_multiplier": 2.0,
        "risk_reward": 1.5,       # 1.5:1 R/R ratio
    }
    
    def __init__(self, params: Dict[str, Any] = None):
        merged_params = {**self.DEFAULT_PARAMS, **(params or {})}
        super().__init__(merged_params)
    
    def get_name(self) -> str:
        return "squeeze_breakout"
    
    def _detect_squeeze(self, df: pd.DataFrame):
        """Detect squeeze condition (BB inside Keltner)."""
        close = df['close']
        high = df['high']
        low = df['low']
        
        # Bollinger Bands
        bb_sma = close.rolling(self.params["bb_period"]).mean()
        bb_std = close.rolling(self.params["bb_period"]).std()
        bb_upper = bb_sma + (bb_std * self.params["bb_std"])
        bb_lower = bb_sma - (bb_std * self.params["bb_std"])
        
        # Keltner Channels
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        atr = tr.rolling(self.params["keltner_period"]).mean()
        
        kc_middle = close.rolling(self.params["keltner_period"]).mean()
        kc_upper = kc_middle + (atr * self.params["keltner_atr_mult"])
        kc_lower = kc_middle - (atr * self.params["keltner_atr_mult"])
        
        # Squeeze when BB is inside KC
        squeeze = (bb_lower > kc_lower) & (bb_upper < kc_upper)
        
        # Momentum (simple: close vs kc_middle)
        momentum = close - kc_middle
        
        return {
            "squeeze": squeeze,
            "momentum": momentum,
            "bb_upper": bb_upper,
            "bb_lower": bb_lower,
            "kc_upper": kc_upper,
            "kc_lower": kc_lower,
            "atr": atr,
        }
    
    def generate_signal(
        self,
        df: pd.DataFrame,
        balance: float,
        symbol: str = "BTCUSDT"
    ) -> Optional[TradeSetup]:
        """Generate signal on squeeze breakout."""
        
        min_bars = max(self.params["bb_period"], self.params["keltner_period"]) + 10
        if len(df) < min_bars:
            return None
        
        squeeze_data = self._detect_squeeze(df)
        
        squeeze = squeeze_data['squeeze']
        momentum = squeeze_data['momentum']
        atr = squeeze_data['atr'].iloc[-1]
        current_price = df['close'].iloc[-1]
        
        # Count recent squeeze bars
        recent_squeeze = squeeze.iloc[-self.params["min_squeeze_bars"]-1:-1]
        squeeze_count = recent_squeeze.sum()
        
        # Was in squeeze, now breaking out
        was_in_squeeze = squeeze_count >= self.params["min_squeeze_bars"]
        is_breaking_out = not squeeze.iloc[-1]  # Squeeze released
        
        if not (was_in_squeeze and is_breaking_out):
            return None
        
        # Determine direction from momentum
        curr_momentum = momentum.iloc[-1]
        prev_momentum = momentum.iloc[-2]
        
        signal = None
        
        if curr_momentum > 0 and curr_momentum > prev_momentum:
            signal = TradeSignal.LONG
        elif curr_momentum < 0 and curr_momentum < prev_momentum:
            signal = TradeSignal.SHORT
        
        if signal is None:
            return None
        
        # Calculate SL/TP
        atr_sl = atr * self.params["atr_multiplier"]
        atr_tp = atr_sl * self.params["risk_reward"]
        
        if signal == TradeSignal.LONG:
            stop_loss = current_price - atr_sl
            take_profit = current_price + atr_tp
        else:
            stop_loss = current_price + atr_sl
            take_profit = current_price - atr_tp
        
        position_size = self.calculate_position_size(
            balance, current_price, stop_loss,
            risk_percent=0.008,  # 0.8% risk
            leverage=1  # 1.5x max leverage
        )
        
        # Confidence based on squeeze duration
        confidence = min(0.9, 0.5 + squeeze_count * 0.05)
        
        return TradeSetup(
            signal=signal,
            entry_price=current_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
            confidence=confidence,
            metadata={
                "strategy": self.get_name(),
                "squeeze_bars": int(squeeze_count),
                "momentum": curr_momentum,
                "atr": atr,
            }
        )


# TF-specific parameter presets (stricter for quality breakouts)
TF_PARAMS = {
    "1m": {"min_squeeze_bars": 2, "atr_multiplier": 2.0, "risk_reward": 1.5, "keltner_atr_mult": 1.3},
    "3m": {"min_squeeze_bars": 3, "atr_multiplier": 2.0, "risk_reward": 1.5, "keltner_atr_mult": 1.4},
    "5m": {"min_squeeze_bars": 4, "atr_multiplier": 2.0, "risk_reward": 1.5, "keltner_atr_mult": 1.5},
}


def get_breakout_for_tf(interval: str) -> BreakoutStrategy:
    """Get breakout strategy optimized for specific timeframe."""
    params = TF_PARAMS.get(interval, BreakoutStrategy.DEFAULT_PARAMS)
    return BreakoutStrategy(params)
