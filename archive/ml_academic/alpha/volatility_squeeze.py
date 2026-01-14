"""
Volatility Squeeze Detection

Detects low volatility compression before expansion.
Provides structural edge based on volatility mean reversion.
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple
from dataclasses import dataclass
from enum import Enum


class SqueezeState(Enum):
    """Volatility squeeze state."""
    NO_SQUEEZE = "no_squeeze"
    SQUEEZE_FORMING = "squeeze_forming"
    SQUEEZE_ACTIVE = "squeeze_active"
    SQUEEZE_FIRING = "squeeze_firing"  # Breakout starting


@dataclass
class SqueezeSignal:
    """Volatility squeeze analysis result."""
    state: SqueezeState
    squeeze_bars: int  # How long in squeeze
    predicted_direction: int  # 1=up, -1=down, 0=unknown
    expansion_probability: float
    bollinger_bandwidth: float
    momentum_direction: int


class VolatilitySqueezeDetector:
    """
    Volatility Squeeze → Expansion Pattern Detector.
    
    Based on John Carter's TTM Squeeze indicator.
    
    Core Concept:
    - Bollinger Bands inside Keltner Channels = Squeeze
    - When BB expands outside KC = Squeeze fires
    
    Statistical Edge:
    - Volatility is mean-reverting (GARCH effect)
    - Low vol periods precede large moves (7-12% edge)
    - Direction predicted by momentum oscillator
    
    Mathematical Basis:
    σ(t) → μ_σ as volatility mean-reverts
    P(large move | squeeze) > P(large move | no squeeze)
    """
    
    def __init__(
        self,
        bb_length: int = 20,
        bb_mult: float = 2.0,
        kc_length: int = 20,
        kc_mult: float = 1.5,
        momentum_length: int = 12,
    ):
        self.bb_length = bb_length
        self.bb_mult = bb_mult
        self.kc_length = kc_length
        self.kc_mult = kc_mult
        self.momentum_length = momentum_length
    
    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Full squeeze analysis on OHLCV data.
        
        Returns DataFrame with squeeze metrics.
        """
        result = pd.DataFrame(index=df.index)
        
        # Bollinger Bands
        bb_mid = df['close'].rolling(self.bb_length).mean()
        bb_std = df['close'].rolling(self.bb_length).std()
        result['bb_upper'] = bb_mid + self.bb_mult * bb_std
        result['bb_lower'] = bb_mid - self.bb_mult * bb_std
        result['bb_bandwidth'] = (result['bb_upper'] - result['bb_lower']) / bb_mid
        
        # Keltner Channels (using ATR)
        tr = self._true_range(df)
        atr = tr.rolling(self.kc_length).mean()
        kc_mid = df['close'].rolling(self.kc_length).mean()
        result['kc_upper'] = kc_mid + self.kc_mult * atr
        result['kc_lower'] = kc_mid - self.kc_mult * atr
        
        # Squeeze detection: BB inside KC
        result['squeeze_on'] = (
            (result['bb_lower'] > result['kc_lower']) &
            (result['bb_upper'] < result['kc_upper'])
        )
        
        # Momentum (linear regression of price)
        result['momentum'] = self._calculate_momentum(df['close'])
        result['momentum_direction'] = np.sign(result['momentum'])
        
        # Squeeze firing: BB was inside KC, now expanding
        result['squeeze_off'] = ~result['squeeze_on']
        result['squeeze_fired'] = (
            result['squeeze_off'] &
            result['squeeze_on'].shift(1).fillna(False)
        )
        
        # Count consecutive squeeze bars
        result['squeeze_bars'] = self._count_consecutive(result['squeeze_on'])
        
        # Bandwidth percentile (historical context)
        result['bandwidth_pct'] = result['bb_bandwidth'].rolling(100).apply(
            lambda x: (x.iloc[-1] - x.min()) / (x.max() - x.min() + 1e-10)
        )
        
        return result
    
    def _true_range(self, df: pd.DataFrame) -> pd.Series:
        """Calculate True Range."""
        high = df['high']
        low = df['low']
        close_prev = df['close'].shift(1)
        
        tr1 = high - low
        tr2 = abs(high - close_prev)
        tr3 = abs(low - close_prev)
        
        return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    
    def _calculate_momentum(self, prices: pd.Series) -> pd.Series:
        """
        Calculate momentum using linear regression slope.
        
        Positive slope = upward momentum
        Negative slope = downward momentum
        """
        momentum = pd.Series(index=prices.index, dtype=float)
        
        for i in range(self.momentum_length, len(prices)):
            y = prices.iloc[i-self.momentum_length:i].values
            x = np.arange(self.momentum_length)
            
            # Linear regression slope
            slope = np.polyfit(x, y, 1)[0]
            momentum.iloc[i] = slope
        
        return momentum
    
    def _count_consecutive(self, condition: pd.Series) -> pd.Series:
        """Count consecutive True values."""
        count = pd.Series(index=condition.index, dtype=int)
        
        current_count = 0
        for i, val in enumerate(condition):
            if val:
                current_count += 1
            else:
                current_count = 0
            count.iloc[i] = current_count
        
        return count
    
    def get_signal(self, df: pd.DataFrame) -> SqueezeSignal:
        """
        Get current squeeze signal.
        
        Returns structured signal for strategy integration.
        """
        if len(df) < max(self.bb_length, self.kc_length, self.momentum_length) + 10:
            return SqueezeSignal(
                state=SqueezeState.NO_SQUEEZE,
                squeeze_bars=0,
                predicted_direction=0,
                expansion_probability=0.0,
                bollinger_bandwidth=0.0,
                momentum_direction=0,
            )
        
        analysis = self.analyze(df)
        latest = analysis.iloc[-1]
        
        # Determine state
        if latest['squeeze_fired']:
            state = SqueezeState.SQUEEZE_FIRING
        elif latest['squeeze_on']:
            if latest['squeeze_bars'] > 6:
                state = SqueezeState.SQUEEZE_ACTIVE
            else:
                state = SqueezeState.SQUEEZE_FORMING
        else:
            state = SqueezeState.NO_SQUEEZE
        
        # Predicted direction based on momentum
        momentum_dir = int(latest['momentum_direction']) if pd.notna(latest['momentum_direction']) else 0
        
        # Expansion probability increases with squeeze duration
        squeeze_bars = int(latest['squeeze_bars'])
        if squeeze_bars > 0:
            # Probability increases with time in squeeze
            expansion_prob = min(0.5 + squeeze_bars * 0.05, 0.95)
        else:
            expansion_prob = 0.2
        
        return SqueezeSignal(
            state=state,
            squeeze_bars=squeeze_bars,
            predicted_direction=momentum_dir,
            expansion_probability=expansion_prob,
            bollinger_bandwidth=float(latest['bb_bandwidth']) if pd.notna(latest['bb_bandwidth']) else 0,
            momentum_direction=momentum_dir,
        )
    
    def should_trade(self, df: pd.DataFrame) -> Tuple[bool, int, float]:
        """
        Determine if squeeze provides trading opportunity.
        
        Returns:
            (should_trade, direction, confidence)
        """
        signal = self.get_signal(df)
        
        if signal.state == SqueezeState.SQUEEZE_FIRING:
            # Best opportunity: squeeze just fired
            return True, signal.predicted_direction, 0.8
        
        elif signal.state == SqueezeState.SQUEEZE_ACTIVE and signal.squeeze_bars > 8:
            # Extended squeeze, prepare for breakout
            return True, signal.predicted_direction, 0.6
        
        else:
            return False, 0, 0.0
