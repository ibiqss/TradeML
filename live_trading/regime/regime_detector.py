"""
Market Regime Detection

Rule-based regime classification without ML.
Prevents trading the right setup in the wrong market.
"""

from enum import Enum
from dataclasses import dataclass
from typing import Optional, Tuple
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


class TrendStrength(Enum):
    """Trend strength classification."""
    STRONG = "strong"      # ADX > 30
    WEAK = "weak"          # ADX 20-30
    NONE = "none"          # ADX < 20


class VolatilityRegime(Enum):
    """Volatility regime classification."""
    LOW = "low"            # ATR < 0.5x normal
    NORMAL = "normal"      # ATR 0.5x - 2x normal
    HIGH = "high"          # ATR 2x - 3x normal
    EXTREME = "extreme"    # ATR > 3x normal


class MarketRegime(Enum):
    """Overall market regime."""
    STRONG_TREND = "strong_trend"  # Trade full size
    WEAK_TREND = "weak_trend"      # Trade half size
    RANGE = "range"                # No trade
    VOLATILE = "volatile"          # No trade
    DEAD = "dead"                  # No trade


@dataclass
class RegimeAnalysis:
    """Result of regime analysis."""
    regime: MarketRegime
    trend_strength: TrendStrength
    volatility: VolatilityRegime
    adx: float
    atr_ratio: float
    htf_trend: Optional[str]
    can_trade: bool
    size_multiplier: float  # 1.0 = full, 0.5 = half, 0 = no trade
    block_reason: Optional[str] = None


class RegimeDetector:
    """
    Market regime detection using ADX and ATR.
    
    Rules:
    - ADX > 30 → Strong trend → Full size
    - ADX 20-30 → Weak trend → Half size
    - ADX < 20 → Range → No trade
    - ATR > 3x normal → Extreme volatility → No trade
    - ATR < 0.3x normal → Dead market → No trade
    
    Higher Timeframe Confirmation:
    - 1H EMA direction must match signal direction
    """
    
    def __init__(
        self,
        adx_strong: float = 30,
        adx_weak: float = 20,
        atr_extreme_mult: float = 3.0,
        atr_dead_mult: float = 0.3,
        atr_high_mult: float = 2.0,
        atr_low_mult: float = 0.5,
        ema_period: int = 20,
    ):
        self.adx_strong = adx_strong
        self.adx_weak = adx_weak
        self.atr_extreme_mult = atr_extreme_mult
        self.atr_dead_mult = atr_dead_mult
        self.atr_high_mult = atr_high_mult
        self.atr_low_mult = atr_low_mult
        self.ema_period = ema_period
        
        # Track normal ATR for volatility comparison
        self.normal_atr: Optional[float] = None
    
    def analyze(
        self,
        df: pd.DataFrame,
        htf_df: Optional[pd.DataFrame] = None,
    ) -> RegimeAnalysis:
        """
        Analyze current market regime.
        
        Args:
            df: Primary timeframe OHLCV data
            htf_df: Higher timeframe data for confirmation
        """
        # Calculate indicators
        adx = self._calculate_adx(df)
        atr = self._calculate_atr(df)
        atr_ratio = self._calculate_atr_ratio(atr, df)
        
        # Classify trend
        trend_strength = self._classify_trend(adx)
        
        # Classify volatility
        volatility = self._classify_volatility(atr_ratio)
        
        # Get HTF trend
        htf_trend = self._get_htf_trend(htf_df) if htf_df is not None else None
        
        # Determine regime
        regime, can_trade, size_mult, block_reason = self._determine_regime(
            trend_strength, volatility
        )
        
        return RegimeAnalysis(
            regime=regime,
            trend_strength=trend_strength,
            volatility=volatility,
            adx=adx,
            atr_ratio=atr_ratio,
            htf_trend=htf_trend,
            can_trade=can_trade,
            size_multiplier=size_mult,
            block_reason=block_reason,
        )
    
    def check_htf_alignment(
        self,
        signal_direction: str,
        htf_df: pd.DataFrame,
    ) -> Tuple[bool, str]:
        """
        Check if signal aligns with higher timeframe trend.
        
        Returns: (is_aligned, reason)
        """
        htf_trend = self._get_htf_trend(htf_df)
        
        if htf_trend is None:
            return True, "HTF_UNKNOWN"
        
        if signal_direction.lower() == "long" and htf_trend == "up":
            return True, "HTF_ALIGNED"
        elif signal_direction.lower() == "short" and htf_trend == "down":
            return True, "HTF_ALIGNED"
        else:
            return False, "HTF_MISMATCH"
    
    def _calculate_adx(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculate ADX."""
        high = df['high']
        low = df['low']
        close = df['close']
        
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        
        smoothed_tr = tr.rolling(period).mean()
        plus_di = 100 * (plus_dm.rolling(period).mean() / smoothed_tr)
        minus_di = 100 * (minus_dm.rolling(period).mean() / smoothed_tr)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = dx.rolling(period).mean()
        
        return adx.iloc[-1] if not pd.isna(adx.iloc[-1]) else 0
    
    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculate ATR."""
        high = df['high']
        low = df['low']
        close = df['close']
        
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        
        atr = tr.rolling(period).mean()
        return atr.iloc[-1] if not pd.isna(atr.iloc[-1]) else 0
    
    def _calculate_atr_ratio(self, current_atr: float, df: pd.DataFrame) -> float:
        """Calculate ATR ratio vs normal."""
        # Calculate rolling ATR for comparison
        high = df['high']
        low = df['low']
        close = df['close']
        
        tr = pd.concat([
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1))
        ], axis=1).max(axis=1)
        
        # Rolling 100-bar average as "normal"
        if len(df) >= 100:
            normal_atr = tr.rolling(100).mean().iloc[-1]
        else:
            normal_atr = tr.mean()
        
        self.normal_atr = normal_atr
        
        if normal_atr > 0:
            return current_atr / normal_atr
        return 1.0
    
    def _classify_trend(self, adx: float) -> TrendStrength:
        """Classify trend strength from ADX."""
        if adx >= self.adx_strong:
            return TrendStrength.STRONG
        elif adx >= self.adx_weak:
            return TrendStrength.WEAK
        else:
            return TrendStrength.NONE
    
    def _classify_volatility(self, atr_ratio: float) -> VolatilityRegime:
        """Classify volatility regime."""
        if atr_ratio >= self.atr_extreme_mult:
            return VolatilityRegime.EXTREME
        elif atr_ratio >= self.atr_high_mult:
            return VolatilityRegime.HIGH
        elif atr_ratio <= self.atr_dead_mult:
            return VolatilityRegime.LOW
        else:
            return VolatilityRegime.NORMAL
    
    def _get_htf_trend(self, htf_df: pd.DataFrame) -> Optional[str]:
        """Get higher timeframe trend direction from EMA."""
        if htf_df is None or len(htf_df) < self.ema_period:
            return None
        
        ema = htf_df['close'].ewm(span=self.ema_period).mean()
        current_price = htf_df['close'].iloc[-1]
        ema_value = ema.iloc[-1]
        
        # Also check EMA slope
        ema_slope = ema.iloc[-1] - ema.iloc[-3] if len(ema) >= 3 else 0
        
        if current_price > ema_value and ema_slope > 0:
            return "up"
        elif current_price < ema_value and ema_slope < 0:
            return "down"
        else:
            return "neutral"
    
    def _determine_regime(
        self,
        trend: TrendStrength,
        volatility: VolatilityRegime,
    ) -> Tuple[MarketRegime, bool, float, Optional[str]]:
        """
        Determine market regime and trading permission.
        
        Returns: (regime, can_trade, size_multiplier, block_reason)
        """
        # Extreme volatility blocks all
        if volatility == VolatilityRegime.EXTREME:
            return MarketRegime.VOLATILE, False, 0, "EXTREME_VOLATILITY"
        
        # Dead market blocks all
        if volatility == VolatilityRegime.LOW:
            return MarketRegime.DEAD, False, 0, "DEAD_MARKET"
        
        # Strong trend = green light
        if trend == TrendStrength.STRONG:
            return MarketRegime.STRONG_TREND, True, 1.0, None
        
        # Weak trend = reduced size
        if trend == TrendStrength.WEAK:
            return MarketRegime.WEAK_TREND, True, 0.5, None
        
        # No trend = range
        return MarketRegime.RANGE, False, 0, "RANGE_MARKET"
    
    def get_decision_table(self) -> str:
        """Print decision table for reference."""
        table = """
REGIME DECISION TABLE
=====================
ADX > 30 + Normal Vol   → STRONG_TREND → Full Size
ADX 20-30 + Normal Vol  → WEAK_TREND   → Half Size
ADX < 20                → RANGE        → No Trade
ATR > 3x normal         → VOLATILE     → No Trade
ATR < 0.3x normal       → DEAD         → No Trade

HTF ALIGNMENT
=============
Long signal + HTF UP    → Trade
Short signal + HTF DOWN → Trade
Any mismatch            → Block
"""
        return table
