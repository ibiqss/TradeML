"""
Market Regime Detection Module

Detects market conditions: trending up, trending down, or ranging.
"""

from enum import Enum
from typing import List, Optional, Tuple
from dataclasses import dataclass


class MarketRegime(Enum):
    """Market regime types."""
    TRENDING_UP = "trending_up"
    TRENDING_DOWN = "trending_down"
    RANGING = "ranging"
    HIGH_VOLATILITY = "high_volatility"
    LOW_VOLATILITY = "low_volatility"


@dataclass
class RegimeInfo:
    """Market regime information."""
    regime: MarketRegime
    strength: float  # 0.0 to 1.0
    adx: float
    atr_pct: float
    trend_direction: int  # 1 = up, -1 = down, 0 = neutral


class RegimeDetector:
    """
    Detects market regime using ADX, ATR, and price action.
    
    Regimes:
    - TRENDING_UP: ADX > 25, +DI > -DI
    - TRENDING_DOWN: ADX > 25, -DI > +DI
    - RANGING: ADX < 20
    - HIGH_VOLATILITY: ATR % > threshold
    - LOW_VOLATILITY: ATR % < threshold
    """
    
    def __init__(
        self,
        adx_period: int = 14,
        adx_trending_threshold: float = 25.0,
        adx_ranging_threshold: float = 20.0,
        atr_period: int = 14,
        volatility_high_pct: float = 0.03,  # 3%
        volatility_low_pct: float = 0.01,   # 1%
    ):
        """
        Initialize regime detector.
        
        Args:
            adx_period: ADX calculation period
            adx_trending_threshold: ADX above this = trending
            adx_ranging_threshold: ADX below this = ranging
            atr_period: ATR calculation period
            volatility_high_pct: ATR % above this = high volatility
            volatility_low_pct: ATR % below this = low volatility
        """
        self.adx_period = adx_period
        self.adx_trending_threshold = adx_trending_threshold
        self.adx_ranging_threshold = adx_ranging_threshold
        self.atr_period = atr_period
        self.volatility_high_pct = volatility_high_pct
        self.volatility_low_pct = volatility_low_pct
    
    def detect(
        self,
        highs: List[float],
        lows: List[float],
        closes: List[float],
    ) -> RegimeInfo:
        """
        Detect current market regime.
        
        Args:
            highs: List of high prices
            lows: List of low prices
            closes: List of close prices
            
        Returns:
            RegimeInfo with detected regime
        """
        if len(closes) < self.adx_period + 1:
            return RegimeInfo(
                regime=MarketRegime.RANGING,
                strength=0.0,
                adx=0.0,
                atr_pct=0.0,
                trend_direction=0,
            )
        
        # Calculate ADX and directional indicators
        adx, plus_di, minus_di = self._calculate_adx(highs, lows, closes)
        
        # Calculate ATR percentage
        atr = self._calculate_atr(highs, lows, closes)
        current_price = closes[-1]
        atr_pct = atr / current_price if current_price > 0 else 0
        
        # Determine regime
        if adx >= self.adx_trending_threshold:
            if plus_di > minus_di:
                regime = MarketRegime.TRENDING_UP
                trend_direction = 1
            else:
                regime = MarketRegime.TRENDING_DOWN
                trend_direction = -1
            strength = min(1.0, (adx - self.adx_trending_threshold) / 25)
        elif adx <= self.adx_ranging_threshold:
            regime = MarketRegime.RANGING
            trend_direction = 0
            strength = 1.0 - (adx / self.adx_ranging_threshold)
        else:
            # Transitional zone
            if plus_di > minus_di:
                regime = MarketRegime.TRENDING_UP
                trend_direction = 1
            else:
                regime = MarketRegime.TRENDING_DOWN
                trend_direction = -1
            strength = 0.5
        
        # Override with volatility regime if extreme
        if atr_pct >= self.volatility_high_pct:
            regime = MarketRegime.HIGH_VOLATILITY
        elif atr_pct <= self.volatility_low_pct:
            regime = MarketRegime.LOW_VOLATILITY
        
        return RegimeInfo(
            regime=regime,
            strength=strength,
            adx=adx,
            atr_pct=atr_pct * 100,
            trend_direction=trend_direction,
        )
    
    def _calculate_adx(
        self,
        highs: List[float],
        lows: List[float],
        closes: List[float],
    ) -> Tuple[float, float, float]:
        """Calculate ADX, +DI, and -DI."""
        period = self.adx_period
        
        if len(closes) < period + 1:
            return 0.0, 0.0, 0.0
        
        # Calculate True Range and Directional Movement
        tr_list = []
        plus_dm_list = []
        minus_dm_list = []
        
        for i in range(1, len(closes)):
            high = highs[i]
            low = lows[i]
            prev_close = closes[i - 1]
            prev_high = highs[i - 1]
            prev_low = lows[i - 1]
            
            # True Range
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            tr_list.append(tr)
            
            # Directional Movement
            up_move = high - prev_high
            down_move = prev_low - low
            
            plus_dm = up_move if up_move > down_move and up_move > 0 else 0
            minus_dm = down_move if down_move > up_move and down_move > 0 else 0
            
            plus_dm_list.append(plus_dm)
            minus_dm_list.append(minus_dm)
        
        # Smoothed averages
        atr = sum(tr_list[-period:]) / period
        plus_dm_avg = sum(plus_dm_list[-period:]) / period
        minus_dm_avg = sum(minus_dm_list[-period:]) / period
        
        # Directional Indicators
        plus_di = (plus_dm_avg / atr * 100) if atr > 0 else 0
        minus_di = (minus_dm_avg / atr * 100) if atr > 0 else 0
        
        # ADX
        di_sum = plus_di + minus_di
        di_diff = abs(plus_di - minus_di)
        dx = (di_diff / di_sum * 100) if di_sum > 0 else 0
        adx = dx  # Simplified (should be smoothed DX)
        
        return adx, plus_di, minus_di
    
    def _calculate_atr(
        self,
        highs: List[float],
        lows: List[float],
        closes: List[float],
    ) -> float:
        """Calculate Average True Range."""
        period = self.atr_period
        
        if len(closes) < period + 1:
            return 0.0
        
        tr_list = []
        for i in range(1, len(closes)):
            high = highs[i]
            low = lows[i]
            prev_close = closes[i - 1]
            
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            tr_list.append(tr)
        
        return sum(tr_list[-period:]) / period
    
    def is_trending(self, regime: MarketRegime) -> bool:
        """Check if regime is trending."""
        return regime in (MarketRegime.TRENDING_UP, MarketRegime.TRENDING_DOWN)
    
    def is_ranging(self, regime: MarketRegime) -> bool:
        """Check if regime is ranging."""
        return regime == MarketRegime.RANGING
    
    def should_trade_trend(self, regime_info: RegimeInfo) -> bool:
        """Check if conditions favor trend trading."""
        return (
            self.is_trending(regime_info.regime) and
            regime_info.strength >= 0.3 and
            regime_info.adx >= self.adx_trending_threshold
        )
    
    def should_trade_mean_reversion(self, regime_info: RegimeInfo) -> bool:
        """Check if conditions favor mean reversion."""
        return (
            self.is_ranging(regime_info.regime) and
            regime_info.regime != MarketRegime.HIGH_VOLATILITY
        )
