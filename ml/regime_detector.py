# -*- coding: utf-8 -*-
"""
Regime Detector — Market state classification.
===============================================
Classifies market into trending / ranging / volatile regimes
using ADX, ATR percentile rank, and trend consistency metrics.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# =============================================================================
# REGIME TYPES
# =============================================================================

REGIME_TRENDING = "trending"
REGIME_RANGING = "ranging"
REGIME_VOLATILE = "volatile"

ALL_REGIMES = (REGIME_TRENDING, REGIME_RANGING, REGIME_VOLATILE)


@dataclass(frozen=True)
class RegimeSnapshot:
    """Current market regime with supporting metrics."""

    regime: str
    adx: float
    atr_percentile: float
    trend_consistency: float
    confidence: float


# =============================================================================
# HELPER INDICATORS (self-contained, no external dependency)
# =============================================================================

def _adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Average Directional Index."""
    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low - close.shift(1)),
    ], axis=1).max(axis=1)

    atr_val = tr.rolling(period).mean()
    pdm = high.diff()
    mdm = -low.diff()
    pdm = pdm.where((pdm > mdm) & (pdm > 0), 0)
    mdm = mdm.where((mdm > pdm) & (mdm > 0), 0)

    pdi = 100 * (pdm.rolling(period).mean() / atr_val.replace(0, np.nan))
    mdi = 100 * (mdm.rolling(period).mean() / atr_val.replace(0, np.nan))
    dx = 100 * abs(pdi - mdi) / (pdi + mdi).replace(0, np.nan)
    return dx.rolling(period).mean()


def _atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Average True Range."""
    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low - close.shift(1)),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _trend_consistency(close: pd.Series, lookback: int = 20) -> pd.Series:
    """Fraction of bars moving in the dominant direction over lookback."""
    direction = np.sign(close.diff())
    pos_fraction = direction.rolling(lookback).apply(
        lambda x: (x > 0).sum() / len(x), raw=True
    )
    return abs(pos_fraction - 0.5) * 2  # 0 = random, 1 = perfectly directional


# =============================================================================
# DETECTOR
# =============================================================================

class RegimeDetector:
    """Classify current market regime from OHLCV data.

    Thresholds:
        - **trending**: ADX > 25 AND volatility percentile < 0.7
        - **volatile**: volatility percentile > 0.75
        - **ranging**: everything else (ADX < 20 or moderate vol)
    """

    def __init__(
        self,
        *,
        adx_trending_threshold: float = 25.0,
        adx_ranging_threshold: float = 20.0,
        vol_volatile_percentile: float = 0.75,
        vol_trending_cap: float = 0.70,
        lookback_bars: int = 100,
    ) -> None:
        self.adx_trending = adx_trending_threshold
        self.adx_ranging = adx_ranging_threshold
        self.vol_volatile_pct = vol_volatile_percentile
        self.vol_trending_cap = vol_trending_cap
        self.lookback = lookback_bars

    def detect(self, df: pd.DataFrame) -> RegimeSnapshot:
        """Detect current regime from OHLCV DataFrame.

        Args:
            df: DataFrame with at least 'high', 'low', 'close' columns.

        Returns:
            RegimeSnapshot with regime classification and metrics.
        """
        if df is None or len(df) < self.lookback + 20:
            return RegimeSnapshot(
                regime=REGIME_RANGING,
                adx=0.0,
                atr_percentile=0.5,
                trend_consistency=0.0,
                confidence=0.0,
            )

        high, low, close = df["high"], df["low"], df["close"]

        adx_series = _adx(high, low, close)
        current_adx = float(adx_series.iloc[-1]) if not np.isnan(adx_series.iloc[-1]) else 0.0

        atr_series = _atr(high, low, close)
        atr_norm = atr_series / close
        vol_rank = float(
            atr_norm.rolling(self.lookback).rank(pct=True).iloc[-1]
        ) if not atr_norm.empty else 0.5

        consistency = _trend_consistency(close, lookback=20)
        current_consistency = float(consistency.iloc[-1]) if not np.isnan(consistency.iloc[-1]) else 0.0

        # Classification logic
        if vol_rank > self.vol_volatile_pct:
            regime = REGIME_VOLATILE
            confidence = min(1.0, (vol_rank - self.vol_volatile_pct) / 0.25 + 0.5)
        elif current_adx > self.adx_trending and vol_rank < self.vol_trending_cap:
            regime = REGIME_TRENDING
            confidence = min(1.0, (current_adx - self.adx_trending) / 20 + 0.5)
        elif current_adx < self.adx_ranging:
            regime = REGIME_RANGING
            confidence = min(1.0, (self.adx_ranging - current_adx) / 10 + 0.5)
        else:
            # Ambiguous zone: use trend consistency as tiebreaker
            if current_consistency > 0.6:
                regime = REGIME_TRENDING
            else:
                regime = REGIME_RANGING
            confidence = 0.4 + current_consistency * 0.3

        return RegimeSnapshot(
            regime=regime,
            adx=round(current_adx, 2),
            atr_percentile=round(vol_rank, 4),
            trend_consistency=round(current_consistency, 4),
            confidence=round(confidence, 4),
        )

    def detect_history(
        self, df: pd.DataFrame, step: int = 96
    ) -> list[tuple[pd.Timestamp, RegimeSnapshot]]:
        """Detect regime at regular intervals over historical data.

        Useful for labeling training data with regime context.

        Args:
            df: Full historical OHLCV DataFrame.
            step: Interval in bars between detections (default=1 day).

        Returns:
            List of (timestamp, RegimeSnapshot) tuples.
        """
        results: list[tuple[pd.Timestamp, RegimeSnapshot]] = []
        min_bars = self.lookback + 20

        for i in range(min_bars, len(df), step):
            window = df.iloc[:i + 1]
            snapshot = self.detect(window)
            results.append((df.index[i], snapshot))

        return results
