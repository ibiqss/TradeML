# -*- coding: utf-8 -*-
"""
Regime Detector — Market state classification.
===============================================
Classifies market into trending / ranging / volatile / breakout regimes
using ADX, ATR percentile rank, Choppiness Index, CVD divergence,
and trend consistency metrics.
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
REGIME_BREAKOUT = "breakout"

ALL_REGIMES = (REGIME_TRENDING, REGIME_RANGING, REGIME_VOLATILE, REGIME_BREAKOUT)


@dataclass(frozen=True)
class PreComputedSeries:
    """Pre-computed indicator series for performance-sensitive loops.

    Pass to detect() to avoid recalculating from scratch on every call.
    """

    adx: pd.Series
    atr_norm: pd.Series
    chop: pd.Series
    cvd: pd.Series
    consistency: pd.Series


@dataclass(frozen=True)
class RegimeSnapshot:
    """Current market regime with supporting metrics."""

    regime: str
    sub_regime: str  # e.g. "low_vol", "normal", "high_vol", "extreme"
    adx: float
    atr_percentile: float
    trend_consistency: float
    choppiness: float
    cvd_diverging: bool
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
    tr = pd.concat(
        [
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1)),
        ],
        axis=1,
    ).max(axis=1)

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
    tr = pd.concat(
        [
            high - low,
            abs(high - close.shift(1)),
            abs(low - close.shift(1)),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def _trend_consistency(close: pd.Series, lookback: int = 20) -> pd.Series:
    """Fraction of bars moving in the dominant direction over lookback."""
    direction = np.sign(close.diff())
    pos_fraction = direction.rolling(lookback).apply(
        lambda x: (x > 0).sum() / len(x), raw=True
    )
    return abs(pos_fraction - 0.5) * 2  # 0 = random, 1 = perfectly directional


def _choppiness_index(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Choppiness Index — 0-100, high = ranging, low = trending."""
    atr_1 = _atr(high, low, close, 1)
    atr_sum = atr_1.rolling(period).sum()
    highest = high.rolling(period).max()
    lowest = low.rolling(period).min()
    hl_range = (highest - lowest).replace(0, np.nan)
    chop = 100 * np.log10(atr_sum / hl_range) / np.log10(period)
    return chop.clip(0, 100)


def _cvd_proxy(
    open_: pd.Series,
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    volume: pd.Series,
) -> pd.Series:
    """CVD proxy — estimates buy vs sell delta from OHLCV.

    When hl_range=0 (doji), uses 50/50 neutral split.
    """
    hl_range = (high - low).replace(0, np.nan)
    buy_ratio = ((close - low) / hl_range).fillna(0.5).clip(0, 1)
    buy_vol = volume * buy_ratio
    sell_vol = volume * (1 - buy_ratio)
    return (buy_vol - sell_vol).cumsum()


# =============================================================================
# DETECTOR
# =============================================================================


class RegimeDetector:
    """Classify current market regime from OHLCV data.

    Enhanced with Choppiness Index, CVD divergence, and breakout detection.

    Regimes:
        - **trending**: ADX > 25, choppiness < 50, consistent direction
        - **ranging**: ADX < 20, choppiness > 60
        - **volatile**: ATR percentile > 0.75
        - **breakout**: High ADX + high volatility = momentum surge
    """

    def __init__(
        self,
        *,
        adx_trending_threshold: float = 25.0,
        adx_ranging_threshold: float = 20.0,
        vol_volatile_percentile: float = 0.75,
        vol_trending_cap: float = 0.70,
        chop_ranging_threshold: float = 60.0,
        chop_trending_threshold: float = 45.0,
        lookback_bars: int = 100,
    ) -> None:
        self.adx_trending = adx_trending_threshold
        self.adx_ranging = adx_ranging_threshold
        self.vol_volatile_pct = vol_volatile_percentile
        self.vol_trending_cap = vol_trending_cap
        self.chop_ranging = chop_ranging_threshold
        self.chop_trending = chop_trending_threshold
        self.lookback = lookback_bars

    def precompute(self, df: pd.DataFrame) -> PreComputedSeries:
        """Pre-compute all indicator series for use in detect().

        Call once per DataFrame then pass result to detect() or
        detect_history() to avoid redundant computation in loops.
        """
        high, low, close = df["high"], df["low"], df["close"]
        open_ = df.get("open", close)
        volume = df.get("volume", pd.Series(1.0, index=df.index))
        return PreComputedSeries(
            adx=_adx(high, low, close),
            atr_norm=_atr(high, low, close) / close,
            chop=_choppiness_index(high, low, close),
            cvd=_cvd_proxy(open_, close, high, low, volume),
            consistency=_trend_consistency(close, lookback=20),
        )

    def detect(
        self,
        df: pd.DataFrame,
        precomputed: PreComputedSeries | None = None,
    ) -> RegimeSnapshot:
        """Detect current regime from OHLCV DataFrame.

        Args:
            df: DataFrame with at least 'open', 'high', 'low', 'close', 'volume'.

        Returns:
            RegimeSnapshot with regime classification and metrics.
        """
        if df is None or len(df) < self.lookback + 20:
            return RegimeSnapshot(
                regime=REGIME_RANGING,
                sub_regime="insufficient_data",
                adx=0.0,
                atr_percentile=0.5,
                trend_consistency=0.0,
                choppiness=50.0,
                cvd_diverging=False,
                confidence=0.0,
            )

        high, low, close = df["high"], df["low"], df["close"]
        open_ = df["open"] if "open" in df.columns else close
        volume = (
            df["volume"] if "volume" in df.columns else pd.Series(1.0, index=df.index)
        )

        # Use pre-computed series if provided (speeds up detect_history loops)
        if precomputed is not None:
            adx_series = precomputed.adx
            atr_norm = precomputed.atr_norm
            consistency = precomputed.consistency
            chop = precomputed.chop
        else:
            adx_series = _adx(high, low, close)
            atr_norm = _atr(high, low, close) / close
            consistency = _trend_consistency(close, lookback=20)
            chop = _choppiness_index(high, low, close)
        cvd = (
            precomputed.cvd
            if precomputed is not None
            else _cvd_proxy(open_, close, high, low, volume)
        )

        # Core metrics
        current_adx = (
            float(adx_series.iloc[-1]) if not np.isnan(adx_series.iloc[-1]) else 0.0
        )

        vol_rank = (
            float(atr_norm.rolling(self.lookback).rank(pct=True).iloc[-1])
            if not atr_norm.empty
            else 0.5
        )

        current_consistency = (
            float(consistency.iloc[-1]) if not np.isnan(consistency.iloc[-1]) else 0.0
        )
        current_chop = float(chop.iloc[-1]) if not np.isnan(chop.iloc[-1]) else 50.0

        # CVD divergence: price going up but CVD going down (or vice versa)
        price_slope = float(close.diff(10).iloc[-1]) if len(close) > 10 else 0.0
        cvd_slope = float(cvd.diff(10).iloc[-1]) if len(cvd) > 10 else 0.0
        cvd_diverging = bool(
            (price_slope > 0 and cvd_slope < 0) or (price_slope < 0 and cvd_slope > 0)
        )

        # Sub-regime (volatility granularity)
        if vol_rank < 0.25:
            sub_regime = "low_vol"
        elif vol_rank < 0.50:
            sub_regime = "normal"
        elif vol_rank < 0.75:
            sub_regime = "high_vol"
        else:
            sub_regime = "extreme"

        # Classification logic (enhanced)
        if vol_rank > self.vol_volatile_pct:
            regime = REGIME_VOLATILE
            confidence = min(1.0, (vol_rank - self.vol_volatile_pct) / 0.25 + 0.5)
        elif current_adx > self.adx_trending and current_chop < self.chop_trending:
            regime = REGIME_TRENDING
            confidence = min(1.0, (current_adx - self.adx_trending) / 20 + 0.5)
        elif current_chop > self.chop_ranging and current_adx < self.adx_ranging:
            regime = REGIME_RANGING
            confidence = min(1.0, (current_chop - self.chop_ranging) / 20 + 0.4)
        elif current_adx > 30 and vol_rank > 0.6:
            # High ADX + high vol = potential breakout
            regime = REGIME_BREAKOUT
            confidence = min(1.0, (current_adx - 30) / 15 + 0.5)
        elif current_adx < self.adx_ranging:
            regime = REGIME_RANGING
            confidence = min(1.0, (self.adx_ranging - current_adx) / 10 + 0.5)
        else:
            # Ambiguous zone: use trend consistency + choppiness as tiebreaker
            if current_consistency > 0.6 and current_chop < 55:
                regime = REGIME_TRENDING
            else:
                regime = REGIME_RANGING
            confidence = 0.4 + current_consistency * 0.3

        return RegimeSnapshot(
            regime=regime,
            sub_regime=sub_regime,
            adx=round(current_adx, 2),
            atr_percentile=round(vol_rank, 4),
            trend_consistency=round(current_consistency, 4),
            choppiness=round(current_chop, 2),
            cvd_diverging=cvd_diverging,
            confidence=round(confidence, 4),
        )

    def detect_history(
        self, df: pd.DataFrame, step: int = 96
    ) -> list[tuple[pd.Timestamp, RegimeSnapshot]]:
        """Detect regime at regular intervals over historical data.

        Pre-computes all indicator series once for the full DataFrame,
        then slices per window — much faster than calling detect() naively.

        Args:
            df: Full historical OHLCV DataFrame.
            step: Interval in bars between detections (default=1 day).

        Returns:
            List of (timestamp, RegimeSnapshot) tuples.
        """
        results: list[tuple[pd.Timestamp, RegimeSnapshot]] = []
        min_bars = self.lookback + 20

        # Pre-compute once for the full DataFrame
        precomputed = self.precompute(df)

        for i in range(min_bars, len(df), step):
            window = df.iloc[: i + 1]
            # Slice pre-computed series to match the window
            sliced = PreComputedSeries(
                adx=precomputed.adx.iloc[: i + 1],
                atr_norm=precomputed.atr_norm.iloc[: i + 1],
                chop=precomputed.chop.iloc[: i + 1],
                cvd=precomputed.cvd.iloc[: i + 1],
                consistency=precomputed.consistency.iloc[: i + 1],
            )
            snapshot = self.detect(window, precomputed=sliced)
            results.append((df.index[i], snapshot))

        return results
