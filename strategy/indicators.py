# -*- coding: utf-8 -*-
"""
Technical Indicators — Single Source of Truth.

Used by BOTH backtest (optimized_backtest.py) and live (signal_engine.py).
Any change here applies everywhere. No duplication.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# =============================================================================
# CORE INDICATORS
# =============================================================================

def calc_ema(s: pd.Series, p: int) -> pd.Series:
    """Exponential Moving Average."""
    return s.ewm(span=p, adjust=False).mean()


def calc_t3(c: pd.Series, p: int = 8, v: float = 0.7) -> pd.Series:
    """Tillson T3 — 6x smoothed EMA, less lag than standard EMA."""
    e1 = calc_ema(c, p)
    e2 = calc_ema(e1, p)
    e3 = calc_ema(e2, p)
    e4 = calc_ema(e3, p)
    e5 = calc_ema(e4, p)
    e6 = calc_ema(e5, p)
    c1 = -(v ** 3)
    c2 = 3 * v ** 2 + 3 * v ** 3
    c3 = -6 * v ** 2 - 3 * v - 3 * v ** 3
    c4 = 1 + 3 * v + v ** 3 + 3 * v ** 2
    return c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3


def calc_atr(h: pd.Series, l: pd.Series, c: pd.Series, p: int = 14) -> pd.Series:
    """Average True Range."""
    tr = pd.concat(
        [h - l, abs(h - c.shift(1)), abs(l - c.shift(1))], axis=1
    ).max(axis=1)
    return tr.rolling(p).mean()


def calc_wae(
    c: pd.Series,
    f: int = 20,
    s: int = 40,
    bp: int = 20,
    bm: float = 2.0,
) -> tuple[pd.Series, pd.Series]:
    """Waddah Attar Explosion — trend strength + explosion threshold.

    Returns:
        (trend, explosion) — trend > 0 = bullish, < 0 = bearish.
        |trend| > explosion = "exploding" → valid signal.
    """
    mf = calc_ema(c, f)
    ms = calc_ema(c, s)
    md = mf - ms
    trend = (md - md.shift(1)) * 150
    explosion = c.rolling(bp).std() * bm
    return trend, explosion


# =============================================================================
# NOT USED IN CURRENT STRATEGY — kept for future use
# =============================================================================

def calc_rsi(c: pd.Series, p: int = 14) -> pd.Series:
    """Relative Strength Index."""
    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(p).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(p).mean()
    rs = gain / loss.replace(0, np.inf)
    return 100 - (100 / (1 + rs))


def calc_adx(
    h: pd.Series, l: pd.Series, c: pd.Series, p: int = 14
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """ADX with +DI and -DI (SMA-based)."""
    tr = pd.concat(
        [h - l, abs(h - c.shift(1)), abs(l - c.shift(1))], axis=1
    ).max(axis=1)
    atr = tr.rolling(p).mean()
    pdm = h.diff()
    mdm = -l.diff()
    pdm = pdm.where((pdm > mdm) & (pdm > 0), 0)
    mdm = mdm.where((mdm > pdm) & (mdm > 0), 0)
    pdi = 100 * (pdm.rolling(p).mean() / atr)
    mdi = 100 * (mdm.rolling(p).mean() / atr)
    dx = 100 * abs(pdi - mdi) / (pdi + mdi).replace(0, np.inf)
    adx = dx.rolling(p).mean()
    return adx, pdi, mdi


# =============================================================================
# HELPERS — strategy building blocks
# =============================================================================

def slope(series: pd.Series, lookback: int = 1) -> pd.Series:
    """Trend direction: positive = rising, negative = falling."""
    return series - series.shift(lookback)


def cross_up(a: pd.Series, b: pd.Series) -> pd.Series:
    """True where `a` crosses above `b` (was below, now above)."""
    return (a > b) & (a.shift(1) <= b.shift(1))


def cross_down(a: pd.Series, b: pd.Series) -> pd.Series:
    """True where `a` crosses below `b` (was above, now below)."""
    return (a < b) & (a.shift(1) >= b.shift(1))


def atr_stop(entry: float, atr: float, k: float, side: str) -> float:
    """Calculate ATR-based stop loss.

    Args:
        entry: Entry price.
        atr: ATR value at entry.
        k: Multiplier (e.g., 1.5).
        side: 'LONG' or 'SHORT'.
    """
    if side == "LONG":
        return entry - k * atr
    return entry + k * atr
