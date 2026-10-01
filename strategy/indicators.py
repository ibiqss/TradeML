# -*- coding: utf-8 -*-
"""
Technical Indicators — Shared utility library.

Used by backtest engine, live bot exit engine, and ML strategies.
Only strategy-agnostic indicators live here (ATR, RSI, ADX, etc.).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# =============================================================================
# CORE INDICATORS
# =============================================================================

def calc_atr(h: pd.Series, l: pd.Series, c: pd.Series, p: int = 14) -> pd.Series:
    """Average True Range."""
    tr = pd.concat(
        [h - l, abs(h - c.shift(1)), abs(l - c.shift(1))], axis=1
    ).max(axis=1)
    return tr.rolling(p).mean()


def calc_rsi(c: pd.Series, p: int = 14) -> pd.Series:
    """Relative Strength Index."""
    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(p).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(p).mean()
    rs = gain / loss.replace(0, np.inf)
    return 100 - (100 / (1 + rs))


def calc_ema(s: pd.Series, p: int) -> pd.Series:
    """Exponential Moving Average."""
    return s.ewm(span=p, adjust=False).mean()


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
