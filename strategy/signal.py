# -*- coding: utf-8 -*-
"""
Signal Generator — Single Source of Truth.

Used by BOTH backtest and live. The entry logic lives HERE only.
Change it once → applies everywhere.

Strategy: T3 + WAE + 200 EMA (TradingLab original)
"""
from __future__ import annotations

from typing import Optional


def generate_signal(
    close: float,
    t3: float,
    ema: float,
    wae: float,
    explosion: float,
    wae_strength_mult: float = 1.0,
) -> Optional[str]:
    """Generate a trade signal based on T3 + WAE + EMA conditions.

    Conditions:
        LONG:  close > EMA  AND  close > T3  AND  WAE > 0  AND  |WAE| > explosion * mult
        SHORT: close < EMA  AND  close < T3  AND  WAE < 0  AND  |WAE| > explosion * mult

    Args:
        close: Closed candle's close price.
        t3: T3 value at closed candle.
        ema: EMA value at closed candle (e.g., 200 EMA).
        wae: WAE trend value. Positive = bullish, negative = bearish.
        explosion: WAE explosion threshold.
        wae_strength_mult: Multiplier for explosion threshold.

    Returns:
        "LONG", "SHORT", or None.
    """
    wae_exploding = abs(wae) > (explosion * wae_strength_mult)

    if not wae_exploding:
        return None

    if close > ema and close > t3 and wae > 0:
        return "LONG"

    if close < ema and close < t3 and wae < 0:
        return "SHORT"

    return None


def check_wae_exit(
    side: str,
    wae_current: float,
    wae_previous: float,
) -> bool:
    """Check if WAE momentum loss warrants an exit.

    Triggers when WAE trend crosses zero against position:
    - LONG: WAE was positive, now negative (momentum lost)
    - SHORT: WAE was negative, now positive (momentum lost)

    Args:
        side: Current position side ("LONG" or "SHORT").
        wae_current: WAE trend value at current bar.
        wae_previous: WAE trend value at previous bar.

    Returns:
        True if WAE signals an exit.
    """
    if side == "LONG":
        return wae_previous > 0 and wae_current <= 0
    if side == "SHORT":
        return wae_previous < 0 and wae_current >= 0
    return False
