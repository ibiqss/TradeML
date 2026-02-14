# -*- coding: utf-8 -*-
"""
T3 + WAE + EMA Strategy Signal Engine.

Uses shared strategy module for indicator calculation and signal generation.
EXACT SAME LOGIC as backtest — "write once, run everywhere".
"""
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

# Ensure project root is on sys.path for strategy imports
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from strategy.indicators import calc_ema, calc_t3, calc_wae, calc_atr  # noqa: E402
from strategy.signal import generate_signal  # noqa: E402

from .config import BotConfig, logger
from .models import Signal, TradeSetup


class SignalEngine:
    """
    T3 + WAE + EMA Strategy Engine (Simplified)

    Entry Conditions (IDENTICAL to backtest):
    LONG:
        1. Close > 200 EMA (Uptrend)
        2. Close > T3 (Momentum up)
        3. WAE > 0 AND |WAE| > Explosion (Bullish explosion)

    SHORT:
        1. Close < 200 EMA (Downtrend)
        2. Close < T3 (Momentum down)
        3. WAE < 0 AND |WAE| > Explosion (Bearish explosion)
    """

    def __init__(self, config: BotConfig):
        self.config = config

    # =========================================================================
    # MAIN ANALYSIS
    # =========================================================================
    def analyze(self, df: pd.DataFrame) -> Optional[TradeSetup]:
        """
        Analyze latest candle for trade signal.
        Uses CLOSED candle (-2 index) for signal, current price for entry.
        """
        if len(df) < 100:
            return None

        c = self.config
        close = df["close"]
        high = df["high"]
        low = df["low"]

        # Calculate indicators — SAME functions as backtest
        t3 = calc_t3(close, p=c.t3_period, v=c.t3_volume_factor)
        wae_trend, wae_explosion = calc_wae(
            close, f=c.wae_fast_ma, s=c.wae_slow_ma,
            bp=c.wae_bb_period, bm=c.wae_bb_mult,
        )
        ema = calc_ema(close, c.ema_period)
        atr_series = calc_atr(high, low, close, c.atr_period)

        # Use PREVIOUS CLOSED candle for signal (matches backtest idx = i-1)
        idx = -2

        curr_close = close.iloc[idx]
        curr_t3 = t3.iloc[idx]
        curr_ema = ema.iloc[idx]
        curr_wae = wae_trend.iloc[idx]
        curr_explosion = wae_explosion.iloc[idx]
        curr_atr = atr_series.iloc[idx]
        live_price = close.iloc[-1]

        # Debug logging
        trend_dir = "UP" if curr_close > curr_t3 else "DOWN"
        ema_dir = "ABOVE" if curr_close > curr_ema else "BELOW"
        wae_color = "GREEN" if curr_wae > 0 else "RED"
        wae_explosive = abs(curr_wae) > (curr_explosion * c.wae_strength_mult)

        logger.info(
            f"🔍 SCAN | ${live_price:.2f} | T3: {trend_dir} | "
            f"EMA{c.ema_period}: {ema_dir} | WAE: {wae_color} "
            f"Explode:{'YES' if wae_explosive else 'NO'}"
        )

        # SIGNAL GENERATION — SAME function as backtest
        signal_str = generate_signal(
            close=curr_close,
            t3=curr_t3,
            ema=curr_ema,
            wae=curr_wae,
            explosion=curr_explosion,
            wae_strength_mult=c.wae_strength_mult,
        )

        if signal_str is None:
            self._log_no_signal(
                curr_close, curr_t3, curr_ema, wae_explosive
            )
            return None

        signal = Signal.LONG if signal_str == "LONG" else Signal.SHORT

        # CALCULATE SL/TP
        entry_price = live_price
        sl_distance = curr_atr * c.sl_atr_mult
        tp_distance = curr_atr * c.tp_atr_mult

        if signal == Signal.LONG:
            sl = entry_price - sl_distance
            tp = entry_price + tp_distance
        else:
            sl = entry_price + sl_distance
            tp = entry_price - tp_distance

        logger.info(
            f"🎯 {'🟢 LONG' if signal == Signal.LONG else '🔴 SHORT'} SIGNAL | "
            f"Entry: ${entry_price:.2f} | SL: ${sl:.2f} | TP: ${tp:.2f}"
        )

        return TradeSetup(signal, entry_price, sl, tp, curr_atr, "T3_WAE_EMA")

    def _log_no_signal(
        self, close: float, t3: float, ema: float, wae_explosive: bool
    ) -> None:
        """Log reasons why no signal was generated."""
        reasons = []
        above_ema = close > ema
        above_t3 = close > t3

        if above_ema and not above_t3:
            reasons.append("Above EMA but below T3")
        elif not above_ema and above_t3:
            reasons.append("Above T3 but below EMA")
        elif above_ema == above_t3 and not wae_explosive:
            reasons.append("WAE not exploding")
        elif not above_ema and not above_t3:
            reasons.append("Below both EMA and T3 (no WAE green)")
        elif above_ema and above_t3:
            reasons.append("Above both but WAE red")

        logger.debug(
            f"NO SIGNAL | {', '.join(reasons) if reasons else 'Mixed conditions'}"
        )
