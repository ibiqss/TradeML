# -*- coding: utf-8 -*-
"""Default T3 + WAE + EMA strategy implementation."""

from __future__ import annotations

from typing import Optional, TYPE_CHECKING

import pandas as pd

from strategy.indicators import calc_atr, calc_ema, calc_t3, calc_wae
from strategy.signal import generate_signal

from .base import BaseStrategy, StrategyDecision

if TYPE_CHECKING:
    from live_trading.core.config import BotConfig


class T3WaeEmaStrategy(BaseStrategy):
    """Original shared strategy used in live and backtest."""

    name = "t3_wae_ema"

    def __init__(self, config: "BotConfig"):
        self.config = config

    def analyze(self, df: pd.DataFrame) -> Optional[StrategyDecision]:
        if df is None or len(df) < 100:
            return None

        c = self.config
        close = df["close"]
        high = df["high"]
        low = df["low"]

        t3 = calc_t3(close, p=c.t3_period, v=c.t3_volume_factor)
        wae_trend, wae_explosion = calc_wae(
            close,
            f=c.wae_fast_ma,
            s=c.wae_slow_ma,
            bp=c.wae_bb_period,
            bm=c.wae_bb_mult,
        )
        ema = calc_ema(close, c.ema_period)
        atr_series = calc_atr(high, low, close, c.atr_period)

        idx = -2
        curr_close = float(close.iloc[idx])
        curr_t3 = float(t3.iloc[idx])
        curr_ema = float(ema.iloc[idx])
        curr_wae = float(wae_trend.iloc[idx])
        curr_explosion = float(wae_explosion.iloc[idx])
        curr_atr = float(atr_series.iloc[idx])

        signal_str = generate_signal(
            close=curr_close,
            t3=curr_t3,
            ema=curr_ema,
            wae=curr_wae,
            explosion=curr_explosion,
            wae_strength_mult=c.wae_strength_mult,
        )
        if signal_str is None:
            return None

        signal = "LONG" if signal_str == "LONG" else "SHORT"
        strength_base = abs(curr_wae)
        strength_ref = max(curr_explosion * c.wae_strength_mult, 1e-9)
        confidence = min(1.0, strength_base / strength_ref)

        return StrategyDecision(
            signal=signal,
            atr=curr_atr,
            confidence=float(confidence),
            reason="T3_WAE_EMA",
            metadata={
                "close": curr_close,
                "t3": curr_t3,
                "ema": curr_ema,
                "wae": curr_wae,
                "wae_explosion": curr_explosion,
            },
        )
