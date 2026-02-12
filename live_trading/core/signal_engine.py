# -*- coding: utf-8 -*-
"""
WAE + T3 + ADX Strategy Signal Engine.
"""
from typing import Optional

import pandas as pd
import numpy as np

from .config import BotConfig, logger
from .models import Signal, TradeSetup


class SignalEngine:
    """
    WAE + T3 + ADX Strategy Engine
    
    Entry Conditions:
    LONG:
        1. Close > T3 (Trend Up)
        2. ADX > threshold (Strong Trend)
        3. WAE Histogram > 0 (Green)
        4. WAE Histogram > Explosion Line (Momentum Burst)
    
    SHORT:
        1. Close < T3 (Trend Down)
        2. ADX > threshold (Strong Trend)
        3. WAE Histogram < 0 (Red)
        4. |WAE Histogram| > Explosion Line (Momentum Burst)
    """
    
    def __init__(self, config: BotConfig):
        self.config = config
    
    # =========================================================================
    # INDICATOR CALCULATIONS
    # =========================================================================
    def _calc_ema(self, series: pd.Series, period: int) -> pd.Series:
        """Standard EMA calculation."""
        return series.ewm(span=period, adjust=False).mean()
    
    def _calc_t3(self, series: pd.Series, period: int, vfactor: float) -> pd.Series:
        """
        Tillson T3 Moving Average (6x Smoothed EMA)
        More responsive than standard EMA, less lag.
        """
        e1 = self._calc_ema(series, period)
        e2 = self._calc_ema(e1, period)
        e3 = self._calc_ema(e2, period)
        e4 = self._calc_ema(e3, period)
        e5 = self._calc_ema(e4, period)
        e6 = self._calc_ema(e5, period)
        
        # T3 Coefficients
        c1 = -vfactor**3
        c2 = 3*vfactor**2 + 3*vfactor**3
        c3 = -6*vfactor**2 - 3*vfactor - 3*vfactor**3
        c4 = 1 + 3*vfactor + vfactor**3 + 3*vfactor**2
        
        return c1*e6 + c2*e5 + c3*e4 + c4*e3
    
    def _calc_adx(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> tuple:
        """
        Average Directional Index (ADX) - Correct Wilder calculation
        Returns: (ADX, +DI, -DI) for directional momentum analysis
        >20 = trending, <20 = ranging/choppy
        """
        up_move = high - high.shift(1)
        down_move = low.shift(1) - low
        
        plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0), index=high.index)
        minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0), index=high.index)
        
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        atr = tr.ewm(alpha=1/period, adjust=False).mean()
        smoothed_plus_dm = plus_dm.ewm(alpha=1/period, adjust=False).mean()
        smoothed_minus_dm = minus_dm.ewm(alpha=1/period, adjust=False).mean()
        
        plus_di = 100 * (smoothed_plus_dm / (atr + 1e-10))
        minus_di = 100 * (smoothed_minus_dm / (atr + 1e-10))
        
        dx = (abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)) * 100
        adx = dx.ewm(alpha=1/period, adjust=False).mean()
        
        return adx, plus_di, minus_di
    
    def _calc_wae(self, close: pd.Series) -> tuple:
        """
        Waddah Attar Explosion — MUST match backtest exactly.
        Trend = delta of (EMA_fast - EMA_slow) × sensitivity
        Explosion = close.rolling(bb_period).std() × bb_mult
        """
        c = self.config
        mf = close.ewm(span=c.wae_fast_ma, adjust=False).mean()
        ms = close.ewm(span=c.wae_slow_ma, adjust=False).mean()
        md = mf - ms
        t1 = (md - md.shift(1)) * c.wae_sensitivity
        exp = close.rolling(c.wae_bb_period).std() * c.wae_bb_mult
        return t1, exp
    
    def _calc_rsi(self, close: pd.Series, period: int) -> pd.Series:
        """Relative Strength Index."""
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calc_atr(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
        """Average True Range for SL/TP calculation."""
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(period).mean()
    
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
        close = df['close']
        high = df['high']
        low = df['low']
        
        # Calculate all indicators
        t3 = self._calc_t3(close, c.t3_period, c.t3_volume_factor)
        adx, plus_di, minus_di = self._calc_adx(high, low, close, c.adx_period)
        wae_trend, wae_explosion = self._calc_wae(close)
        atr_series = self._calc_atr(high, low, close, c.atr_period)
        
        # Use PREVIOUS CLOSED candle for signal (matches backtest)
        idx = -2
        
        curr_close = close.iloc[idx]
        live_price = close.iloc[-1]
        
        curr_t3 = t3.iloc[idx]
        curr_adx = adx.iloc[idx]
        curr_pdi = plus_di.iloc[idx]
        curr_mdi = minus_di.iloc[idx]
        curr_wae = wae_trend.iloc[idx]
        curr_explosion = wae_explosion.iloc[idx]
        curr_atr = atr_series.iloc[idx]
        
        # Debug logging
        trend_dir = "UP" if curr_close > curr_t3 else "DOWN"
        wae_color = "GREEN" if curr_wae > 0 else "RED"
        wae_explosive = "YES" if abs(curr_wae) > curr_explosion else "NO"
        di_dir = "+DI" if curr_pdi > curr_mdi else "-DI"
        
        logger.info(
            f"🔍 SCAN | ${live_price:.2f} | T3: {trend_dir} | ADX: {curr_adx:.1f} | WAE: {wae_color} Explode:{wae_explosive} | {di_dir}"
        )
        
        # 1H TREND FILTER
        h1_trend_up, h1_trend_down = self._calc_htf_trend(df, '1h')
        # 4H TREND FILTER
        h4_trend_up, h4_trend_down = self._calc_htf_trend(df, '4h', min_bars=200)
        
        logger.info(f"📊 HTF: 1H {'UP' if h1_trend_up else ('DOWN' if h1_trend_down else 'NEUTRAL')} | 4H {'UP' if h4_trend_up else ('DOWN' if h4_trend_down else 'NEUTRAL')}")
        
        # SIGNAL GENERATION
        signal = Signal.NONE
        
        trend_up = curr_close > curr_t3
        trend_down = curr_close < curr_t3
        
        wae_green = curr_wae > 0
        wae_red = curr_wae < 0
        wae_exploding = abs(curr_wae) > (curr_explosion * c.wae_strength_mult)
        
        adx_strong_long = curr_adx >= c.adx_threshold_long
        adx_strong_short = curr_adx >= c.adx_threshold_short
        
        di_bullish = curr_pdi > curr_mdi
        di_bearish = curr_mdi > curr_pdi
        
        # Entry filters
        long_entry_ok, short_entry_ok, long_atr_ok, short_atr_ok = self._check_entry_filters(df, idx, atr_series, adx)
        
        # === SHARED FILTERS (backtest parity) ===
        di_spread = abs(curr_pdi - curr_mdi)
        di_spread_ok = di_spread >= c.min_di_spread if c.min_di_spread > 0 else True
        adx_not_exhausted = curr_adx <= c.adx_max if c.adx_max > 0 else True
        
        composite_ok = True
        if c.weak_signal_max > 0:
            atr_avg_50 = atr_series.rolling(50, min_periods=1).mean().iloc[idx]
            rsi = self._calc_rsi(df['close'], 14).iloc[idx]
            atr_ratio_comp = (curr_atr / atr_avg_50) if (not pd.isna(atr_avg_50) and atr_avg_50 > 0) else 1.0
            weak_count = 0
            if not pd.isna(rsi) and (rsi < 20 or rsi > 80): weak_count += 1
            if atr_ratio_comp > 1.5: weak_count += 1
            if curr_adx > 55: weak_count += 1
            if di_spread < 18: weak_count += 1
            composite_ok = weak_count < c.weak_signal_max
        
        shared_ok = di_spread_ok and adx_not_exhausted and composite_ok
        
        # LONG
        if trend_up and wae_green and wae_exploding and adx_strong_long and h1_trend_up and (not h4_trend_down) and di_bullish and long_entry_ok and long_atr_ok and shared_ok:
            signal = Signal.LONG
            logger.info(f"🟢 LONG SIGNAL | T3 + WAE + ADX{curr_adx:.0f}>={c.adx_threshold_long} + 1H + 4H + DI")
        
        # SHORT
        elif trend_down and wae_red and wae_exploding and adx_strong_short and h1_trend_down and (not h4_trend_up) and di_bearish and short_entry_ok and short_atr_ok and shared_ok:
            signal = Signal.SHORT
            logger.info(f"🔴 SHORT SIGNAL | T3 + WAE + ADX{curr_adx:.0f}>={c.adx_threshold_short} + 1H + 4H + DI")
        
        if signal == Signal.NONE:
            self._log_no_signal(curr_adx, curr_close, curr_t3, wae_exploding, h1_trend_up, h1_trend_down, long_entry_ok, short_entry_ok, long_atr_ok, trend_up, trend_down)
            return None
        
        # CALCULATE SL/TP
        entry_price = close.iloc[-1]
        sl_distance = curr_atr * c.sl_atr_mult
        tp_distance = curr_atr * c.tp_atr_mult
        
        if signal == Signal.LONG:
            sl = entry_price - sl_distance
            tp = entry_price + tp_distance
        else:
            sl = entry_price + sl_distance
            tp = entry_price - tp_distance
        
        logger.info(f"🎯 SIGNAL: {signal.value.upper()} | Entry: ${entry_price:.2f} | SL: ${sl:.2f} | TP: ${tp:.2f}")
        
        return TradeSetup(signal, entry_price, sl, tp, curr_atr, "ATR_PULLBACK_ENTRY")
    
    def _calc_htf_trend(self, df: pd.DataFrame, timeframe: str, min_bars: int = 100) -> tuple:
        """Calculate higher timeframe trend using T3."""
        trend_up = False
        trend_down = False
        if len(df) >= min_bars and isinstance(df.index, pd.DatetimeIndex):
            df_htf = df.resample(timeframe).agg({
                'open': 'first', 'high': 'max', 'low': 'min',
                'close': 'last', 'volume': 'sum'
            }).dropna()
            if len(df_htf) >= 20:
                htf_t3 = self._calc_t3(df_htf['close'], self.config.t3_period, self.config.t3_volume_factor)
                if len(htf_t3) >= 2 and not pd.isna(htf_t3.iloc[-2]):
                    trend_up = df_htf['close'].iloc[-2] > htf_t3.iloc[-2]
                    trend_down = df_htf['close'].iloc[-2] < htf_t3.iloc[-2]
        return trend_up, trend_down
    
    def _check_entry_filters(self, df: pd.DataFrame, idx: int, atr_series: pd.Series, adx: pd.Series) -> tuple:
        """Check GENETIC_V2 entry filters. Returns (long_ok, short_ok, long_atr_ok, short_atr_ok)."""
        c = self.config
        volume = df['volume']
        vol_avg = volume.rolling(20).mean().iloc[idx]
        curr_vol = volume.iloc[idx]
        curr_atr = atr_series.iloc[idx]
        atr_avg_50 = atr_series.rolling(50).mean().iloc[idx]
        
        rsi = self._calc_rsi(df['close'], 14)
        curr_rsi = rsi.iloc[idx]
        
        # LONG filters
        is_green = df['close'].iloc[idx] > df['open'].iloc[idx]
        long_vol_ok = (curr_vol > (vol_avg * c.volume_mult_long)) if not pd.isna(vol_avg) else True
        long_atr_ok = (curr_atr / atr_avg_50) < c.atr_ratio_max_long if (not pd.isna(atr_avg_50) and atr_avg_50 > 0) else True
        long_rsi_ok = curr_rsi <= c.rsi_long_max if not pd.isna(curr_rsi) else True
        
        atr_spike_ok = True
        if c.atr_spike_max > 0 and not pd.isna(atr_avg_50) and atr_avg_50 > 0:
            atr_spike_ok = (curr_atr / atr_avg_50) < c.atr_spike_max
        
        consecutive_green_ok = True
        if c.min_consecutive_green > 0:
            count = 0
            for j in range(1, c.min_consecutive_green + 1):
                check_idx = idx - j + 1
                if check_idx >= 0 and df['close'].iloc[check_idx] > df['open'].iloc[check_idx]:
                    count += 1
                else:
                    break
            consecutive_green_ok = count >= c.min_consecutive_green
        
        long_entry_ok = long_vol_ok and is_green and long_rsi_ok and atr_spike_ok and consecutive_green_ok
        
        # SHORT filters
        is_red = df['close'].iloc[idx] < df['open'].iloc[idx]
        short_vol_ok = (curr_vol > (vol_avg * c.volume_mult_short)) if (c.volume_mult_short > 0 and not pd.isna(vol_avg)) else True
        short_atr_ok = (curr_atr / atr_avg_50) < c.atr_ratio_max_short if (not pd.isna(atr_avg_50) and atr_avg_50 > 0) else True
        short_rsi_ok = (c.rsi_short_min <= curr_rsi <= c.rsi_short_max) if not pd.isna(curr_rsi) else True
        
        adx_slope_ok = True
        if c.adx_slope_max_short > 0 and len(adx) > 3:
            adx_change = abs(float(adx.iloc[idx]) - float(adx.iloc[idx - 3]))
            adx_slope_ok = adx_change < c.adx_slope_max_short
        
        # RSI oversold protection for SHORT (backtest parity)
        rsi_oversold_ok = True
        if c.rsi_short_min_oversold > 0 and not pd.isna(curr_rsi):
            rsi_oversold_ok = curr_rsi >= c.rsi_short_min_oversold
        
        short_entry_ok = short_vol_ok and is_red and short_rsi_ok and adx_slope_ok and rsi_oversold_ok
        
        return long_entry_ok, short_entry_ok, long_atr_ok, short_atr_ok
    
    def _log_no_signal(self, curr_adx, curr_close, curr_t3, wae_exploding, h1_up, h1_down, long_ok, short_ok, long_atr_ok, trend_up, trend_down):
        """Log reasons why no signal was generated."""
        c = self.config
        reasons = []
        if curr_adx < c.adx_threshold_long and curr_adx < c.adx_threshold_short:
            reasons.append(f"ADX {curr_adx:.0f} low")
        if not wae_exploding:
            reasons.append("WAE not exploding")
        if trend_up and not h1_up:
            reasons.append("15m UP but 1H DOWN")
        if trend_down and not h1_down:
            reasons.append("15m DOWN but 1H UP")
        if trend_up and not long_ok:
            reasons.append("LONG: filter fail")
        if trend_down and not short_ok:
            reasons.append("SHORT: filter fail")
        if trend_up and not long_atr_ok:
            reasons.append("LONG ATR ratio high")
        logger.debug(f"NO SIGNAL | {', '.join(reasons) if reasons else 'No trend'}")
