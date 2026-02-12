# -*- coding: utf-8 -*-
"""
PRODUCTION LIVE TRADING BOT v5.0 (GENETIC_V2 + Production Hardening)
====================================================================
15M WAE + T3 + ADX Scalping Strategy for Binance Futures
Based on: DaviddTech / Trade Pro YouTube Strategy

Architecture:
- Exchange = EXECUTOR (SL/TP orders)
- Bot = OBSERVER (monitors, does NOT close positions)

v5.0 Features:
- Paper Trading / Dry-run mode
- Spread check, funding rate check
- Daily trade limit, cooldown after loss
- Heartbeat, duplicate protection
- Dynamic min_notional, liquidation awareness
- Network reconnection

Author: TradeBOT
"""

import asyncio
import sys
import signal
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum
import logging

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import ccxt
import time as _time  # for dry-run order IDs

# =============================================================================
# CONFIGURATION
# =============================================================================
@dataclass
class BotConfig:
    """All bot configuration in one place."""
    # Exchange
    symbol: str = "SOL/USDT"
    timeframe: str = "15m"
    leverage: int = 10
    
    # T3 Moving Average (Trend Direction)
    t3_period: int = 8  # Faster response for trend changes
    t3_volume_factor: float = 0.7
    
    # ADX (Trend Strength) - OPTIMIZED 2026-02-12
    adx_period: int = 14
    adx_threshold_long: int = 10       # Optimized v2 (lowered from 11)
    adx_threshold_short: float = 10.95  # Optimized v2 (lowered from 13.09)
    
    # Waddah Attar Explosion (WAE)
    wae_sensitivity: int = 150
    wae_fast_ma: int = 20
    wae_slow_ma: int = 40
    wae_bb_period: int = 20
    wae_bb_mult: float = 2.0
    
    # SL/TP (ATR Based) - OPTIMIZED 2026-02-12
    atr_period: int = 14
    sl_atr_mult: float = 1.5     # Optimized v2 (tighter SL)
    tp_atr_mult: float = 1.0     # Optimized v2 (fast TP)
    
    # Risk Management - OPTIMIZED 2026-02-12
    risk_per_trade: float = 0.20    # 20% per trade (Optimized v2)
    daily_loss_limit: float = 0.10  # 10% max daily loss
    min_notional: float = 5.0  # Minimum $5 notional value
    profit_protection_pct: float = 0.09  # Auto-close at +9% profit
    
    # Entry Filters - OPTIMIZED 2026-02-12
    volume_mult_long: float = 0.43    # Optimized v2 (more relaxed)
    volume_mult_short: float = 0.26   # Optimized v2
    wae_strength_mult: float = 0.53   # Optimized v2
    atr_ratio_max_long: float = 2.83  # Optimized v2
    atr_ratio_max_short: float = 3.0  # Default
    min_consecutive_green: int = 0    # Optimized (disabled)
    rsi_long_max: float = 95.85      # Optimized v2
    rsi_short_min: float = 6.52      # Optimized v2
    rsi_short_max: float = 72.28     # Optimized v2
    atr_spike_max: float = 2.48      # Optimized v2
    adx_slope_max_short: float = 10.0  # Optimized v2
    
    # Dynamic Position Management - OPTIMIZED 2026-02-12
    adx_exit_threshold: float = 12.0  # (DISABLED - not in backtest)
    enable_trailing_stop: bool = True
    trailing_atr_mult: float = 1.5  # ATR-based trailing distance
    trailing_start_pct: float = 0.02  # Start trailing at 2% profit
    breakeven_trigger_pct: float = 0.0191  # Optimized v2: Breakeven at 1.91%
    enable_profit_protection: bool = False  # Trailing handles this
    partial_close_pct: float = 1.0    # Optimized v2: Partial close at 100% profit (disabled)
    partial_size: float = 1.0    # Optimized v2: 100% close at partial target
    
    # Early Exit for Fake Moves - OPTIMIZED 2026-02-12
    early_exit_bars: int = 0  # Optimized v2: disabled
    early_exit_loss_pct: float = 0.039  # Optimized v2 (3.9%)
    
    # MAX_TIME and RETRACE Exit Rules - OPTIMIZED 2026-02-12
    max_bars_in_trade: int = 24  # Optimized v2: capped at 24 (optimizer said 80)
    stale_timeout_bars: int = 3  # Optimized v2: Exit if <0.61% profit after 3 bars
    stale_min_profit: float = 0.0061  # Optimized v2: 0.61% minimum profit
    retrace_trigger_pct: float = 0.03  # Start tracking after 3% profit
    retrace_exit_pct: float = 0.05  # Exit if price retraces 5% from peak
    
    # Production Safety — v5.0
    max_spread_pct: float = 0.0005  # Max bid-ask spread (0.05%) before entry
    max_daily_trades: int = 50  # Raised: strategy does ~6 trades/day
    cooldown_bars: int = 2  # Bars to wait after a loss before new entry
    max_funding_rate: float = 0.001  # Max funding rate (0.1%)
    dry_run: bool = True  # 🧪 DRY RUN — Paper trading mode
    
    # Polling
    poll_interval: int = 15  # seconds (fast polling for better exit timing)


# =============================================================================
# LOGGING (Same as live_bot.py)
# =============================================================================
LOG_DIR = Path(__file__).parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

# File handler
file_handler = logging.FileHandler(
    LOG_DIR / f"botv2_{datetime.now().strftime('%Y%m%d')}.log",
    encoding='utf-8'
)
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter(
    '%(asctime)s | %(levelname)s | %(message)s'
))

# Console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))

# Logger — use named logger with propagate=False to avoid duplicate output
logger = logging.getLogger('LiveBotV2')
logger.setLevel(logging.DEBUG)
logger.addHandler(file_handler)
logger.addHandler(console_handler)
logger.propagate = False

# Trade logger (separate file)
trade_logger = logging.getLogger('TradeLogV2')
trade_handler = logging.FileHandler(LOG_DIR / f"tradesv2_{datetime.now().strftime('%Y%m%d')}.log", encoding='utf-8')
trade_handler.setFormatter(logging.Formatter('%(asctime)s | %(message)s'))
trade_logger.addHandler(trade_handler)
trade_logger.setLevel(logging.INFO)


# =============================================================================
# SIGNAL ENGINE (WAE + T3 + ADX Strategy)
# =============================================================================
class Signal(Enum):
    LONG = "long"
    SHORT = "short"
    NONE = "none"


@dataclass
class TradeSetup:
    signal: Signal
    entry_price: float
    stop_loss: float
    take_profit: float
    atr: float
    reason: str = ""


class SignalEngine:
    """
    WAE + T3 + ADX Strategy Engine
    
    Entry Conditions:
    LONG:
        1. Close > T3 (Trend Up)
        2. ADX > 20 (Strong Trend)
        3. WAE Histogram > 0 (Green)
        4. WAE Histogram > Explosion Line (Momentum Burst)
    
    SHORT:
        1. Close < T3 (Trend Down)
        2. ADX > 20 (Strong Trend)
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
        # Correct Wilder Directional Movement calculation
        up_move = high - high.shift(1)
        down_move = low.shift(1) - low
        
        # +DM: up_move > down_move AND up_move > 0
        plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0), index=high.index)
        # -DM: down_move > up_move AND down_move > 0
        minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0), index=high.index)
        
        # True Range
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        # Wilder smoothing (EMA with alpha = 1/period)
        atr = tr.ewm(alpha=1/period, adjust=False).mean()
        smoothed_plus_dm = plus_dm.ewm(alpha=1/period, adjust=False).mean()
        smoothed_minus_dm = minus_dm.ewm(alpha=1/period, adjust=False).mean()
        
        # Directional Indicators
        plus_di = 100 * (smoothed_plus_dm / (atr + 1e-10))
        minus_di = 100 * (smoothed_minus_dm / (atr + 1e-10))
        
        # DX and ADX
        dx = (abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)) * 100
        adx = dx.ewm(alpha=1/period, adjust=False).mean()
        
        return adx, plus_di, minus_di
    
    def _calc_wae(self, close: pd.Series) -> tuple:
        """
        Waddah Attar Explosion — MUST match backtest exactly.
        Trend = delta of (EMA_fast - EMA_slow) × sensitivity
        Explosion = close.rolling(bb_period).std() × bb_mult
        
        CRITICAL: Previous formula used (MACD - Signal) which is WRONG.
        Backtest uses (MACD - MACD.shift(1)) = rate of change of MACD.
        """
        c = self.config
        mf = close.ewm(span=c.wae_fast_ma, adjust=False).mean()
        ms = close.ewm(span=c.wae_slow_ma, adjust=False).mean()
        md = mf - ms
        t1 = (md - md.shift(1)) * c.wae_sensitivity  # Delta of MACD (matches backtest)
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
        
        # Calculate all indicators (with DI for direction filter)
        t3 = self._calc_t3(close, c.t3_period, c.t3_volume_factor)
        adx, plus_di, minus_di = self._calc_adx(high, low, close, c.adx_period)  # ADX + DI direction
        wae_trend, wae_explosion = self._calc_wae(close)
        atr_series = self._calc_atr(high, low, close, c.atr_period)
        
        # FIX 1: Use PREVIOUS CLOSED candle for signal (matches backtest idx=i-1)
        # -1 = current (incomplete/changing), -2 = last closed (stable indicators)
        idx = -2
        
        # Get values from CLOSED candle
        curr_close = close.iloc[idx]          # Closed candle price
        live_price = close.iloc[-1]           # Current live price (for entry)
        
        curr_t3 = t3.iloc[idx]
        curr_adx = adx.iloc[idx]
        curr_pdi = plus_di.iloc[idx]   # +DI value
        curr_mdi = minus_di.iloc[idx]  # -DI value
        curr_wae = wae_trend.iloc[idx]
        curr_explosion = wae_explosion.iloc[idx]
        curr_atr = atr_series.iloc[idx]
        
        # DEBUG: Log indicator values
        trend_dir = "🟢 UP" if curr_close > curr_t3 else "🔴 DOWN"
        wae_color = "🟢 GREEN" if curr_wae > 0 else "🔴 RED"
        wae_explosive = "💥 YES" if abs(curr_wae) > curr_explosion else "❌ NO"
        adx_status_l = "✅" if curr_adx >= c.adx_threshold_long else "❌"
        adx_status_s = "✅" if curr_adx >= c.adx_threshold_short else "❌"
        di_dir = "📈 +DI" if curr_pdi > curr_mdi else "📉 -DI"
        
        logger.info(
            f"📊 SCAN | ${live_price:.2f} | T3: {trend_dir} | ADX: {curr_adx:.1f} (L{adx_status_l} S{adx_status_s}) | WAE: {wae_color} {wae_explosive} | {di_dir}"
        )
        
        # =====================================================================
        # 1H TREND FILTER - Proper resample (matches backtest)
        # =====================================================================
        h1_trend_up = False
        h1_trend_down = False
        if len(df) >= 100 and isinstance(df.index, pd.DatetimeIndex):
            df_1h = df.resample('1h').agg({
                'open': 'first', 'high': 'max', 'low': 'min',
                'close': 'last', 'volume': 'sum'
            }).dropna()
            if len(df_1h) >= 20:
                h1_t3 = self._calc_t3(df_1h['close'], c.t3_period, c.t3_volume_factor)
                # Use PREVIOUS completed hour (no look-ahead)
                if len(h1_t3) >= 2 and not pd.isna(h1_t3.iloc[-2]):
                    h1_trend_up = df_1h['close'].iloc[-2] > h1_t3.iloc[-2]
                    h1_trend_down = df_1h['close'].iloc[-2] < h1_t3.iloc[-2]

        h1_status = "📈 1H BULLISH" if h1_trend_up else ("📉 1H BEARISH" if h1_trend_down else "⚪ 1H NEUTRAL")

        # =====================================================================
        # 4H TREND FILTER - Proper resample (matches backtest)
        # =====================================================================
        h4_trend_up = False
        h4_trend_down = False
        if len(df) >= 200 and isinstance(df.index, pd.DatetimeIndex):
            df_4h = df.resample('4h').agg({
                'open': 'first', 'high': 'max', 'low': 'min',
                'close': 'last', 'volume': 'sum'
            }).dropna()
            if len(df_4h) >= 20:
                h4_t3 = self._calc_t3(df_4h['close'], c.t3_period, c.t3_volume_factor)
                # Use PREVIOUS completed 4H bar (no look-ahead)
                if len(h4_t3) >= 2 and not pd.isna(h4_t3.iloc[-2]):
                    h4_trend_up = df_4h['close'].iloc[-2] > h4_t3.iloc[-2]
                    h4_trend_down = df_4h['close'].iloc[-2] < h4_t3.iloc[-2]
        
        h4_status = "📈 4H BULLISH" if h4_trend_up else ("📉 4H BEARISH" if h4_trend_down else "⚪ 4H NEUTRAL")
        logger.info(f"🔍 HTF: {h1_status} | {h4_status}")
        
        # =====================================================================
        # PURE 3-LAYER SIGNAL GENERATION + 1H + 4H + DI FILTER
        # =====================================================================
        signal = Signal.NONE
        
        # Layer 1: T3 Direction
        trend_up = curr_close > curr_t3
        trend_down = curr_close < curr_t3
        
        # Layer 2: WAE Explosion (wae_strength_mult=0.5 from GENETIC_V2)
        wae_green = curr_wae > 0
        wae_red = curr_wae < 0
        wae_exploding = abs(curr_wae) > (curr_explosion * c.wae_strength_mult)
        
        # Layer 3: ADX Strength (SPLIT by side - GENETIC_V2)
        adx_strong_long = curr_adx >= c.adx_threshold_long
        adx_strong_short = curr_adx >= c.adx_threshold_short
        
        # Layer 4: DI Direction Filter
        di_bullish = curr_pdi > curr_mdi  # Buyers in control
        di_bearish = curr_mdi > curr_pdi  # Sellers in control

        # =====================================================================
        # GENETIC_V2 ENTRY FILTERS (matches backtest exactly)
        # =====================================================================
        volume = df['volume']
        vol_avg = volume.rolling(20).mean().iloc[idx]
        curr_vol = volume.iloc[idx]
        
        # RSI calculation for entry filter
        rsi = self._calc_rsi(close, 14)
        curr_rsi = rsi.iloc[idx]
        
        # ATR average for ATR ratio and spike filter
        atr_avg_50 = atr_series.rolling(50).mean().iloc[idx]
        
        # --- LONG FILTERS ---
        is_green_candle = df['close'].iloc[idx] > df['open'].iloc[idx]
        vol_mult_long = c.volume_mult_long
        long_vol_ok = (curr_vol > (vol_avg * vol_mult_long)) if not pd.isna(vol_avg) else True
        long_atr_ok = (curr_atr / atr_avg_50) < c.atr_ratio_max_long if (not pd.isna(atr_avg_50) and atr_avg_50 > 0) else True
        long_rsi_ok = curr_rsi <= c.rsi_long_max if not pd.isna(curr_rsi) else True
        
        # ATR spike filter (GENETIC_V2)
        atr_spike_ok = True
        if c.atr_spike_max > 0 and not pd.isna(atr_avg_50) and atr_avg_50 > 0:
            atr_spike_ok = (curr_atr / atr_avg_50) < c.atr_spike_max
        
        # Consecutive green candle filter (GENETIC_V2: min_consecutive_green=3)
        consecutive_green_ok = True
        if c.min_consecutive_green > 0:
            count = 0
            for j in range(1, c.min_consecutive_green + 1):
                check_idx = idx - j + 1  # Check bars before signal bar
                if check_idx >= 0 and df['close'].iloc[check_idx] > df['open'].iloc[check_idx]:
                    count += 1
                else:
                    break
            consecutive_green_ok = count >= c.min_consecutive_green
        
        # Combine: Volume OK + Green Candle + RSI + ATR spike + Consecutive green
        long_entry_ok = long_vol_ok and is_green_candle and long_rsi_ok and atr_spike_ok and consecutive_green_ok

        # --- SHORT FILTERS ---
        is_red_candle = df['close'].iloc[idx] < df['open'].iloc[idx]
        vol_mult_short = c.volume_mult_short
        short_vol_ok = (curr_vol > (vol_avg * vol_mult_short)) if (vol_mult_short > 0 and not pd.isna(vol_avg)) else True
        short_atr_ok = (curr_atr / atr_avg_50) < c.atr_ratio_max_short if (not pd.isna(atr_avg_50) and atr_avg_50 > 0) else True
        short_rsi_ok = (c.rsi_short_min <= curr_rsi <= c.rsi_short_max) if not pd.isna(curr_rsi) else True
        
        # ADX slope filter for SHORT (GENETIC_V2)
        adx_slope_ok = True
        if c.adx_slope_max_short > 0 and len(adx) > 3:
            adx_change = abs(float(adx.iloc[idx]) - float(adx.iloc[idx - 3]))
            adx_slope_ok = adx_change < c.adx_slope_max_short
        
        # Combine: Volume OK + Red Candle + RSI + ADX slope
        short_entry_ok = short_vol_ok and is_red_candle and short_rsi_ok and adx_slope_ok

        # Volume & ATR log
        vol_ratio = curr_vol / vol_avg if (vol_avg and vol_avg > 0) else 0
        atr_ratio = curr_atr / atr_avg_50 if (atr_avg_50 and atr_avg_50 > 0) else 0
        
        logger.info(f"📈 LONG FILTERS | Vol: {vol_ratio:.2f}x ({'✅' if long_vol_ok else '❌'}) Green:{'✅' if is_green_candle else '❌'} | ATR: {atr_ratio:.2f} ({'✅' if long_atr_ok else '❌'})")
        logger.info(f"📉 SHORT FILTERS | Vol: {vol_ratio:.2f}x ({'✅' if short_vol_ok else '❌'}) Red:{'✅' if is_red_candle else '❌'} | ATR: {atr_ratio:.2f} ({'✅' if short_atr_ok else '❌'})")

        # LONG: All layers + volume + ATR ratio + RSI + consecutive green (GENETIC_V2)
        if trend_up and wae_green and wae_exploding and adx_strong_long and h1_trend_up and (not h4_trend_down) and di_bullish and long_entry_ok and long_atr_ok:
            signal = Signal.LONG
            logger.info(f"📈 LONG SIGNAL | T3↑ + WAE💥 + ADX{curr_adx:.0f}≥{c.adx_threshold_long} + 1H↑ + 4H✓ + DI↑ + Vol✓ + ConsGreen✓")

        # SHORT: All layers (GENETIC_V2: higher ADX threshold)
        elif trend_down and wae_red and wae_exploding and adx_strong_short and h1_trend_down and (not h4_trend_up) and di_bearish and short_entry_ok and short_atr_ok:
            signal = Signal.SHORT
            logger.info(f"📉 SHORT SIGNAL | T3↓ + WAE💥 + ADX{curr_adx:.0f}≥{c.adx_threshold_short} + 1H↓ + 4H✓ + DI↓ + Vol✓ + RSI✓")
        
        if signal == Signal.NONE:
            # Detailed logging for debugging
            reasons = []
            if not adx_strong_long and not adx_strong_short:
                reasons.append(f"ADX {curr_adx:.0f} < L{c.adx_threshold_long}/S{c.adx_threshold_short}")
            if not wae_exploding:
                reasons.append("WAE not exploding")
            if trend_up and not h1_trend_up:
                reasons.append("15m↑ but 1H↓")
            if trend_down and not h1_trend_down:
                reasons.append("15m↓ but 1H↑")
            
            # Revised reasons for new logic
            if trend_up and not long_entry_ok:
                if not is_green_candle: reasons.append("LONG: Red candle 📉")
                else: reasons.append("LONG: Low Vol")
            if trend_down and not short_entry_ok:
                if not is_red_candle: reasons.append("SHORT: Green candle 📈")
                else: reasons.append("SHORT: Low Vol")

            if trend_up and not long_atr_ok:
                reasons.append("LONG ATR ratio high")
            logger.debug(f"❌ NO SIGNAL | {', '.join(reasons) if reasons else 'No trend'}")
            return None
        
        # =====================================================================
        # CALCULATE SL/TP (ATR-Based)
        # =====================================================================
        entry_price = close.iloc[-1]  # Use current price for entry
        
        # ATR-based SL/TP
        sl_distance = curr_atr * c.sl_atr_mult
        tp_distance = curr_atr * c.tp_atr_mult
        
        if signal == Signal.LONG:
            sl = entry_price - sl_distance
            tp = entry_price + tp_distance
        else:
            sl = entry_price + sl_distance
            tp = entry_price - tp_distance
        
        logger.info(
            f"🚀 SIGNAL: {signal.value.upper()} | "
            f"Entry: ${entry_price:.2f} | SL: ${sl:.2f} (ATR×{c.sl_atr_mult}) | TP: ${tp:.2f} (ATR×{c.tp_atr_mult})"
        )
        
        return TradeSetup(signal, entry_price, sl, tp, curr_atr, "ATR_PULLBACK_ENTRY")


# =============================================================================
# RISK ENGINE
# =============================================================================
class RiskEngine:
    """Position sizing and risk checks."""
    
    STATE_FILE = Path(__file__).parent / "bot_state.json"
    
    def __init__(self, config: BotConfig):
        self.config = config
        self.exchange = None
        self.daily_pnl = 0.0
        self.daily_start_balance = 0.0
        self.wins = 0
        self.losses = 0
        self.consecutive_losses = 0  # Track for loss streak protection
        self.pause_until = None  # Pause trading until this time
        self.highest_balance = 0.0  # All-time high balance for ATH drawdown
        self.total_trades = 0
        self.total_wins = 0
        # v5.0 Production Safety
        self.daily_trades = 0  # Trade count today
        self.cooldown_until_bar: Optional[datetime] = None  # Cooldown after loss
        self.bars_since_loss = 999  # Large default = no cooldown active
        self._load_state()  # Load saved state on init
    
    def _load_state(self):
        """Load state from JSON file."""
        try:
            if self.STATE_FILE.exists():
                import json
                with open(self.STATE_FILE, 'r') as f:
                    state = json.load(f)
                self.consecutive_losses = state.get('consecutive_losses', 0)
                self.highest_balance = state.get('highest_balance', 0.0)
                self.total_trades = state.get('total_trades', 0)
                self.total_wins = state.get('total_wins', 0)
                pause_str = state.get('pause_until')
                if pause_str:
                    self.pause_until = datetime.fromisoformat(pause_str)
                logger.info(f"📥 State loaded: highest=${self.highest_balance:.2f}, trades={self.total_trades}")
        except Exception as e:
            logger.warning(f"⚠️ Could not load state: {e}")
    
    def _save_state(self):
        """Save state to JSON file."""
        try:
            import json
            state = {
                'consecutive_losses': self.consecutive_losses,
                'highest_balance': self.highest_balance,
                'pause_until': self.pause_until.isoformat() if self.pause_until else None,
                'total_trades': self.total_trades,
                'total_wins': self.total_wins
            }
            with open(self.STATE_FILE, 'w') as f:
                json.dump(state, f)
        except Exception as e:
            logger.warning(f"⚠️ Could not save state: {e}")
    
    def update_highest_balance(self, balance: float):
        """Update highest balance if new ATH."""
        if balance > self.highest_balance:
            self.highest_balance = balance
            self._save_state()
    
    def set_exchange(self, exchange):
        self.exchange = exchange
    
    def reset_daily(self, balance: float):
        """Reset daily tracking."""
        self.daily_pnl = 0.0
        self.daily_start_balance = balance
        self.daily_trades = 0  # v5.0: Reset daily trade counter
        self.highest_balance = balance  # Reset ATH daily — prevents permanent lockout
        self._save_state()
    
    def record_pnl(self, pnl: float) -> Optional[str]:
        """Record trade PnL. Returns pause message if triggered."""
        self.daily_pnl += pnl
        self.total_trades += 1  # Track total trades
        self.daily_trades += 1  # v5.0: Track daily trades
        
        if pnl > 0:
            self.wins += 1
            self.total_wins += 1
            self.losses = 0
            self.consecutive_losses = 0
            self.bars_since_loss = 999  # Reset cooldown
        else:
            self.losses += 1
            self.wins = 0
            self.consecutive_losses += 1
            self.bars_since_loss = 0  # v5.0: Start cooldown counter
            
            # 3 consecutive losses → 24h pause
            if self.consecutive_losses >= 3:
                self.pause_until = datetime.utcnow() + timedelta(hours=24)
                self._save_state()
                return f"🛑 3 consecutive losses! Bot paused until {self.pause_until.strftime('%Y-%m-%d %H:%M')} UTC"
        
        self._save_state()  # Save state after each trade
        return None
    
    def get_daily_summary(self, balance: float) -> str:
        """Generate daily performance summary for Telegram."""
        total = self.total_trades
        wins = self.total_wins
        win_rate = (wins / total * 100) if total > 0 else 0
        
        # Calculate max drawdown from ATH
        ath_dd = ((self.highest_balance - balance) / self.highest_balance * 100) if self.highest_balance > 0 else 0
        
        return (
            f"📊 <b>DAILY SUMMARY</b>\n"
            f"━━━━━━━━━━━━━━\n"
            f"📈 Balance: ${balance:.2f}\n"
            f"🏆 ATH: ${self.highest_balance:.2f}\n"
            f"📉 ATH DD: {ath_dd:.1f}%\n"
            f"━━━━━━━━━━━━━━\n"
            f"🎯 Total Trades: {total}\n"
            f"✅ Wins: {wins}\n"
            f"📊 Win Rate: {win_rate:.1f}%\n"
            f"💰 Daily PnL: ${self.daily_pnl:+.2f}"
        )
    
    def can_trade(self, balance: float) -> tuple[bool, str]:
        """Check if trading is allowed."""
        # Auto-init start balance
        if self.daily_start_balance <= 1.0 and balance > 5:
            self.daily_start_balance = balance
        
        # Update highest balance (ATH)
        self.update_highest_balance(balance)
        
        # Check if paused due to consecutive losses
        if self.pause_until and datetime.utcnow() < self.pause_until:
            remaining = self.pause_until - datetime.utcnow()
            return False, f"Paused for {remaining.seconds // 3600}h {(remaining.seconds % 3600) // 60}m (loss streak)"
        elif self.pause_until and datetime.utcnow() >= self.pause_until:
            # Pause expired, reset
            self.pause_until = None
            self.consecutive_losses = 0
            self._save_state()
            logger.info("✅ Loss streak pause expired, trading resumed")
        
        # ATH Drawdown protection (>20% from highest balance STOP)
        if self.highest_balance > 0:
            ath_drawdown_pct = (self.highest_balance - balance) / self.highest_balance
            if ath_drawdown_pct >= 0.20:
                return False, f"ATH drawdown limit: {ath_drawdown_pct*100:.1f}% (max 20% from ${self.highest_balance:.2f})"
        
        # Daily Drawdown protection (>10% stop)
        if self.daily_start_balance > 0:
            drawdown_pct = -self.daily_pnl / self.daily_start_balance
            if drawdown_pct >= 0.10:
                return False, f"Daily drawdown limit: {drawdown_pct*100:.1f}% (max 10%)"
        
        # Daily loss limit
        max_loss = self.daily_start_balance * self.config.daily_loss_limit
        if self.daily_pnl <= -max_loss:
            return False, f"Daily loss limit hit: ${self.daily_pnl:.2f}"
        
        # Minimum balance
        if balance < 2:
            return False, f"Balance too low: ${balance:.2f}"
        
        # v5.0: Daily trade limit
        if self.daily_trades >= self.config.max_daily_trades:
            return False, f"Daily trade limit reached: {self.daily_trades}/{self.config.max_daily_trades}"
        
        # v5.0: Cooldown after loss
        if self.bars_since_loss < self.config.cooldown_bars:
            return False, f"Loss cooldown: {self.bars_since_loss}/{self.config.cooldown_bars} bars"
        
        return True, "OK"
    
    def increment_cooldown_bar(self):
        """Call on each new candle to advance cooldown counter."""
        if self.bars_since_loss < 999:
            self.bars_since_loss += 1
    
    def calculate_position_size(self, balance: float, entry: float, sl: float) -> tuple[float, float]:
        """Calculate position size with proper exchange precision."""
        if not self.exchange:
            max_cap = balance * self.config.leverage * 0.95
            size = max_cap / entry
            return size, max_cap
        
        # GENETIC_V2: Flat risk, no adjustment (backtest uses constant risk_per_trade)
        base_risk = self.config.risk_per_trade
        risk_amount = balance * base_risk
        
        # Calculate SL distance as percentage
        sl_distance = abs(entry - sl)
        sl_distance_pct = sl_distance / entry
        
        if sl_distance_pct <= 0:
            return 0.0, 0.0
        
        # Position sizing: How much can we risk?
        # If SL hits: loss = SL_distance × size
        # We want: loss = risk_amount
        # So: size = risk_amount / SL_distance
        raw_size = risk_amount / sl_distance
        position_notional = raw_size * entry
        
        # Check min notional
        if position_notional < self.config.min_notional:
            raw_size = (self.config.min_notional + 0.1) / entry
        
        # Apply exchange precision
        try:
            symbol = self.config.symbol
            size_str = self.exchange.amount_to_precision(symbol, raw_size)
            final_size = float(size_str)
        except Exception as e:
            logger.error(f"❌ Precision Error: {e}")
            final_size = float(int(raw_size / 0.001) * 0.001)
        
    
        # Let exchange handle minimum size (Binance will reject if too small)
        # Don't artificially inflate position size - it breaks risk calculation!
    
        
        final_notional = final_size * entry
        
        # Check wallet capacity (reduced buffer for margin requirements)
        max_wallet_capacity = balance * self.config.leverage * 0.85
        if final_notional > max_wallet_capacity:
            final_notional = max_wallet_capacity
            final_size = final_notional / entry
            # Let exchange precision handle minimum
            try:
                final_size = float(self.exchange.amount_to_precision(symbol, final_size))
            except:
                pass
        
        return final_size, final_notional


# =============================================================================
# ORDER EXECUTOR
# =============================================================================
class OrderExecutor:
    """Execute orders on Binance (supports dry-run mode)."""
    
    def __init__(self, exchange: ccxt.Exchange, config: BotConfig):
        self.exchange = exchange
        self.config = config
        self._dry_run_counter = 0  # For generating fake order IDs
    
    def _next_dry_id(self) -> str:
        """Generate unique dry-run order ID."""
        self._dry_run_counter += 1
        return f"DRY_{int(_time.time())}_{self._dry_run_counter}"
    
    def place_market_order(self, side: str, size: float) -> Optional[dict]:
        """Place market order (or simulate in dry-run)."""
        if self.config.dry_run:
            fake_id = self._next_dry_id()
            # Get approximate price for simulation
            try:
                ticker = self.exchange.fetch_ticker(self.config.symbol)
                price = ticker.get('last', 0)
            except:
                price = 0
            logger.info(f"� [DRY-RUN] Market {side.upper()} | Size: {size} | ~Price: {price:.2f}")
            return {'id': fake_id, 'average': price, 'status': 'closed', 'dry_run': True}
        try:
            logger.info(f"�🔍 DEBUG: Attempting {side} order for {size} units")
            
            # Simple market order for Binance Futures
            order = self.exchange.create_market_order(
                symbol=self.config.symbol,
                side=side,
                amount=size
            )
                
            logger.info(f"✅ Market order filled: {order['id']}")
            return order
        except Exception as e:
            logger.error(f"❌ Market order failed: {e}")
            logger.error(f"🔍 DEBUG: Side={side}, Size={size}, Symbol={self.config.symbol}")
            return None
    
    def place_sl_order(self, close_side: str, size: float, stop_price: float) -> Optional[str]:
        """Place stop-loss order with verification (or simulate in dry-run)."""
        if self.config.dry_run:
            fake_id = self._next_dry_id()
            logger.info(f"📝 [DRY-RUN] SL {close_side.upper()} | Size: {size} | Stop: ${stop_price:.2f}")
            return fake_id
        import time
        try:
            order = self.exchange.create_order(
                symbol=self.config.symbol,
                type='STOP_MARKET',
                side=close_side,
                amount=size,
                params={'stopPrice': stop_price, 'reduceOnly': True}
            )
            order_id = order['id']
            
            # Verify order was placed
            time.sleep(0.3)
            open_orders = self.exchange.fetch_open_orders(self.config.symbol)
            exists = any(o['id'] == order_id for o in open_orders)
            
            if exists:
                logger.info(f"🛡️ SL order placed + verified: {order_id} @ ${stop_price:.2f}")
            else:
                logger.warning(f"⚠️ SL order {order_id} not found in open orders (may have filled)")
            return order_id
        except Exception as e:
            logger.error(f"❌ SL order failed: {e}")
            return None
    
    def place_tp_order(self, close_side: str, size: float, stop_price: float) -> Optional[str]:
        """Place take-profit order (or simulate in dry-run)."""
        if self.config.dry_run:
            fake_id = self._next_dry_id()
            logger.info(f"📝 [DRY-RUN] TP {close_side.upper()} | Size: {size} | Stop: ${stop_price:.2f}")
            return fake_id
        import time
        try:
            order = self.exchange.create_order(
                symbol=self.config.symbol,
                type='TAKE_PROFIT_MARKET',
                side=close_side,
                amount=size,
                params={'stopPrice': stop_price, 'reduceOnly': True}
            )
            order_id = order['id']
            
            # Verify order was placed
            time.sleep(0.3)
            open_orders = self.exchange.fetch_open_orders(self.config.symbol)
            exists = any(o['id'] == order_id for o in open_orders)
            
            if exists:
                logger.info(f"🎯 TP order placed + verified: {order_id} @ ${stop_price:.2f}")
            else:
                logger.warning(f"⚠️ TP order {order_id} not found in open orders")
            return order_id
        except Exception as e:
            logger.warning(f"⚠️ TP order failed: {e}")
            return None
    
    def cancel_order(self, order_id: str, retries: int = 3) -> bool:
        """Cancel order by ID with retry and verification (skip in dry-run)."""
        if self.config.dry_run:
            logger.info(f"📝 [DRY-RUN] Cancel order: {order_id}")
            return True
        import time
        
        for attempt in range(retries):
            try:
                self.exchange.cancel_order(order_id, self.config.symbol)
                time.sleep(0.3)  # Wait for exchange to process
                
                # CRITICAL: Verify order was actually cancelled
                open_orders = self.exchange.fetch_open_orders(self.config.symbol)
                still_exists = any(o['id'] == order_id for o in open_orders)
                
                if not still_exists:
                    logger.info(f"🗑️ Order cancelled + verified: {order_id}")
                    return True
                else:
                    logger.warning(f"⚠️ Order {order_id} still open after cancel, retrying...")
                    
            except Exception as e:
                error_msg = str(e)
                # Order already cancelled or filled - treat as success
                if 'Unknown order' in error_msg or 'UNKNOWN_ORDER' in error_msg:
                    logger.info(f"🗑️ Order already closed: {order_id}")
                    return True
                    
                if attempt < retries - 1:
                    wait_time = 0.5 * (2 ** attempt)  # Exponential backoff: 0.5s, 1s, 2s
                    logger.warning(f"⚠️ Cancel attempt {attempt+1} failed, retrying in {wait_time}s: {e}")
                    time.sleep(wait_time)
                else:
                    logger.warning(f"⚠️ Cancel failed after {retries} attempts for {order_id}: {e}")
                    return False
        return False


# =============================================================================
# POSITION MANAGER
# =============================================================================
@dataclass
class Position:
    side: str
    entry_price: float
    size: float
    stop_loss: float
    take_profit: float
    entry_time: datetime
    sl_order_id: Optional[str] = None
    tp_order_id: Optional[str] = None
    breakeven_done: bool = False  # Track if breakeven already triggered
    partial_close_done: bool = False  # Track if partial close done
    entry_volume: float = 0.0  # 20-bar avg volume at entry
    # NEW: Bar tracking fields (prevent reset on sync)
    bars_in_trade: int = 0
    highest_pnl: float = 0.0
    highest_price: float = 0.0
    last_bar_time: Optional[datetime] = None


class PositionManager:
    """Track and manage open position."""
    
    def __init__(self):
        self.position: Optional[Position] = None
        self.last_trade_candle_time: Optional[datetime] = None
    
    def has_position(self) -> bool:
        return self.position is not None
    
    def open_position(self, side: str, entry: float, size: float, sl: float, tp: float, candle_time: datetime, entry_volume: float = 0.0):
        """Record new position."""
        self.position = Position(
            side=side,
            entry_price=entry,
            size=size,
            stop_loss=sl,
            take_profit=tp,
            entry_time=datetime.now(),
            entry_volume=entry_volume
        )
        self.last_trade_candle_time = candle_time
    
    def set_order_ids(self, sl_id: Optional[str], tp_id: Optional[str]):
        """Store SL/TP order IDs."""
        if self.position:
            self.position.sl_order_id = sl_id
            self.position.tp_order_id = tp_id
    
    def close_position(self) -> Optional[Position]:
        """Clear position and return it."""
        pos = self.position
        self.position = None
        return pos


# =============================================================================
# DATA FETCHER
# =============================================================================
class DataFetcher:
    """Fetch and manage candle data."""
    
    def __init__(self, exchange: ccxt.Exchange, config: BotConfig):
        self.exchange = exchange
        self.config = config
        self.candles: Optional[pd.DataFrame] = None
    
    def fetch_candles(self, limit: int = 200) -> pd.DataFrame:
        """Fetch OHLCV data."""
        ohlcv = self.exchange.fetch_ohlcv(
            self.config.symbol,
            self.config.timeframe,
            limit=limit
        )
        
        df = pd.DataFrame(
            ohlcv,
            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
        )
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)
        
        self.candles = df
        return df
    
    def get_last_price(self) -> float:
        """Get latest close price."""
        if self.candles is None or self.candles.empty:
            return 0.0
        return float(self.candles['close'].iloc[-1])
    
    def get_last_candle_time(self) -> Optional[datetime]:
        """Get timestamp of last candle."""
        if self.candles is None or len(self.candles) == 0:
            return None
        return self.candles.index[-1]


# =============================================================================
# TELEGRAM NOTIFIER
# =============================================================================
class TelegramNotifier:
    """Simple Telegram notifications."""
    
    def __init__(self, token: str, chat_id: str):
        self.token = token
        self.chat_id = chat_id
        self.enabled = bool(token and chat_id)
    
    def send(self, message: str):
        """Send Telegram message."""
        if not self.enabled:
            return
        
        try:
            import requests
            url = f"https://api.telegram.org/bot{self.token}/sendMessage"
            requests.post(
                url,
                data={'chat_id': self.chat_id, 'text': message, 'parse_mode': 'HTML'},
                timeout=5
            )
        except Exception as e:
            logger.debug(f"Telegram error: {e}")


# =============================================================================
# LIVE TRADING BOT
# =============================================================================
class LiveTradingBot:
    """
    Production Live Trading Bot v5.0 (GENETIC_V2 + Production Hardening)
    
    ARCHITECTURE:
    - Bot places entry order + SL/TP orders on Binance
    - Binance executes SL/TP when price hits
    - Bot monitors position status via API
    - v5.0: Spread check, daily trade limit, cooldown, funding rate
    """
    
    def __init__(
        self,
        api_key: str,
        api_secret: str,
        telegram_token: str = None,
        telegram_chat_id: str = None,
        config: BotConfig = None,
    ):
        self.api_key = api_key
        self.api_secret = api_secret
        self.config = config or BotConfig()
        
        # Components
        self.exchange: Optional[ccxt.Exchange] = None
        self.data_fetcher: Optional[DataFetcher] = None
        self.signal_engine: Optional[SignalEngine] = None
        self.risk_engine: Optional[RiskEngine] = None
        self.order_executor: Optional[OrderExecutor] = None
        self.position_manager: Optional[PositionManager] = None
        self.telegram: Optional[TelegramNotifier] = None
        
        # State
        self.running = False
        self.balance = 0.0
        self.last_candle_time = None
        self._last_balance_snapshot = 0.0
        self._last_reset_date = datetime.utcnow().date()
        self._is_entering = False  # v5.0: Duplicate entry protection
        self._consecutive_errors = 0  # v5.0: Network reconnection counter
        
        # Stats
        self.stats = {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "total_pnl": 0.0,
            "start_time": None
        }
        
        # Telegram
        if telegram_token and telegram_chat_id:
            self.telegram = TelegramNotifier(telegram_token, telegram_chat_id)
        
        logger.info("\n" + "=" * 60)
        logger.info("🤖 Live Trading Bot v5.0 (WAE Strategy + Production Hardening)")
        logger.info(f"   Symbol: {self.config.symbol}")
        logger.info(f"   Timeframe: {self.config.timeframe}")
        logger.info(f"   Leverage: {self.config.leverage}x")
        logger.info(f"   Strategy: T3 + ADX + WAE (GENETIC_V2)")
        logger.info("=" * 60)
    
    async def start(self):
        """Start the bot."""
        logger.info("🚀 Starting bot...")
        
        # Initialize exchange
        self.exchange = ccxt.binance({
            'apiKey': self.api_key,
            'secret': self.api_secret,
            'enableRateLimit': True,
            'options': {
                'defaultType': 'future',
                'adjustForTimeDifference': True,
                'recvWindow': 60000,
                'fetchCurrencies': False,  # Skip spot API call (futures-only key)
            }
        })
        
        # Load markets
        logger.info("📊 Loading markets...")
        self.exchange.load_markets()
        
        # Set leverage
        try:
            self.exchange.set_leverage(self.config.leverage, self.config.symbol.replace("/", ""))
            logger.info(f"✅ Leverage set to {self.config.leverage}x")
        except Exception as e:
            logger.warning(f"⚠️ Leverage setting failed: {e}")
        
        # v5.0: Dynamic min_notional from exchange
        try:
            market = self.exchange.market(self.config.symbol)
            limits = market.get('limits', {}).get('cost', {})
            exchange_min = limits.get('min')
            if exchange_min and exchange_min > 0:
                old_min = self.config.min_notional
                self.config.min_notional = float(exchange_min)
                logger.info(f"✅ Dynamic min_notional: ${self.config.min_notional} (was ${old_min})")
        except Exception as e:
            logger.warning(f"⚠️ Could not fetch dynamic min_notional: {e} — using default ${self.config.min_notional}")
        
        # Initialize components
        self.data_fetcher = DataFetcher(self.exchange, self.config)
        self.signal_engine = SignalEngine(self.config)
        self.risk_engine = RiskEngine(self.config)
        self.risk_engine.set_exchange(self.exchange)
        self.order_executor = OrderExecutor(self.exchange, self.config)
        self.position_manager = PositionManager()
        
        # CRITICAL: Sync existing position and orders from Binance
        await self._sync_existing_position()
        
        # Sync balance
        await self._sync_balance()
        self.risk_engine.reset_daily(self.balance)
        self._last_balance_snapshot = self.balance
        
        self.running = True
        self.stats["start_time"] = datetime.now()
        
        # Startup notification with state info
        pause_status = "⏸️ PAUSED" if self.risk_engine.pause_until else "✅ Active"
        if self.risk_engine.pause_until:
            remaining = self.risk_engine.pause_until - datetime.utcnow()
            pause_status = f"⏸️ Paused ({remaining.seconds // 3600}h remaining)"
        
        mode_label = "🟡 DRY-RUN" if self.config.dry_run else "🟢 LIVE"
        
        self._notify(
            f"{mode_label} <b>BOT V5 STARTED</b>\n"
            f"━━━━━━━━━━━━━━\n"
            f"💰 Balance: ${self.balance:.2f}\n"
            f"🏆 ATH: ${self.risk_engine.highest_balance:.2f}\n"
            f"📊 Total Trades: {self.risk_engine.total_trades}\n"
            f"━━━━━━━━━━━━━━\n"
            f"Status: {pause_status}\n"
            f"Symbol: {self.config.symbol}\n"
            f"Min Notional: ${self.config.min_notional}\n"
            f"Strategy: WAE + T3 + ADX (GENETIC_V2)\n"
            f"Safety: Spread✓ DailyLimit✓ Cooldown✓ FundingRate✓"
        )
        
        # Main loop
        await self._main_loop()
    
    async def _sync_existing_position(self):
        """Sync with existing Binance position and orders on startup."""
        try:
            symbol = self.config.symbol.replace("/", "")
            
            # Check for existing position
            positions = self.exchange.fetch_positions([self.config.symbol])
            open_pos = None
            for p in positions:
                if float(p.get('contracts', 0)) != 0:
                    open_pos = p
                    break
            
            # Check for existing open orders
            open_orders = self.exchange.fetch_open_orders(self.config.symbol)
            
            if open_pos:
                # Position exists - sync it
                contracts = abs(float(open_pos['contracts']))
                # Binance uses 'side' field: 'long' or 'short'
                binance_side = open_pos.get('side', '').lower()
                side = 'buy' if binance_side == 'long' else 'sell'
                entry_price = float(open_pos.get('entryPrice', 0))
                
                logger.info(f"🔄 Found existing position: {side.upper()} {contracts} @ ${entry_price:.2f}")
                
                # Find SL/TP orders
                sl_id, tp_id = None, None
                sl_price, tp_price = entry_price * 1.05, entry_price * 0.95  # defaults
                
                for order in open_orders:
                    order_type = order.get('type', '')
                    if 'stop' in order_type.lower():
                        sl_id = order['id']
                        sl_price = float(order.get('stopPrice', sl_price))
                    elif 'take' in order_type.lower() or 'limit' in order_type.lower():
                        tp_id = order['id']
                        tp_price = float(order.get('price', tp_price))
                
                # Create position in manager
                self.position_manager.position = Position(
                    side=side,
                    entry_price=entry_price,
                    size=contracts,
                    stop_loss=sl_price,
                    take_profit=tp_price,
                    entry_time=datetime.now(),
                    sl_order_id=sl_id,
                    tp_order_id=tp_id
                )
                logger.info(f"✅ Position synced | SL: ${sl_price:.2f} | TP: ${tp_price:.2f}")
            
            elif open_orders:
                # No position but orphan orders exist - cancel them
                logger.warning(f"⚠️ Found {len(open_orders)} orphan orders, canceling...")
                for order in open_orders:
                    try:
                        self.exchange.cancel_order(order['id'], self.config.symbol)
                        logger.info(f"🗑️ Cancelled orphan order: {order['id']}")
                    except:
                        pass
            else:
                logger.info("✅ No existing position or orders")
                
        except Exception as e:
            logger.error(f"❌ Position sync failed: {e}")
    
    async def _sync_position_with_exchange(self):
        """Sync internal state with Binance - detect manual closes."""
        try:
            # Check if we think we have a position
            internal_has_pos = self.position_manager.has_position()
            
            # Check Binance for actual position
            positions = self.exchange.fetch_positions([self.config.symbol])
            exchange_has_pos = any(abs(float(p.get('contracts', 0))) > 0 for p in positions)
            
            # Mismatch: We think we have position but exchange doesn't
            if internal_has_pos and not exchange_has_pos:
                logger.warning("🔄 MANUAL CLOSE DETECTED - Syncing internal state")
                
                # Cancel any orphan orders
                try:
                    open_orders = self.exchange.fetch_open_orders(self.config.symbol)
                    for order in open_orders:
                        self.exchange.cancel_order(order['id'], self.config.symbol)
                        logger.info(f"🗑️ Cancelled orphan order: {order['id']}")
                except:
                    pass
                
                # Reset internal state
                self.position_manager.close_position()
                self.position_manager.last_trade_candle_time = None  # Allow immediate re-entry
                self._last_balance_snapshot = self.balance
                logger.info("✅ Internal state synced with exchange - ready for new trade")
                
        except Exception as e:
            logger.debug(f"Sync check failed: {e}")
    
    async def _main_loop(self):
        """Main trading loop."""
        logger.info("📊 Entering main loop...")
        
        while self.running:
            try:
                # Fetch data
                await asyncio.to_thread(self.data_fetcher.fetch_candles)
                curr_time = self.data_fetcher.get_last_candle_time()
                self._consecutive_errors = 0  # Reset on success
                # Sync balance
                await self._sync_balance()
                
                # Daily reset check + Summary notification
                today = datetime.utcnow().date()
                if today != self._last_reset_date:
                    # Send daily summary before reset
                    summary = self.risk_engine.get_daily_summary(self.balance)
                    self._notify(summary)
                    
                    # Reset daily stats
                    self.risk_engine.reset_daily(self.balance)
                    self._last_reset_date = today
                    logger.info("🔄 Daily stats reset + summary sent")
                
                # CRITICAL: Sync with Binance to detect manual closes
                await self._sync_position_with_exchange()
                
                # FIX 1: Detect new candle BEFORE signal analysis
                is_new_candle = (curr_time != self.last_candle_time)
                if is_new_candle:
                    logger.info(f"🕐 New Candle: {curr_time} | Balance: ${self.balance:.2f}")
                    self.last_candle_time = curr_time
                
                # Check position management (runs every poll for SL/TP/trailing)
                if self.position_manager.has_position():
                    await self._check_position_status()
                else:
                    # FIX 1: Only look for NEW signals when a candle has CLOSED
                    if is_new_candle:
                        # v5.0: Advance cooldown counter on each new candle
                        self.risk_engine.increment_cooldown_bar()
                        
                        setup = self.signal_engine.analyze(self.data_fetcher.candles)
                        
                        if setup:
                            can_trade, msg = self.risk_engine.can_trade(self.balance)
                            if can_trade:
                                await self._execute_entry(setup, curr_time)
                            else:
                                logger.warning(f"⚠️ Risk blocked: {msg}")
                    else:
                        logger.debug(f"⏳ Waiting for candle close... (polling)")
                
                await asyncio.sleep(self.config.poll_interval)
                
            except Exception as e:
                self._consecutive_errors += 1
                logger.error(f"❌ Loop error ({self._consecutive_errors}x): {e}")
                
                # v5.0: Auto-reconnect after 5 consecutive errors
                if self._consecutive_errors >= 5:
                    logger.warning("🔄 5 consecutive errors — attempting reconnection...")
                    await self._reconnect_exchange()
                    self._consecutive_errors = 0
                
                await asyncio.sleep(10)
    
    async def _execute_entry(self, setup: TradeSetup, candle_time):
        """Execute trade entry with production safety checks."""
        # v5.0: Duplicate entry protection
        if self._is_entering:
            logger.warning("⚠️ Entry already in progress, skipping (duplicate protection)")
            return
        self._is_entering = True
        
        try:
            # v5.0: Spread check
            spread_ok = self._check_spread()
            if not spread_ok:
                return
            
            # v5.0: Funding rate check
            side = "buy" if setup.signal == Signal.LONG else "sell"
            funding_ok = self._check_funding_rate(side)
            if not funding_ok:
                return
            
            size, notional = self.risk_engine.calculate_position_size(
                self.balance, setup.entry_price, setup.stop_loss
            )
            
            if size == 0:
                logger.warning("⚠️ Position size is 0, skipping")
                return
            
            close_side = "sell" if side == "buy" else "buy"
            
            logger.info(f"⚡ Executing {side.upper()} | Size: {size} | Notional: ${notional:.2f}")
        
            # Market order
            order = self.order_executor.place_market_order(side, size)
            if not order:
                return
            
            fill_price = float(order.get('average', setup.entry_price))
            
            # Recalculate SL/TP based on fill price
            atr = setup.atr
            if side == "buy":
                sl = fill_price - (atr * self.config.sl_atr_mult)
                tp = fill_price + (atr * self.config.tp_atr_mult)
            else:
                sl = fill_price + (atr * self.config.sl_atr_mult)
                tp = fill_price - (atr * self.config.tp_atr_mult)
            
            # Place SL/TP orders
            sl_id = self.order_executor.place_sl_order(close_side, size, sl)
            tp_id = self.order_executor.place_tp_order(close_side, size, tp)
            
            if not sl_id:
                # Emergency close if SL fails
                logger.error("❌ SL order failed, closing position")
                self.order_executor.place_market_order(close_side, size)
                return
            
            # Calculate entry volume (20-bar average) for volume exit detection
            df = self.data_fetcher.candles
            if 'volume' in df.columns and len(df) >= 20:
                avg_volume = df['volume'].iloc[-20:].mean()
            else:
                avg_volume = 0.0
            
            # Record position
            self.position_manager.open_position(side, fill_price, size, sl, tp, candle_time, entry_volume=avg_volume)
            self.position_manager.set_order_ids(sl_id, tp_id)
            
            self.stats['trades'] += 1
            
            # v5.0: Calculate liquidation price for awareness
            liq_distance_pct = 100.0 / self.config.leverage  # e.g. 10x → 10%
            if side == "buy":
                liq_price = fill_price * (1 - liq_distance_pct / 100)
            else:
                liq_price = fill_price * (1 + liq_distance_pct / 100)
            sl_to_liq_pct = abs(sl - liq_price) / fill_price * 100
            
            if sl_to_liq_pct < 2.0:
                logger.warning(f"⚠️ SL is only {sl_to_liq_pct:.1f}% from liquidation! Liq: ${liq_price:.2f}")
            
            mode_tag = "[DRY-RUN] " if self.config.dry_run else ""
            # Notify
            self._notify(
                f"🚀 <b>{mode_tag}ENTRY {side.upper()}</b>\n"
                f"Price: {fill_price:.2f}\n"
                f"SL: {sl:.2f}\n"
                f"TP: {tp:.2f}\n"
                f"Size: {size}\n"
                f"Liq: ~${liq_price:.2f} ({liq_distance_pct:.0f}% away)"
            )
            trade_logger.info(f"OPEN | {side.upper()} | {fill_price} | {size} | SL:{sl:.2f} | TP:{tp:.2f} | Liq:{liq_price:.2f}")
        finally:
            self._is_entering = False
    
    def _check_spread(self) -> bool:
        """v5.0: Check bid-ask spread before entry. Returns True if acceptable."""
        try:
            ticker = self.exchange.fetch_ticker(self.config.symbol)
            bid = ticker.get('bid', 0)
            ask = ticker.get('ask', 0)
            if bid and ask and bid > 0:
                spread_pct = (ask - bid) / bid
                if spread_pct > self.config.max_spread_pct:
                    logger.warning(
                        f"⚠️ SPREAD TOO WIDE: {spread_pct*100:.4f}% > {self.config.max_spread_pct*100:.4f}% | "
                        f"Bid: {bid:.4f} Ask: {ask:.4f} — skipping entry"
                    )
                    return False
                logger.debug(f"✅ Spread OK: {spread_pct*100:.4f}%")
            return True
        except Exception as e:
            logger.warning(f"⚠️ Spread check failed: {e} — allowing entry")
            return True
    
    def _check_funding_rate(self, side: str) -> bool:
        """v5.0: Check funding rate before entry. Skip if against our direction."""
        try:
            funding = self.exchange.fetch_funding_rate(self.config.symbol)
            rate = funding.get('fundingRate', 0)
            if rate is None:
                return True
            
            # Positive funding = longs pay shorts
            # Negative funding = shorts pay longs
            # Skip if we'd be paying AND rate is high
            is_paying = (side == 'buy' and rate > 0) or (side == 'sell' and rate < 0)
            abs_rate = abs(rate)
            
            if is_paying and abs_rate > self.config.max_funding_rate:
                logger.warning(
                    f"⚠️ FUNDING RATE: {rate*100:.4f}% — {side.upper()} would pay | "
                    f"Threshold: {self.config.max_funding_rate*100:.2f}% — skipping entry"
                )
                return False
            
            logger.debug(f"✅ Funding OK: {rate*100:.4f}% ({'paying' if is_paying else 'receiving'})")
            return True
        except Exception as e:
            logger.debug(f"Funding check skipped: {e}")
            return True
    
    async def _reconnect_exchange(self):
        """v5.0: Reconnect to exchange after consecutive errors."""
        try:
            logger.info("🔄 Reconnecting to Binance...")
            self._notify("🔄 <b>RECONNECTING</b>\nMultiple errors detected, refreshing connection...")
            
            # Close existing connection
            try:
                self.exchange.close()
            except:
                pass
            
            # Create fresh connection
            self.exchange = ccxt.binance({
                'apiKey': self.api_key,
                'secret': self.api_secret,
                'enableRateLimit': True,
                'options': {
                    'defaultType': 'future',
                    'adjustForTimeDifference': True,
                    'recvWindow': 60000,
                    'fetchCurrencies': False,
                }
            })
            self.exchange.load_markets()
            
            # Update all components with new exchange
            self.data_fetcher.exchange = self.exchange
            self.order_executor.exchange = self.exchange
            self.risk_engine.set_exchange(self.exchange)
            
            logger.info("✅ Reconnection successful")
            self._notify("✅ <b>RECONNECTED</b>\nExchange connection restored.")
        except Exception as e:
            logger.error(f"❌ Reconnection failed: {e}")
            self._notify(f"❌ <b>RECONNECT FAILED</b>\n{e}")
    
    async def _check_position_status(self):
        """Check if position was closed by exchange."""
        try:
            # In dry-run mode, use internal state (exchange has no real position)
            if self.config.dry_run:
                is_open = self.position_manager.has_position()
            else:
                positions = self.exchange.fetch_positions([self.config.symbol])
                is_open = any(abs(float(p['contracts'])) > 0 for p in positions)
            
            logger.debug(f"🔍 Position check: exchange_open={is_open}, internal_has_position={self.position_manager.has_position()}")
            
            # Dynamic position management when open
            if is_open and self.position_manager.has_position():
                pos = self.position_manager.position  # Fixed: was current_position
                curr_price = self.data_fetcher.get_last_price()
                
                # Calculate unrealized PnL % (accounting for leverage)
                if pos.side == 'buy':
                    price_change_pct = (curr_price - pos.entry_price) / pos.entry_price
                else:
                    price_change_pct = (pos.entry_price - curr_price) / pos.entry_price
                
                # Account PnL = Price change % × Leverage
                pnl_pct = price_change_pct * self.config.leverage
                
                # -----------------------------------------------------------
                # MAX_TIME RULE: Close if position open > 40 bars (~10 hours)
                # -----------------------------------------------------------
                # Initialize highest_price if not set
                if pos.highest_price == 0.0:
                    pos.highest_price = pos.entry_price
                
                # CRITICAL: Only increment bars on NEW candle, not every poll
                curr_candle_time = self.data_fetcher.get_last_candle_time()
                if pos.last_bar_time != curr_candle_time:
                    pos.bars_in_trade += 1
                    pos.last_bar_time = curr_candle_time
                    logger.debug(f"📊 Bar {pos.bars_in_trade} | PnL: {pnl_pct*100:+.1f}%")
                    
                pos.highest_pnl = max(pos.highest_pnl, pnl_pct)
                
                # Track highest/lowest price for retrace calculation
                if pos.side == 'buy':
                    pos.highest_price = max(pos.highest_price, curr_price)
                else:
                    pos.highest_price = min(pos.highest_price, curr_price)
                
                # -----------------------------------------------------------
                # STALE TIMEOUT: Exit if trade going nowhere after N bars
                # Backtest: bars >= 18 AND highest_pnl < 1% → market close
                # -----------------------------------------------------------
                if pos.bars_in_trade >= self.config.stale_timeout_bars:
                    if pos.highest_pnl < self.config.stale_min_profit:
                        logger.warning(
                            f"🐌 STALE EXIT | Bar {pos.bars_in_trade}/{self.config.stale_timeout_bars} | "
                            f"Best PnL: {pos.highest_pnl*100:.1f}% < {self.config.stale_min_profit*100:.0f}% threshold"
                        )

                        # Close position
                        close_side = 'sell' if pos.side == 'buy' else 'buy'
                        order = self.order_executor.place_market_order(close_side, pos.size)

                        if order:
                            # Cancel SL/TP orders
                            if pos.sl_order_id:
                                self.order_executor.cancel_order(pos.sl_order_id)
                            if pos.tp_order_id:
                                self.order_executor.cancel_order(pos.tp_order_id)

                            pnl = pos.size * pos.entry_price * pnl_pct / self.config.leverage
                            self.balance += pnl
                            if pnl > 0:
                                self.stats['wins'] += 1
                            else:
                                self.stats['losses'] += 1
                            self.stats['total_pnl'] += pnl

                            self._notify(
                                f"🐌 <b>STALE EXIT</b>\n"
                                f"Bars: {pos.bars_in_trade} (~{pos.bars_in_trade * 15 / 60:.1f} hours)\n"
                                f"Best PnL: {pos.highest_pnl*100:.1f}%\n"
                                f"PnL: {pnl:+.2f} USDT ({pnl_pct*100:+.1f}%)\n"
                                f"Balance: ${self.balance:.2f}"
                            )
                            trade_logger.info(f"STALE | Bar {pos.bars_in_trade} | Best {pos.highest_pnl*100:.1f}% | PnL: {pnl:+.2f}")
                            self.position_manager.close_position()
                            return

                if pos.bars_in_trade >= self.config.max_bars_in_trade:
                    logger.warning(
                        f"⏰ MAX_TIME EXIT | Bar {pos.bars_in_trade}/{self.config.max_bars_in_trade} | "
                        f"PnL: {pnl_pct*100:.1f}%"
                    )
                    
                    # Close position
                    close_side = 'sell' if pos.side == 'buy' else 'buy'
                    order = self.order_executor.place_market_order(close_side, pos.size)
                    
                    if order:
                        # Cancel SL/TP orders
                        if pos.sl_order_id:
                            self.order_executor.cancel_order(pos.sl_order_id)
                        if pos.tp_order_id:
                            self.order_executor.cancel_order(pos.tp_order_id)
                        
                        pnl = pos.size * pos.entry_price * pnl_pct / self.config.leverage
                        self.balance += pnl
                        # PnL already tracked in stats
                        if pnl > 0:
                            self.stats['wins'] += 1
                        else:
                            self.stats['losses'] += 1
                        self.stats['total_pnl'] += pnl
                        
                        self._notify(
                            f"⏰ <b>MAX_TIME EXIT</b>\n"
                            f"Bars: {pos.bars_in_trade} (~{pos.bars_in_trade * 15 / 60:.1f} hours)\n"
                            f"PnL: {pnl:+.2f} USDT ({pnl_pct*100:+.1f}%)\n"
                            f"Balance: ${self.balance:.2f}"
                        )
                        trade_logger.info(f"MAX_TIME | Bar {pos.bars_in_trade} | PnL: {pnl:+.2f}")
                        self.position_manager.close_position()
                        return
                
                # -----------------------------------------------------------
                # RETRACE EXIT: If made 3%+ profit but pulled back 5%+, exit
                # -----------------------------------------------------------
                if pos.highest_pnl >= self.config.retrace_trigger_pct * 100:
                    if pos.side == 'buy':
                        retrace_pct = (pos.highest_price - curr_price) / pos.highest_price
                    else:
                        retrace_pct = (curr_price - pos.highest_price) / pos.highest_price
                    
                    if retrace_pct >= self.config.retrace_exit_pct:
                        logger.warning(
                            f"📉 RETRACE EXIT | Peak: {pos.highest_pnl:.1f}% | "
                            f"Retrace: {retrace_pct*100:.1f}%"
                        )
                        
                        # Close position
                        close_side = 'sell' if pos.side == 'buy' else 'buy'
                        order = self.order_executor.place_market_order(close_side, pos.size)
                        
                        if order:
                            if pos.sl_order_id:
                                self.order_executor.cancel_order(pos.sl_order_id)
                            if pos.tp_order_id:
                                self.order_executor.cancel_order(pos.tp_order_id)
                            
                            pnl = pos.size * pos.entry_price * pnl_pct / self.config.leverage
                            self.balance += pnl
                            # PnL already tracked in stats
                            if pnl > 0:
                                self.stats['wins'] += 1
                            else:
                                self.stats['losses'] += 1
                            self.stats['total_pnl'] += pnl
                            
                            self._notify(
                                f"📉 <b>RETRACE EXIT</b>\n"
                                f"Peak PnL: {pos.highest_pnl:.1f}%\n"
                                f"Retrace: {retrace_pct*100:.1f}%\n"
                                f"PnL: {pnl:+.2f} USDT ({pnl_pct*100:+.1f}%)\n"
                                f"Balance: ${self.balance:.2f}"
                            )
                            trade_logger.info(f"RETRACE | Peak {pos.highest_pnl:.1f}% | PnL: {pnl:+.2f}")
                            self.position_manager.close_position()
                            return
                
                # -----------------------------------------------------------
                # EARLY EXIT RULE: First N bars, if losing > X%, cut the trade
                # This catches fake moves before they hit full SL
                # -----------------------------------------------------------
                
                if pos.bars_in_trade <= self.config.early_exit_bars:
                    if pnl_pct < -self.config.early_exit_loss_pct:
                        logger.warning(
                            f"⚠️ EARLY EXIT | Bar {pos.bars_in_trade}/{self.config.early_exit_bars} | "
                            f"Loss: {pnl_pct*100:.1f}% > {self.config.early_exit_loss_pct*100:.0f}% threshold"
                        )
                        
                        # Close position immediately
                        close_side = 'sell' if pos.side == 'buy' else 'buy'
                        order = self.order_executor.place_market_order(close_side, pos.size)
                        
                        if order:
                            # Cancel SL/TP orders
                            if pos.sl_order_id:
                                self.order_executor.cancel_order(pos.sl_order_id)
                            if pos.tp_order_id:
                                self.order_executor.cancel_order(pos.tp_order_id)
                            
                            pnl = pos.size * pos.entry_price * pnl_pct / self.config.leverage
                            self.balance += pnl
                            # PnL already tracked in stats
                            self.stats['losses'] += 1
                            self.stats['total_pnl'] += pnl
                            
                            self._notify(
                                f"⚡ <b>EARLY EXIT (Fake Move)</b>\n"
                                f"Bar: {pos.bars_in_trade}/{self.config.early_exit_bars}\n"
                                f"PnL: {pnl:+.2f} USDT ({pnl_pct*100:+.1f}%)\n"
                                f"Reason: Quick reversal detected\n"
                                f"Balance: ${self.balance:.2f}"
                            )
                            trade_logger.info(f"EARLY_EXIT | Bar {pos.bars_in_trade} | PnL: {pnl:+.2f}")
                            self.position_manager.close_position()
                            return
                
                # -----------------------------------------------------------
                # PARTIAL CLOSE: GENETIC_V2 = 100% close at 1.3% profit
                # -----------------------------------------------------------
                if pnl_pct >= self.config.partial_close_pct and not pos.partial_close_done:
                    close_side = 'sell' if pos.side == 'buy' else 'buy'
                    partial_amount = pos.size * self.config.partial_size  # 100% = full close
                    partial_notional = partial_amount * curr_price
                    
                    # Skip if size too small for min notional
                    if partial_notional < self.config.min_notional:
                        logger.debug(f"⏭️ Partial close skipped: ${partial_notional:.2f} < ${self.config.min_notional}")
                        pos.partial_close_done = True
                    else:
                        order = self.order_executor.place_market_order(close_side, partial_amount)
                        
                        if order:
                            pos.partial_close_done = True
                            
                            if self.config.partial_size >= 1.0:
                                # V2: Full close — cancel all orders and close position
                                if pos.sl_order_id:
                                    self.order_executor.cancel_order(pos.sl_order_id)
                                if pos.tp_order_id:
                                    self.order_executor.cancel_order(pos.tp_order_id)
                                
                                pnl = pos.size * pos.entry_price * pnl_pct / self.config.leverage
                                self.balance += pnl
                                if pnl > 0:
                                    self.stats['wins'] += 1
                                else:
                                    self.stats['losses'] += 1
                                self.stats['total_pnl'] += pnl
                                
                                self._notify(
                                    f"💰 <b>PARTIAL FULL CLOSE</b>\n"
                                    f"100% closed @ +{pnl_pct*100:.1f}%\n"
                                    f"PnL: {pnl:+.2f} USDT\n"
                                    f"Balance: ${self.balance:.2f}"
                                )
                                trade_logger.info(f"PARTIAL_FULL | PnL: {pnl:+.2f} | {pnl_pct*100:.1f}%")
                                self.position_manager.close_position()
                                return
                            else:
                                # Fractional partial close — update remaining SL/TP
                                remaining_size = pos.size * (1.0 - self.config.partial_size)
                                pos.size = remaining_size
                                
                                old_sl_id = pos.sl_order_id
                                old_tp_id = pos.tp_order_id
                                
                                new_sl_id = self.order_executor.place_sl_order(close_side, remaining_size, pos.stop_loss)
                                new_tp_id = self.order_executor.place_tp_order(close_side, remaining_size, pos.take_profit)
                                
                                if new_sl_id:
                                    if old_sl_id:
                                        self.order_executor.cancel_order(old_sl_id)
                                    pos.sl_order_id = new_sl_id
                                else:
                                    logger.error("❌ New SL failed after partial close, keeping old SL")
                                
                                if new_tp_id:
                                    if old_tp_id:
                                        self.order_executor.cancel_order(old_tp_id)
                                    pos.tp_order_id = new_tp_id
                                
                                logger.info(
                                    f"💰 PARTIAL CLOSE | {self.config.partial_size*100:.0f}% @ {pnl_pct*100:.1f}% profit | "
                                    f"Remaining: {remaining_size:.4f}"
                                )
                                self._notify(
                                    f"💰 <b>PARTIAL CLOSE</b>\n"
                                    f"{self.config.partial_size*100:.0f}% closed @ +{pnl_pct*100:.1f}%\n"
                                    f"Trailing on {(1-self.config.partial_size)*100:.0f}%"
                                )
                # BREAKEVEN: At configured % profit, move SL to entry price
                # -----------------------------------------------------------
                if pnl_pct >= self.config.breakeven_trigger_pct and not pos.breakeven_done:
                    close_side = 'sell' if pos.side == 'buy' else 'buy'
                    
                    # FIX 3: SAFE ORDER UPDATE — Place NEW SL first, cancel OLD after
                    old_sl_id = pos.sl_order_id
                    old_tp_id = pos.tp_order_id
                    
                    new_sl_id = self.order_executor.place_sl_order(close_side, pos.size, pos.entry_price)
                    if new_sl_id:
                        # New SL confirmed — now safe to cancel old
                        if old_sl_id:
                            self.order_executor.cancel_order(old_sl_id)
                        pos.sl_order_id = new_sl_id
                        pos.stop_loss = pos.entry_price
                        pos.breakeven_done = True
                        
                        logger.info(
                            f"🔒 BREAKEVEN | SL moved to entry @ ${pos.entry_price:.2f} | "
                            f"Profit locked at +{pnl_pct*100:.1f}%"
                        )
                        
                        self._notify(
                            f"🔒 <b>BREAKEVEN</b>\n"
                            f"SL moved to entry\n"
                            f"Profit locked at +{pnl_pct*100:.1f}%"
                        )
                    else:
                        logger.error("❌ Breakeven SL failed, keeping existing SL — position still protected")
                # -----------------------------------------------------------
                # CHECK 0: Volume Exit — DISABLED (not in backtest)
                # -----------------------------------------------------------
                # NOTE: Removed VOLUME_COLLAPSE exit - not tested in backtest
                
                # -----------------------------------------------------------
                # CHECK 1: ADX Exit — DISABLED (not in backtest)
                # -----------------------------------------------------------
                # NOTE: Removed ADX_EXIT - not tested in backtest
                
                # -----------------------------------------------------------
                # CHECK 2: Breakeven — ACTIVE via PARTIAL CLOSE section above
                # (line ~1540: triggered at breakeven_trigger_pct=3%, SL→entry)
                # Duplicate implementation removed for clarity.
                # -----------------------------------------------------------
                
                # -----------------------------------------------------------
                # CHECK 2.5: TREND REVERSAL EXIT — DISABLED (not in backtest)
                # -----------------------------------------------------------
                # NOTE: Removed TREND_REVERSAL exit - not tested in backtest
                # This was closing positions based on a 4/5 scoring system
                # that doesn't exist in the optimizer-validated backtest.
                
                # -----------------------------------------------------------
                # CHECK 3: Trailing Stop (When Profitable)
                # -----------------------------------------------------------
                if self.config.enable_trailing_stop and pnl_pct > self.config.trailing_start_pct:
                    if df is not None and len(df) > 50:
                        atr_series = self.signal_engine._calc_atr(df['high'], df['low'], df['close'], 14)
                        current_atr = atr_series.iloc[-1]
                        
                        # DYNAMIC TRAILING: Tighter at higher profit (BACKTEST SYNC)
                        if pnl_pct >= 0.05:
                            trail_mult = 1.2  # Tight at 5%+
                        elif pnl_pct >= 0.03:
                            trail_mult = 1.4  # Medium at 3%+
                        else:
                            trail_mult = 1.6  # Looser at 2%+
                        
                        if pos.side == 'buy':
                            trailing_sl = curr_price - (current_atr * trail_mult)
                            # Only update if improvement is significant (min 0.5%)
                            improvement_pct = (trailing_sl - pos.stop_loss) / pos.entry_price
                            should_update = trailing_sl > pos.stop_loss and improvement_pct >= 0.005
                        else:
                            trailing_sl = curr_price + (current_atr * trail_mult)
                            # Only update if improvement is significant (min 0.5%)
                            improvement_pct = (pos.stop_loss - trailing_sl) / pos.entry_price
                            should_update = trailing_sl < pos.stop_loss and improvement_pct >= 0.005
                        
                        if should_update:
                            logger.info(
                                f"📈 TRAILING STOP | ${pos.stop_loss:.2f} → ${trailing_sl:.2f} | "
                                f"PnL: {pnl_pct*100:+.1f}%"
                            )
                            
                            # FIX 3: SAFE ORDER UPDATE — Place NEW SL first, cancel OLD after
                            close_side = 'sell' if pos.side == 'buy' else 'buy'
                            old_sl_id = pos.sl_order_id
                            
                            new_sl_id = self.order_executor.place_sl_order(close_side, pos.size, trailing_sl)
                            
                            if new_sl_id:
                                # New SL confirmed — now safe to cancel old
                                if old_sl_id:
                                    self.order_executor.cancel_order(old_sl_id)
                                pos.sl_order_id = new_sl_id
                                pos.stop_loss = trailing_sl
                                trade_logger.info(f"TRAILING_UPDATE | New SL: ${trailing_sl:.2f}")
                            else:
                                logger.error("❌ Trailing SL failed, keeping existing SL — position still protected")
                
                # -----------------------------------------------------------
                # CHECK 4: Profit Protection (Hard Limit) - Optional
                # -----------------------------------------------------------
                if self.config.enable_profit_protection and pnl_pct >= self.config.profit_protection_pct:
                    logger.info(f"💰 PROFIT PROTECTION: {pnl_pct*100:.1f}% >= {self.config.profit_protection_pct*100:.0f}%")
                    
                    # Market close the position
                    close_side = 'sell' if pos.side == 'buy' else 'buy'
                    order = self.order_executor.place_market_order(close_side, pos.size)
                    
                    if order:
                        # Cancel SL/TP orders
                        if pos.sl_order_id:
                            self.order_executor.cancel_order(pos.sl_order_id)
                        if pos.tp_order_id:
                            self.order_executor.cancel_order(pos.tp_order_id)
                        
                        # Close position in tracker
                        closed_pos = self.position_manager.close_position()
                        
                        # Calculate PnL
                        pnl = self.balance - self._last_balance_snapshot
                        logger.info(f"💰 PROFIT PROTECTION TRIGGERED | PnL: {pnl:+.2f}")
                        self._last_balance_snapshot = self.balance
                        
                        # Update stats
                        self.stats['wins'] += 1
                        self.stats['total_pnl'] += pnl
                        
                        # Notify
                        self._notify(
                            f"💰 <b>PROFIT LOCKED</b>\n"
                            f"PnL: {pnl:+.2f} USDT ({pnl_pct*100:+.1f}%)\n"
                            f"Balance: ${self.balance:.2f}"
                        )
                        trade_logger.info(f"PROFIT_CLOSE | {pnl_pct*100:.1f}% | PnL: {pnl:+.2f}")
                        return
            
            # --- DRY-RUN: Simulate SL/TP fills by checking price vs levels ---
            if self.config.dry_run and self.position_manager.has_position():
                pos = self.position_manager.position
                curr_price = self.data_fetcher.get_last_price()
                hit_sl = False
                hit_tp = False
                
                if pos.side == 'buy':
                    hit_sl = curr_price <= pos.stop_loss
                    hit_tp = curr_price >= pos.take_profit
                else:
                    hit_sl = curr_price >= pos.stop_loss
                    hit_tp = curr_price <= pos.take_profit
                
                if hit_sl or hit_tp:
                    exit_price = pos.stop_loss if hit_sl else pos.take_profit
                    if pos.side == 'buy':
                        pnl_pct = (exit_price - pos.entry_price) / pos.entry_price * self.config.leverage
                    else:
                        pnl_pct = (pos.entry_price - exit_price) / pos.entry_price * self.config.leverage
                    
                    pnl = pos.size * pos.entry_price * pnl_pct / self.config.leverage
                    self.balance += pnl
                    
                    exit_type = "SL" if hit_sl else "TP"
                    emoji = "❌" if hit_sl else "✅"
                    
                    if pnl > 0:
                        self.stats['wins'] += 1
                    else:
                        self.stats['losses'] += 1
                    self.stats['total_pnl'] += pnl
                    
                    self._notify(
                        f"{emoji} 📝 [DRY-RUN] {exit_type} HIT\n"
                        f"Entry: ${pos.entry_price:.2f} → Exit: ${exit_price:.2f}\n"
                        f"PnL: {pnl:+.2f} USDT ({pnl_pct*100:+.1f}%)\n"
                        f"Balance: ${self.balance:.2f}"
                    )
                    trade_logger.info(f"DRY_{exit_type} | Entry ${pos.entry_price:.2f} | Exit ${exit_price:.2f} | PnL: {pnl:+.2f}")
                    
                    pause_msg = self.risk_engine.record_pnl(pnl)
                    self.position_manager.close_position()
                    return
            
            if not is_open and self.position_manager.has_position():
                pos = self.position_manager.close_position()
                
                # Cancel remaining orders
                if pos.sl_order_id:
                    self.order_executor.cancel_order(pos.sl_order_id)
                if pos.tp_order_id:
                    self.order_executor.cancel_order(pos.tp_order_id)
                
                # Calculate PnL
                pnl = self.balance - self._last_balance_snapshot
                # PnL tracked in stats
                logger.info(f"📊 POSITION CLOSED BY EXCHANGE | PnL: {pnl:+.2f}")
                self._last_balance_snapshot = self.balance
                
                # Update stats
                if pnl > 0:
                    self.stats['wins'] += 1
                else:
                    self.stats['losses'] += 1
                self.stats['total_pnl'] += pnl
                
                # Notify
                emoji = "✅" if pnl > 0 else "❌"
                self._notify(
                    f"{emoji} <b>POSITION CLOSED</b>\n"
                    f"PnL: {pnl:+.2f} USDT\n"
                    f"Balance: ${self.balance:.2f}"
                )
                trade_logger.info(f"CLOSE | PnL: {pnl:+.2f}")
                
        except Exception as e:
            logger.error(f"❌ Position check error: {e}")
    
    async def _sync_balance(self):
        """Sync balance with exchange."""
        try:
            bal = self.exchange.fetch_balance()['USDT']
            self.balance = float(bal['free']) + float(bal['used'])
        except Exception as e:
            logger.debug(f"Balance sync error: {e}")
    
    def _notify(self, msg: str):
        """Send notification via Telegram and log."""
        if self.telegram:
            self.telegram.send(msg)
        # Log clean version
        clean_msg = msg.replace('<b>', '').replace('</b>', '').split('\n')[0]
        logger.info(f"📱 {clean_msg}")
    
    async def stop(self):
        """Stop the bot."""
        self.running = False
        self._notify("🔴 <b>BOT STOPPED</b>")
        logger.info("Bot stopped")


# =============================================================================
# RUNNER
# =============================================================================
async def main():
    import os
    from dotenv import load_dotenv
    
    # Fix: Use explicit path to .env (same directory as script or parent)
    script_dir = Path(__file__).parent
    env_path = script_dir / ".env"
    if not env_path.exists():
        env_path = script_dir.parent / ".env"
    load_dotenv(env_path)
    
    # v5.0: Paper trading mode — DEFAULT is DRY RUN (safe)
    # Use --live flag or LIVE_MODE=true env var to trade with real money
    live_mode = '--live' in sys.argv or os.getenv('LIVE_MODE', '').lower() in ('true', '1', 'yes')
    config = BotConfig(dry_run=not live_mode)
    
    if config.dry_run:
        logger.info("\n" + "🟡" * 20)
        logger.info("📝 PAPER TRADING MODE — No real orders will be placed")
        logger.info("   To go live: python3 live_botv2.py --live")
        logger.info("🟡" * 20 + "\n")
    else:
        logger.info("\n" + "🔴" * 20)
        logger.info("⚠️  LIVE TRADING MODE — REAL MONEY AT RISK")
        logger.info("🔴" * 20 + "\n")
    
    bot = LiveTradingBot(
        api_key=os.getenv("BINANCE_API_KEY"),
        api_secret=os.getenv("BINANCE_API_SECRET"),
        telegram_token=os.getenv("TELEGRAM_BOT_TOKEN"),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID"),
        config=config
    )
    
    # Setup signal handlers for graceful shutdown
    def signal_handler(signum, frame):
        logger.info(f"🛑 Received signal {signum}, shutting down gracefully...")
        asyncio.create_task(bot.stop())
    
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        await bot.start()
    except KeyboardInterrupt:
        logger.info("⌨️ Keyboard interrupt received")
        await bot.stop()
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        await bot.stop()


if __name__ == "__main__":
    asyncio.run(main())
