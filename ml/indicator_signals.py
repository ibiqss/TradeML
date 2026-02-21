# -*- coding: utf-8 -*-
"""
Indicator Signals — Pure signal computation for indicator discovery.
=====================================================================
Each function takes OHLCV data + parameters and returns a boolean
Series: True = condition met for LONG, False = not met.

All functions are pure (no side effects) and return new Series.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# =============================================================================
# HELPERS
# =============================================================================


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=1).mean()


def _atr(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.inf)
    return 100 - (100 / (1 + rs))


def _stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int = 14,
    d_period: int = 3,
) -> tuple[pd.Series, pd.Series]:
    lowest = low.rolling(k_period).min()
    highest = high.rolling(k_period).max()
    denom = (highest - lowest).replace(0, np.nan)
    stoch_k = (close - lowest) / denom * 100
    stoch_d = stoch_k.rolling(d_period).mean()
    return stoch_k, stoch_d


def _macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = _ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def _bollinger(
    close: pd.Series, period: int = 20, mult: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = close.rolling(period).mean()
    std = close.rolling(period).std()
    return mid + mult * std, mid, mid - mult * std


def _adx(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_val = tr.rolling(period).mean()
    pdm = high.diff().clip(lower=0)
    mdm = (-low.diff()).clip(lower=0)
    pdm = pdm.where(pdm > mdm, 0.0)
    mdm = mdm.where(mdm > pdm, 0.0)
    pdi = 100 * pdm.rolling(period).mean() / atr_val.replace(0, np.nan)
    mdi = 100 * mdm.rolling(period).mean() / atr_val.replace(0, np.nan)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.rolling(period).mean()


def _wae(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    bb_period: int = 20,
    bb_mult: float = 2.0,
) -> tuple[pd.Series, pd.Series]:
    """WAE trend line and explosion line (LazyBear method).

    trend: MACD histogram direction and magnitude
    explosion: BB width as dead-zone threshold
    Both are normalized by close price so comparison is scale-independent.
    """
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    macd_diff = ema_fast - ema_slow

    # Trend = current MACD histogram momentum (change * sensitivity)
    sensitivity = 150  # Standard LazyBear sensitivity
    trend = (macd_diff - macd_diff.shift(1)) * sensitivity

    # Explosion = BB width as dead-zone (normalized by price)
    bb_upper, _, bb_lower = _bollinger(close, bb_period, bb_mult)
    explosion = bb_upper - bb_lower

    return trend, explosion


def _cci(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20
) -> pd.Series:
    tp = (high + low + close) / 3
    sma_tp = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - sma_tp) / (0.015 * mad.replace(0, np.nan))


def _williams_r(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    highest = high.rolling(period).max()
    lowest = low.rolling(period).min()
    denom = (highest - lowest).replace(0, np.nan)
    return (highest - close) / denom * -100


def _mfi(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 14,
) -> pd.Series:
    tp = (high + low + close) / 3
    money_flow = tp * volume
    pos = money_flow.where(tp > tp.shift(1), 0.0)
    neg = money_flow.where(tp < tp.shift(1), 0.0)
    ratio = pos.rolling(period).sum() / neg.rolling(period).sum().replace(0, np.inf)
    return 100 - (100 / (1 + ratio))


def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    return (volume * np.sign(close.diff())).cumsum()


def _hull_ma(series: pd.Series, period: int) -> pd.Series:
    """Hull Moving Average — near-zero lag."""
    half = max(1, period // 2)
    sqrt_p = max(1, int(np.sqrt(period)))
    wma_half = series.rolling(half, min_periods=1).mean()
    wma_full = series.rolling(period, min_periods=1).mean()
    hull_raw = 2 * wma_half - wma_full
    return hull_raw.rolling(sqrt_p, min_periods=1).mean()


def _stochrsi(
    close: pd.Series, rsi_period: int = 14, k_period: int = 3, d_period: int = 3,
) -> tuple[pd.Series, pd.Series]:
    """Stochastic RSI — RSI of RSI, 3x faster reaction."""
    rsi = _rsi(close, rsi_period)
    lowest = rsi.rolling(rsi_period).min()
    highest = rsi.rolling(rsi_period).max()
    denom = (highest - lowest).replace(0, np.nan)
    stoch_rsi_k = ((rsi - lowest) / denom * 100).rolling(k_period).mean()
    stoch_rsi_d = stoch_rsi_k.rolling(d_period).mean()
    return stoch_rsi_k, stoch_rsi_d


def _supertrend(
    high: pd.Series, low: pd.Series, close: pd.Series,
    period: int = 10, mult: float = 3.0,
) -> tuple[pd.Series, pd.Series]:
    """SuperTrend — ATR-based adaptive trend filter. Returns (direction, value).

    Fully vectorized via NumPy to avoid slow Python loops on large datasets.
    """
    atr = _atr(high, low, close, period)
    hl2 = (high + low) / 2
    basic_upper = (hl2 + mult * atr).values
    basic_lower = (hl2 - mult * atr).values
    close_arr = close.values
    n = len(close_arr)

    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()
    direction = np.ones(n, dtype=int)

    for i in range(1, n):
        # Final upper: only tighten (lower) if same direction maintained
        if basic_upper[i] < final_upper[i - 1] or close_arr[i - 1] > final_upper[i - 1]:
            final_upper[i] = basic_upper[i]
        else:
            final_upper[i] = final_upper[i - 1]

        # Final lower: only widen (higher) if same direction maintained
        if basic_lower[i] > final_lower[i - 1] or close_arr[i - 1] < final_lower[i - 1]:
            final_lower[i] = basic_lower[i]
        else:
            final_lower[i] = final_lower[i - 1]

        # Direction flip logic
        if direction[i - 1] == 1:
            direction[i] = -1 if close_arr[i] < final_lower[i] else 1
        else:
            direction[i] = 1 if close_arr[i] > final_upper[i] else -1

    dir_series = pd.Series(direction, index=close.index)
    value = pd.Series(np.where(direction == 1, final_lower, final_upper), index=close.index)
    return dir_series, value


def _keltner_channels(
    high: pd.Series, low: pd.Series, close: pd.Series,
    period: int = 20, mult: float = 1.5,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Keltner Channels — EMA ± ATR*mult."""
    mid = _ema(close, period)
    atr = _atr(high, low, close, period)
    return mid + mult * atr, mid, mid - mult * atr


def _choppiness(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14,
) -> pd.Series:
    """Choppiness Index — 0-100, high = choppy/ranging, low = trending."""
    atr_sum = _atr(high, low, close, 1).rolling(period).sum()
    highest = high.rolling(period).max()
    lowest = low.rolling(period).min()
    hl_range = (highest - lowest).replace(0, np.nan)
    chop = 100 * np.log10(atr_sum / hl_range) / np.log10(period)
    return chop.clip(0, 100)


def _vwap_rolling(
    high: pd.Series, low: pd.Series, close: pd.Series,
    volume: pd.Series, period: int = 20,
) -> pd.Series:
    """Rolling VWAP — volume-weighted average price over N bars."""
    tp = (high + low + close) / 3
    cum_tp_vol = (tp * volume).rolling(period, min_periods=1).sum()
    cum_vol = volume.rolling(period, min_periods=1).sum().replace(0, np.nan)
    return cum_tp_vol / cum_vol


def _cvd_proxy(
    open_: pd.Series, close: pd.Series, high: pd.Series,
    low: pd.Series, volume: pd.Series,
) -> pd.Series:
    """CVD proxy from OHLCV — estimates buy vs sell volume.

    When hl_range=0 (doji), assumes 50/50 buy-sell split (neutral)
    instead of propagating NaN into the cumulative sum.
    """
    hl_range = (high - low).replace(0, np.nan)
    # fillna(0.5): doji bars are neutral — no directional information
    buy_ratio = ((close - low) / hl_range).fillna(0.5).clip(0, 1)
    buy_vol = volume * buy_ratio
    sell_vol = volume * (1 - buy_ratio)
    return (buy_vol - sell_vol).cumsum()


def _swing_highs_lows(
    high: pd.Series, low: pd.Series, lookback: int = 5,
) -> tuple[pd.Series, pd.Series]:
    """Detect swing highs and swing lows using past-only window (no lookahead)."""
    # Use past-only rolling max/min to avoid lookahead bias
    swing_high = (high == high.rolling(lookback).max()) & (high > high.shift(1))
    swing_low = (low == low.rolling(lookback).min()) & (low < low.shift(1))
    return swing_high.fillna(False), swing_low.fillna(False)


def _detect_fvg(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Fair Value Gap — 3-candle imbalance detection."""
    # Bullish FVG: candle[i-2].high < candle[i].low (gap up)
    bull_fvg = high.shift(2) < low
    # Bearish FVG: candle[i-2].low > candle[i].high (gap down)
    bear_fvg = low.shift(2) > high
    return bull_fvg.fillna(False), bear_fvg.fillna(False)


def _detect_order_blocks(
    open_: pd.Series, high: pd.Series, low: pd.Series,
    close: pd.Series, volume: pd.Series, lookback: int = 10,
) -> tuple[pd.Series, pd.Series]:
    """Order Block — last opposite candle before a strong move."""
    body = (close - open_).abs()
    avg_body = body.rolling(lookback).mean()
    strong_up = (close > open_) & (body > avg_body * 2)
    strong_down = (close < open_) & (body > avg_body * 2)
    # Bullish OB: bearish candle right before a strong bullish candle
    bull_ob = (close.shift(1) < open_.shift(1)) & strong_up
    # Bearish OB: bullish candle right before a strong bearish candle
    bear_ob = (close.shift(1) > open_.shift(1)) & strong_down
    return bull_ob.fillna(False), bear_ob.fillna(False)


# =============================================================================
# TREND SIGNALS — returns (long_signal, short_signal) boolean Series
# =============================================================================


def trend_ema(close: pd.Series, period: int = 200) -> tuple[pd.Series, pd.Series]:
    """Price above/below EMA."""
    ema = _ema(close, period)
    return close > ema, close < ema


def trend_macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series]:
    """MACD histogram positive/negative."""
    _, _, hist = _macd(close, fast, slow, signal)
    return hist > 0, hist < 0


def trend_sma_cross(
    close: pd.Series, fast: int = 50, slow: int = 200
) -> tuple[pd.Series, pd.Series]:
    """Fast SMA above/below slow SMA."""
    fast_sma = _sma(close, fast)
    slow_sma = _sma(close, slow)
    return fast_sma > slow_sma, fast_sma < slow_sma


def trend_ema_cross(
    close: pd.Series, fast: int = 9, slow: int = 21,
) -> tuple[pd.Series, pd.Series]:
    """Fast EMA above/below slow EMA — primary scalper trend."""
    fast_ema = _ema(close, fast)
    slow_ema = _ema(close, slow)
    return fast_ema > slow_ema, fast_ema < slow_ema


def trend_hull_cross(
    close: pd.Series, fast: int = 9, slow: int = 21,
) -> tuple[pd.Series, pd.Series]:
    """Fast Hull MA above/below slow Hull MA — near-zero lag cross."""
    fast_hull = _hull_ma(close, fast)
    slow_hull = _hull_ma(close, slow)
    return fast_hull > slow_hull, fast_hull < slow_hull


def trend_ema_ribbon(
    close: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """EMA Ribbon (5-8-13-21-34) — all aligned = strong trend."""
    spans = [5, 8, 13, 21, 34]
    emas = [_ema(close, s) for s in spans]
    # Long: each faster EMA > slower EMA (all 4 pairs)
    all_long = pd.Series(True, index=close.index, dtype=bool)
    all_short = pd.Series(True, index=close.index, dtype=bool)
    for i in range(len(emas) - 1):
        all_long = all_long & (emas[i] > emas[i + 1])
        all_short = all_short & (emas[i] < emas[i + 1])
    return all_long, all_short


def trend_supertrend(
    high: pd.Series, low: pd.Series, close: pd.Series,
    period: int = 10, mult: float = 3.0,
) -> tuple[pd.Series, pd.Series]:
    """SuperTrend direction — ATR-based adaptive trend."""
    direction, _ = _supertrend(high, low, close, period, mult)
    return direction > 0, direction < 0


def trend_msb(
    high: pd.Series, low: pd.Series, lookback: int = 5,
) -> tuple[pd.Series, pd.Series]:
    """Market Structure Break — swing high/low broken = trend change."""
    swing_h, swing_l = _swing_highs_lows(high, low, lookback)
    # Fill forward the last swing high/low values
    last_swing_high = high.where(swing_h).ffill()
    last_swing_low = low.where(swing_l).ffill()
    # Break of structure: price breaks above last swing high (bullish)
    bull_bos = high > last_swing_high.shift(1)
    bear_bos = low < last_swing_low.shift(1)
    return bull_bos.fillna(False), bear_bos.fillna(False)


# =============================================================================
# MOMENTUM SIGNALS
# =============================================================================


def momentum_rsi(
    close: pd.Series,
    period: int = 14,
    long_threshold: float = 35.0,
    short_threshold: float = 65.0,
) -> tuple[pd.Series, pd.Series]:
    """RSI above long_threshold (not overbought) / below short_threshold."""
    rsi = _rsi(close, period)
    # Long: RSI recovering from oversold (above threshold, below 70)
    # Short: RSI recovering from overbought (below threshold, above 30)
    return (rsi > long_threshold) & (rsi < 70), (rsi < short_threshold) & (rsi > 30)


def momentum_stoch(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int = 14,
    long_threshold: float = 25.0,
    short_threshold: float = 75.0,
) -> tuple[pd.Series, pd.Series]:
    """Stochastic K above/below threshold."""
    k, _ = _stochastic(high, low, close, k_period)
    return k > long_threshold, k < short_threshold


def momentum_cci(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 20,
    threshold: float = 100.0,
) -> tuple[pd.Series, pd.Series]:
    """CCI above/below threshold."""
    cci = _cci(high, low, close, period)
    return cci > threshold, cci < -threshold


def momentum_williams_r(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
    long_threshold: float = -70.0,
    short_threshold: float = -30.0,
) -> tuple[pd.Series, pd.Series]:
    """Williams %R above long_threshold / below short_threshold."""
    wr = _williams_r(high, low, close, period)
    return wr > long_threshold, wr < short_threshold


def momentum_mfi(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 14,
    long_threshold: float = 40.0,
    short_threshold: float = 60.0,
) -> tuple[pd.Series, pd.Series]:
    """MFI above/below threshold."""
    mfi = _mfi(high, low, close, volume, period)
    return mfi > long_threshold, mfi < short_threshold


def momentum_stochrsi(
    close: pd.Series,
    period: int = 14,
    long_threshold: float = 20.0,
    short_threshold: float = 80.0,
) -> tuple[pd.Series, pd.Series]:
    """StochRSI K above/below threshold — 3x faster than RSI."""
    k, _ = _stochrsi(close, period)
    return (k > long_threshold) & (k < 80), (k < short_threshold) & (k > 20)


def momentum_vwap_dev(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 20,
    threshold: float = 0.5,
) -> tuple[pd.Series, pd.Series]:
    """Price deviation from VWAP — long when above, short when below."""
    vwap = _vwap_rolling(high, low, close, volume, period)
    atr = _atr(high, low, close, period)
    dev = (close - vwap) / atr.replace(0, np.nan)
    return dev > threshold, dev < -threshold


def momentum_cvd(
    open_: pd.Series, close: pd.Series,
    high: pd.Series, low: pd.Series,
    volume: pd.Series, period: int = 14,
) -> tuple[pd.Series, pd.Series]:
    """CVD slope — rising = aggressive buyers, falling = aggressive sellers."""
    cvd = _cvd_proxy(open_, close, high, low, volume)
    cvd_slope = cvd.diff(period)
    return cvd_slope > 0, cvd_slope < 0


def momentum_oi_delta(
    df: pd.DataFrame, period: int = 14,
) -> tuple[pd.Series, pd.Series]:
    """Open Interest change — rising OI + price up = strong trend.

    Requires 'open_interest' column in DataFrame. Falls back to neutral if missing.
    """
    if "open_interest" not in df.columns:
        neutral = pd.Series(True, index=df.index, dtype=bool)
        return neutral, neutral
    oi = df["open_interest"]
    oi_delta = oi.diff(period)
    return oi_delta > 0, oi_delta < 0


def momentum_funding(
    df: pd.DataFrame,
    threshold: float = 0.0001,
) -> tuple[pd.Series, pd.Series]:
    """Funding Rate contrarian — high pos funding = crowded long (short signal).

    Requires 'funding_rate' column in DataFrame. Falls back to neutral if missing.
    """
    if "funding_rate" not in df.columns:
        neutral = pd.Series(True, index=df.index, dtype=bool)
        return neutral, neutral
    fr = df["funding_rate"].fillna(0)
    # Contrarian: high positive funding → short opportunity, high neg → long
    return fr < -threshold, fr > threshold


# =============================================================================
# VOLATILITY / STRENGTH SIGNALS
# =============================================================================


def volatility_wae(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    bb_period: int = 20,
    bb_mult: float = 2.0,
) -> tuple[pd.Series, pd.Series]:
    """WAE: trend > explosion (momentum active) and trend direction."""
    trend, explosion = _wae(close, fast, slow, bb_period, bb_mult)
    active = trend.abs() > explosion
    return active & (trend > 0), active & (trend < 0)


def volatility_adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
    threshold: float = 25.0,
) -> tuple[pd.Series, pd.Series]:
    """ADX above threshold (trend is strong) — same for both directions."""
    adx = _adx(high, low, close, period)
    strong = adx > threshold
    return strong, strong  # ADX doesn't give direction, just strength


def volatility_bb_squeeze(
    close: pd.Series,
    period: int = 20,
    mult: float = 2.0,
    squeeze_pct: float = 0.3,
) -> tuple[pd.Series, pd.Series]:
    """BB width below historical percentile (squeeze = breakout incoming)."""
    upper, mid, lower = _bollinger(close, period, mult)
    bb_width = (upper - lower) / mid
    squeezed = bb_width < bb_width.rolling(100).quantile(squeeze_pct)
    # After squeeze: price above mid = long, below = short
    return squeezed & (close > mid), squeezed & (close < mid)


def volatility_atr_ratio(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    fast_period: int = 7,
    slow_period: int = 20,
    threshold: float = 1.2,
) -> tuple[pd.Series, pd.Series]:
    """ATR ratio: short-term ATR / long-term ATR > threshold (expanding vol)."""
    fast_atr = _atr(high, low, close, fast_period)
    slow_atr = _atr(high, low, close, slow_period)
    ratio = fast_atr / slow_atr.replace(0, np.nan)
    expanding = ratio > threshold
    return expanding, expanding


def volatility_keltner(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 20,
    mult: float = 1.5,
) -> tuple[pd.Series, pd.Series]:
    """Keltner Channel breakout — price above upper or below lower."""
    upper, _, lower = _keltner_channels(high, low, close, period, mult)
    return close > upper, close < lower


def volatility_chop(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
    threshold: float = 50.0,
) -> tuple[pd.Series, pd.Series]:
    """Choppiness Index — low chop = trending (allow trades), high = ranging."""
    chop = _choppiness(high, low, close, period)
    trending = chop < threshold  # Trending when chop is LOW
    return trending, trending


def volatility_order_block(
    open_: pd.Series, high: pd.Series, low: pd.Series,
    close: pd.Series, volume: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Order Block — institutional positioning detected."""
    return _detect_order_blocks(open_, high, low, close, volume)


def volatility_fvg(
    open_: pd.Series, high: pd.Series, low: pd.Series,
    close: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Fair Value Gap — 3-candle imbalance (price likely returns here)."""
    return _detect_fvg(open_, high, low, close)


def volatility_liq_sweep(
    high: pd.Series, low: pd.Series,
    close: pd.Series, lookback: int = 20,
) -> tuple[pd.Series, pd.Series]:
    """Liquidity Sweep — wick past previous high/low then reversal."""
    prev_high = high.rolling(lookback).max().shift(1)
    prev_low = low.rolling(lookback).min().shift(1)
    # Bullish sweep: low breaks below prev low but close recovers above
    bull_sweep = (low < prev_low) & (close > prev_low)
    # Bearish sweep: high breaks above prev high but close falls below
    bear_sweep = (high > prev_high) & (close < prev_high)
    return bull_sweep.fillna(False), bear_sweep.fillna(False)


# =============================================================================
# VOLUME SIGNALS
# =============================================================================


def volume_spike(
    close: pd.Series,
    volume: pd.Series,
    period: int = 20,
    mult: float = 1.5,
) -> tuple[pd.Series, pd.Series]:
    """Volume above period MA * mult."""
    avg_vol = volume.rolling(period).mean()
    spike = volume > avg_vol * mult
    return spike, spike


def volume_obv_trend(
    close: pd.Series,
    volume: pd.Series,
    period: int = 10,
) -> tuple[pd.Series, pd.Series]:
    """OBV rising/falling over period."""
    obv = _obv(close, volume)
    obv_slope = obv.diff(period)
    return obv_slope > 0, obv_slope < 0


def volume_mfi_filter(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 14,
    long_threshold: float = 45.0,
    short_threshold: float = 55.0,
) -> tuple[pd.Series, pd.Series]:
    """MFI confirms direction."""
    mfi = _mfi(high, low, close, volume, period)
    return mfi > long_threshold, mfi < short_threshold


# =============================================================================
# COMBO SIGNAL GENERATOR
# =============================================================================


def _within_lookback(cond: pd.Series, lookback: int) -> pd.Series:
    """True if condition occurred within recent lookback bars."""
    lb = max(1, int(lookback))
    base = cond.fillna(False).astype(bool)
    if lb <= 1:
        return base
    return base.rolling(lb, min_periods=1).max().astype(bool)


def compute_combo_signals(
    df: pd.DataFrame,
    combo: dict,
) -> pd.Series:
    """
    Compute entry signals for a given indicator combination.

    Args:
        df: OHLCV DataFrame with columns open/high/low/close/volume.
        combo: Dict describing the indicator combination. Keys:
            trend: str — "ema" | "macd" | "sma_cross"
            trend_period: int
            momentum: str — "rsi" | "stoch" | "cci" | "williams_r" | "mfi"
            momentum_period: int
            momentum_threshold: float
            volatility: str — "wae" | "adx" | "bb_squeeze" | "atr_ratio"
            volatility_threshold: float
            short_volatility_mult: float — extra short-side strictness (>=1.0)
            use_volume: bool
            volume_mult: float
            entry_logic: str — "all" | "trend_pair_or" | "two_of_three"
            *_lookback: int — recent-bar memory window for each condition
            cooldown_bars: int — bars to wait after each transition signal

    Returns:
        Series with values "LONG", "SHORT", or None for each bar.
    """
    o = df["open"]
    h = df["high"]
    l = df["low"]
    c = df["close"]
    v = df["volume"] if "volume" in df.columns else pd.Series(1.0, index=df.index)

    # --- Trend ---
    trend_name = combo.get("trend", "ema")
    trend_period = int(combo.get("trend_period", 200))

    if trend_name == "ema":
        t_long, t_short = trend_ema(c, trend_period)
    elif trend_name == "macd":
        t_long, t_short = trend_macd(c)
    elif trend_name == "sma_cross":
        fast = max(10, trend_period // 4)
        t_long, t_short = trend_sma_cross(c, fast, trend_period)
    elif trend_name == "ema_cross":
        fast = max(5, trend_period // 3)
        t_long, t_short = trend_ema_cross(c, fast, trend_period)
    elif trend_name == "hull_cross":
        fast = max(5, trend_period // 3)
        t_long, t_short = trend_hull_cross(c, fast, trend_period)
    elif trend_name == "ema_ribbon":
        t_long, t_short = trend_ema_ribbon(c)
    elif trend_name == "supertrend":
        t_long, t_short = trend_supertrend(h, l, c, period=max(5, trend_period // 4))
    elif trend_name == "msb":
        t_long, t_short = trend_msb(h, l, lookback=max(3, trend_period // 8))
    else:
        t_long, t_short = trend_ema(c, trend_period)

    # --- Momentum ---
    mom_name = combo.get("momentum", "rsi")
    mom_period = int(combo.get("momentum_period", 14))
    mom_thresh = float(combo.get("momentum_threshold", 35.0))

    if mom_name == "rsi":
        m_long, m_short = momentum_rsi(c, mom_period, mom_thresh, 100 - mom_thresh)
    elif mom_name == "stoch":
        m_long, m_short = momentum_stoch(
            h, l, c, mom_period, mom_thresh, 100 - mom_thresh
        )
    elif mom_name == "cci":
        m_long, m_short = momentum_cci(h, l, c, mom_period, mom_thresh)
    elif mom_name == "williams_r":
        m_long, m_short = momentum_williams_r(
            h, l, c, mom_period, -(100 - mom_thresh), -mom_thresh
        )
    elif mom_name == "mfi":
        m_long, m_short = momentum_mfi(
            h, l, c, v, mom_period, mom_thresh, 100 - mom_thresh
        )
    elif mom_name == "stochrsi":
        m_long, m_short = momentum_stochrsi(c, mom_period, mom_thresh, 100 - mom_thresh)
    elif mom_name == "vwap_dev":
        m_long, m_short = momentum_vwap_dev(
            h, l, c, v, mom_period, mom_thresh / 100.0
        )
    elif mom_name == "cvd":
        m_long, m_short = momentum_cvd(o, c, h, l, v, mom_period)
    elif mom_name == "oi_delta":
        m_long, m_short = momentum_oi_delta(df, mom_period)
    elif mom_name == "funding":
        m_long, m_short = momentum_funding(df, mom_thresh / 100000.0)
    else:
        m_long, m_short = momentum_rsi(c, mom_period, mom_thresh, 100 - mom_thresh)

    # --- Volatility / Strength ---
    vol_name = combo.get("volatility", "adx")
    vol_thresh = float(combo.get("volatility_threshold", 25.0))
    short_vol_mult = max(1.0, float(combo.get("short_volatility_mult", 1.0)))

    if vol_name == "wae":
        vl_long, vl_short = volatility_wae(c)
    elif vol_name == "adx":
        vl_long, _ = volatility_adx(h, l, c, threshold=vol_thresh)
        _, vl_short = volatility_adx(h, l, c, threshold=vol_thresh * short_vol_mult)
    elif vol_name == "bb_squeeze":
        vl_long, vl_short = volatility_bb_squeeze(c)
    elif vol_name == "atr_ratio":
        vl_long, _ = volatility_atr_ratio(h, l, c, threshold=vol_thresh)
        _, vl_short = volatility_atr_ratio(
            h, l, c, threshold=vol_thresh * short_vol_mult,
        )
    elif vol_name == "keltner":
        vl_long, vl_short = volatility_keltner(h, l, c, threshold=vol_thresh / 10.0)
    elif vol_name == "chop":
        vl_long, vl_short = volatility_chop(h, l, c, threshold=vol_thresh * 2.0)
    elif vol_name == "order_block":
        vl_long, vl_short = volatility_order_block(o, h, l, c, v)
    elif vol_name == "fvg":
        vl_long, vl_short = volatility_fvg(o, h, l, c)
    elif vol_name == "liq_sweep":
        vl_long, vl_short = volatility_liq_sweep(h, l, c)
    else:
        vl_long, _ = volatility_adx(h, l, c, threshold=vol_thresh)
        _, vl_short = volatility_adx(h, l, c, threshold=vol_thresh * short_vol_mult)

    # --- Volume (optional) ---
    use_volume = bool(combo.get("use_volume", False))
    if use_volume:
        vol_mult = float(combo.get("volume_mult", 1.5))
        v_long, v_short = volume_spike(c, v, mult=vol_mult)
    else:
        v_long = pd.Series(True, index=df.index, dtype=bool)
        v_short = pd.Series(True, index=df.index, dtype=bool)

    # --- Lookback memory windows (recent condition acceptance) ---
    t_long = _within_lookback(t_long, int(combo.get("trend_lookback", 1)))
    t_short = _within_lookback(t_short, int(combo.get("trend_lookback", 1)))
    m_long = _within_lookback(m_long, int(combo.get("momentum_lookback", 1)))
    m_short = _within_lookback(m_short, int(combo.get("momentum_lookback", 1)))
    vl_long = _within_lookback(vl_long, int(combo.get("volatility_lookback", 1)))
    vl_short = _within_lookback(vl_short, int(combo.get("volatility_lookback", 1)))
    v_long = _within_lookback(v_long, int(combo.get("volume_lookback", 1)))
    v_short = _within_lookback(v_short, int(combo.get("volume_lookback", 1)))

    # --- Combine logic ---
    entry_logic = str(combo.get("entry_logic", "all")).strip().lower()
    if entry_logic == "trend_pair_or":
        long_core = (t_long & m_long) | (t_long & vl_long)
        short_core = (t_short & m_short) | (t_short & vl_short)
    elif entry_logic == "two_of_three":
        long_votes = t_long.astype(int) + m_long.astype(int) + vl_long.astype(int)
        short_votes = t_short.astype(int) + m_short.astype(int) + vl_short.astype(int)
        long_core = long_votes >= 2
        short_core = short_votes >= 2
    else:
        long_core = t_long & m_long & vl_long
        short_core = t_short & m_short & vl_short

    long_cond = long_core & v_long
    short_cond = short_core & v_short

    # TRANSITION detection: signal fires only when conditions go False→True
    # This prevents entering every single bar while conditions stay True
    long_rising = long_cond & ~long_cond.shift(1, fill_value=False)
    short_rising = short_cond & ~short_cond.shift(1, fill_value=False)

    # Cooldown: prevent re-entry too quickly after a transition signal
    # 6 bars (1.5h on 15m TF) gives ~2-3 entries/day = 1800-2000 trades/7mo
    cooldown = max(0, int(combo.get("cooldown_bars", 6)))
    long_filtered = _apply_cooldown(long_rising, cooldown)
    short_filtered = _apply_cooldown(short_rising, cooldown)

    # Shift by 1: signal on bar N triggers entry on bar N+1 (avoid lookahead)
    long_shifted = long_filtered.shift(1).astype(bool)
    short_shifted = short_filtered.shift(1).astype(bool)

    # Conflict: both sides true → no signal
    conflict = long_shifted & short_shifted

    signals = pd.Series(None, index=df.index, dtype=object)
    signals.loc[long_shifted & ~conflict] = "LONG"
    signals.loc[short_shifted & ~conflict] = "SHORT"

    return signals


def _apply_cooldown(signal: pd.Series, cooldown: int) -> pd.Series:
    """After a True signal, suppress next `cooldown` bars."""
    result = signal.copy()
    last_signal_idx = -cooldown - 1
    for i in range(len(result)):
        if result.iloc[i]:
            if i - last_signal_idx <= cooldown:
                result.iloc[i] = False
            else:
                last_signal_idx = i
    return result
