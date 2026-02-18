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


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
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
    high: pd.Series, low: pd.Series, close: pd.Series,
    k_period: int = 14, d_period: int = 3,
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
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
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
    close: pd.Series, fast: int = 12, slow: int = 26,
    bb_period: int = 20, bb_mult: float = 2.0,
) -> tuple[pd.Series, pd.Series]:
    """WAE trend line and explosion line."""
    macd_diff = _ema(close, fast) - _ema(close, slow)
    trend = macd_diff - macd_diff.shift(1)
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
    high: pd.Series, low: pd.Series, close: pd.Series,
    volume: pd.Series, period: int = 14,
) -> pd.Series:
    tp = (high + low + close) / 3
    money_flow = tp * volume
    pos = money_flow.where(tp > tp.shift(1), 0.0)
    neg = money_flow.where(tp < tp.shift(1), 0.0)
    ratio = pos.rolling(period).sum() / neg.rolling(period).sum().replace(0, np.inf)
    return 100 - (100 / (1 + ratio))


def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    return (volume * np.sign(close.diff())).cumsum()


# =============================================================================
# TREND SIGNALS — returns (long_signal, short_signal) boolean Series
# =============================================================================

def trend_ema(
    close: pd.Series, period: int = 200
) -> tuple[pd.Series, pd.Series]:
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


# =============================================================================
# MOMENTUM SIGNALS
# =============================================================================

def momentum_rsi(
    close: pd.Series, period: int = 14,
    long_threshold: float = 35.0, short_threshold: float = 65.0,
) -> tuple[pd.Series, pd.Series]:
    """RSI above long_threshold (not overbought) / below short_threshold."""
    rsi = _rsi(close, period)
    # Long: RSI recovering from oversold (above threshold, below 70)
    # Short: RSI recovering from overbought (below threshold, above 30)
    return (rsi > long_threshold) & (rsi < 70), (rsi < short_threshold) & (rsi > 30)


def momentum_stoch(
    high: pd.Series, low: pd.Series, close: pd.Series,
    k_period: int = 14, long_threshold: float = 25.0, short_threshold: float = 75.0,
) -> tuple[pd.Series, pd.Series]:
    """Stochastic K above/below threshold."""
    k, _ = _stochastic(high, low, close, k_period)
    return k > long_threshold, k < short_threshold


def momentum_cci(
    high: pd.Series, low: pd.Series, close: pd.Series,
    period: int = 20, threshold: float = 100.0,
) -> tuple[pd.Series, pd.Series]:
    """CCI above/below threshold."""
    cci = _cci(high, low, close, period)
    return cci > threshold, cci < -threshold


def momentum_williams_r(
    high: pd.Series, low: pd.Series, close: pd.Series,
    period: int = 14, long_threshold: float = -70.0, short_threshold: float = -30.0,
) -> tuple[pd.Series, pd.Series]:
    """Williams %R above long_threshold / below short_threshold."""
    wr = _williams_r(high, low, close, period)
    return wr > long_threshold, wr < short_threshold


def momentum_mfi(
    high: pd.Series, low: pd.Series, close: pd.Series,
    volume: pd.Series, period: int = 14,
    long_threshold: float = 40.0, short_threshold: float = 60.0,
) -> tuple[pd.Series, pd.Series]:
    """MFI above/below threshold."""
    mfi = _mfi(high, low, close, volume, period)
    return mfi > long_threshold, mfi < short_threshold


# =============================================================================
# VOLATILITY / STRENGTH SIGNALS
# =============================================================================

def volatility_wae(
    close: pd.Series, fast: int = 12, slow: int = 26,
    bb_period: int = 20, bb_mult: float = 2.0,
) -> tuple[pd.Series, pd.Series]:
    """WAE: trend > explosion (momentum active) and trend direction."""
    trend, explosion = _wae(close, fast, slow, bb_period, bb_mult)
    active = trend.abs() > explosion
    return active & (trend > 0), active & (trend < 0)


def volatility_adx(
    high: pd.Series, low: pd.Series, close: pd.Series,
    period: int = 14, threshold: float = 25.0,
) -> tuple[pd.Series, pd.Series]:
    """ADX above threshold (trend is strong) — same for both directions."""
    adx = _adx(high, low, close, period)
    strong = adx > threshold
    return strong, strong  # ADX doesn't give direction, just strength


def volatility_bb_squeeze(
    close: pd.Series, period: int = 20, mult: float = 2.0,
    squeeze_pct: float = 0.3,
) -> tuple[pd.Series, pd.Series]:
    """BB width below historical percentile (squeeze = breakout incoming)."""
    upper, mid, lower = _bollinger(close, period, mult)
    bb_width = (upper - lower) / mid
    squeezed = bb_width < bb_width.rolling(100).quantile(squeeze_pct)
    # After squeeze: price above mid = long, below = short
    return squeezed & (close > mid), squeezed & (close < mid)


def volatility_atr_ratio(
    high: pd.Series, low: pd.Series, close: pd.Series,
    fast_period: int = 7, slow_period: int = 20, threshold: float = 1.2,
) -> tuple[pd.Series, pd.Series]:
    """ATR ratio: short-term ATR / long-term ATR > threshold (expanding vol)."""
    fast_atr = _atr(high, low, close, fast_period)
    slow_atr = _atr(high, low, close, slow_period)
    ratio = fast_atr / slow_atr.replace(0, np.nan)
    expanding = ratio > threshold
    return expanding, expanding


# =============================================================================
# VOLUME SIGNALS
# =============================================================================

def volume_spike(
    close: pd.Series, volume: pd.Series,
    period: int = 20, mult: float = 1.5,
) -> tuple[pd.Series, pd.Series]:
    """Volume above period MA * mult."""
    avg_vol = volume.rolling(period).mean()
    spike = volume > avg_vol * mult
    return spike, spike


def volume_obv_trend(
    close: pd.Series, volume: pd.Series, period: int = 10,
) -> tuple[pd.Series, pd.Series]:
    """OBV rising/falling over period."""
    obv = _obv(close, volume)
    obv_slope = obv.diff(period)
    return obv_slope > 0, obv_slope < 0


def volume_mfi_filter(
    high: pd.Series, low: pd.Series, close: pd.Series,
    volume: pd.Series, period: int = 14,
    long_threshold: float = 45.0, short_threshold: float = 55.0,
) -> tuple[pd.Series, pd.Series]:
    """MFI confirms direction."""
    mfi = _mfi(high, low, close, volume, period)
    return mfi > long_threshold, mfi < short_threshold


# =============================================================================
# COMBO SIGNAL GENERATOR
# =============================================================================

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
            use_volume: bool
            volume_mult: float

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
    else:
        t_long, t_short = trend_ema(c, trend_period)

    # --- Momentum ---
    mom_name = combo.get("momentum", "rsi")
    mom_period = int(combo.get("momentum_period", 14))
    mom_thresh = float(combo.get("momentum_threshold", 35.0))

    if mom_name == "rsi":
        m_long, m_short = momentum_rsi(c, mom_period, mom_thresh, 100 - mom_thresh)
    elif mom_name == "stoch":
        m_long, m_short = momentum_stoch(h, l, c, mom_period, mom_thresh, 100 - mom_thresh)
    elif mom_name == "cci":
        m_long, m_short = momentum_cci(h, l, c, mom_period, mom_thresh)
    elif mom_name == "williams_r":
        m_long, m_short = momentum_williams_r(h, l, c, mom_period, -(100 - mom_thresh), -mom_thresh)
    elif mom_name == "mfi":
        m_long, m_short = momentum_mfi(h, l, c, v, mom_period, mom_thresh, 100 - mom_thresh)
    else:
        m_long, m_short = momentum_rsi(c, mom_period, mom_thresh, 100 - mom_thresh)

    # --- Volatility / Strength ---
    vol_name = combo.get("volatility", "adx")
    vol_thresh = float(combo.get("volatility_threshold", 25.0))

    if vol_name == "wae":
        vl_long, vl_short = volatility_wae(c)
    elif vol_name == "adx":
        vl_long, vl_short = volatility_adx(h, l, c, threshold=vol_thresh)
    elif vol_name == "bb_squeeze":
        vl_long, vl_short = volatility_bb_squeeze(c)
    elif vol_name == "atr_ratio":
        vl_long, vl_short = volatility_atr_ratio(h, l, c, threshold=vol_thresh)
    else:
        vl_long, vl_short = volatility_adx(h, l, c, threshold=vol_thresh)

    # --- Volume (optional) ---
    use_volume = bool(combo.get("use_volume", False))
    if use_volume:
        vol_mult = float(combo.get("volume_mult", 1.5))
        v_long, v_short = volume_spike(c, v, mult=vol_mult)
    else:
        v_long = pd.Series(True, index=df.index, dtype=bool)
        v_short = pd.Series(True, index=df.index, dtype=bool)

    # --- Combine: ALL conditions must be True ---
    long_cond = t_long & m_long & vl_long & v_long
    short_cond = t_short & m_short & vl_short & v_short

    # TRANSITION detection: signal fires only when conditions go False→True
    # This prevents entering every single bar while conditions stay True
    long_rising = long_cond & ~long_cond.shift(1, fill_value=False)
    short_rising = short_cond & ~short_cond.shift(1, fill_value=False)

    # Cooldown: prevent re-entry too quickly after a transition signal
    # 6 bars (1.5h on 15m TF) gives ~2-3 entries/day = 1800-2000 trades/7mo
    cooldown = 6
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
