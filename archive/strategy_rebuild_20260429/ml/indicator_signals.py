# -*- coding: utf-8 -*-
"""
Indicator Signals (V8) — Full Crypto Signal Library (18 signals)
================================================================
Tier 1A — Classic (OHLCV):
  supertrend, ema_ribbon, hull_cross, keltner_breakout,
  cvd_divergence, rsi_div, bollinger_reversion, vwap_dev

Tier 1B — Smart Money Concepts (OHLCV):
  fvg (Fair Value Gap), msb (Market Structure Break),
  liquidity_sweep, obv_divergence, stoch_rsi

Tier 1C — Advanced Hybrid (OHLCV):
  squeeze_momentum (TTM Squeeze), heikin_ashi, choppiness

Tier 2 — Derivatives (require funding_rate / open_interest columns):
  funding_extreme, oi_spike

All signal functions are pure and return (long_sig, short_sig) boolean Series.
Parameters are read from combo dict — GA optimizes them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# Per-signal default parameters for dispatch (mult, fast, slow)
# Each signal type has its own natural defaults — using primary's params
# for confirmation signals causes wrong behavior (e.g. Supertrend mult=3.0
# applied to Bollinger which expects mult=2.0).
SIGNAL_DEFAULTS = {
    "supertrend": {"mult": 3.0, "fast": 10, "slow": 30},
    "ema_ribbon": {"mult": 2.0, "fast": 8, "slow": 34},
    "hull_cross": {"mult": 2.0, "fast": 9, "slow": 21},
    "keltner_breakout": {"mult": 2.0, "fast": 15, "slow": 45},
    "bollinger_reversion": {"mult": 2.0, "fast": 20, "slow": 60},
    "cvd_divergence": {"mult": 3.0, "fast": 14, "slow": 42},
    "rsi_div": {"mult": 2.0, "fast": 14, "slow": 42},
    "vwap_dev": {"mult": 2.0, "fast": 14, "slow": 42},
    "fvg": {"mult": 2.0, "fast": 14, "slow": 42},
    "msb": {"mult": 2.0, "fast": 14, "slow": 42},
    "liquidity_sweep": {"mult": 2.0, "fast": 14, "slow": 42},
    "obv_divergence": {"mult": 2.0, "fast": 14, "slow": 42},
    "stoch_rsi": {"mult": 2.0, "fast": 14, "slow": 42},
    "squeeze_momentum": {"mult": 2.0, "fast": 20, "slow": 60},
    "heikin_ashi": {"mult": 2.0, "fast": 14, "slow": 42},
    "choppiness": {"mult": 2.0, "fast": 14, "slow": 42},
    "funding_extreme": {"mult": 2.0, "fast": 14, "slow": 42},
    "oi_spike": {"mult": 2.0, "fast": 14, "slow": 42},
}

SIGNAL_PROFILES = {
    # Screening is a WIDE net — min_edge_bps is low on purpose.
    # Actual quality filtering happens in Phase 2 backtest and Phase 4 walk-forward.
    "supertrend": {
        "family": "trend",
        "screening_horizon_bars": 6,
        "min_total_events": 15,
        "min_side_events": 6,
        "min_edge_bps": 0.0,
    },
    "ema_ribbon": {
        "family": "trend",
        "screening_horizon_bars": 6,
        "min_total_events": 15,
        "min_side_events": 6,
        "min_edge_bps": 0.0,
    },
    "hull_cross": {
        "family": "trend",
        "screening_horizon_bars": 6,
        "min_total_events": 15,
        "min_side_events": 6,
        "min_edge_bps": 0.0,
    },
    "keltner_breakout": {
        "family": "breakout",
        "screening_horizon_bars": 8,
        "min_total_events": 12,
        "min_side_events": 5,
        "min_edge_bps": 0.0,
    },
    "cvd_divergence": {
        "family": "orderflow",
        "screening_horizon_bars": 8,
        "min_total_events": 10,
        "min_side_events": 4,
        "min_edge_bps": 0.0,
    },
    "rsi_div": {
        "family": "reversion",
        "screening_horizon_bars": 8,
        "min_total_events": 10,
        "min_side_events": 4,
        "min_edge_bps": 0.0,
    },
    "bollinger_reversion": {
        "family": "reversion",
        "screening_horizon_bars": 8,
        "min_total_events": 12,
        "min_side_events": 5,
        "min_edge_bps": 0.0,
    },
    "vwap_dev": {
        "family": "breakout",
        "screening_horizon_bars": 8,
        "min_total_events": 12,
        "min_side_events": 5,
        "min_edge_bps": 0.0,
    },
    "fvg": {
        "family": "structure",
        "screening_horizon_bars": 12,
        "min_total_events": 10,
        "min_side_events": 4,
        "min_edge_bps": 0.0,
    },
    "msb": {
        "family": "structure",
        "screening_horizon_bars": 12,
        "min_total_events": 10,
        "min_side_events": 4,
        "min_edge_bps": 0.0,
    },
    "liquidity_sweep": {
        "family": "structure",
        "screening_horizon_bars": 10,
        "min_total_events": 10,
        "min_side_events": 4,
        "min_edge_bps": 0.0,
    },
    "obv_divergence": {
        "family": "orderflow",
        "screening_horizon_bars": 8,
        "min_total_events": 8,
        "min_side_events": 3,
        "min_edge_bps": 0.0,
    },
    "stoch_rsi": {
        "family": "momentum",
        "screening_horizon_bars": 5,
        "min_total_events": 15,
        "min_side_events": 6,
        "min_edge_bps": 0.0,
    },
    "squeeze_momentum": {
        "family": "momentum",
        "screening_horizon_bars": 6,
        "min_total_events": 10,
        "min_side_events": 4,
        "min_edge_bps": 0.0,
    },
    "heikin_ashi": {
        "family": "trend",
        "screening_horizon_bars": 6,
        "min_total_events": 15,
        "min_side_events": 6,
        "min_edge_bps": 0.0,
    },
    "choppiness": {
        "family": "regime",
        "screening_horizon_bars": 10,
        "min_total_events": 8,
        "min_side_events": 3,
        "min_edge_bps": 0.0,
    },
    "funding_extreme": {
        "family": "derivatives",
        "screening_horizon_bars": 10,
        "min_total_events": 8,
        "min_side_events": 3,
        "min_edge_bps": 0.0,
    },
    "oi_spike": {
        "family": "derivatives",
        "screening_horizon_bars": 8,
        "min_total_events": 8,
        "min_side_events": 3,
        "min_edge_bps": 0.0,
    },
}

SIGNAL_ROLE_OVERRIDES = {
    "supertrend": {
        "allowed_roles": ["primary", "confirmation"],
        "primary_priority": 3,
        "confirmation_priority": 2,
        "filter_priority": 0,
        "quarantine": False,
    },
    "ema_ribbon": {
        "allowed_roles": ["confirmation", "filter"],
        "primary_priority": 0,
        "confirmation_priority": 4,
        "filter_priority": 2,
        "quarantine": False,
    },
    "hull_cross": {
        "allowed_roles": ["primary", "confirmation"],
        "primary_priority": 3,
        "confirmation_priority": 3,
        "filter_priority": 0,
        "quarantine": False,
    },
    "keltner_breakout": {
        "allowed_roles": ["primary", "confirmation"],
        "primary_priority": 5,
        "confirmation_priority": 3,
        "filter_priority": 0,
        "quarantine": False,
    },
    "cvd_divergence": {
        "allowed_roles": ["confirmation", "filter"],
        "primary_priority": 0,
        "confirmation_priority": 2,
        "filter_priority": 2,
        "quarantine": True,
    },
    "rsi_div": {
        "allowed_roles": ["primary", "confirmation"],
        "primary_priority": 3,
        "confirmation_priority": 2,
        "filter_priority": 0,
        "quarantine": False,
    },
    "bollinger_reversion": {
        "allowed_roles": ["primary", "confirmation"],
        "primary_priority": 5,
        "confirmation_priority": 2,
        "filter_priority": 1,
        "quarantine": False,
    },
    "vwap_dev": {
        "allowed_roles": ["primary", "filter"],
        "primary_priority": 4,
        "confirmation_priority": 0,
        "filter_priority": 3,
        "quarantine": False,
    },
    "fvg": {
        "allowed_roles": ["primary", "confirmation"],
        "primary_priority": 3,
        "confirmation_priority": 2,
        "filter_priority": 0,
        "quarantine": True,
    },
    "msb": {
        "allowed_roles": ["primary", "confirmation"],
        "primary_priority": 4,
        "confirmation_priority": 2,
        "filter_priority": 0,
        "quarantine": False,
    },
    "liquidity_sweep": {
        "allowed_roles": ["confirmation", "filter"],
        "primary_priority": 0,
        "confirmation_priority": 2,
        "filter_priority": 3,
        "quarantine": True,
    },
    "obv_divergence": {
        "allowed_roles": ["confirmation"],
        "primary_priority": 0,
        "confirmation_priority": 4,
        "filter_priority": 1,
        "quarantine": False,
    },
    "stoch_rsi": {
        "allowed_roles": ["confirmation"],
        "primary_priority": 0,
        "confirmation_priority": 2,
        "filter_priority": 0,
        "quarantine": True,
    },
    "squeeze_momentum": {
        "allowed_roles": ["confirmation", "filter"],
        "primary_priority": 0,
        "confirmation_priority": 5,
        "filter_priority": 3,
        "quarantine": False,
    },
    "heikin_ashi": {
        "allowed_roles": ["confirmation", "filter"],
        "primary_priority": 0,
        "confirmation_priority": 3,
        "filter_priority": 2,
        "quarantine": False,
    },
    "choppiness": {
        "allowed_roles": ["filter"],
        "primary_priority": 0,
        "confirmation_priority": 0,
        "filter_priority": 5,
        "quarantine": False,
    },
    "funding_extreme": {
        "allowed_roles": ["filter"],
        "primary_priority": 0,
        "confirmation_priority": 0,
        "filter_priority": 4,
        "quarantine": False,
    },
    "oi_spike": {
        "allowed_roles": ["confirmation", "filter"],
        "primary_priority": 0,
        "confirmation_priority": 3,
        "filter_priority": 3,
        "quarantine": False,
    },
}


def get_signal_profile(trigger: str) -> dict:
    profile = SIGNAL_PROFILES.get(str(trigger).lower(), {})
    role_meta = SIGNAL_ROLE_OVERRIDES.get(str(trigger).lower(), {})
    return {
        "family": str(profile.get("family", "generic")),
        "screening_horizon_bars": int(profile.get("screening_horizon_bars", 6)),
        "min_total_events": int(profile.get("min_total_events", 20)),
        "min_side_events": int(profile.get("min_side_events", 8)),
        "min_edge_bps": float(profile.get("min_edge_bps", 4.0)),
        "allowed_roles": list(
            role_meta.get("allowed_roles", ["primary", "confirmation"])
        ),
        "primary_priority": int(role_meta.get("primary_priority", 1)),
        "confirmation_priority": int(role_meta.get("confirmation_priority", 1)),
        "filter_priority": int(role_meta.get("filter_priority", 0)),
        "quarantine": bool(role_meta.get("quarantine", False)),
    }


# =============================================================================
# CORE MATH HELPERS
# =============================================================================


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=1).mean()


def _wma(series: pd.Series, period: int) -> pd.Series:
    """Weighted Moving Average."""
    weights = np.arange(1, period + 1, dtype=float)
    return series.rolling(period).apply(
        lambda x: np.dot(x, weights) / weights.sum(), raw=True
    )


def _hma(series: pd.Series, period: int) -> pd.Series:
    """Hull Moving Average — WMA(2*WMA(n/2) - WMA(n), sqrt(n))."""
    half = max(2, period // 2)
    sqrt_period = max(2, int(np.sqrt(period)))
    wma_half = _wma(series, half)
    wma_full = _wma(series, period)
    diff = 2 * wma_half - wma_full
    return _wma(diff, sqrt_period)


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


def _bollinger(
    close: pd.Series, period: int = 20, mult: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = close.rolling(period).mean()
    std = close.rolling(period).std()
    return mid + mult * std, mid, mid - mult * std


# =============================================================================
# TIER 1 — OHLCV SIGNALS
# =============================================================================


def signal_supertrend(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 10,
    mult: float = 3.0,
) -> tuple[pd.Series, pd.Series]:
    """Supertrend breakout signal."""
    hl2 = (high + low) / 2
    atr_val = _atr(high, low, close, period)

    basic_ub = hl2 + mult * atr_val
    basic_lb = hl2 - mult * atr_val

    final_ub = np.zeros(len(close))
    final_lb = np.zeros(len(close))
    trend = np.ones(len(close))

    close_arr = close.values

    for i in range(1, len(close)):
        if basic_ub.iloc[i] < final_ub[i - 1] or close_arr[i - 1] > final_ub[i - 1]:
            final_ub[i] = basic_ub.iloc[i]
        else:
            final_ub[i] = final_ub[i - 1]

        if basic_lb.iloc[i] > final_lb[i - 1] or close_arr[i - 1] < final_lb[i - 1]:
            final_lb[i] = basic_lb.iloc[i]
        else:
            final_lb[i] = final_lb[i - 1]

        if trend[i - 1] == 1 and close_arr[i] < final_lb[i]:
            trend[i] = -1
        elif trend[i - 1] == -1 and close_arr[i] > final_ub[i]:
            trend[i] = 1
        else:
            trend[i] = trend[i - 1]

    trend_s = pd.Series(trend, index=close.index)
    long_sig = (trend_s == 1) & (trend_s.shift(1) == -1)
    short_sig = (trend_s == -1) & (trend_s.shift(1) == 1)
    return long_sig, short_sig


def signal_ema_ribbon(
    close: pd.Series, fast: int = 8, slow: int = 34
) -> tuple[pd.Series, pd.Series]:
    """EMA Ribbon crossover (legacy — prefer hull_cross)."""
    ema_f = _ema(close, fast)
    ema_s = _ema(close, slow)
    long_sig = (ema_f > ema_s) & (ema_f.shift(1) <= ema_s.shift(1))
    short_sig = (ema_f < ema_s) & (ema_f.shift(1) >= ema_s.shift(1))
    return long_sig, short_sig


def signal_hull_cross(
    close: pd.Series, fast: int = 9, slow: int = 21
) -> tuple[pd.Series, pd.Series]:
    """Hull Moving Average crossover — 50% less lag than EMA.

    HMA uses WMA(2*WMA(n/2) - WMA(n), sqrt(n)) which eliminates
    lag while maintaining smoothness. Critical for fast crypto.
    """
    hma_f = _hma(close, fast)
    hma_s = _hma(close, slow)

    # Crossover + slope confirmation
    long_sig = (
        (hma_f > hma_s)
        & (hma_f.shift(1) <= hma_s.shift(1))
        & (hma_f > hma_f.shift(1))  # slope up
    )
    short_sig = (
        (hma_f < hma_s)
        & (hma_f.shift(1) >= hma_s.shift(1))
        & (hma_f < hma_f.shift(1))  # slope down
    )
    return long_sig, short_sig


def signal_keltner_breakout(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 15,
    mult: float = 2.0,
) -> tuple[pd.Series, pd.Series]:
    """Keltner Channel breakout — ATR-based, smoother than Bollinger.

    Uses EMA center + ATR bands. In volatile crypto:
    - Less false breakouts than Bollinger (std-based)
    - Better trend-following confirmation
    - Band width adapts to true volatility, not std noise
    """
    ema_mid = _ema(close, period)
    atr_val = _atr(high, low, close, period)

    upper = ema_mid + mult * atr_val
    lower = ema_mid - mult * atr_val

    # Breakout: close crosses outside band (transition signal)
    long_sig = (close > upper) & (close.shift(1) <= upper.shift(1))
    short_sig = (close < lower) & (close.shift(1) >= lower.shift(1))
    return long_sig, short_sig


def signal_cvd_divergence(
    open_: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 14,
    taker_buy_volume: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series]:
    """CVD (Cumulative Volume Delta) divergence — hidden absorption detection.

    Uses real taker_buy_volume from Binance klines when available:
        real_delta = taker_buy_volume - (volume - taker_buy_volume)
                   = 2 * taker_buy_volume - volume

    Falls back to OHLCV approximation when taker_buy_volume is not available:
        signed_vol = volume * sign(close - open)  ← less accurate

    Divergence: price makes new low but CVD makes higher low (bullish)
    or price makes new high but CVD makes lower high (bearish).
    This reveals institutional accumulation/distribution.
    """
    lookback = max(5, period)

    if (
        taker_buy_volume is not None
        and not taker_buy_volume.isna().all()
        and (taker_buy_volume > 0).any()
    ):
        # Real CVD: buy_vol - sell_vol = 2 * taker_buy - total_vol
        sell_vol = volume - taker_buy_volume
        signed_vol = taker_buy_volume - sell_vol  # = 2*taker_buy - volume
    else:
        # Fallback: candle direction approximation
        direction = np.sign(close - open_)
        signed_vol = volume * direction

    # Windowed rolling CVD — eliminates path-dependency (live ≠ backtest start)
    window = lookback * 3
    cvd = signed_vol.rolling(window, min_periods=lookback).sum()

    # Rolling lows/highs for divergence detection
    price_low = close.rolling(lookback).min()
    price_high = close.rolling(lookback).max()
    cvd_low = cvd.rolling(lookback).min()
    cvd_high = cvd.rolling(lookback).max()

    # Bullish divergence: price near rolling low + CVD above rolling low
    near_low = close <= price_low * 1.005  # within 0.5% of rolling low
    cvd_higher_low = cvd > cvd_low * 1.01  # CVD not at its low
    long_sig = near_low & cvd_higher_low & (close > close.shift(1))

    # Bearish divergence: price near rolling high + CVD below rolling high
    near_high = close >= price_high * 0.995
    cvd_lower_high = cvd < cvd_high * 0.99
    short_sig = near_high & cvd_lower_high & (close < close.shift(1))

    return long_sig, short_sig


def signal_rsi_div(
    close: pd.Series, low: pd.Series, high: pd.Series, period: int = 14
) -> tuple[pd.Series, pd.Series]:
    """RSI extreme + reversal (proxy for divergence)."""
    rsi_s = _rsi(close, period)
    long_sig = (rsi_s < 30) & (rsi_s > rsi_s.shift(1)) & (low < low.shift(1))
    short_sig = (rsi_s > 70) & (rsi_s < rsi_s.shift(1)) & (high > high.shift(1))
    return long_sig, short_sig


def signal_bollinger_reversion(
    close: pd.Series, period: int = 20, mult: float = 2.0
) -> tuple[pd.Series, pd.Series]:
    """Mean reversion from Bollinger Band extremes (legacy)."""
    upper, mid, lower = _bollinger(close, period, mult)
    long_sig = (close > lower) & (close.shift(1) <= lower.shift(1))
    short_sig = (close < upper) & (close.shift(1) >= upper.shift(1))
    return long_sig, short_sig


def signal_vwap_dev(
    high: pd.Series, low: pd.Series, close: pd.Series, vol: pd.Series, period: int = 14
) -> tuple[pd.Series, pd.Series]:
    """VWAP deviation band breakout."""
    typ = (high + low + close) / 3
    cum_pv = (typ * vol).rolling(period).sum()
    cum_v = vol.rolling(period).sum()
    vwap = cum_pv / cum_v.replace(0, np.inf)

    diff_sq = ((typ - vwap) ** 2 * vol).rolling(period).sum()
    vwap_std = np.sqrt(diff_sq / cum_v.replace(0, np.inf))

    upper = vwap + (2.0 * vwap_std)
    lower = vwap - (2.0 * vwap_std)

    long_sig = (close > upper) & (close.shift(1) <= upper.shift(1))
    short_sig = (close < lower) & (close.shift(1) >= lower.shift(1))
    return long_sig, short_sig


# =============================================================================
# TIER 1B — SMART MONEY CONCEPTS (SMC) & ADVANCED MOMENTUM
# =============================================================================


def signal_fvg(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> tuple[pd.Series, pd.Series]:
    """Fair Value Gap (FVG / Imbalance) — 3-candle gap detection.

    A bullish FVG occurs when candle[i-2].high < candle[i].low — there's
    a gap between the first candle's high and third candle's low.
    The market tends to "fill" these gaps. Signal fires when price
    returns to fill the FVG.

    'period' is used as lookback for FVG detection window.
    """
    n = len(close)
    bull_fvg = pd.Series(False, index=close.index, dtype=bool)
    bear_fvg = pd.Series(False, index=close.index, dtype=bool)

    max_age = max(1, int(period))
    active_bull: list[tuple[int, float]] = []
    active_bear: list[tuple[int, float]] = []

    # Causal implementation (no look-ahead):
    # 1) detect FVG on bar i using i and i-2
    # 2) wait for FUTURE bars to fill gap midpoint within max_age bars
    for i in range(2, n):
        curr_low = float(low.iloc[i])
        curr_high = float(high.iloc[i])
        prev2_high = float(high.iloc[i - 2])
        prev2_low = float(low.iloc[i - 2])

        # Bullish FVG: gap between candle[i-2].high and candle[i].low
        if np.isfinite(curr_low) and np.isfinite(prev2_high) and curr_low > prev2_high:
            gap_mid = (curr_low + prev2_high) / 2.0
            active_bull.append((i, gap_mid))

        # Bearish FVG: gap between candle[i].high and candle[i-2].low
        if np.isfinite(curr_high) and np.isfinite(prev2_low) and curr_high < prev2_low:
            gap_mid = (prev2_low + curr_high) / 2.0
            active_bear.append((i, gap_mid))

        if not (np.isfinite(curr_low) and np.isfinite(curr_high)):
            continue

        # Fill detection for previously created bullish gaps
        next_bull: list[tuple[int, float]] = []
        for created_i, gap_mid in active_bull:
            age = i - created_i
            if age <= 0:
                next_bull.append((created_i, gap_mid))
                continue
            if age > max_age:
                continue
            if curr_low <= gap_mid <= curr_high:
                bull_fvg.iloc[i] = True
                continue
            next_bull.append((created_i, gap_mid))
        active_bull = next_bull

        # Fill detection for previously created bearish gaps
        next_bear: list[tuple[int, float]] = []
        for created_i, gap_mid in active_bear:
            age = i - created_i
            if age <= 0:
                next_bear.append((created_i, gap_mid))
                continue
            if age > max_age:
                continue
            if curr_low <= gap_mid <= curr_high:
                bear_fvg.iloc[i] = True
                continue
            next_bear.append((created_i, gap_mid))
        active_bear = next_bear

    # Signal: price bouncing from FVG fill + direction confirmation
    long_sig = bull_fvg & (close > open_)
    short_sig = bear_fvg & (close < open_)
    return long_sig, short_sig


def signal_msb(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> tuple[pd.Series, pd.Series]:
    """Market Structure Break (MSB/BOS) — swing HH/LL detection.

    Detects when price breaks a recent swing high (bullish BOS) or
    swing low (bearish BOS). This catches trend changes earlier than
    RSI divergence or moving average crossovers.
    """
    lookback = max(5, period)

    # Find swing highs and swing lows
    swing_high = high.rolling(lookback, center=False).max()
    swing_low = low.rolling(lookback, center=False).min()

    # Previous swing references (shifted to avoid look-ahead)
    prev_swing_high = swing_high.shift(1)
    prev_swing_low = swing_low.shift(1)

    # Bullish BOS: close breaks above previous swing high
    long_sig = (close > prev_swing_high) & (close.shift(1) <= prev_swing_high.shift(1))

    # Bearish BOS: close breaks below previous swing low
    short_sig = (close < prev_swing_low) & (close.shift(1) >= prev_swing_low.shift(1))

    return long_sig, short_sig


def signal_liquidity_sweep(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    open_: pd.Series,
    period: int = 14,
) -> tuple[pd.Series, pd.Series]:
    """Liquidity Sweep (Stop Hunt) — wick beyond swing then reversal.

    Detects "stop hunts": price wicks above a recent high (sweeping
    stop-losses) but closes back below it. This is a strong reversal
    signal used in Smart Money Concepts.
    """
    lookback = max(5, period)

    prev_high = high.shift(1).rolling(lookback).max()
    prev_low = low.shift(1).rolling(lookback).min()

    # Bullish sweep: wick below previous low but close back above it
    # (swept the shorts, now reversing up)
    long_sig = (
        (low < prev_low)  # Wick swept below
        & (close > prev_low)  # But closed back above
        & (close > open_)  # Bullish close
    )

    # Bearish sweep: wick above previous high but close back below it
    short_sig = (
        (high > prev_high)  # Wick swept above
        & (close < prev_high)  # But closed back below
        & (close < open_)  # Bearish close
    )

    return long_sig, short_sig


def signal_obv_divergence(
    close: pd.Series, volume: pd.Series, period: int = 14
) -> tuple[pd.Series, pd.Series]:
    """OBV Slope Divergence — volume flow vs price disagreement.

    When price is flat/falling but OBV slope is rising, someone is
    accumulating. When price is rising but OBV slope is falling,
    distribution is happening. OBV reads volume BEFORE price moves.
    """
    # Calculate OBV — windowed rolling sum to avoid path-dependency across windows
    direction = np.sign(close.diff()).fillna(0)
    window = lookback * 3
    obv = (volume * direction).rolling(window, min_periods=lookback).sum()

    lookback = max(5, period)

    # Slopes via linear regression approximation (simple: end - start)
    price_slope = close - close.shift(lookback)
    obv_slope = obv - obv.shift(lookback)

    # Normalize slopes for comparison
    price_norm = price_slope / close.shift(lookback).replace(0, 1e-9)
    obv_norm = obv_slope / obv.shift(lookback).abs().replace(0, 1e-9)

    # Bullish divergence: price falling/flat, OBV rising
    long_sig = (price_norm < -0.005) & (obv_norm > 0.05)

    # Bearish divergence: price rising/flat, OBV falling
    short_sig = (price_norm > 0.005) & (obv_norm < -0.05)

    # Only fire on first bar of divergence (transition)
    long_sig = long_sig & ~long_sig.shift(1, fill_value=False)
    short_sig = short_sig & ~short_sig.shift(1, fill_value=False)

    return long_sig, short_sig


def signal_stoch_rsi(close: pd.Series, period: int = 14) -> tuple[pd.Series, pd.Series]:
    """Stochastic RSI — RSI's stochastic, much faster reaction.

    Applies the Stochastic formula to RSI values instead of price.
    Reacts 2-3x faster than plain RSI, catching crypto's rapid
    momentum shifts. Cross-based entry at extreme zones.
    """
    rsi_s = _rsi(close, period)

    stoch_period = max(3, period)
    rsi_min = rsi_s.rolling(stoch_period).min()
    rsi_max = rsi_s.rolling(stoch_period).max()
    rsi_range = (rsi_max - rsi_min).replace(0, 1e-9)

    # Stoch RSI: 0-1 range
    stoch = (rsi_s - rsi_min) / rsi_range

    # Smooth with 3-period SMA (%K and %D lines)
    k_line = stoch.rolling(3, min_periods=1).mean()
    d_line = k_line.rolling(3, min_periods=1).mean()

    # Bullish: %K crosses above %D in oversold zone (<0.20)
    long_sig = (
        (k_line > d_line) & (k_line.shift(1) <= d_line.shift(1)) & (d_line < 0.20)
    )

    # Bearish: %K crosses below %D in overbought zone (>0.80)
    short_sig = (
        (k_line < d_line) & (k_line.shift(1) >= d_line.shift(1)) & (d_line > 0.80)
    )

    return long_sig, short_sig


# =============================================================================
# TIER 1C — ADVANCED HYBRID & FILTER SIGNALS
# =============================================================================


def signal_squeeze_momentum(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 20,
    mult: float = 2.0,
) -> tuple[pd.Series, pd.Series]:
    """TTM Squeeze Momentum — Bollinger + Keltner hybrid.

    When Bollinger Bands fit INSIDE Keltner Channels, volatility is
    compressed ("squeeze"). When the squeeze releases, the momentum
    direction predicts the breakout. This combines both indicators'
    strengths into one signal.

    Entry: squeeze releases + momentum direction confirms.
    """
    # Bollinger Bands
    bb_mid = close.rolling(period).mean()
    bb_std = close.rolling(period).std()
    bb_upper = bb_mid + mult * bb_std
    bb_lower = bb_mid - mult * bb_std

    # Keltner Channels (using 1.5x ATR — tighter than default for squeeze)
    kc_mid = _ema(close, period)
    atr_val = _atr(high, low, close, period)
    kc_mult = mult * 0.75  # Keltner typically uses smaller mult than BB
    kc_upper = kc_mid + kc_mult * atr_val
    kc_lower = kc_mid - kc_mult * atr_val

    # Squeeze state: BB inside KC
    squeeze_on = (bb_lower > kc_lower) & (bb_upper < kc_upper)

    # Momentum: close relative to midline of highest high - lowest low
    highest = high.rolling(period).max()
    lowest = low.rolling(period).min()
    midline = (highest + lowest) / 2
    momentum = close - (midline + bb_mid) / 2

    # Signal: squeeze just released + momentum direction
    squeeze_off = ~squeeze_on & squeeze_on.shift(1, fill_value=False)
    long_sig = squeeze_off & (momentum > 0) & (momentum > momentum.shift(1))
    short_sig = squeeze_off & (momentum < 0) & (momentum < momentum.shift(1))

    return long_sig, short_sig


def signal_heikin_ashi(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> tuple[pd.Series, pd.Series]:
    """Heikin Ashi momentum — noise-filtered trend change detection.

    HA candles smooth price action. Signal requires:
    1. Color transition (bearish→bullish or vice versa)
    2. Consecutive confirmation (N same-color HA candles after transition)
    3. Strong candle body (minimal wick on trend side)

    'period' controls consecutive candle confirmation count (clamped 2-5).
    """
    # Calculate Heikin Ashi values
    ha_close = (open_ + high + low + close) / 4

    ha_open = pd.Series(np.nan, index=close.index)
    ha_open.iloc[0] = (open_.iloc[0] + close.iloc[0]) / 2
    for i in range(1, len(close)):
        ha_open.iloc[i] = (ha_open.iloc[i - 1] + ha_close.iloc[i - 1]) / 2

    # HA candle direction
    ha_bullish = ha_close > ha_open
    ha_bearish = ha_close < ha_open

    # Consecutive same-color confirmation (2-5 bars)
    confirm_bars = max(2, min(5, period // 3))

    # Count consecutive bullish/bearish bars
    bull_streak = ha_bullish.astype(int)
    bear_streak = ha_bearish.astype(int)
    for i in range(1, confirm_bars):
        bull_streak = bull_streak & ha_bullish.shift(i, fill_value=False).astype(int)
        bear_streak = bear_streak & ha_bearish.shift(i, fill_value=False).astype(int)

    # Transition: was bearish N bars ago, now have N consecutive bullish
    was_bearish = ha_bearish.shift(confirm_bars, fill_value=False)
    was_bullish = ha_bullish.shift(confirm_bars, fill_value=False)

    long_raw = bull_streak.astype(bool) & was_bearish
    short_raw = bear_streak.astype(bool) & was_bullish

    # Strong candle body requirement (body > 60% of total range)
    ha_body = (ha_close - ha_open).abs()
    ha_range = (high - low).replace(0, 1e-9)
    strong_body = ha_body > ha_range * 0.4

    # Only fire on first bar of confirmed streak (transition)
    long_sig = long_raw & ~long_raw.shift(1, fill_value=False) & strong_body
    short_sig = short_raw & ~short_raw.shift(1, fill_value=False) & strong_body

    return long_sig, short_sig


def signal_choppiness(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> tuple[pd.Series, pd.Series]:
    """Choppiness Index — trend quality filter as entry signal.

    CI < 38.2 = strong directional trend → trade breakout direction
    CI > 61.8 = choppy/ranging → signals suppressed

    When CI drops from choppy (>61.8) into trending (<38.2), it
    signals a new clean trend has started. Entry follows price direction.
    """
    # Choppiness Index = 100 * LOG10(SUM(ATR, period) / (Highest - Lowest)) / LOG10(period)
    atr_val = _atr(high, low, close, period)
    atr_sum = atr_val.rolling(period).sum()
    highest = high.rolling(period).max()
    lowest = low.rolling(period).min()
    hl_range = (highest - lowest).replace(0, 1e-9)

    ci = 100 * np.log10(atr_sum / hl_range) / np.log10(period)

    # Transition: choppy → trending
    was_choppy = ci.shift(1) > 61.8
    now_trending = ci < 38.2

    transition = was_choppy & now_trending

    # Direction from price: close vs period-ago close
    price_up = close > close.shift(period)
    price_down = close < close.shift(period)

    long_sig = transition & price_up
    short_sig = transition & price_down

    return long_sig, short_sig


# =============================================================================
# TIER 2 — DERIVATIVES SIGNALS (require funding_rate / open_interest columns)
# =============================================================================


def signal_funding_extreme(
    df: pd.DataFrame, period: int = 14
) -> tuple[pd.Series, pd.Series]:
    """Funding rate extreme — contrarian reversal signal.

    When funding rate is extremely positive → market is overleveraged long
    → contrarian SHORT signal (crowd will get squeezed).
    When extremely negative → overleveraged short → contrarian LONG.

    The 'period' controls the lookback for z-score normalization.
    """
    fr = df.get("funding_rate")
    if fr is None or fr.isna().all():
        idx = df.index
        return pd.Series(False, index=idx), pd.Series(False, index=idx)

    fr = fr.fillna(0.0)

    # Z-score normalization for adaptive thresholds
    fr_mean = fr.rolling(period * 8, min_periods=period).mean()
    fr_std = fr.rolling(period * 8, min_periods=period).std().replace(0, 1e-9)
    fr_z = (fr - fr_mean) / fr_std

    # Extreme thresholds: >2σ is extreme positive, <-2σ is extreme negative
    # Contrarian: extreme positive → short, extreme negative → long
    long_sig = (fr_z < -2.0) & (fr_z.shift(1) >= -2.0)  # transition into extreme
    short_sig = (fr_z > 2.0) & (fr_z.shift(1) <= 2.0)
    return long_sig, short_sig


def signal_oi_spike(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series]:
    """Open Interest delta spike — position buildup detection.

    Large OI increase + price rise → new longs opening → trend continuation
    Large OI increase + price drop → new shorts opening → trend continuation
    Large OI decrease → liquidation/closing → potential reversal

    The 'period' controls the EMA smoothing for OI change detection.
    """
    oi = df.get("open_interest")
    close = df["close"]
    if oi is None or oi.isna().all():
        idx = df.index
        return pd.Series(False, index=idx), pd.Series(False, index=idx)

    oi = oi.ffill()
    oi_pct = oi.pct_change().fillna(0)

    # Smooth and detect spikes vs rolling baseline
    oi_mean = oi_pct.rolling(period * 4, min_periods=period).mean()
    oi_std = oi_pct.rolling(period * 4, min_periods=period).std().replace(0, 1e-9)
    oi_z = (oi_pct - oi_mean) / oi_std

    price_up = close > close.shift(1)
    price_down = close < close.shift(1)

    # OI spike up + price up → new longs → bullish continuation
    long_sig = (oi_z > 2.0) & price_up
    # OI spike up + price down → new shorts → bearish continuation
    short_sig = (oi_z > 2.0) & price_down

    return long_sig, short_sig


# =============================================================================
# COMBO DISPATCHER & REGIME FILTER
# =============================================================================


def apply_regime_filter(
    long_sig: pd.Series, short_sig: pd.Series, regime_s: pd.Series, target_regime: str
) -> tuple[pd.Series, pd.Series]:
    """Filters signals so they ONLY fire during the specified regime."""
    if target_regime == "any":
        return long_sig, short_sig
    mask = regime_s == target_regime
    return long_sig & mask, short_sig & mask


def apply_cooldown(signal: pd.Series, cooldown: int = 5) -> pd.Series:
    """Prevents re-entry within `cooldown` bars."""
    if cooldown <= 0:
        return signal
    res = signal.copy()
    last_idx = -cooldown - 1
    for i in range(len(res)):
        if res.iloc[i]:
            if i - last_idx <= cooldown:
                res.iloc[i] = False
            else:
                last_idx = i
    return res


def _dispatch_signal(
    trigger: str,
    df: pd.DataFrame,
    period: int = 14,
    mult: float = 3.0,
    fast: int = 8,
    slow: int = 34,
) -> tuple[pd.Series, pd.Series]:
    """Dispatch to the correct signal function by trigger name.

    Returns (long_signal, short_signal) boolean Series.
    """
    h = df["high"]
    l = df["low"]
    c = df["close"]
    o = df["open"]
    v = df.get("volume", pd.Series(1, index=df.index))

    if trigger == "ema_ribbon":
        return signal_ema_ribbon(c, fast=fast, slow=slow)
    elif trigger == "hull_cross":
        return signal_hull_cross(c, fast=fast, slow=slow)
    elif trigger == "keltner_breakout":
        return signal_keltner_breakout(h, l, c, period=period, mult=mult)
    elif trigger == "cvd_divergence":
        taker_buy = df.get("taker_buy_volume", None)
        return signal_cvd_divergence(o, c, v, period=period, taker_buy_volume=taker_buy)
    elif trigger == "rsi_div":
        return signal_rsi_div(c, l, h, period=period)
    elif trigger == "bollinger_reversion":
        return signal_bollinger_reversion(c, period=period, mult=mult)
    elif trigger == "vwap_dev":
        return signal_vwap_dev(h, l, c, v, period=period)
    elif trigger == "fvg":
        return signal_fvg(o, h, l, c, period=period)
    elif trigger == "msb":
        return signal_msb(h, l, c, period=period)
    elif trigger == "liquidity_sweep":
        return signal_liquidity_sweep(h, l, c, o, period=period)
    elif trigger == "obv_divergence":
        return signal_obv_divergence(c, v, period=period)
    elif trigger == "stoch_rsi":
        return signal_stoch_rsi(c, period=period)
    elif trigger == "squeeze_momentum":
        return signal_squeeze_momentum(h, l, c, period=period, mult=mult)
    elif trigger == "heikin_ashi":
        return signal_heikin_ashi(o, h, l, c, period=period)
    elif trigger == "choppiness":
        return signal_choppiness(h, l, c, period=period)
    elif trigger == "funding_extreme":
        return signal_funding_extreme(df, period=period)
    elif trigger == "oi_spike":
        return signal_oi_spike(df, period=period)
    else:
        return signal_supertrend(h, l, c, period=period, mult=mult)


def _apply_confirm_window(
    primary_long: pd.Series,
    primary_short: pd.Series,
    confirm_long: pd.Series,
    confirm_short: pd.Series,
    window: int = 2,
) -> tuple[pd.Series, pd.Series]:
    """AND-mode multi-signal: both must fire within `window` bars.

    Primary signal fires → check if confirming signal fired in last `window` bars.
    Returns filtered (long, short) boolean Series.
    """
    # Rolling max creates a "was True in last N bars" mask
    confirm_long_window = (
        confirm_long.astype(float).rolling(window, min_periods=1).max().astype(bool)
    )
    confirm_short_window = (
        confirm_short.astype(float).rolling(window, min_periods=1).max().astype(bool)
    )

    # Primary fires AND confirming was active within window
    combined_long = primary_long & confirm_long_window
    combined_short = primary_short & confirm_short_window

    return combined_long, combined_short


def compute_combo_signals(
    df: pd.DataFrame, combo: dict, regime_series: pd.Series = None
) -> pd.Series:
    """Computes pure long/short signals for a given combo.

    combo expects:
    - signal_trigger: one of SIGNAL_TRIGGER_OPTIONS
    - regime_target: "trending", "ranging", "volatile", "any"
    - signal_period: int (default 14)
    - signal_mult: float (default 3.0)
    - signal_fast_period: int (default 8)
    - signal_slow_period: int (default 34)
    - cooldown_bars: int (default 5)

    Multi-signal (optional):
    - signal_trigger_2: secondary signal trigger (None = single mode)
    - signal_period_2: period for secondary signal (default 14)
    - confirm_window: bars within which both must agree (default 3)
    """
    trigger = str(combo.get("signal_trigger", "supertrend")).lower()
    target_regime = str(combo.get("regime_target", "any")).lower()
    period = int(combo.get("signal_period", 14))
    mult = float(combo.get("signal_mult", 3.0))
    fast = int(combo.get("signal_fast_period", 8))
    slow = int(combo.get("signal_slow_period", 34))
    cooldown = int(combo.get("cooldown_bars", 5))

    # Multi-signal params
    extra_triggers = combo.get("extra_triggers", [])
    extra_periods = combo.get("extra_periods", [])
    filter_triggers = combo.get("filter_triggers", [])
    filter_periods = combo.get("filter_periods", [])
    confirm_window = int(combo.get("confirm_window", 2))

    # Primary signal
    long_sig, short_sig = _dispatch_signal(
        trigger, df, period=period, mult=mult, fast=fast, slow=slow
    )

    # Chain all confirmation signals (AND mode)
    for i, extra_trig in enumerate(extra_triggers):
        extra_trig = str(extra_trig).lower()
        if extra_trig in ("", "none") or extra_trig == trigger:
            continue
        extra_period = int(extra_periods[i]) if i < len(extra_periods) else 14
        # Use per-signal defaults instead of primary's params
        defaults = SIGNAL_DEFAULTS.get(
            extra_trig, {"mult": 2.0, "fast": 14, "slow": 42}
        )
        long_confirm, short_confirm = _dispatch_signal(
            extra_trig,
            df,
            period=extra_period,
            mult=defaults["mult"],
            fast=defaults["fast"],
            slow=defaults["slow"],
        )
        long_sig, short_sig = _apply_confirm_window(
            long_sig, short_sig, long_confirm, short_confirm, window=confirm_window
        )

    # Apply filter signals as directional context gates.
    # Unlike confirmations, filters are intended to constrain entries, so we
    # require the primary signal to occur within the filter window as well.
    for i, filter_trig in enumerate(filter_triggers):
        filter_trig = str(filter_trig).lower()
        if filter_trig in ("", "none") or filter_trig == trigger:
            continue
        filter_period = int(filter_periods[i]) if i < len(filter_periods) else 14
        defaults = SIGNAL_DEFAULTS.get(
            filter_trig, {"mult": 2.0, "fast": 14, "slow": 42}
        )
        long_filter, short_filter = _dispatch_signal(
            filter_trig,
            df,
            period=filter_period,
            mult=defaults["mult"],
            fast=defaults["fast"],
            slow=defaults["slow"],
        )
        long_sig, short_sig = _apply_confirm_window(
            long_sig,
            short_sig,
            long_filter,
            short_filter,
            window=max(confirm_window, 2),
        )

    # Apply Regime Filter (if regime_series provided)
    if regime_series is not None and target_regime != "any":
        long_sig, short_sig = apply_regime_filter(
            long_sig, short_sig, regime_series, target_regime
        )

    # Clean & Shift signals (avoid lookahead bias: signal fires ON NEXT BAR)
    long_sig = apply_cooldown(long_sig, cooldown).shift(1).astype(bool)
    short_sig = apply_cooldown(short_sig, cooldown).shift(1).astype(bool)

    conflict = long_sig & short_sig

    # Return series mapping
    signals = pd.Series(None, index=df.index, dtype=object)
    signals.loc[long_sig & ~conflict] = "LONG"
    signals.loc[short_sig & ~conflict] = "SHORT"

    return signals
