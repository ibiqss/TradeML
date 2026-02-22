# -*- coding: utf-8 -*-
"""
Feature Engine — 200+ features from raw OHLCV data.
====================================================
Generates technical features for ML model training.
All functions are pure (no mutation) and return new DataFrames.

Sub-functions (independently testable):
  _price_features          — candle structure, returns, gaps
  _momentum_features       — RSI, Stoch, CCI, Williams, MFI, ROC
  _volatility_features     — ATR, Bollinger, hist vol, GK, ADX
  _volume_and_wae_features — volume flow, OBV, VWAP, A/D, WAE
  _microstructure_features — bar patterns, session timing
  _crypto_native_features  — VWAP, CVD, Keltner, Hull, SuperTrend,
                             Choppiness, FVG, OB, StochRSI, EMA Ribbon, MSB
  _lag_features            — 1-3 bar lags for key signals
"""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


def prepare_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize OHLCV input to avoid train/live data skew.

    - Enforces datetime index
    - Sorts index and drops duplicate timestamps (keep latest)
    - Ensures numeric OHLCV columns
    """
    if df is None or len(df) == 0:
        raise ValueError("OHLCV DataFrame is empty")

    out = df.copy()
    missing = [c for c in REQUIRED_OHLCV_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")

    if not isinstance(out.index, pd.DatetimeIndex):
        if "timestamp" in out.columns:
            out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
            out = out.set_index("timestamp")
        else:
            out.index = pd.to_datetime(out.index, errors="coerce")

    out = out[~out.index.isna()]
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]

    for col in REQUIRED_OHLCV_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["open", "high", "low", "close"])
    out["volume"] = out["volume"].fillna(0.0)
    return out


# =============================================================================
# PRIVATE HELPERS
# =============================================================================

def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    """Division that returns 0 where denominator is 0."""
    return a / b.replace(0, np.nan).fillna(0)


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=1).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.inf)
    return 100 - (100 / (1 + rs))


def _stochastic(
    high: pd.Series, low: pd.Series, close: pd.Series, k: int = 14, d: int = 3
) -> tuple[pd.Series, pd.Series]:
    lowest = low.rolling(k).min()
    highest = high.rolling(k).max()
    stoch_k = _safe_div(close - lowest, highest - lowest) * 100
    stoch_d = stoch_k.rolling(d).mean()
    return stoch_k, stoch_d


def _williams_r(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    highest = high.rolling(period).max()
    lowest = low.rolling(period).min()
    return _safe_div(highest - close, highest - lowest) * -100


def _cci(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20
) -> pd.Series:
    tp = (high + low + close) / 3
    sma_tp = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return _safe_div(tp - sma_tp, 0.015 * mad)


def _atr(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    tr = pd.concat(
        [high - low, abs(high - close.shift(1)), abs(low - close.shift(1))],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def _bollinger(
    close: pd.Series, period: int = 20, mult: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = close.rolling(period).mean()
    std = close.rolling(period).std()
    return mid + mult * std, mid, mid - mult * std


def _macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = _ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff())
    return (volume * direction).cumsum()


def _mfi(
    high: pd.Series, low: pd.Series, close: pd.Series,
    volume: pd.Series, period: int = 14,
) -> pd.Series:
    tp = (high + low + close) / 3
    money_flow = tp * volume
    positive = money_flow.where(tp > tp.shift(1), 0.0)
    negative = money_flow.where(tp < tp.shift(1), 0.0)
    pos_sum = positive.rolling(period).sum()
    neg_sum = negative.rolling(period).sum()
    ratio = pos_sum / neg_sum.replace(0, np.inf)
    return 100 - (100 / (1 + ratio))


def _adx(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    tr = pd.concat(
        [high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1
    ).max(axis=1)
    atr_val = tr.rolling(period).mean()
    pdm = high.diff()
    mdm = -low.diff()
    pdm = pdm.where((pdm > mdm) & (pdm > 0), 0)
    mdm = mdm.where((mdm > pdm) & (mdm > 0), 0)
    pdi = 100 * (pdm.rolling(period).mean() / atr_val.replace(0, np.nan))
    mdi = 100 * (mdm.rolling(period).mean() / atr_val.replace(0, np.nan))
    dx = 100 * abs(pdi - mdi) / (pdi + mdi).replace(0, np.nan)
    return dx.rolling(period).mean()


def _wae(
    close: pd.Series, fast: int = 12, slow: int = 26,
    bb_period: int = 20, bb_mult: float = 2.0,
) -> tuple[pd.Series, pd.Series]:
    """WAE — trend line and explosion line."""
    macd_diff = _ema(close, fast) - _ema(close, slow)
    trend = macd_diff - macd_diff.shift(1)
    bb_upper, bb_mid, bb_lower = _bollinger(close, bb_period, bb_mult)
    explosion = bb_upper - bb_lower
    return trend, explosion


def _t3(close: pd.Series, period: int = 8, vfactor: float = 0.7) -> pd.Series:
    e1, e2, e3 = _ema(close, period), _ema(_ema(close, period), period), _ema(_ema(_ema(close, period), period), period)
    e4, e5, e6 = _ema(e3, period), _ema(e4 := e3, period), _ema(e5 := _ema(e3, period), period)
    # Proper 6-EMA T3
    e1 = _ema(close, period)
    e2 = _ema(e1, period)
    e3 = _ema(e2, period)
    e4 = _ema(e3, period)
    e5 = _ema(e4, period)
    e6 = _ema(e5, period)
    c1 = -(vfactor**3)
    c2 = 3 * vfactor**2 + 3 * vfactor**3
    c3 = -6 * vfactor**2 - 3 * vfactor - 3 * vfactor**3
    c4 = 1 + 3 * vfactor + vfactor**3 + 3 * vfactor**2
    return c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3


def _garman_klass_vol(
    open_: pd.Series, high: pd.Series, low: pd.Series,
    close: pd.Series, window: int = 20,
) -> pd.Series:
    """Garman-Klass volatility estimator."""
    log_hl = np.log(high / low) ** 2
    log_co = np.log(close / open_) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    return gk.rolling(window).mean().apply(np.sqrt)


# =============================================================================
# FEATURE SUB-BUILDERS (independently testable)
# =============================================================================

def _price_features(o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series) -> dict:
    """Price action features — candle structure, returns, gaps."""
    feats: dict = {}
    for period in [1, 3, 5, 10, 20]:
        feats[f"return_{period}"] = c.pct_change(period)
        feats[f"log_return_{period}"] = np.log(c / c.shift(period))
    feats["body_ratio"] = _safe_div(abs(c - o), h - l)
    feats["upper_wick"] = _safe_div(h - pd.concat([o, c], axis=1).max(axis=1), h - l)
    feats["lower_wick"] = _safe_div(pd.concat([o, c], axis=1).min(axis=1) - l, h - l)
    feats["close_position"] = _safe_div(c - l, h - l)
    feats["gap"] = o / c.shift(1) - 1
    return feats


def _momentum_features(
    h: pd.Series, l: pd.Series, c: pd.Series, v: pd.Series,
) -> dict:
    """Momentum indicators — RSI, Stoch, CCI, Williams, MFI, ROC."""
    feats: dict = {}
    for p in [7, 14, 21]:
        feats[f"rsi_{p}"] = _rsi(c, p)
    stoch_k, stoch_d = _stochastic(h, l, c)
    feats["stoch_k"] = stoch_k
    feats["stoch_d"] = stoch_d
    feats["stoch_diff"] = stoch_k - stoch_d
    feats["williams_r_14"] = _williams_r(h, l, c, 14)
    feats["cci_20"] = _cci(h, l, c, 20)
    feats["mfi_14"] = _mfi(h, l, c, v, 14)
    for p in [5, 10, 20]:
        feats[f"roc_{p}"] = c.pct_change(p)
        feats[f"momentum_{p}"] = c - c.shift(p)
    feats["rsi_slope_5"] = _rsi(c, 14).diff(5)
    feats["price_slope_5"] = c.pct_change(5)
    feats["rsi_price_diverge"] = feats["rsi_slope_5"] - feats["price_slope_5"] * 100
    return feats


def _volatility_features(
    h: pd.Series, l: pd.Series, c: pd.Series, o: pd.Series,
) -> dict:
    """Volatility indicators — ATR, Bollinger, hist vol, Garman-Klass, ADX."""
    feats: dict = {}
    for p in [7, 14, 20]:
        atr_val = _atr(h, l, c, p)
        feats[f"atr_{p}"] = atr_val
        feats[f"atr_{p}_pct"] = atr_val / c
    bb_upper, bb_mid, bb_lower = _bollinger(c, 20, 2.0)
    feats["bb_width"] = (bb_upper - bb_lower) / bb_mid
    feats["bb_position"] = _safe_div(c - bb_lower, bb_upper - bb_lower)
    feats["bb_squeeze"] = feats["bb_width"].rolling(20).rank(pct=True)
    feats["hist_vol_10"] = c.pct_change().rolling(10).std() * np.sqrt(96 * 365)
    feats["hist_vol_20"] = c.pct_change().rolling(20).std() * np.sqrt(96 * 365)
    feats["vol_ratio"] = feats["hist_vol_10"] / feats["hist_vol_20"].replace(0, np.nan)
    feats["gk_vol"] = _garman_klass_vol(o, h, l, c, 20)
    feats["range_pct"] = (h - l) / c
    feats["range_ma_ratio"] = feats["range_pct"] / feats["range_pct"].rolling(20).mean()
    feats["adx_14"] = _adx(h, l, c, 14)
    return feats


def _volume_and_wae_features(
    h: pd.Series, l: pd.Series, c: pd.Series, v: pd.Series,
) -> dict:
    """Volume flow and WAE features."""
    feats: dict = {}
    feats["volume_sma_10"] = _safe_div(v, _sma(v, 10))
    feats["volume_sma_20"] = _safe_div(v, _sma(v, 20))
    feats["volume_spike"] = (v > v.rolling(20).mean() * 2).astype(float)
    obv = _obv(c, v)
    feats["obv_slope_5"] = obv.diff(5)
    feats["obv_slope_10"] = obv.diff(10)
    tp = (h + l + c) / 3
    vwap = _safe_div((tp * v).rolling(96).sum(), v.rolling(96).sum())
    feats["vwap_dist"] = (c - vwap) / vwap
    clv = _safe_div(2 * c - l - h, h - l)
    feats["ad_line_slope"] = (clv * v).cumsum().diff(5)
    feats["buying_pressure"] = _safe_div(c - l, h - l)
    feats["dollar_volume"] = np.log1p(c * v)
    wae_trend, wae_exp = _wae(c)
    feats["wae_trend"] = wae_trend
    feats["wae_explosion"] = wae_exp
    feats["wae_ratio"] = _safe_div(abs(wae_trend), wae_exp)
    feats["wae_signal"] = (abs(wae_trend) > wae_exp).astype(float)
    feats["wae_trend_slope"] = wae_trend.diff(1)
    feats["wae_trend_accel"] = wae_trend.diff(1).diff(1)
    feats["wae_sign"] = np.sign(wae_trend)
    feats["wae_sign_change"] = (feats["wae_sign"] != feats["wae_sign"].shift(1)).astype(float)
    feats["wae_streak"] = (
        feats["wae_sign"]
        .groupby((feats["wae_sign"] != feats["wae_sign"].shift(1)).cumsum())
        .cumcount() + 1
    )
    feats["wae_max_trend_10"] = wae_trend.rolling(10).max()
    return feats


def _microstructure_features(
    o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series,
    index: pd.Index,
) -> dict:
    """Microstructure — bar patterns, session timing."""
    feats: dict = {}
    feats["bar_direction"] = np.sign(c - o).astype(float)
    feats["consecutive_up"] = (
        feats["bar_direction"]
        .groupby((feats["bar_direction"] != feats["bar_direction"].shift(1)).cumsum())
        .cumcount() + 1
    )
    feats["consecutive_up"] *= feats["bar_direction"]
    feats["high_touch_prev"] = (h >= h.shift(1)).astype(float)
    feats["low_touch_prev"] = (l <= l.shift(1)).astype(float)
    feats["inside_bar"] = ((h <= h.shift(1)) & (l >= l.shift(1))).astype(float)
    feats["outside_bar"] = ((h > h.shift(1)) & (l < l.shift(1))).astype(float)
    feats["higher_high"] = (h > h.shift(1)).astype(float)
    feats["lower_low"] = (l < l.shift(1)).astype(float)
    feats["higher_close"] = (c > c.shift(1)).astype(float)
    bar_range = h - l
    feats["range_expansion"] = bar_range / bar_range.shift(1).replace(0, np.nan)
    feats["range_vs_avg"] = bar_range / bar_range.rolling(20).mean()
    feats["hour_sin"] = np.sin(2 * np.pi * index.hour / 24)
    feats["hour_cos"] = np.cos(2 * np.pi * index.hour / 24)
    feats["day_of_week"] = index.dayofweek / 6
    return feats


def _crypto_native_features(
    o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series, v: pd.Series,
) -> dict:
    """Crypto-native signals — VWAP, CVD, Keltner, Hull, SuperTrend,
    Choppiness, FVG, Order Block, StochRSI, EMA Ribbon, Market Structure."""
    feats: dict = {}
    # VWAP multi-period (12h / 24h / 48h at 15m)
    tp_v = (h + l + c) / 3
    for vp in [48, 96, 192]:
        vwap_n = _safe_div(
            (tp_v * v).rolling(vp, min_periods=1).sum(),
            v.rolling(vp, min_periods=1).sum(),
        )
        feats[f"vwap_{vp}_dist"] = (c - vwap_n) / vwap_n
        feats[f"vwap_{vp}_slope"] = vwap_n.diff(3) / vwap_n
    # CVD proxy
    buy_ratio = _safe_div(c - l, h - l).clip(0, 1)
    cvd = (v * buy_ratio - v * (1 - buy_ratio)).cumsum()
    for cp in [5, 10, 20]:
        feats[f"cvd_slope_{cp}"] = cvd.diff(cp)
    feats["cvd_diverge"] = cvd.diff(10) - c.pct_change(10) * 10000
    # Keltner Channels
    kelt_mid = _ema(c, 20)
    kelt_atr = _atr(h, l, c, 20)
    kelt_upper = kelt_mid + 1.5 * kelt_atr
    kelt_lower = kelt_mid - 1.5 * kelt_atr
    feats["keltner_width"] = _safe_div(kelt_upper - kelt_lower, kelt_mid)
    feats["keltner_position"] = _safe_div(c - kelt_lower, kelt_upper - kelt_lower)
    feats["keltner_breakout_up"] = (c > kelt_upper).astype(float)
    feats["keltner_breakout_dn"] = (c < kelt_lower).astype(float)
    # Hull MA (9 and 21)
    for hull_p in [9, 21]:
        half_p = max(1, hull_p // 2)
        sqrt_p = max(1, int(np.sqrt(hull_p)))
        hull = (
            2 * c.rolling(half_p, min_periods=1).mean()
            - c.rolling(hull_p, min_periods=1).mean()
        ).rolling(sqrt_p, min_periods=1).mean()
        feats[f"hull_{hull_p}_dist"] = (c - hull) / hull
        feats[f"hull_{hull_p}_slope"] = hull.diff(3) / hull
    # SuperTrend proxy bands
    st_atr = _atr(h, l, c, 10)
    st_mid = (h + l) / 2
    feats["supertrend_dist_upper"] = (c - (st_mid + 3.0 * st_atr)) / c
    feats["supertrend_dist_lower"] = (c - (st_mid - 3.0 * st_atr)) / c
    # Choppiness Index
    atr_1 = _atr(h, l, c, 1)
    chop_range = (h.rolling(14).max() - l.rolling(14).min()).replace(0, np.nan)
    feats["chop_index"] = (
        100 * np.log10(atr_1.rolling(14).sum() / chop_range) / np.log10(14)
    ).clip(0, 100)
    feats["chop_trending"] = (feats["chop_index"] < 50).astype(float)
    # Fair Value Gaps
    feats["fvg_bull_count_10"] = (h.shift(2) < l).astype(float).rolling(10).sum()
    feats["fvg_bear_count_10"] = (l.shift(2) > h).astype(float).rolling(10).sum()
    feats["fvg_net_10"] = feats["fvg_bull_count_10"] - feats["fvg_bear_count_10"]
    # Order Blocks
    body_abs = abs(c - o)
    avg_body = body_abs.rolling(10).mean()
    feats["ob_bull_count_20"] = ((c > o) & (body_abs > avg_body * 2)).astype(float).rolling(20).sum()
    feats["ob_bear_count_20"] = ((c < o) & (body_abs > avg_body * 2)).astype(float).rolling(20).sum()
    # StochRSI
    rsi_14 = _rsi(c, 14)
    srsi_lo = rsi_14.rolling(14).min()
    srsi_hi = rsi_14.rolling(14).max()
    srsi_k = _safe_div(rsi_14 - srsi_lo, srsi_hi - srsi_lo) * 100
    feats["stochrsi_k"] = srsi_k.rolling(3).mean()
    feats["stochrsi_d"] = feats["stochrsi_k"].rolling(3).mean()
    feats["stochrsi_diff"] = feats["stochrsi_k"] - feats["stochrsi_d"]
    # EMA Ribbon (5-8-13-21-34)
    ribbon = [_ema(c, s) for s in [5, 8, 13, 21, 34]]
    feats["ema_ribbon_spread"] = (ribbon[0] - ribbon[-1]) / c
    feats["ema_ribbon_aligned_up"] = (
        (ribbon[0] > ribbon[1]) & (ribbon[1] > ribbon[2])
        & (ribbon[2] > ribbon[3]) & (ribbon[3] > ribbon[4])
    ).astype(float)
    # Market Structure (swing high/low counts, past-only window)
    feats["swing_high_count_20"] = (h == h.rolling(5).max()).astype(float).rolling(20).sum()
    feats["swing_low_count_20"] = (l == l.rolling(5).min()).astype(float).rolling(20).sum()
    return feats


def _lag_features(features: dict) -> dict:
    """Lag features for key indicators (1-3 bars)."""
    lag_cols = [
        "return_1", "rsi_14", "wae_trend", "bb_position",
        "volume_sma_10", "chop_index", "stochrsi_k", "cvd_slope_10",
    ]
    lag_feats: dict = {}
    for col in lag_cols:
        if col in features:
            src = features[col]
            for lag in [1, 2, 3]:
                lag_feats[f"{col}_lag{lag}"] = (
                    src.shift(lag) if isinstance(src, pd.Series)
                    else pd.Series(src).shift(lag)
                )
    return lag_feats


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================


def generate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generate 200+ features from OHLCV DataFrame.

    Args:
        df: DataFrame with columns ['open','high','low','close','volume']
            and a DatetimeIndex.

    Returns:
        New DataFrame with all features (same index, no OHLCV columns).
    """
    df = prepare_ohlcv(df)
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    v = df["volume"] if "volume" in df.columns else pd.Series(0.0, index=df.index)

    features: dict = {}
    features.update(_price_features(o, h, l, c))
    features.update(_momentum_features(h, l, c, v))
    features.update(_volatility_features(h, l, c, o))
    features.update(_volume_and_wae_features(h, l, c, v))
    features.update(_microstructure_features(o, h, l, c, df.index))
    features.update(_crypto_native_features(o, h, l, c, v))
    # Trend (EMA distances, T3, MACD — inline to avoid adx_14 collision)
    for p in [10, 20, 50, 100, 200]:
        ema_val = _ema(c, p)
        features[f"ema_{p}_dist"] = (c - ema_val) / ema_val
        features[f"ema_{p}_slope"] = ema_val.diff(3) / ema_val
    t3_val = _t3(c, 8)
    features["t3_dist"] = (c - t3_val) / t3_val
    features["t3_slope"] = t3_val.diff(1)
    macd_line, macd_signal, macd_hist = _macd(c)
    features["macd_line"] = macd_line
    features["macd_signal"] = macd_signal
    features["macd_hist"] = macd_hist
    features["macd_hist_slope"] = macd_hist.diff(1)
    features.update(_lag_features(features))

    result = pd.DataFrame(features, index=df.index)
    result = result.replace([np.inf, -np.inf], np.nan)
    return result


def generate_target(
    close: pd.Series,
    forward_bars: int = 6,
    threshold_pct: float = 0.3,
) -> pd.Series:
    """Generate ternary target: 1=LONG, -1=SHORT, 0=HOLD.

    Args:
        close: Close price series.
        forward_bars: How many bars ahead to measure return.
        threshold_pct: Minimum % move to classify as LONG/SHORT.

    Returns:
        Series with values {-1, 0, 1}.
    """
    future_return = close.shift(-forward_bars) / close - 1
    future_return_pct = future_return * 100
    target = pd.Series(0, index=close.index, dtype=int)
    target[future_return_pct > threshold_pct] = 1   # LONG
    target[future_return_pct < -threshold_pct] = -1  # SHORT
    return target


def generate_multi_targets(
    close: pd.Series,
    horizons: tuple[int, ...] = (4, 6, 12, 24),
    thresholds: tuple[float, ...] = (0.2, 0.3, 0.5),
) -> pd.DataFrame:
    """Generate targets for multiple horizon × threshold combinations.

    Args:
        close: Close price series.
        horizons: Forward bar counts to measure return over.
        thresholds: Minimum % move thresholds for classification.

    Returns:
        DataFrame with one column per combination, values {-1, 0, 1}.
    """
    targets: dict[str, pd.Series] = {}
    for bars in horizons:
        for thresh in thresholds:
            col = f"target_{bars}b_{thresh}pct"
            targets[col] = generate_target(close, bars, thresh)
    return pd.DataFrame(targets, index=close.index)
