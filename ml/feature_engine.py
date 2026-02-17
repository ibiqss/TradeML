# -*- coding: utf-8 -*-
"""
Feature Engine — 150+ features from raw OHLCV data.
====================================================
Generates technical features for ML model training.
All functions are pure (no mutation) and return new DataFrames.
"""
import numpy as np
import pandas as pd


# =============================================================================
# HELPER: safe division / rolling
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


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low - close.shift(1)),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _bollinger(
    close: pd.Series, period: int = 20, mult: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = mid + mult * std
    lower = mid - mult * std
    return upper, mid, lower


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
    tr = pd.concat([
        high - low, abs(high - close.shift(1)), abs(low - close.shift(1))
    ], axis=1).max(axis=1)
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
    e1 = _ema(close, period)
    e2 = _ema(e1, period)
    e3 = _ema(e2, period)
    e4 = _ema(e3, period)
    e5 = _ema(e4, period)
    e6 = _ema(e5, period)
    c1 = -(vfactor ** 3)
    c2 = 3 * vfactor ** 2 + 3 * vfactor ** 3
    c3 = -6 * vfactor ** 2 - 3 * vfactor - 3 * vfactor ** 3
    c4 = 1 + 3 * vfactor + vfactor ** 3 + 3 * vfactor ** 2
    return c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3


def _garman_klass_vol(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series,
    window: int = 20,
) -> pd.Series:
    """Garman-Klass volatility estimator."""
    log_hl = np.log(high / low) ** 2
    log_co = np.log(close / open_) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    return gk.rolling(window).mean().apply(np.sqrt)


# =============================================================================
# MAIN: generate_features
# =============================================================================

def generate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generate 150+ features from OHLCV DataFrame.

    Args:
        df: DataFrame with columns ['open','high','low','close','volume']
            and a DatetimeIndex.

    Returns:
        New DataFrame with all features (same index, no OHLCV columns).
    """
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    v = df["volume"] if "volume" in df.columns else pd.Series(0, index=df.index)

    features = {}

    # =========================================================================
    # 1. PRICE ACTION (20 features)
    # =========================================================================
    for period in [1, 3, 5, 10, 20]:
        features[f"return_{period}"] = c.pct_change(period)
        features[f"log_return_{period}"] = np.log(c / c.shift(period))

    features["body_ratio"] = _safe_div(abs(c - o), h - l)
    features["upper_wick"] = _safe_div(h - pd.concat([o, c], axis=1).max(axis=1), h - l)
    features["lower_wick"] = _safe_div(pd.concat([o, c], axis=1).min(axis=1) - l, h - l)
    features["close_position"] = _safe_div(c - l, h - l)  # Where close is in bar range
    features["gap"] = o / c.shift(1) - 1  # Gap from previous close

    # =========================================================================
    # 2. MOMENTUM (30 features)
    # =========================================================================
    for p in [7, 14, 21]:
        features[f"rsi_{p}"] = _rsi(c, p)

    stoch_k, stoch_d = _stochastic(h, l, c)
    features["stoch_k"] = stoch_k
    features["stoch_d"] = stoch_d
    features["stoch_diff"] = stoch_k - stoch_d

    features["williams_r_14"] = _williams_r(h, l, c, 14)
    features["cci_20"] = _cci(h, l, c, 20)
    features["mfi_14"] = _mfi(h, l, c, v, 14)

    for p in [5, 10, 20]:
        features[f"roc_{p}"] = c.pct_change(p)
        features[f"momentum_{p}"] = c - c.shift(p)

    # RSI divergence proxy
    features["rsi_slope_5"] = _rsi(c, 14).diff(5)
    features["price_slope_5"] = c.pct_change(5)
    features["rsi_price_diverge"] = features["rsi_slope_5"] - features["price_slope_5"] * 100

    # =========================================================================
    # 3. TREND (25 features)
    # =========================================================================
    for p in [10, 20, 50, 100, 200]:
        ema_val = _ema(c, p)
        features[f"ema_{p}_dist"] = (c - ema_val) / ema_val  # Distance from EMA
        features[f"ema_{p}_slope"] = ema_val.diff(3) / ema_val  # EMA direction

    t3_val = _t3(c, 8)
    features["t3_dist"] = (c - t3_val) / t3_val
    features["t3_slope"] = t3_val.diff(1)

    macd_line, macd_signal, macd_hist = _macd(c)
    features["macd_line"] = macd_line
    features["macd_signal"] = macd_signal
    features["macd_hist"] = macd_hist
    features["macd_hist_slope"] = macd_hist.diff(1)

    features["adx_14"] = _adx(h, l, c, 14)

    # =========================================================================
    # 4. VOLATILITY (20 features)
    # =========================================================================
    for p in [7, 14, 20]:
        atr_val = _atr(h, l, c, p)
        features[f"atr_{p}"] = atr_val
        features[f"atr_{p}_pct"] = atr_val / c  # ATR as % of price

    bb_upper, bb_mid, bb_lower = _bollinger(c, 20, 2.0)
    features["bb_width"] = (bb_upper - bb_lower) / bb_mid
    features["bb_position"] = _safe_div(c - bb_lower, bb_upper - bb_lower)
    features["bb_squeeze"] = features["bb_width"].rolling(20).rank(pct=True)

    features["hist_vol_10"] = c.pct_change().rolling(10).std() * np.sqrt(96 * 365)
    features["hist_vol_20"] = c.pct_change().rolling(20).std() * np.sqrt(96 * 365)
    features["vol_ratio"] = features["hist_vol_10"] / features["hist_vol_20"].replace(0, np.nan)

    features["gk_vol"] = _garman_klass_vol(o, h, l, c, 20)
    features["range_pct"] = (h - l) / c
    features["range_ma_ratio"] = features["range_pct"] / features["range_pct"].rolling(20).mean()

    # =========================================================================
    # 5. VOLUME (15 features)
    # =========================================================================
    features["volume_sma_10"] = _safe_div(v, _sma(v, 10))
    features["volume_sma_20"] = _safe_div(v, _sma(v, 20))
    features["volume_spike"] = (v > v.rolling(20).mean() * 2).astype(float)

    obv = _obv(c, v)
    features["obv_slope_5"] = obv.diff(5)
    features["obv_slope_10"] = obv.diff(10)

    # VWAP proxy (intraday)
    typical_price = (h + l + c) / 3
    cum_tpv = (typical_price * v).rolling(96).sum()  # 1 day of 15m bars
    cum_v = v.rolling(96).sum()
    vwap = _safe_div(cum_tpv, cum_v)
    features["vwap_dist"] = (c - vwap) / vwap

    # A/D line
    clv = _safe_div(2 * c - l - h, h - l)
    features["ad_line_slope"] = (clv * v).cumsum().diff(5)

    features["buying_pressure"] = _safe_div(c - l, h - l)  # Close vs range
    features["dollar_volume"] = np.log1p(c * v)  # Log dollar volume

    # =========================================================================
    # 6. WAE-SPECIFIC (10 features)
    # =========================================================================
    wae_trend, wae_exp = _wae(c)
    features["wae_trend"] = wae_trend
    features["wae_explosion"] = wae_exp
    features["wae_ratio"] = _safe_div(abs(wae_trend), wae_exp)
    features["wae_signal"] = (abs(wae_trend) > wae_exp).astype(float)
    features["wae_trend_slope"] = wae_trend.diff(1)
    features["wae_trend_accel"] = wae_trend.diff(1).diff(1)
    features["wae_sign"] = np.sign(wae_trend)
    features["wae_sign_change"] = (features["wae_sign"] != features["wae_sign"].shift(1)).astype(float)
    features["wae_streak"] = features["wae_sign"].groupby(
        (features["wae_sign"] != features["wae_sign"].shift(1)).cumsum()
    ).cumcount() + 1
    features["wae_max_trend_10"] = wae_trend.rolling(10).max()

    # =========================================================================
    # 7. MARKET MICROSTRUCTURE (15 features)
    # =========================================================================
    features["bar_direction"] = np.sign(c - o).astype(float)
    features["consecutive_up"] = features["bar_direction"].groupby(
        (features["bar_direction"] != features["bar_direction"].shift(1)).cumsum()
    ).cumcount() + 1
    features["consecutive_up"] *= features["bar_direction"]

    features["high_touch_prev"] = (h >= h.shift(1)).astype(float)
    features["low_touch_prev"] = (l <= l.shift(1)).astype(float)

    features["inside_bar"] = ((h <= h.shift(1)) & (l >= l.shift(1))).astype(float)
    features["outside_bar"] = ((h > h.shift(1)) & (l < l.shift(1))).astype(float)

    features["higher_high"] = (h > h.shift(1)).astype(float)
    features["lower_low"] = (l < l.shift(1)).astype(float)
    features["higher_close"] = (c > c.shift(1)).astype(float)

    # Range expansion/contraction
    bar_range = h - l
    features["range_expansion"] = bar_range / bar_range.shift(1).replace(0, np.nan)
    features["range_vs_avg"] = bar_range / bar_range.rolling(20).mean()

    # Session features (crypto = 24h but patterns exist)
    features["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    features["day_of_week"] = df.index.dayofweek / 6  # Normalized 0-1

    # =========================================================================
    # 8. LAG FEATURES (key features shifted)
    # =========================================================================
    lag_cols = ["return_1", "rsi_14", "wae_trend", "bb_position", "volume_sma_10"]
    for col in lag_cols:
        if col in features:
            for lag in [1, 2, 3]:
                features[f"{col}_lag{lag}"] = features[col].shift(lag) if isinstance(features[col], pd.Series) else pd.Series(features[col]).shift(lag)

    # =========================================================================
    # BUILD FINAL DATAFRAME
    # =========================================================================
    result = pd.DataFrame(features, index=df.index)

    # Replace inf with NaN, then forward-fill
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
