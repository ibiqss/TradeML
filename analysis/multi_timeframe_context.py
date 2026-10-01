# -*- coding: utf-8 -*-
"""Causal multi-timeframe context features for 1h SOL research.

The higher-timeframe frame is context only. It is indexed by the time a closed
HTF candle becomes available, then joined onto 1h rows by decision time.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


MTF_TIMEFRAMES = {"1h": pd.Timedelta(hours=1), "4h": pd.Timedelta(hours=4), "1d": pd.Timedelta(days=1)}
MTF_REQUIRED_COLUMNS = [
    "mtf_4h_trend_bucket",
    "mtf_1d_trend_bucket",
    "mtf_4h_volatility_bucket",
    "mtf_1d_volatility_bucket",
    "mtf_4h_price_vs_ema200_pct",
    "mtf_1d_price_vs_ema200_pct",
    "mtf_4h_ema50_slope_pct",
    "mtf_1d_ema50_slope_pct",
    "mtf_4h_range_position_50",
    "mtf_1d_range_position_50",
    "mtf_4h_range_expansion_ratio",
    "mtf_1d_range_expansion_ratio",
    "mtf_trend_alignment",
    "mtf_no_trade",
]


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.set_index("timestamp")
    out.index = pd.to_datetime(out.index, errors="coerce")
    out = out[~out.index.isna()].sort_index()
    return out


def _timeframe_delta(timeframe: str) -> pd.Timedelta:
    key = timeframe.lower()
    if key not in MTF_TIMEFRAMES:
        raise ValueError(f"unsupported MTF timeframe: {timeframe}")
    return MTF_TIMEFRAMES[key]


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.where(denominator != 0)


def _rolling_rank(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    return series.rolling(window, min_periods=min_periods).rank(pct=True)


def resample_ohlcv(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resample canonical 1h OHLCV into complete closed HTF candles."""

    base = _normalize_ohlcv(df)
    delta = _timeframe_delta(timeframe)
    freq = timeframe.lower()
    if freq.endswith("d"):
        freq = freq.upper()
    expected = max(1, int(delta / _infer_base_delta(base.index)))
    aggregations: dict[str, str] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    for optional in ["quote_volume", "num_trades", "taker_buy_volume", "taker_buy_quote_volume"]:
        if optional in base.columns:
            aggregations[optional] = "sum"

    resampled = base.resample(freq, label="left", closed="left").agg(aggregations)
    counts = base["close"].resample(freq, label="left", closed="left").count()
    resampled = resampled.loc[counts == expected].dropna(subset=["open", "high", "low", "close"])
    return resampled


def _classify_trend(close: pd.Series, ema200: pd.Series, ema50_slope_pct: pd.Series) -> pd.Series:
    trend = pd.Series("neutral", index=close.index, dtype=object)
    trend.loc[(close > ema200) & (ema50_slope_pct > 0)] = "bullish"
    trend.loc[(close < ema200) & (ema50_slope_pct < 0)] = "bearish"
    return trend


def _classify_volatility(atr_rank: pd.Series, range_expansion: pd.Series) -> pd.Series:
    bucket = pd.Series("normal", index=atr_rank.index, dtype=object)
    bucket.loc[(atr_rank < 0.25) & (range_expansion < 0.90)] = "low"
    bucket.loc[(atr_rank >= 0.70) | (range_expansion >= 1.20)] = "high"
    bucket.loc[(atr_rank >= 0.90) | (range_expansion >= 1.80)] = "extreme"
    return bucket.fillna("normal")


def _context_features(htf: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    key = timeframe.lower()
    close = pd.to_numeric(htf["close"], errors="coerce")
    high = pd.to_numeric(htf["high"], errors="coerce")
    low = pd.to_numeric(htf["low"], errors="coerce")
    prev_close = close.shift(1)
    true_range = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = true_range.rolling(14, min_periods=4).mean()
    atr_pct = _safe_div(atr, close).abs() * 100.0
    atr_rank = _rolling_rank(atr_pct, 100, 20)

    ema50 = close.ewm(span=50, adjust=False, min_periods=10).mean()
    ema200 = close.ewm(span=200, adjust=False, min_periods=20).mean()
    ema50_slope_pct = _safe_div(ema50 - ema50.shift(3), ema50.shift(3)) * 100.0

    rolling_high = high.rolling(50, min_periods=10).max()
    rolling_low = low.rolling(50, min_periods=10).min()
    range_position = _safe_div(close - rolling_low, rolling_high - rolling_low).clip(0, 1)
    range_expansion = _safe_div(high - low, (high - low).rolling(20, min_periods=5).mean())

    out = pd.DataFrame(index=htf.index)
    out[f"mtf_{key}_trend_bucket"] = _classify_trend(close, ema200, ema50_slope_pct)
    out[f"mtf_{key}_volatility_bucket"] = _classify_volatility(atr_rank, range_expansion)
    out[f"mtf_{key}_price_vs_ema200_pct"] = _safe_div(close - ema200, ema200) * 100.0
    out[f"mtf_{key}_ema50_slope_pct"] = ema50_slope_pct
    out[f"mtf_{key}_range_position_50"] = range_position
    out[f"mtf_{key}_range_expansion_ratio"] = range_expansion
    return out


def build_mtf_context_frame(df: pd.DataFrame, timeframes: Iterable[str] = ("4h", "1d")) -> pd.DataFrame:
    """Build a context frame indexed by HTF feature availability time."""

    frames: list[pd.DataFrame] = []
    for timeframe in timeframes:
        key = timeframe.lower()
        htf = resample_ohlcv(df, key)
        features = _context_features(htf, key)
        features.index = features.index + _timeframe_delta(key)
        frames.append(features)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).sort_index()


def _infer_base_delta(index: pd.Index) -> pd.Timedelta:
    if len(index) < 2:
        return pd.Timedelta(hours=1)
    diffs = pd.Series(pd.to_datetime(index)).diff().dropna()
    if diffs.empty:
        return pd.Timedelta(hours=1)
    return pd.Timedelta(diffs.mode().iloc[0])


def _alignment(row: pd.Series) -> str:
    four = str(row.get("mtf_4h_trend_bucket", "neutral"))
    day = str(row.get("mtf_1d_trend_bucket", "neutral"))
    if four == "bullish" and day == "bullish":
        return "bullish"
    if four == "bearish" and day == "bearish":
        return "bearish"
    if "neutral" in {four, day}:
        return "neutral"
    return "mixed"


def add_mtf_context(features: pd.DataFrame, base_df: pd.DataFrame, timeframes: Iterable[str] = ("4h", "1d")) -> pd.DataFrame:
    """Append closed-candle HTF context features to a 1h feature frame."""

    out = features.copy()
    out.index = pd.to_datetime(out.index, errors="coerce")
    out = out.sort_index()
    context = build_mtf_context_frame(base_df, timeframes)
    if context.empty:
        return out

    base_delta = _infer_base_delta(out.index)
    left = pd.DataFrame({"_decision_time": out.index + base_delta, "_row_ts": out.index}).sort_values("_decision_time")
    right = context.rename_axis("_available_at").reset_index().sort_values("_available_at")
    joined = pd.merge_asof(left, right, left_on="_decision_time", right_on="_available_at", direction="backward")
    joined = joined.set_index("_row_ts").drop(columns=["_decision_time", "_available_at"])
    for column in joined.columns:
        out[column] = joined[column].reindex(out.index)

    if {"mtf_4h_trend_bucket", "mtf_1d_trend_bucket"}.issubset(out.columns):
        out["mtf_trend_alignment"] = out.apply(_alignment, axis=1)
    else:
        out["mtf_trend_alignment"] = "neutral"

    vol_cols = [col for col in ["mtf_4h_volatility_bucket", "mtf_1d_volatility_bucket"] if col in out.columns]
    trend_cols = [col for col in ["mtf_4h_trend_bucket", "mtf_1d_trend_bucket"] if col in out.columns]
    extreme = pd.Series(False, index=out.index)
    for col in vol_cols:
        extreme |= out[col].fillna("normal").eq("extreme")
    missing_context = pd.Series(False, index=out.index)
    for col in trend_cols:
        missing_context |= out[col].isna()
    out["mtf_no_trade"] = (extreme | missing_context).astype(bool)
    return out


def build_mtf_readiness_report(features: pd.DataFrame) -> dict:
    missing = [col for col in MTF_REQUIRED_COLUMNS if col not in features.columns]
    warm = features.iloc[min(240, len(features)) :]
    fully_null = [col for col in MTF_REQUIRED_COLUMNS if col in features.columns and (warm.empty or not warm[col].notna().any())]
    numeric_cols = [col for col in MTF_REQUIRED_COLUMNS if col in features.columns and pd.api.types.is_numeric_dtype(features[col])]
    inf_values = int(np.isinf(features[numeric_cols].to_numpy(dtype=float)).sum()) if numeric_cols else 0
    unexpected_alignment = []
    if "mtf_trend_alignment" in features.columns:
        allowed = {"bullish", "bearish", "mixed", "neutral"}
        unexpected_alignment = sorted(set(features["mtf_trend_alignment"].dropna().astype(str)) - allowed)
    status = "PASS" if not missing and not fully_null and inf_values == 0 and not unexpected_alignment else "FAIL"
    return {
        "status": status,
        "rows": int(len(features)),
        "required_columns": len(MTF_REQUIRED_COLUMNS),
        "missing_features": missing,
        "fully_null_after_warmup": fully_null,
        "infinite_values": inf_values,
        "unexpected_alignment_values": unexpected_alignment,
    }
