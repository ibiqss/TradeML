# -*- coding: utf-8 -*-
"""Deterministic feature layer for canonical 15m historical data.

Raw historical Parquet remains the source of truth. This module appends rolling
context features without mutating or persisting the raw dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_FEATURE_COLUMNS = [
    "vwap_96",
    "vwap_dev_pct_96",
    "vwap_z_96",
    "rolling_high_50",
    "rolling_low_50",
    "overextension_up_pct_50",
    "overextension_down_pct_50",
    "delta",
    "cvd",
    "cvd_window_96",
    "cvd_slope_12",
    "delta_ratio_sma_20",
    "taker_buy_ratio_sma_20",
    "taker_buy_ratio_z_96",
    "volume_sma_20",
    "volume_sma_96",
    "rvol_20",
    "rvol_96",
    "quote_rvol_20",
    "num_trades_rvol_20",
    "atr_14",
    "atr_pct_14",
    "atr_pct_rank_200",
    "range_pct",
    "body_pct",
    "upper_wick_pct",
    "lower_wick_pct",
    "ema_50",
    "ema_200",
    "ema_50_slope_12_pct",
    "ema_200_slope_12_pct",
    "price_vs_ema_200_pct",
    "price_vs_vwap_96_pct",
    "close_location_pct",
    "upper_wick_to_range",
    "lower_wick_to_range",
    "body_to_range",
    "range_expansion_ratio",
    "participation_score",
    "buy_pressure",
    "sell_pressure",
    "buy_pressure_z_96",
    "sell_pressure_z_96",
    "flow_strength",
    "flow_strength_z_96",
    "buy_absorption_score",
    "sell_absorption_score",
    "breakout_participation_score",
    "fake_breakout_up_score",
    "fake_breakout_down_score",
]

BUCKET_COLUMNS = {
    "vwap_z_bucket": {"far_below", "below", "near", "above", "far_above", "unknown"},
    "delta_ratio_bucket": {"sell_aggressive", "sell_lean", "balanced", "buy_lean", "buy_aggressive", "unknown"},
    "rvol_bucket": {"dry", "normal", "active", "surge", "unknown"},
    "atr_regime_bucket": {"low", "normal", "high", "extreme", "unknown"},
    "overextension_bucket": {"near_low", "normal", "extended", "very_extended", "unknown"},
    "taker_buy_ratio_bucket": {"sell_dominant", "balanced", "buy_lean", "buy_dominant", "unknown"},
    "participation_bucket": {"dry", "normal", "active", "extreme", "unknown"},
    "flow_strength_bucket": {"weak", "normal", "strong", "extreme", "unknown"},
    "buy_absorption_bucket": {"none", "mild", "strong", "extreme", "unknown"},
    "sell_absorption_bucket": {"none", "mild", "strong", "extreme", "unknown"},
    "breakout_quality_bucket": {"none", "weak_up", "confirmed_up", "weak_down", "confirmed_down"},
    "cvd_divergence_bucket": {"none", "bearish", "bullish", "both"},
    "trend_regime_bucket": {"uptrend", "downtrend", "range", "unknown"},
    "vwap_side_bucket": {"below", "near", "above", "unknown"},
}

COMPATIBILITY_ALIASES = {
    "vwap": "vwap_96",
    "vwap_dev_pct": "vwap_dev_pct_96",
    "vwap_z": "vwap_z_96",
    "cvd_window": "cvd_window_96",
    "cvd_slope": "cvd_slope_12",
    "atr": "atr_14",
}


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.where(denominator != 0)


def _signed_bucket(value: float, cuts: list[float], labels: list[str]) -> str:
    if not np.isfinite(value):
        return "unknown"
    for cut, label in zip(cuts, labels):
        if value < cut:
            return label
    return labels[-1]


def _bucket(value: float, cuts: list[float], labels: list[str]) -> str:
    if not np.isfinite(value):
        return "unknown"
    for cut, label in zip(cuts, labels):
        if value < cut:
            return label
    return labels[-1]


def _series_bucket(series: pd.Series, cuts: list[float], labels: list[str]) -> pd.Series:
    return series.apply(lambda value: _bucket(float(value), cuts, labels))


def _series_signed_bucket(series: pd.Series, cuts: list[float], labels: list[str]) -> pd.Series:
    return series.apply(lambda value: _signed_bucket(float(value), cuts, labels))


def _zscore(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    mean = series.rolling(window, min_periods=min_periods).mean()
    std = series.rolling(window, min_periods=min_periods).std().replace(0, np.nan)
    return (series - mean) / std


def _calc_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.rolling(period, min_periods=period).mean()


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Append SOL 15m research features to a canonical OHLCV frame.

    All rolling calculations use current/past bars only. The function accepts an
    indexed frame or a frame with a `timestamp` column and returns an indexed
    frame sorted by timestamp.
    """
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.set_index("timestamp")
    out = out.sort_index()

    numeric_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "num_trades",
        "taker_buy_volume",
        "taker_sell_volume",
        "taker_buy_quote_volume",
        "taker_sell_quote_volume",
        "taker_buy_ratio",
        "delta_volume",
        "delta_ratio",
    ]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if "taker_sell_volume" not in out.columns and {"volume", "taker_buy_volume"}.issubset(out.columns):
        out["taker_sell_volume"] = out["volume"] - out["taker_buy_volume"]
    if "delta_volume" not in out.columns and {"taker_buy_volume", "taker_sell_volume"}.issubset(out.columns):
        out["delta_volume"] = out["taker_buy_volume"] - out["taker_sell_volume"]
    if "taker_buy_ratio" not in out.columns and {"taker_buy_volume", "volume"}.issubset(out.columns):
        out["taker_buy_ratio"] = _safe_div(out["taker_buy_volume"], out["volume"])
    if "delta_ratio" not in out.columns and {"delta_volume", "volume"}.issubset(out.columns):
        out["delta_ratio"] = _safe_div(out["delta_volume"], out["volume"])

    min_96 = 24
    typical = (out["high"] + out["low"] + out["close"]) / 3.0
    volume = out["volume"].replace(0, np.nan)
    pv = typical * volume
    out["vwap_96"] = pv.rolling(96, min_periods=min_96).sum() / volume.rolling(96, min_periods=min_96).sum()
    vwap_dev = out["close"] - out["vwap_96"]
    vwap_dev_std = vwap_dev.rolling(96, min_periods=min_96).std().replace(0, np.nan)
    out["vwap_dev_pct_96"] = _safe_div(vwap_dev, out["vwap_96"]) * 100.0
    out["vwap_z_96"] = vwap_dev / vwap_dev_std

    out["rolling_high_50"] = out["high"].rolling(50, min_periods=10).max()
    out["rolling_low_50"] = out["low"].rolling(50, min_periods=10).min()
    out["overextension_up_pct_50"] = _safe_div(out["close"] - out["rolling_low_50"], out["rolling_low_50"]) * 100.0
    out["overextension_down_pct_50"] = _safe_div(out["rolling_high_50"] - out["close"], out["rolling_high_50"]) * 100.0

    out["delta"] = out["delta_volume"]
    out["cvd"] = out["delta_volume"].cumsum()
    out["cvd_window_96"] = out["delta_volume"].rolling(96, min_periods=min_96).sum()
    out["cvd_slope_12"] = out["cvd_window_96"].diff(12)
    out["delta_ratio_sma_20"] = out["delta_ratio"].rolling(20, min_periods=10).mean()
    out["taker_buy_ratio_sma_20"] = out["taker_buy_ratio"].rolling(20, min_periods=10).mean()
    taker_mean = out["taker_buy_ratio"].rolling(96, min_periods=min_96).mean()
    taker_std = out["taker_buy_ratio"].rolling(96, min_periods=min_96).std().replace(0, np.nan)
    out["taker_buy_ratio_z_96"] = (out["taker_buy_ratio"] - taker_mean) / taker_std

    out["volume_sma_20"] = out["volume"].rolling(20, min_periods=10).mean()
    out["volume_sma_96"] = out["volume"].rolling(96, min_periods=min_96).mean()
    out["rvol_20"] = _safe_div(out["volume"], out["volume_sma_20"])
    out["rvol_96"] = _safe_div(out["volume"], out["volume_sma_96"])
    out["quote_rvol_20"] = _safe_div(out["quote_volume"], out["quote_volume"].rolling(20, min_periods=10).mean()) if "quote_volume" in out.columns else np.nan
    out["num_trades_rvol_20"] = _safe_div(out["num_trades"], out["num_trades"].rolling(20, min_periods=10).mean()) if "num_trades" in out.columns else np.nan

    out["atr_14"] = _calc_atr(out["high"], out["low"], out["close"], 14)
    out["atr_pct_14"] = _safe_div(out["atr_14"], out["close"]) * 100.0
    out["atr_pct_rank_200"] = out["atr_pct_14"].rolling(200, min_periods=50).rank(pct=True)
    out["range_pct"] = _safe_div(out["high"] - out["low"], out["close"]) * 100.0
    candle_range = (out["high"] - out["low"]).replace(0, np.nan)
    out["body_pct"] = _safe_div((out["close"] - out["open"]).abs(), candle_range) * 100.0
    out["upper_wick_pct"] = _safe_div(out["high"] - out[["open", "close"]].max(axis=1), candle_range) * 100.0
    out["lower_wick_pct"] = _safe_div(out[["open", "close"]].min(axis=1) - out["low"], candle_range) * 100.0
    out["ema_50"] = out["close"].ewm(span=50, adjust=False, min_periods=50).mean()
    out["ema_200"] = out["close"].ewm(span=200, adjust=False, min_periods=200).mean()
    out["ema_50_slope_12_pct"] = _safe_div(out["ema_50"] - out["ema_50"].shift(12), out["ema_50"].shift(12)) * 100.0
    out["ema_200_slope_12_pct"] = _safe_div(out["ema_200"] - out["ema_200"].shift(12), out["ema_200"].shift(12)) * 100.0
    out["price_vs_ema_200_pct"] = _safe_div(out["close"] - out["ema_200"], out["ema_200"]) * 100.0
    out["price_vs_vwap_96_pct"] = _safe_div(out["close"] - out["vwap_96"], out["vwap_96"]) * 100.0
    out["close_location_pct"] = _safe_div(out["close"] - out["low"], candle_range).clip(0.0, 1.0)
    out["upper_wick_to_range"] = _safe_div(out["high"] - out[["open", "close"]].max(axis=1), candle_range).clip(0.0, 1.0)
    out["lower_wick_to_range"] = _safe_div(out[["open", "close"]].min(axis=1) - out["low"], candle_range).clip(0.0, 1.0)
    out["body_to_range"] = _safe_div((out["close"] - out["open"]).abs(), candle_range).clip(0.0, 1.0)
    out["range_expansion_ratio"] = _safe_div(out["high"] - out["low"], (out["high"] - out["low"]).rolling(20, min_periods=10).mean())

    clipped_participation = pd.concat(
        [
            out["rvol_20"].clip(0.0, 3.0),
            out["quote_rvol_20"].clip(0.0, 3.0),
            out["num_trades_rvol_20"].clip(0.0, 3.0),
        ],
        axis=1,
    )
    out["participation_score"] = clipped_participation.mean(axis=1)
    out["buy_pressure"] = _safe_div(out["taker_buy_volume"], out["volume_sma_20"])
    out["sell_pressure"] = _safe_div(out["taker_sell_volume"], out["volume_sma_20"])
    out["buy_pressure_z_96"] = _zscore(out["buy_pressure"], 96, min_96)
    out["sell_pressure_z_96"] = _zscore(out["sell_pressure"], 96, min_96)
    out["flow_strength"] = out["delta_ratio"].abs() * out["participation_score"]
    out["flow_strength_z_96"] = _zscore(out["flow_strength"], 96, min_96)

    buy_pressure_positive = out["buy_pressure_z_96"].clip(lower=0.0)
    sell_pressure_positive = out["sell_pressure_z_96"].clip(lower=0.0)
    out["buy_absorption_score"] = buy_pressure_positive * out["upper_wick_to_range"] * (1.0 - out["close_location_pct"])
    out["sell_absorption_score"] = sell_pressure_positive * out["lower_wick_to_range"] * out["close_location_pct"]

    prior_20_high = out["high"].shift(1).rolling(20, min_periods=20).max()
    prior_20_low = out["low"].shift(1).rolling(20, min_periods=20).min()
    out["breakout_up_20"] = (out["close"] > prior_20_high).fillna(False)
    out["breakout_down_20"] = (out["close"] < prior_20_low).fillna(False)
    out["breakout_participation_score"] = out["participation_score"] * out["delta_ratio"].abs()
    low_participation = out["participation_score"] < 1.0
    weak_close = out["close_location_pct"] < 0.5
    strong_close = out["close_location_pct"] > 0.5
    out["fake_breakout_up_score"] = (out["breakout_up_20"].astype(float) * low_participation.astype(float) * weak_close.astype(float))
    out["fake_breakout_down_score"] = (out["breakout_down_20"].astype(float) * low_participation.astype(float) * strong_close.astype(float))

    prior_price_high_50 = out["high"].shift(1).rolling(50, min_periods=50).max()
    prior_price_low_50 = out["low"].shift(1).rolling(50, min_periods=50).min()
    prior_cvd_high_50 = out["cvd"].shift(1).rolling(50, min_periods=50).max()
    prior_cvd_low_50 = out["cvd"].shift(1).rolling(50, min_periods=50).min()
    out["price_higher_high_50"] = (out["high"] > prior_price_high_50).fillna(False)
    out["price_lower_low_50"] = (out["low"] < prior_price_low_50).fillna(False)
    out["cvd_higher_high_50"] = (out["cvd"] > prior_cvd_high_50).fillna(False)
    out["cvd_lower_low_50"] = (out["cvd"] < prior_cvd_low_50).fillna(False)
    out["bearish_cvd_divergence"] = out["price_higher_high_50"] & ~out["cvd_higher_high_50"]
    out["bullish_cvd_divergence"] = out["price_lower_low_50"] & ~out["cvd_lower_low_50"]

    out["vwap_z_bucket"] = _series_signed_bucket(out["vwap_z_96"], [-2.0, -1.0, 1.0, 2.0], ["far_below", "below", "near", "above", "far_above"])
    out["delta_ratio_bucket"] = _series_signed_bucket(out["delta_ratio"], [-0.35, -0.10, 0.10, 0.35], ["sell_aggressive", "sell_lean", "balanced", "buy_lean", "buy_aggressive"])
    out["rvol_bucket"] = _series_bucket(out["rvol_20"], [0.8, 1.2, 1.8], ["dry", "normal", "active", "surge"])
    out["atr_regime_bucket"] = _series_bucket(out["atr_pct_14"], [0.6, 1.0, 1.5], ["low", "normal", "high", "extreme"])
    out["overextension_bucket"] = _series_bucket(out["overextension_up_pct_50"], [2.0, 5.0, 10.0], ["near_low", "normal", "extended", "very_extended"])
    out["taker_buy_ratio_bucket"] = _series_bucket(out["taker_buy_ratio"], [0.45, 0.55, 0.65], ["sell_dominant", "balanced", "buy_lean", "buy_dominant"])
    out["participation_bucket"] = _series_bucket(out["participation_score"], [0.8, 1.2, 1.8], ["dry", "normal", "active", "extreme"])
    out["flow_strength_bucket"] = _series_bucket(out["flow_strength"], [0.10, 0.25, 0.50], ["weak", "normal", "strong", "extreme"])
    out["buy_absorption_bucket"] = _series_bucket(out["buy_absorption_score"], [0.25, 0.75, 1.50], ["none", "mild", "strong", "extreme"])
    out["sell_absorption_bucket"] = _series_bucket(out["sell_absorption_score"], [0.25, 0.75, 1.50], ["none", "mild", "strong", "extreme"])
    out["breakout_quality_bucket"] = "none"
    out.loc[out["breakout_up_20"] & (out["breakout_participation_score"] < 0.25), "breakout_quality_bucket"] = "weak_up"
    out.loc[out["breakout_up_20"] & (out["breakout_participation_score"] >= 0.25), "breakout_quality_bucket"] = "confirmed_up"
    out.loc[out["breakout_down_20"] & (out["breakout_participation_score"] < 0.25), "breakout_quality_bucket"] = "weak_down"
    out.loc[out["breakout_down_20"] & (out["breakout_participation_score"] >= 0.25), "breakout_quality_bucket"] = "confirmed_down"
    out["cvd_divergence_bucket"] = "none"
    out.loc[out["bearish_cvd_divergence"], "cvd_divergence_bucket"] = "bearish"
    out.loc[out["bullish_cvd_divergence"], "cvd_divergence_bucket"] = "bullish"
    out.loc[out["bearish_cvd_divergence"] & out["bullish_cvd_divergence"], "cvd_divergence_bucket"] = "both"
    out["trend_regime_bucket"] = "range"
    out.loc[
        (out["close"] > out["ema_200"])
        & (out["ema_50"] > out["ema_200"])
        & (out["ema_50_slope_12_pct"] > 0),
        "trend_regime_bucket",
    ] = "uptrend"
    out.loc[
        (out["close"] < out["ema_200"])
        & (out["ema_50"] < out["ema_200"])
        & (out["ema_50_slope_12_pct"] < 0),
        "trend_regime_bucket",
    ] = "downtrend"
    out["vwap_side_bucket"] = "near"
    out.loc[out["price_vs_vwap_96_pct"] > 0.15, "vwap_side_bucket"] = "above"
    out.loc[out["price_vs_vwap_96_pct"] < -0.15, "vwap_side_bucket"] = "below"

    out[REQUIRED_FEATURE_COLUMNS] = out[REQUIRED_FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)

    # Compatibility aliases used by the current hypothesis diagnostics.
    for alias, source in COMPATIBILITY_ALIASES.items():
        out[alias] = out[source]

    return out


def build_feature_readiness_report(df: pd.DataFrame, warmup_bars: int = 240) -> dict:
    """Return a compact readiness report for the runtime feature frame."""

    features = build_feature_frame(df)
    missing_features = [col for col in REQUIRED_FEATURE_COLUMNS if col not in features.columns]
    missing_buckets = [col for col in BUCKET_COLUMNS if col not in features.columns]
    warm = features.iloc[min(max(int(warmup_bars), 0), len(features)) :]

    fully_null_after_warmup = [
        col
        for col in REQUIRED_FEATURE_COLUMNS
        if col in features.columns and (warm.empty or not features.loc[warm.index, col].notna().any())
    ]
    numeric_cols = [col for col in REQUIRED_FEATURE_COLUMNS if col in features.columns]
    infinite_values = int(np.isinf(features[numeric_cols].select_dtypes(include=[np.number])).sum().sum()) if numeric_cols else 0

    unexpected_bucket_values: dict[str, list[str]] = {}
    for col, allowed in BUCKET_COLUMNS.items():
        if col not in features.columns:
            continue
        values = {str(value) for value in features[col].dropna().unique()}
        unexpected = sorted(values - allowed)
        if unexpected:
            unexpected_bucket_values[col] = unexpected

    return {
        "rows": int(len(features)),
        "warmup_bars": int(warmup_bars),
        "feature_columns": int(len(REQUIRED_FEATURE_COLUMNS)),
        "bucket_columns": int(len(BUCKET_COLUMNS)),
        "missing_features": missing_features,
        "missing_buckets": missing_buckets,
        "fully_null_after_warmup": fully_null_after_warmup,
        "infinite_values": infinite_values,
        "unexpected_bucket_values": unexpected_bucket_values,
        "status": "PASS"
        if not missing_features
        and not missing_buckets
        and not fully_null_after_warmup
        and infinite_values == 0
        and not unexpected_bucket_values
        else "FAIL",
    }
