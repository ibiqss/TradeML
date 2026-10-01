# -*- coding: utf-8 -*-
"""Causal liquidity-level context for 1h research frames.

The context is built only from closed historical OHLCV bars. It creates level
features that raw anomaly detectors can use without pulling in legacy strategy
builders or live-only market data.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


LIQUIDITY_CONTEXT_COLUMNS = [
    "prev_day_high",
    "prev_day_low",
    "prev_day_mid",
    "prior_session_high",
    "prior_session_low",
    "session_high_so_far",
    "session_low_so_far",
    "last_swing_high",
    "last_swing_low",
    "distance_to_prev_day_high_pct",
    "distance_to_prev_day_low_pct",
    "distance_to_prior_session_high_pct",
    "distance_to_prior_session_low_pct",
    "distance_to_session_high_pct",
    "distance_to_session_low_pct",
    "distance_to_last_swing_high_pct",
    "distance_to_last_swing_low_pct",
    "nearest_liquidity_distance_pct",
    "nearest_liquidity_side",
    "nearest_liquidity_level_type",
    "near_liquidity_level",
]


def _normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.set_index("timestamp")
    out.index = pd.to_datetime(out.index, errors="coerce")
    out = out[~out.index.isna()].sort_index()
    return out


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.where(denominator != 0)


def _session_start(ts: pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    day = ts.normalize()
    hour = int(ts.hour)
    if hour < 8:
        return day
    if hour < 13:
        return day + pd.Timedelta(hours=8)
    if hour < 21:
        return day + pd.Timedelta(hours=13)
    return day + pd.Timedelta(hours=21)


def _session_label(start: pd.Timestamp) -> str:
    hour = int(pd.Timestamp(start).hour)
    if hour == 0:
        return "asia"
    if hour == 8:
        return "europe"
    if hour == 13:
        return "us"
    return "late_us"


def _confirmed_swing_levels(series: pd.Series, *, side: str, left: int, right: int) -> pd.Series:
    window = int(left) + int(right) + 1
    centered = series.rolling(window, center=True, min_periods=window)
    if side == "high":
        pivots = series.eq(centered.max())
        for offset in range(1, int(left) + 1):
            pivots &= series > series.shift(offset)
        for offset in range(1, int(right) + 1):
            pivots &= series > series.shift(-offset)
    else:
        pivots = series.eq(centered.min())
        for offset in range(1, int(left) + 1):
            pivots &= series < series.shift(offset)
        for offset in range(1, int(right) + 1):
            pivots &= series < series.shift(-offset)
    return series.where(pivots).shift(int(right) + 1).ffill()


def _distance_pct(close: pd.Series, level: pd.Series) -> pd.Series:
    return (_safe_div(close - level, close).abs() * 100.0).replace([np.inf, -np.inf], np.nan)


def _nearest_level(
    out: pd.DataFrame,
    *,
    level_columns: Iterable[tuple[str, str]],
    proximity_pct: float,
) -> pd.DataFrame:
    close = pd.to_numeric(out["close"], errors="coerce")
    distance_frame = pd.DataFrame(index=out.index)
    for level_type, col in level_columns:
        distance_col = f"distance_to_{level_type}_pct"
        distance_frame[level_type] = _distance_pct(close, pd.to_numeric(out[col], errors="coerce"))
        out[distance_col] = distance_frame[level_type]

    nearest_distance = distance_frame.min(axis=1)
    nearest_type = distance_frame.fillna(np.inf).idxmin(axis=1).where(nearest_distance.notna(), "none")
    high_types = {"prev_day_high", "prior_session_high", "session_high", "last_swing_high"}
    low_types = {"prev_day_low", "prior_session_low", "session_low", "last_swing_low"}
    side = pd.Series("none", index=out.index, dtype=object)
    side.loc[nearest_type.isin(high_types)] = "high"
    side.loc[nearest_type.isin(low_types)] = "low"

    out["nearest_liquidity_distance_pct"] = nearest_distance
    out["nearest_liquidity_level_type"] = nearest_type.fillna("none")
    out["nearest_liquidity_side"] = side
    out["near_liquidity_level"] = nearest_distance.le(float(proximity_pct)).fillna(False)
    return out


def add_liquidity_context(
    df: pd.DataFrame,
    *,
    proximity_pct: float = 0.35,
    swing_left: int = 3,
    swing_right: int = 3,
) -> pd.DataFrame:
    """Append previous-day, session, and confirmed swing liquidity context."""

    out = _normalize_index(df)
    for col in ["open", "high", "low", "close"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    daily = out[["open", "high", "low", "close"]].resample("1D", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    )
    prev_daily = daily.shift(1)
    day_key = out.index.normalize()
    out["prev_day_high"] = day_key.map(prev_daily["high"])
    out["prev_day_low"] = day_key.map(prev_daily["low"])
    out["prev_day_mid"] = (out["prev_day_high"] + out["prev_day_low"]) / 2.0

    session_starts = pd.Index([_session_start(ts) for ts in out.index])
    session_series = pd.Series(session_starts, index=out.index)
    out["session_label"] = session_series.map(_session_label).astype(object)
    out["session_high_so_far"] = out.groupby(session_series)["high"].transform(lambda s: s.cummax().shift(1))
    out["session_low_so_far"] = out.groupby(session_series)["low"].transform(lambda s: s.cummin().shift(1))

    session_agg = out.groupby(session_series).agg(session_high=("high", "max"), session_low=("low", "min"))
    prior_session = session_agg.shift(1)
    out["prior_session_high"] = session_series.map(prior_session["session_high"])
    out["prior_session_low"] = session_series.map(prior_session["session_low"])

    out["last_swing_high"] = _confirmed_swing_levels(out["high"], side="high", left=swing_left, right=swing_right)
    out["last_swing_low"] = _confirmed_swing_levels(out["low"], side="low", left=swing_left, right=swing_right)

    level_columns = [
        ("prev_day_high", "prev_day_high"),
        ("prev_day_low", "prev_day_low"),
        ("prior_session_high", "prior_session_high"),
        ("prior_session_low", "prior_session_low"),
        ("session_high", "session_high_so_far"),
        ("session_low", "session_low_so_far"),
        ("last_swing_high", "last_swing_high"),
        ("last_swing_low", "last_swing_low"),
    ]
    out = _nearest_level(out, level_columns=level_columns, proximity_pct=proximity_pct)
    return out


def build_liquidity_context_readiness_report(features: pd.DataFrame) -> dict:
    missing = [col for col in LIQUIDITY_CONTEXT_COLUMNS if col not in features.columns]
    warm = features.iloc[min(240, len(features)) :]
    nullable_context = {
        "last_swing_high",
        "last_swing_low",
        "distance_to_last_swing_high_pct",
        "distance_to_last_swing_low_pct",
    }
    fully_null = [
        col
        for col in LIQUIDITY_CONTEXT_COLUMNS
        if col in features.columns and col not in nullable_context and (warm.empty or not warm[col].notna().any())
    ]
    numeric_cols = [col for col in LIQUIDITY_CONTEXT_COLUMNS if col in features.columns and pd.api.types.is_numeric_dtype(features[col])]
    inf_values = int(np.isinf(features[numeric_cols].to_numpy(dtype=float)).sum()) if numeric_cols else 0
    level_types = set(features.get("nearest_liquidity_level_type", pd.Series(dtype=object)).dropna().astype(str))
    allowed = {
        "none",
        "prev_day_high",
        "prev_day_low",
        "prior_session_high",
        "prior_session_low",
        "session_high",
        "session_low",
        "last_swing_high",
        "last_swing_low",
    }
    unexpected = sorted(level_types - allowed)
    status = "PASS" if not missing and not fully_null and inf_values == 0 and not unexpected else "FAIL"
    return {
        "status": status,
        "rows": int(len(features)),
        "required_columns": len(LIQUIDITY_CONTEXT_COLUMNS),
        "missing_features": missing,
        "fully_null_after_warmup": fully_null,
        "nullable_context_columns": sorted(nullable_context),
        "infinite_values": inf_values,
        "unexpected_level_types": unexpected,
    }
