# -*- coding: utf-8 -*-
"""Runtime long-history futures context joins for 1h research frames."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data.historical_schema import normalize_timestamp_series
from data.futures_context import FUTURES_CONTEXT_DIR, load_futures_context


FUTURES_CONTEXT_COLUMNS = [
    "funding_rate",
    "funding_rate_abs",
    "funding_rate_z_30",
    "funding_extreme_bucket",
    "funding_age_minutes",
    "funding_available",
    "premium_index_close",
    "premium_basis_bps",
    "premium_basis_z_96",
    "premium_pressure_bucket",
    "premium_age_minutes",
    "premium_available",
    "mark_price_close",
    "mark_price_age_minutes",
    "mark_price_available",
    "index_price_close",
    "index_price_age_minutes",
    "index_price_available",
    "mark_index_basis_bps",
    "mark_index_basis_z_96",
    "mark_index_basis_bucket",
    "context_gap_flag",
    "perp_pressure_gap_flag",
    "futures_context_ready",
    "perp_pressure_context_ready",
    "futures_context_warning",
]


def _ensure_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = normalize_timestamp_series(out["timestamp"])
        out = out.set_index("timestamp")
    out.index = normalize_timestamp_series(pd.Series(out.index)).to_numpy()
    out = out[~out.index.isna()].sort_index()
    return out


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.where(denominator != 0)


def _rolling_z(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    mean = series.rolling(window, min_periods=min_periods).mean()
    std = series.rolling(window, min_periods=min_periods).std().replace(0, np.nan)
    return (series - mean) / std


def _bucket_funding(rate: float, z: float) -> str:
    if not np.isfinite(rate):
        return "unknown"
    if rate >= 0.0005 or (np.isfinite(z) and z >= 1.5):
        return "positive_extreme"
    if rate <= -0.0005 or (np.isfinite(z) and z <= -1.5):
        return "negative_extreme"
    if rate > 0:
        return "positive"
    if rate < 0:
        return "negative"
    return "neutral"


def _bucket_premium_basis(bps: float, z: float) -> str:
    if not np.isfinite(bps):
        return "unknown"
    if bps >= 5.0 or (np.isfinite(z) and z >= 1.5):
        return "positive_extreme"
    if bps <= -5.0 or (np.isfinite(z) and z <= -1.5):
        return "negative_extreme"
    if bps > 0:
        return "positive"
    if bps < 0:
        return "negative"
    return "neutral"


def _merge_asof_context(
    base: pd.DataFrame,
    context: pd.DataFrame,
    *,
    tolerance: pd.Timedelta | None = None,
) -> pd.DataFrame:
    left = base.reset_index(names="timestamp").sort_values("timestamp")
    right = context.reset_index(names="timestamp").sort_values("timestamp")
    left["timestamp"] = normalize_timestamp_series(left["timestamp"])
    right["timestamp"] = normalize_timestamp_series(right["timestamp"])
    joined = pd.merge_asof(left, right, on="timestamp", direction="backward", tolerance=tolerance)
    return joined.set_index("timestamp").sort_index()


def load_available_futures_context(
    symbol: str = "SOL",
    *,
    context_dir: str | Path = FUTURES_CONTEXT_DIR,
) -> dict[str, pd.DataFrame]:
    loaded: dict[str, pd.DataFrame] = {}
    for context in ("funding", "premium_index", "mark_price", "index_price"):
        try:
            loaded[context] = load_futures_context(symbol, context, context_dir=context_dir, index=True)
        except FileNotFoundError:
            loaded[context] = pd.DataFrame()
    return loaded


def _add_missing_premium_columns(out: pd.DataFrame) -> pd.DataFrame:
    out["premium_index_close"] = np.nan
    out["premium_basis_bps"] = np.nan
    out["premium_basis_z_96"] = np.nan
    out["premium_pressure_bucket"] = "unknown"
    out["premium_context_timestamp"] = pd.NaT
    out["premium_age_minutes"] = np.nan
    out["premium_available"] = False
    return out


def _add_price_context(
    out: pd.DataFrame,
    context: pd.DataFrame,
    *,
    prefix: str,
    tolerance: pd.Timedelta,
) -> pd.DataFrame:
    close_col = f"{prefix}_close"
    ts_col = f"{prefix}_context_timestamp"
    age_col = f"{prefix}_age_minutes"
    available_col = f"{prefix}_available"
    context = _ensure_index(context)
    context[ts_col] = context.index
    context[close_col] = pd.to_numeric(context["close"], errors="coerce")
    out = _merge_asof_context(out, context[[ts_col, close_col]], tolerance=tolerance)
    out[age_col] = (out.index.to_series() - normalize_timestamp_series(out[ts_col])) / pd.to_timedelta(1, unit="min")
    out[available_col] = out[close_col].notna() & out[age_col].le(tolerance / pd.to_timedelta(1, unit="min"))
    return out


def _add_missing_price_columns(out: pd.DataFrame, prefix: str) -> pd.DataFrame:
    out[f"{prefix}_close"] = np.nan
    out[f"{prefix}_context_timestamp"] = pd.NaT
    out[f"{prefix}_age_minutes"] = np.nan
    out[f"{prefix}_available"] = False
    return out


def add_futures_context(
    features: pd.DataFrame,
    *,
    symbol: str = "SOL",
    context_dir: str | Path = FUTURES_CONTEXT_DIR,
    funding_tolerance: pd.Timedelta = pd.to_timedelta(8, unit="h"),
    premium_tolerance: pd.Timedelta = pd.to_timedelta(20, unit="min"),
    price_kline_tolerance: pd.Timedelta = pd.to_timedelta(20, unit="min"),
) -> pd.DataFrame:
    """Append rebuildable perp-pressure context without mutating input frame."""

    out = _ensure_index(features)
    contexts = load_available_futures_context(symbol, context_dir=context_dir)
    warnings: list[str] = []

    funding = contexts["funding"]
    if not funding.empty:
        funding = _ensure_index(funding)
        funding["funding_context_timestamp"] = funding.index
        funding["funding_rate"] = pd.to_numeric(funding["funding_rate"], errors="coerce")
        funding["funding_rate_abs"] = funding["funding_rate"].abs()
        funding["funding_rate_z_30"] = _rolling_z(funding["funding_rate"], 30, 5)
        funding["funding_extreme_bucket"] = [
            _bucket_funding(rate, z)
            for rate, z in zip(funding["funding_rate"], funding["funding_rate_z_30"])
        ]
        out = _merge_asof_context(
            out,
            funding[
                [
                    "funding_context_timestamp",
                    "funding_rate",
                    "funding_rate_abs",
                    "funding_rate_z_30",
                    "funding_extreme_bucket",
                ]
            ],
            tolerance=funding_tolerance,
        )
        out["funding_age_minutes"] = (
            out.index.to_series() - normalize_timestamp_series(out["funding_context_timestamp"])
        ) / pd.to_timedelta(1, unit="min")
        out["funding_available"] = out["funding_rate"].notna() & out["funding_age_minutes"].le(
            funding_tolerance / pd.to_timedelta(1, unit="min")
        )
    else:
        warnings.append("MISSING_FUNDING")
        out["funding_rate"] = np.nan
        out["funding_rate_abs"] = np.nan
        out["funding_rate_z_30"] = np.nan
        out["funding_extreme_bucket"] = "unknown"
        out["funding_context_timestamp"] = pd.NaT
        out["funding_age_minutes"] = np.nan
        out["funding_available"] = False

    premium = contexts["premium_index"]
    if not premium.empty:
        premium = _ensure_index(premium)
        premium["premium_context_timestamp"] = premium.index
        premium["premium_index_close"] = pd.to_numeric(premium["premium_index_close"], errors="coerce")
        premium["premium_basis_bps"] = premium["premium_index_close"] * 10_000.0
        premium["premium_basis_z_96"] = _rolling_z(premium["premium_basis_bps"], 96, 20)
        premium["premium_pressure_bucket"] = [
            _bucket_premium_basis(bps, z)
            for bps, z in zip(premium["premium_basis_bps"], premium["premium_basis_z_96"])
        ]
        out = _merge_asof_context(
            out,
            premium[
                [
                    "premium_context_timestamp",
                    "premium_index_close",
                    "premium_basis_bps",
                    "premium_basis_z_96",
                    "premium_pressure_bucket",
                ]
            ],
            tolerance=premium_tolerance,
        )
        out["premium_age_minutes"] = (
            out.index.to_series() - normalize_timestamp_series(out["premium_context_timestamp"])
        ) / pd.to_timedelta(1, unit="min")
        out["premium_available"] = out["premium_index_close"].notna() & out["premium_age_minutes"].le(
            premium_tolerance / pd.to_timedelta(1, unit="min")
        )
    else:
        warnings.append("MISSING_PREMIUM_INDEX")
        out = _add_missing_premium_columns(out)

    mark_price = contexts["mark_price"]
    if not mark_price.empty:
        out = _add_price_context(out, mark_price, prefix="mark_price", tolerance=price_kline_tolerance)
    else:
        warnings.append("MISSING_MARK_PRICE")
        out = _add_missing_price_columns(out, "mark_price")

    index_price = contexts["index_price"]
    if not index_price.empty:
        out = _add_price_context(out, index_price, prefix="index_price", tolerance=price_kline_tolerance)
    else:
        warnings.append("MISSING_INDEX_PRICE")
        out = _add_missing_price_columns(out, "index_price")

    out["mark_index_basis_bps"] = _safe_div(out["mark_price_close"] - out["index_price_close"], out["index_price_close"]) * 10_000.0
    out["mark_index_basis_z_96"] = _rolling_z(out["mark_index_basis_bps"], 96, 20)
    out["mark_index_basis_bucket"] = [
        _bucket_premium_basis(bps, z)
        for bps, z in zip(out["mark_index_basis_bps"], out["mark_index_basis_z_96"])
    ]

    ready = (
        out["funding_available"]
        & out["premium_available"]
        & out["mark_price_available"]
        & out["index_price_available"]
    )
    out["context_gap_flag"] = ~ready
    out["perp_pressure_gap_flag"] = ~ready
    out["futures_context_ready"] = ready
    out["perp_pressure_context_ready"] = ready
    out["futures_context_warning"] = "|".join(warnings) if warnings else "OK"
    return out


def build_futures_context_readiness_report(
    features: pd.DataFrame,
    *,
    min_ready_ratio: float = 0.95,
) -> dict[str, Any]:
    required_columns = list(FUTURES_CONTEXT_COLUMNS)
    missing = [col for col in required_columns if col not in features.columns]
    warm_start = min(200, max(0, len(features) // 2))
    warm = features.iloc[warm_start:]
    readiness_exclusions = {
        "futures_context_ready",
        "perp_pressure_context_ready",
        "futures_context_warning",
        "context_gap_flag",
        "perp_pressure_gap_flag",
        "funding_available",
        "premium_available",
        "mark_price_available",
        "index_price_available",
    }
    fully_null = [
        col
        for col in required_columns
        if col in features.columns
        and col not in readiness_exclusions
        and (warm.empty or not warm[col].notna().any())
    ]
    numeric_cols = [col for col in required_columns if col in features.columns and pd.api.types.is_numeric_dtype(features[col])]
    inf_values = int(np.isinf(features[numeric_cols].to_numpy(dtype=float)).sum()) if numeric_cols else 0
    warnings = sorted(set(features.get("futures_context_warning", pd.Series(dtype=object)).dropna().astype(str)))
    ready_ratio = (
        float(features["futures_context_ready"].mean())
        if "futures_context_ready" in features.columns and len(features)
        else 0.0
    )
    pressure_ready_ratio = (
        float(features["perp_pressure_context_ready"].mean())
        if "perp_pressure_context_ready" in features.columns and len(features)
        else 0.0
    )
    required_nulls = [
        col
        for col in ("funding_rate", "premium_index_close", "mark_price_close", "index_price_close", "mark_index_basis_bps")
        if col in fully_null
    ]
    status = "PASS" if not missing and inf_values == 0 and ready_ratio >= float(min_ready_ratio) and not required_nulls else "FAIL"
    return {
        "status": status,
        "rows": int(len(features)),
        "required_columns": len(required_columns),
        "missing_features": missing,
        "fully_null_after_warmup": fully_null,
        "infinite_values": inf_values,
        "ready_ratio": ready_ratio,
        "perp_pressure_ready_ratio": pressure_ready_ratio,
        "min_ready_ratio": float(min_ready_ratio),
        "required_context_nulls": required_nulls,
        "warnings": warnings,
    }
