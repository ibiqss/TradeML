# -*- coding: utf-8 -*-
"""Canonical historical OHLCV schema helpers.

This module is intentionally exchange-client free so offline research tooling can
read and normalize stored datasets without requiring CCXT or network packages.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


OUTPUT_COLUMNS = [
    "timestamp",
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

BASE_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "taker_buy_volume"]
CANONICAL_RAW_COLUMNS = ["quote_volume", "num_trades", "taker_buy_quote_volume"]


def normalize_timestamp_series(values: pd.Series | list[object] | None) -> pd.Series:
    """Parse exchange epochs and timestamp strings into UTC-naive datetimes.

    Historical files exist in both exchange epoch form and human-readable CSV
    form.  ``pd.to_datetime`` without a unit interprets numeric epochs as
    nanoseconds, so numeric values are classified by magnitude first.
    """

    if values is None:
        return pd.Series(dtype="datetime64[ns]")
    source = values.copy() if isinstance(values, pd.Series) else pd.Series(values)
    source = source.copy()
    result = pd.Series(pd.NaT, index=source.index, dtype="datetime64[ns, UTC]")
    numeric = pd.to_numeric(source, errors="coerce")
    numeric_mask = numeric.notna()
    abs_numeric = numeric.abs()
    for unit, lower, upper in (
        ("ns", 100_000_000_000_000_000, None),
        ("us", 100_000_000_000_000, 100_000_000_000_000_000),
        ("ms", 100_000_000_000, 100_000_000_000_000),
        ("s", 100_000_000, 100_000_000_000),
    ):
        mask = numeric_mask & abs_numeric.ge(lower)
        if upper is not None:
            mask &= abs_numeric.lt(upper)
        if mask.any():
            result.loc[mask] = pd.to_datetime(
                numeric.loc[mask], unit=unit, errors="coerce", utc=True
            )

    text_mask = source.notna() & ~numeric_mask
    if text_mask.any():
        try:
            result.loc[text_mask] = pd.to_datetime(
                source.loc[text_mask], errors="coerce", utc=True, format="mixed"
            )
        except TypeError:  # pragma: no cover - compatibility with older pandas
            result.loc[text_mask] = source.loc[text_mask].map(
                lambda value: pd.to_datetime(value, errors="coerce", utc=True)
            )
    return result.dt.tz_localize(None)


def deduplicate_conflicting_rows(
    df: pd.DataFrame,
    *,
    key_columns: list[str],
    value_columns: list[str],
    label: str,
    reject_conflicts: bool = True,
) -> pd.DataFrame:
    """Collapse identical overlap rows but reject conflicting observations."""

    duplicates = df[df.duplicated(subset=key_columns, keep=False)]
    if not duplicates.empty:
        conflicts = (
            duplicates.groupby(key_columns, dropna=False, sort=False)[value_columns]
            .nunique(dropna=False)
            .gt(1)
            .any(axis=1)
        )
        if conflicts.any() and reject_conflicts:
            examples = list(conflicts[conflicts].index[:3])
            raise ValueError(
                f"{label}: conflicting duplicate rows for {key_columns}: {examples}"
            )
    if not reject_conflicts:
        return df.copy()
    return df.drop_duplicates(subset=key_columns, keep="last")


def validate_frame(df: pd.DataFrame, timeframe: str | None = None) -> list[str]:
    """Validate a normalized historical frame before research/runtime use."""

    errors: list[str] = []
    missing = [col for col in OUTPUT_COLUMNS if col not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if df.empty:
        return ["dataset is empty"]
    timestamps = normalize_timestamp_series(df["timestamp"])
    if timestamps.isna().any():
        errors.append("timestamp contains NaT")
    if timestamps.duplicated().any():
        errors.append("duplicate timestamps remain after merge")

    numeric_cols = [col for col in OUTPUT_COLUMNS if col != "timestamp"]
    numeric = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        errors.append("numeric OHLCV columns contain NaN")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        errors.append("numeric OHLCV columns contain non-finite values")

    if ((numeric[["open", "high", "low", "close"]] <= 0).any().any()):
        errors.append("price columns contain non-positive values")
    high = numeric["high"]
    low = numeric["low"]
    if (
        (high < numeric[["open", "close"]].max(axis=1))
        | (low > numeric[["open", "close"]].min(axis=1))
        | (high < low)
    ).any():
        errors.append("OHLC high/low invariant violation")
    if (numeric["volume"] < 0).any():
        errors.append("negative volume detected")
    if (numeric["quote_volume"] < 0).any():
        errors.append("negative quote_volume detected")
    if (numeric["num_trades"] < 0).any():
        errors.append("negative num_trades detected")
    if (
        (numeric["taker_buy_volume"] < 0)
        | (numeric["taker_buy_volume"] > numeric["volume"])
    ).any():
        errors.append("taker_buy_volume outside [0, volume]")
    if (
        (numeric["taker_buy_quote_volume"] < 0)
        | (numeric["taker_buy_quote_volume"] > numeric["quote_volume"])
    ).any():
        errors.append("taker_buy_quote_volume outside [0, quote_volume]")
    if ((numeric["taker_sell_volume"] < 0) | (numeric["taker_sell_quote_volume"] < 0)).any():
        errors.append("derived taker sell volumes contain negative values")
    if ((numeric["taker_buy_ratio"] < 0) | (numeric["taker_buy_ratio"] > 1)).any():
        errors.append("taker_buy_ratio outside [0, 1]")
    if ((numeric["delta_ratio"] < -1) | (numeric["delta_ratio"] > 1)).any():
        errors.append("delta_ratio outside [-1, 1]")

    if timeframe is not None:
        timeframe_ms = {
            "1m": 60_000,
            "3m": 3 * 60_000,
            "5m": 5 * 60_000,
            "30m": 30 * 60_000,
            "1h": 60 * 60_000,
            "4h": 4 * 60 * 60_000,
        }.get(str(timeframe).strip().lower())
        if timeframe_ms is None:
            errors.append(f"unsupported timeframe: {timeframe}")
        else:
            expected_delta = pd.to_timedelta(timeframe_ms, unit="ms")
            diffs = timestamps.sort_values().diff().dropna()
            bad_intervals = int((diffs != expected_delta).sum())
            if bad_intervals:
                errors.append(
                    f"timestamp continuity has {bad_intervals} non-{timeframe} intervals"
                )
    return errors


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return (numerator / denominator.where(denominator != 0)).fillna(0.0)


def enrich_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in OUTPUT_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA

    out["taker_sell_volume"] = out["volume"] - out["taker_buy_volume"]
    out["taker_sell_quote_volume"] = out["quote_volume"] - out["taker_buy_quote_volume"]
    out["taker_buy_ratio"] = _safe_div(out["taker_buy_volume"], out["volume"])
    out["delta_volume"] = out["taker_buy_volume"] - out["taker_sell_volume"]
    out["delta_ratio"] = _safe_div(out["delta_volume"], out["volume"])
    return out


def normalize_frame(df: pd.DataFrame, *, strict: bool = True) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    out = df.copy()
    if "timestamp" not in out.columns:
        if strict:
            raise ValueError("dataset missing timestamp column")
        out["timestamp"] = pd.NaT
    # Stored candle opens use one canonical representation: UTC without a
    # timezone marker.
    out["timestamp"] = normalize_timestamp_series(out["timestamp"])
    required = ["open", "high", "low", "close", "volume", "taker_buy_volume"]
    for col in required:
        if col not in out.columns:
            if strict:
                raise ValueError(f"dataset missing {col} column")
            out[col] = pd.NA

    for col in [c for c in OUTPUT_COLUMNS if c != "timestamp"]:
        if col not in out.columns:
            out[col] = pd.NA
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = enrich_frame(out)
    out = out[OUTPUT_COLUMNS]
    if strict:
        # Runtime/research callers must never recover from malformed source
        # rows by silently deleting them.  In particular, dropping a bad
        # candle before duplicate detection can make a conflicting source
        # appear clean and can move the effective dataset boundary.
        invalid_required = {
            col: int(out[col].isna().sum())
            for col in BASE_COLUMNS
            if int(out[col].isna().sum()) > 0
        }
        if invalid_required:
            raise ValueError(
                f"historical candles: invalid required fields: {invalid_required}"
            )
    out = deduplicate_conflicting_rows(
        out,
        key_columns=["timestamp"],
        value_columns=[col for col in OUTPUT_COLUMNS if col != "timestamp"],
        label="historical candles",
        reject_conflicts=strict,
    )
    return out.sort_values("timestamp").reset_index(drop=True)


# Backward-compatible aliases for existing imports/tests.
_enrich_frame = enrich_frame
_normalize_frame = normalize_frame
