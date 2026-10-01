# -*- coding: utf-8 -*-
"""Historical futures-context storage helpers.

Futures context is stored outside canonical OHLCV data. V1 active context is
limited to long-history Binance futures data that can be rebuilt over a useful
research window: funding, premium index, mark price, and index price.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from data.historical_schema import (
    deduplicate_conflicting_rows,
    normalize_timestamp_series,
)


FUNDING_COLUMNS = ["timestamp", "symbol", "funding_rate", "mark_price"]
PREMIUM_INDEX_COLUMNS = [
    "timestamp",
    "symbol",
    "premium_index_open",
    "premium_index_high",
    "premium_index_low",
    "premium_index_close",
]
PRICE_KLINE_COLUMNS = ["timestamp", "symbol", "open", "high", "low", "close"]
FUTURES_CONTEXT_DIR = Path("data/futures_context")
PRICE_KLINE_CONTEXTS = {"mark_price", "index_price"}
LONG_HISTORY_CONTEXTS = ("funding", "premium_index", "mark_price", "index_price")


def normalize_context_name(context: str) -> str:
    raw = str(context).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "premium": "premium_index",
        "premiumindex": "premium_index",
        "mark": "mark_price",
        "mark_price_kline": "mark_price",
        "markprice": "mark_price",
        "index": "index_price",
        "index_price_kline": "index_price",
        "indexprice": "index_price",
    }
    return aliases.get(raw, raw)


def context_columns(context: str) -> list[str]:
    context_name = normalize_context_name(context)
    if context_name == "funding":
        return FUNDING_COLUMNS
    if context_name == "premium_index":
        return PREMIUM_INDEX_COLUMNS
    if context_name in PRICE_KLINE_CONTEXTS:
        return PRICE_KLINE_COLUMNS
    raise ValueError(f"unsupported futures context: {context}")


def normalize_symbol(symbol: str) -> str:
    raw = str(symbol).strip().upper().replace("/", "").replace("-", "").replace(":", "")
    while raw.endswith("USDTUSDT"):
        raw = raw[:-4]
    if raw.endswith("USDT"):
        base = raw[:-4]
    else:
        base = raw
    if not base or not base.isalnum():
        raise ValueError(f"invalid symbol: {symbol!r}")
    return f"{base}USDT"


def _normalize_stored_symbols(values: pd.Series) -> pd.Series:
    def _normalize(value: object) -> object:
        if pd.isna(value):
            return pd.NA
        try:
            return normalize_symbol(str(value))
        except (TypeError, ValueError):
            return pd.NA

    return values.map(_normalize).astype("string")


def _validate_expected_symbol(
    values: pd.Series,
    *,
    expected_symbol: str | None,
    label: str,
) -> None:
    if expected_symbol is None:
        return
    expected = normalize_symbol(expected_symbol)
    actual = values.dropna().astype(str)
    if actual.empty or set(actual) != {expected}:
        raise ValueError(
            f"{label}: symbol mismatch; expected {expected}, got {sorted(set(actual))}"
        )


def context_output_path(
    symbol: str,
    context: str,
    *,
    timeframe: str = "1h",
    file_format: str = "parquet",
    context_dir: str | Path = FUTURES_CONTEXT_DIR,
) -> Path:
    symbol_key = normalize_symbol(symbol)
    context_name = normalize_context_name(context)
    suffix = "csv" if file_format == "csv" else "parquet"
    if context_name == "funding":
        stem = f"{symbol_key}_funding"
    elif context_name == "premium_index":
        stem = f"{symbol_key}_premium_index_{timeframe}"
    elif context_name == "mark_price":
        stem = f"{symbol_key}_mark_price_{timeframe}"
    elif context_name == "index_price":
        stem = f"{symbol_key}_index_price_{timeframe}"
    else:
        raise ValueError(f"unsupported futures context: {context}")
    return Path(context_dir) / f"{stem}.{suffix}"


def context_file_candidates(
    symbol: str,
    context: str,
    *,
    timeframe: str = "1h",
    context_dir: str | Path = FUTURES_CONTEXT_DIR,
) -> list[Path]:
    return [
        context_output_path(symbol, context, timeframe=timeframe, file_format="parquet", context_dir=context_dir),
        context_output_path(symbol, context, timeframe=timeframe, file_format="csv", context_dir=context_dir),
    ]


def normalize_funding_response(rows: list[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    if rows is None or len(rows) == 0:
        return pd.DataFrame(columns=FUNDING_COLUMNS)
    raw = pd.DataFrame(rows).copy()
    required = {"symbol", "fundingRate", "fundingTime"}
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"funding response missing fields: {missing}")
    out = pd.DataFrame()
    timestamp_values = raw["fundingTime"] if "fundingTime" in raw else pd.Series(pd.NA, index=raw.index)
    symbol_values = raw["symbol"] if "symbol" in raw else pd.Series(pd.NA, index=raw.index)
    out["timestamp"] = normalize_timestamp_series(timestamp_values)
    out["symbol"] = _normalize_stored_symbols(symbol_values)
    out["funding_rate"] = pd.to_numeric(
        raw.get("fundingRate", pd.Series(pd.NA, index=raw.index)), errors="coerce"
    )
    out["mark_price"] = pd.to_numeric(
        raw.get("markPrice", pd.Series(pd.NA, index=raw.index)), errors="coerce"
    )
    if out[["timestamp", "symbol", "funding_rate"]].isna().any().any():
        raise ValueError("funding response contains invalid required fields")
    out = deduplicate_conflicting_rows(
        out,
        key_columns=["timestamp", "symbol"],
        value_columns=["funding_rate", "mark_price"],
        label="funding context",
    )
    return out[FUNDING_COLUMNS].sort_values("timestamp").reset_index(drop=True)


def normalize_premium_index_response(rows: list[Any] | pd.DataFrame, *, symbol: str = "") -> pd.DataFrame:
    if rows is None or len(rows) == 0:
        return pd.DataFrame(columns=PREMIUM_INDEX_COLUMNS)
    raw = pd.DataFrame(rows).copy()
    if raw.shape[1] < 5:
        raise ValueError("premium index response rows must contain at least 5 columns")
    out = pd.DataFrame()
    out["timestamp"] = normalize_timestamp_series(raw.iloc[:, 0])
    out["symbol"] = normalize_symbol(symbol) if symbol else pd.NA
    out["premium_index_open"] = pd.to_numeric(raw.iloc[:, 1], errors="coerce")
    out["premium_index_high"] = pd.to_numeric(raw.iloc[:, 2], errors="coerce")
    out["premium_index_low"] = pd.to_numeric(raw.iloc[:, 3], errors="coerce")
    out["premium_index_close"] = pd.to_numeric(raw.iloc[:, 4], errors="coerce")
    required_values = [
        "timestamp",
        "symbol",
        "premium_index_open",
        "premium_index_high",
        "premium_index_low",
        "premium_index_close",
    ]
    if out[required_values].isna().any().any():
        raise ValueError("premium index response contains invalid fields")
    out = deduplicate_conflicting_rows(
        out,
        key_columns=["timestamp", "symbol"],
        value_columns=[
            "premium_index_open",
            "premium_index_high",
            "premium_index_low",
            "premium_index_close",
        ],
        label="premium index context",
    )
    return out[PREMIUM_INDEX_COLUMNS].sort_values("timestamp").reset_index(drop=True)


def normalize_price_kline_response(rows: list[Any] | pd.DataFrame, *, symbol: str = "") -> pd.DataFrame:
    if rows is None or len(rows) == 0:
        return pd.DataFrame(columns=PRICE_KLINE_COLUMNS)
    raw = pd.DataFrame(rows).copy()
    if raw.shape[1] < 5:
        raise ValueError("price kline response rows must contain at least 5 columns")
    out = pd.DataFrame()
    out["timestamp"] = normalize_timestamp_series(raw.iloc[:, 0])
    out["symbol"] = normalize_symbol(symbol) if symbol else pd.NA
    out["open"] = pd.to_numeric(raw.iloc[:, 1], errors="coerce")
    out["high"] = pd.to_numeric(raw.iloc[:, 2], errors="coerce")
    out["low"] = pd.to_numeric(raw.iloc[:, 3], errors="coerce")
    out["close"] = pd.to_numeric(raw.iloc[:, 4], errors="coerce")
    required_values = ["timestamp", "symbol", "open", "high", "low", "close"]
    if out[required_values].isna().any().any():
        raise ValueError("price kline response contains invalid fields")
    out = deduplicate_conflicting_rows(
        out,
        key_columns=["timestamp", "symbol"],
        value_columns=["open", "high", "low", "close"],
        label="price kline context",
    )
    return out[PRICE_KLINE_COLUMNS].sort_values("timestamp").reset_index(drop=True)


def read_context_table(
    path: Path,
    context: str,
    *,
    strict: bool = True,
) -> pd.DataFrame:
    context_name = normalize_context_name(context)
    if not path.exists():
        return pd.DataFrame(columns=context_columns(context_name))
    if path.suffix.lower() == ".parquet":
        try:
            df = pd.read_parquet(path)
        except ImportError:
            csv_fallback = path.with_suffix(".csv")
            if not csv_fallback.exists():
                raise
            df = pd.read_csv(csv_fallback)
    else:
        df = pd.read_csv(path)

    out = df.copy()
    columns = context_columns(context_name)
    for col in columns:
        if col not in out.columns:
            out[col] = pd.NA
    out["timestamp"] = normalize_timestamp_series(out["timestamp"])
    out["symbol"] = _normalize_stored_symbols(out["symbol"])
    for col in [item for item in columns if item not in {"timestamp", "symbol"}]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    required_value = {
        "funding": "funding_rate",
        "premium_index": "premium_index_close",
        "mark_price": "close",
        "index_price": "close",
    }[context_name]
    # Keep malformed rows in non-strict mode so audit callers can report them.
    # Strict runtime callers validate the returned frame and fail closed.
    return deduplicate_conflicting_rows(
        out[columns],
        key_columns=["timestamp", "symbol"],
        value_columns=[col for col in columns if col not in {"timestamp", "symbol"}],
        label=f"{context_name} context",
        reject_conflicts=strict,
    ).sort_values("timestamp").reset_index(drop=True)


def resolve_context_path(
    symbol: str,
    context: str,
    *,
    timeframe: str = "1h",
    context_dir: str | Path = FUTURES_CONTEXT_DIR,
) -> Path:
    for path in context_file_candidates(symbol, context, timeframe=timeframe, context_dir=context_dir):
        if path.exists():
            return path
    tried = ", ".join(str(path) for path in context_file_candidates(symbol, context, timeframe=timeframe, context_dir=context_dir))
    raise FileNotFoundError(f"futures context data not found; tried: {tried}")


def load_futures_context(
    symbol: str,
    context: str,
    *,
    timeframe: str = "1h",
    context_dir: str | Path = FUTURES_CONTEXT_DIR,
    index: bool = True,
) -> pd.DataFrame:
    context_name = normalize_context_name(context)
    path = resolve_context_path(symbol, context_name, timeframe=timeframe, context_dir=context_dir)
    normalized = read_context_table(path, context_name, strict=True)
    errors = validate_context_frame(
        normalized,
        context_name,
        expected_symbol=symbol,
    )
    if errors:
        raise ValueError(f"invalid futures context {path}: {errors}")
    if index:
        return normalized.set_index("timestamp").sort_index()
    return normalized.copy()


def merge_context_frames(
    existing: pd.DataFrame,
    fetched: pd.DataFrame,
    context: str,
    *,
    expected_symbol: str | None = None,
) -> pd.DataFrame:
    context_name = normalize_context_name(context)
    columns = context_columns(context_name)
    non_empty = [frame for frame in (existing, fetched) if frame is not None and not frame.empty]
    if not non_empty:
        return pd.DataFrame(columns=columns)
    merged = pd.concat(non_empty, ignore_index=True)
    for col in columns:
        if col not in merged.columns:
            merged[col] = pd.NA
    merged["timestamp"] = normalize_timestamp_series(merged["timestamp"])
    merged["symbol"] = _normalize_stored_symbols(merged["symbol"])
    _validate_expected_symbol(merged["symbol"], expected_symbol=expected_symbol, label=f"{context_name} context")
    # Keep malformed rows until the caller validates the complete candidate.
    # Dropping an invalid existing row here could make an update look clean
    # and would allow the writer to replace a corrupt file with a partial one.
    for col in [c for c in columns if c not in {"timestamp", "symbol"}]:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    return deduplicate_conflicting_rows(
        merged[columns],
        key_columns=["timestamp", "symbol"],
        value_columns=[col for col in columns if col not in {"timestamp", "symbol"}],
        label=f"{context_name} context",
    ).sort_values("timestamp").reset_index(drop=True)


def validate_context_frame(
    df: pd.DataFrame,
    context: str,
    *,
    expected_symbol: str | None = None,
) -> list[str]:
    errors: list[str] = []
    context_name = normalize_context_name(context)
    columns = context_columns(context_name)
    missing = [col for col in columns if col not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if df.empty:
        return ["dataset is empty"]
    timestamps = normalize_timestamp_series(df["timestamp"])
    if timestamps.isna().any():
        errors.append("timestamp contains NaT")
    symbols = _normalize_stored_symbols(df["symbol"])
    if symbols.isna().any():
        errors.append("symbol contains missing or invalid values")
    try:
        _validate_expected_symbol(
            symbols,
            expected_symbol=expected_symbol,
            label=f"{context_name} context",
        )
    except ValueError as exc:
        errors.append(str(exc))
    if pd.DataFrame({"timestamp": timestamps, "symbol": symbols}).duplicated().any():
        errors.append("duplicate timestamp/symbol rows")
    if context_name == "funding":
        funding_values = pd.to_numeric(df["funding_rate"], errors="coerce")
        if funding_values.isna().any():
            errors.append("funding_rate contains NaN")
        if np.isinf(funding_values.to_numpy(dtype=float)).any():
            errors.append("funding_rate contains non-finite values")
    elif context_name == "premium_index":
        price_cols = ["premium_index_open", "premium_index_high", "premium_index_low", "premium_index_close"]
        prices = df[price_cols].apply(pd.to_numeric, errors="coerce")
        if prices.isna().any().any():
            errors.append("premium_index OHLC contains NaN")
        if np.isinf(prices.to_numpy(dtype=float)).any():
            errors.append("premium_index OHLC contains non-finite values")
        if (prices <= -1).any().any():
            errors.append("premium_index OHLC contains invalid values")
        if (
            (prices["premium_index_high"] < prices[["premium_index_open", "premium_index_close"]].max(axis=1))
            | (prices["premium_index_low"] > prices[["premium_index_open", "premium_index_close"]].min(axis=1))
        ).any():
            errors.append("premium_index OHLC invariant violation")
    elif context_name in PRICE_KLINE_CONTEXTS:
        prices = df[["open", "high", "low", "close"]].apply(pd.to_numeric, errors="coerce")
        if prices.isna().any().any():
            errors.append("OHLC contains NaN")
        if np.isinf(prices.to_numpy(dtype=float)).any():
            errors.append("OHLC contains non-finite values")
        if (prices <= 0).any().any():
            errors.append("OHLC contains non-positive values")
        if (
            (prices["high"] < prices[["open", "close"]].max(axis=1))
            | (prices["low"] > prices[["open", "close"]].min(axis=1))
            | (prices["high"] < prices["low"])
        ).any():
            errors.append("OHLC invariant violation")
    return errors


def atomic_write_context(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        if path.suffix.lower() == ".csv":
            df.to_csv(tmp, index=False)
        else:
            df.to_parquet(tmp, index=False)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def coverage_report(df: pd.DataFrame, context: str) -> dict[str, Any]:
    context_name = normalize_context_name(context)
    context_columns(context_name)
    if df.empty:
        return {
            "context": context_name,
            "rows": 0,
            "coverage_days": 0.0,
            "warning": "EMPTY_CONTEXT",
            "latest_1_month_only": False,
        }
    ts = normalize_timestamp_series(df["timestamp"]).dropna()
    coverage_days = float((ts.max() - ts.min()) / pd.to_timedelta(1, unit="D")) if len(ts) > 1 else 0.0
    return {
        "context": context_name,
        "rows": int(len(df)),
        "start": ts.min().isoformat() if len(ts) else None,
        "end": ts.max().isoformat() if len(ts) else None,
        "coverage_days": coverage_days,
        "warning": None,
        "latest_1_month_only": False,
    }
