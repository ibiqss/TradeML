# -*- coding: utf-8 -*-
"""Market microstructure storage helpers for historical aggTrades."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data.historical_schema import (
    deduplicate_conflicting_rows,
    normalize_timestamp_series,
)


MICROSTRUCTURE_DIR = Path("data/microstructure")
AGGTRADE_COLUMNS = [
    "timestamp",
    "symbol",
    "agg_trade_count",
    "agg_trade_volume",
    "agg_trade_quote_volume",
    "agg_taker_buy_volume",
    "agg_taker_buy_quote_volume",
    "agg_taker_sell_volume",
    "agg_taker_sell_quote_volume",
    "agg_delta_volume",
    "agg_delta_quote_volume",
    "agg_delta_ratio",
    "agg_large_trade_count_10k",
    "agg_large_buy_quote_10k",
    "agg_large_sell_quote_10k",
    "agg_large_delta_quote_10k",
    "agg_large_trade_count_50k",
    "agg_large_buy_quote_50k",
    "agg_large_sell_quote_50k",
    "agg_large_delta_quote_50k",
    "agg_max_trade_quote",
    "agg_avg_trade_quote",
    "agg_buyer_maker_trade_ratio",
]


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


def _normalize_input_symbols(values: pd.Series) -> pd.Series:
    def _normalize(value: object) -> str:
        if pd.isna(value):
            raise ValueError("symbol is missing")
        return normalize_symbol(str(value))

    return values.map(_normalize)


def _assert_expected_symbol(values: pd.Series, *, expected: str, label: str) -> None:
    actual = _normalize_input_symbols(values)
    if set(actual) != {expected}:
        raise ValueError(
            f"{label}: symbol mismatch; expected {expected}, got {sorted(set(actual))}"
        )


def aggtrade_output_path(
    symbol: str,
    *,
    timeframe: str = "1h",
    context_dir: str | Path = MICROSTRUCTURE_DIR,
) -> Path:
    return Path(context_dir) / f"{normalize_symbol(symbol)}_aggtrades_{timeframe}.parquet"


def aggtrade_partition_path(
    symbol: str,
    date: str | pd.Timestamp,
    *,
    timeframe: str = "1h",
    context_dir: str | Path = MICROSTRUCTURE_DIR,
) -> Path:
    ts = pd.Timestamp(date).strftime("%Y-%m-%d")
    symbol_key = normalize_symbol(symbol)
    return Path(context_dir) / f"daily_aggtrades_{timeframe}" / symbol_key / f"{symbol_key}_aggtrades_{timeframe}_{ts}.parquet"


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    out = num.astype(float) / den.astype(float).replace(0.0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _read_aggtrade_zip(zip_bytes: bytes) -> pd.DataFrame:
    with ZipFile(BytesIO(zip_bytes)) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            return pd.DataFrame()
        with archive.open(csv_names[0]) as handle:
            raw = pd.read_csv(handle, header=None, low_memory=False)
    if raw.empty:
        return raw
    # Binance daily archives are not fully uniform: some include a CSV header
    # while older files do not.  Never interpret that header as a trade.
    first = {str(value).strip().lower() for value in raw.iloc[0].tolist()}
    if first.intersection({"agg_trade_id", "transact_time", "is_buyer_maker"}):
        raw = raw.iloc[1:].reset_index(drop=True)
    base_columns = [
        "agg_trade_id",
        "price",
        "quantity",
        "first_trade_id",
        "last_trade_id",
        "transact_time",
        "is_buyer_maker",
    ]
    columns = base_columns + (["is_best_match"] if raw.shape[1] >= 8 else [])
    if raw.shape[1] > len(columns):
        columns.extend(f"extra_{idx}" for idx in range(raw.shape[1] - len(columns)))
    raw.columns = columns[: raw.shape[1]]
    return raw


def _epoch_to_timestamp(values: pd.Series) -> pd.Series:
    """Backward-compatible alias for the shared epoch/timestamp parser."""
    return normalize_timestamp_series(values)


def _all_epoch_milliseconds(values: pd.Series) -> bool:
    """True when every value is an int64 epoch in normalize_timestamp_series' millisecond band."""
    if not pd.api.types.is_integer_dtype(values.dtype) or values.empty or values.isna().any():
        return False
    magnitude = np.abs(values.to_numpy(dtype=np.int64))
    return bool(((magnitude >= 100_000_000_000) & (magnitude < 100_000_000_000_000)).all())


def normalize_aggtrade_frame(
    rows: pd.DataFrame,
    *,
    symbol: str,
    strict: bool = True,
) -> pd.DataFrame:
    if rows is None or rows.empty:
        return pd.DataFrame(
            columns=["timestamp", "symbol", "price", "quantity", "quote_qty", "is_buyer_maker"]
        )
    raw = rows.copy()
    aliases = {
        "a": "agg_trade_id",
        "p": "price",
        "q": "quantity",
        "f": "first_trade_id",
        "l": "last_trade_id",
        "T": "transact_time",
        "m": "is_buyer_maker",
    }
    raw = raw.rename(columns={col: aliases.get(str(col), str(col)) for col in raw.columns})
    out = pd.DataFrame()
    expected_symbol = normalize_symbol(symbol)
    if "symbol" in raw.columns:
        _assert_expected_symbol(raw["symbol"], expected=expected_symbol, label="aggtrade input")
    timestamp_values = raw["transact_time"] if "transact_time" in raw else pd.Series(pd.NA, index=raw.index)
    if _all_epoch_milliseconds(timestamp_values):
        # Same values as normalize_timestamp_series for an all-millisecond int column, one vectorised call.
        out["timestamp"] = pd.to_datetime(timestamp_values, unit="ms", utc=True).dt.tz_localize(None)
    else:
        out["timestamp"] = normalize_timestamp_series(timestamp_values)
    out["symbol"] = expected_symbol
    out["price"] = pd.to_numeric(raw.get("price"), errors="coerce")
    out["quantity"] = pd.to_numeric(raw.get("quantity"), errors="coerce")
    buyer_maker = raw.get("is_buyer_maker")
    if buyer_maker is None:
        out["is_buyer_maker"] = pd.NA
    elif buyer_maker.dtype == bool:
        # Already parsed as booleans: identical to the string mapping below without per-row str ops.
        out["is_buyer_maker"] = buyer_maker.to_numpy(copy=True)
    else:
        out["is_buyer_maker"] = (
            buyer_maker.astype(str)
            .str.strip()
            .str.lower()
            .map({"true": True, "false": False, "1": True, "0": False})
        )
    out["quote_qty"] = out["price"] * out["quantity"]
    required = ["timestamp", "price", "quantity", "quote_qty", "is_buyer_maker"]
    invalid = out[required].isna().any(axis=1)
    numeric_required = ["price", "quantity", "quote_qty"]
    invalid |= ~np.isfinite(out[numeric_required].to_numpy(dtype=float)).all(axis=1)
    if invalid.any() and strict:
        raise ValueError(f"aggtrade raw rows contain invalid fields: {int(invalid.sum())}")
    out = out.loc[~invalid]
    return out.sort_values("timestamp").reset_index(drop=True)


def aggregate_aggtrades(rows: pd.DataFrame, *, symbol: str, timeframe: str = "1h") -> pd.DataFrame:
    trades = normalize_aggtrade_frame(rows, symbol=symbol)
    if trades.empty:
        return pd.DataFrame(columns=AGGTRADE_COLUMNS)

    # Pandas 3 removed the ambiguous ``m`` offset alias (it now means month
    # end in some contexts).  Keep the public storage/API name ``5m`` while
    # normalizing it to the unambiguous ``5min`` offset for flooring.
    floor_frequency = {"5m": "5min", "1m": "1min"}.get(
        str(timeframe).strip().lower(), str(timeframe).strip().lower()
    )
    trades["bar_timestamp"] = trades["timestamp"].dt.floor(floor_frequency)
    trades["is_taker_buy"] = ~trades["is_buyer_maker"].astype(bool)
    trades["buy_volume"] = np.where(trades["is_taker_buy"], trades["quantity"], 0.0)
    trades["sell_volume"] = np.where(trades["is_taker_buy"], 0.0, trades["quantity"])
    trades["buy_quote"] = np.where(trades["is_taker_buy"], trades["quote_qty"], 0.0)
    trades["sell_quote"] = np.where(trades["is_taker_buy"], 0.0, trades["quote_qty"])
    trades["large_10k"] = trades["quote_qty"].ge(10_000.0)
    trades["large_50k"] = trades["quote_qty"].ge(50_000.0)
    trades["large_buy_10k"] = np.where(trades["large_10k"] & trades["is_taker_buy"], trades["quote_qty"], 0.0)
    trades["large_sell_10k"] = np.where(trades["large_10k"] & ~trades["is_taker_buy"], trades["quote_qty"], 0.0)
    trades["large_buy_50k"] = np.where(trades["large_50k"] & trades["is_taker_buy"], trades["quote_qty"], 0.0)
    trades["large_sell_50k"] = np.where(trades["large_50k"] & ~trades["is_taker_buy"], trades["quote_qty"], 0.0)

    grouped = trades.groupby("bar_timestamp", sort=True)
    out = pd.DataFrame(index=grouped.size().index)
    out["timestamp"] = out.index
    out["symbol"] = normalize_symbol(symbol)
    out["agg_trade_count"] = grouped.size().astype(int)
    out["agg_trade_volume"] = grouped["quantity"].sum()
    out["agg_trade_quote_volume"] = grouped["quote_qty"].sum()
    out["agg_taker_buy_volume"] = grouped["buy_volume"].sum()
    out["agg_taker_buy_quote_volume"] = grouped["buy_quote"].sum()
    out["agg_taker_sell_volume"] = grouped["sell_volume"].sum()
    out["agg_taker_sell_quote_volume"] = grouped["sell_quote"].sum()
    out["agg_delta_volume"] = out["agg_taker_buy_volume"] - out["agg_taker_sell_volume"]
    out["agg_delta_quote_volume"] = out["agg_taker_buy_quote_volume"] - out["agg_taker_sell_quote_volume"]
    out["agg_delta_ratio"] = _safe_div(out["agg_delta_quote_volume"], out["agg_trade_quote_volume"]).clip(-1.0, 1.0)
    out["agg_large_trade_count_10k"] = grouped["large_10k"].sum().astype(int)
    out["agg_large_buy_quote_10k"] = grouped["large_buy_10k"].sum()
    out["agg_large_sell_quote_10k"] = grouped["large_sell_10k"].sum()
    out["agg_large_delta_quote_10k"] = out["agg_large_buy_quote_10k"] - out["agg_large_sell_quote_10k"]
    out["agg_large_trade_count_50k"] = grouped["large_50k"].sum().astype(int)
    out["agg_large_buy_quote_50k"] = grouped["large_buy_50k"].sum()
    out["agg_large_sell_quote_50k"] = grouped["large_sell_50k"].sum()
    out["agg_large_delta_quote_50k"] = out["agg_large_buy_quote_50k"] - out["agg_large_sell_quote_50k"]
    out["agg_max_trade_quote"] = grouped["quote_qty"].max()
    out["agg_avg_trade_quote"] = grouped["quote_qty"].mean()
    out["agg_buyer_maker_trade_ratio"] = grouped["is_buyer_maker"].mean()
    return out.reset_index(drop=True)[AGGTRADE_COLUMNS]


def aggregate_aggtrade_zip(zip_bytes: bytes, *, symbol: str, timeframe: str = "1h") -> pd.DataFrame:
    return aggregate_aggtrades(_read_aggtrade_zip(zip_bytes), symbol=symbol, timeframe=timeframe)


def aggregate_aggtrades_1h(rows: pd.DataFrame, *, symbol: str) -> pd.DataFrame:
    return aggregate_aggtrades(rows, symbol=symbol, timeframe="1h")


def aggregate_aggtrade_zip_1h(zip_bytes: bytes, *, symbol: str) -> pd.DataFrame:
    return aggregate_aggtrade_zip(zip_bytes, symbol=symbol, timeframe="1h")


def resample_aggtrade_bars(
    bars: pd.DataFrame,
    *,
    symbol: str,
    timeframe: str = "1h",
) -> pd.DataFrame:
    """Roll compact aggTrade bars into a wider timeframe without raw trades.

    Additive fields are summed, maxima remain maxima, and averages/ratios are
    weighted by the underlying aggregate-trade count.  This keeps a 5m -> 1h
    rebuild equivalent to aggregating the same raw daily archive directly.
    """
    source = merge_aggtrade_frames(bars, symbol=symbol)
    if source.empty:
        return pd.DataFrame(columns=AGGTRADE_COLUMNS)

    frequency = {"5m": "5min", "1m": "1min"}.get(
        str(timeframe).strip().lower(), str(timeframe).strip().lower()
    )
    source["bar_timestamp"] = pd.to_datetime(
        source["timestamp"], errors="coerce"
    ).dt.floor(frequency)
    source = source.dropna(subset=["bar_timestamp"])
    grouped = source.groupby("bar_timestamp", sort=True)

    additive = [
        "agg_trade_count",
        "agg_trade_volume",
        "agg_trade_quote_volume",
        "agg_taker_buy_volume",
        "agg_taker_buy_quote_volume",
        "agg_taker_sell_volume",
        "agg_taker_sell_quote_volume",
        "agg_large_trade_count_10k",
        "agg_large_buy_quote_10k",
        "agg_large_sell_quote_10k",
        "agg_large_trade_count_50k",
        "agg_large_buy_quote_50k",
        "agg_large_sell_quote_50k",
    ]
    out = grouped[additive].sum().reset_index().rename(
        columns={"bar_timestamp": "timestamp"}
    )
    out["symbol"] = normalize_symbol(symbol)
    out["agg_delta_volume"] = (
        out["agg_taker_buy_volume"] - out["agg_taker_sell_volume"]
    )
    out["agg_delta_quote_volume"] = (
        out["agg_taker_buy_quote_volume"] - out["agg_taker_sell_quote_volume"]
    )
    out["agg_delta_ratio"] = _safe_div(
        out["agg_delta_quote_volume"], out["agg_trade_quote_volume"]
    ).clip(-1.0, 1.0)
    out["agg_large_delta_quote_10k"] = (
        out["agg_large_buy_quote_10k"] - out["agg_large_sell_quote_10k"]
    )
    out["agg_large_delta_quote_50k"] = (
        out["agg_large_buy_quote_50k"] - out["agg_large_sell_quote_50k"]
    )
    out["agg_max_trade_quote"] = grouped["agg_max_trade_quote"].max().to_numpy()

    trade_count = pd.to_numeric(source["agg_trade_count"], errors="coerce").fillna(0.0)
    source["_avg_quote_weighted"] = source["agg_avg_trade_quote"] * trade_count
    source["_maker_ratio_weighted"] = (
        source["agg_buyer_maker_trade_ratio"] * trade_count
    )
    weighted = source.groupby("bar_timestamp", sort=True)[
        ["_avg_quote_weighted", "_maker_ratio_weighted"]
    ].sum()
    out["agg_avg_trade_quote"] = _safe_div(
        weighted["_avg_quote_weighted"].reset_index(drop=True),
        out["agg_trade_count"],
    )
    out["agg_buyer_maker_trade_ratio"] = _safe_div(
        weighted["_maker_ratio_weighted"].reset_index(drop=True),
        out["agg_trade_count"],
    ).clip(0.0, 1.0)
    return merge_aggtrade_frames(out, symbol=symbol)


def merge_aggtrade_frames(
    frames: list[pd.DataFrame] | pd.DataFrame,
    *,
    symbol: str,
    strict: bool = True,
) -> pd.DataFrame:
    if isinstance(frames, pd.DataFrame):
        merged = frames.copy()
    else:
        non_empty = [frame for frame in frames if frame is not None and not frame.empty]
        if not non_empty:
            return pd.DataFrame(columns=AGGTRADE_COLUMNS)
        merged = pd.concat(non_empty, ignore_index=True)
    expected_symbol = normalize_symbol(symbol)
    missing = [col for col in AGGTRADE_COLUMNS if col not in merged.columns]
    if missing:
        if strict:
            raise ValueError(f"aggtrade input missing columns: {missing}")
        for col in missing:
            merged[col] = pd.NA
    if strict:
        _assert_expected_symbol(merged["symbol"], expected=expected_symbol, label="aggtrade input")
    else:
        try:
            merged["symbol"] = _normalize_input_symbols(merged["symbol"])
        except ValueError:
            merged["symbol"] = merged["symbol"].astype("string")
    merged["timestamp"] = normalize_timestamp_series(merged["timestamp"])
    if strict:
        merged["symbol"] = expected_symbol
    merged = deduplicate_conflicting_rows(
        merged,
        key_columns=["timestamp", "symbol"],
        value_columns=[col for col in AGGTRADE_COLUMNS if col not in {"timestamp", "symbol"}],
        label="aggtrade bars",
        reject_conflicts=strict,
    )
    numeric_cols = [col for col in AGGTRADE_COLUMNS if col not in {"timestamp", "symbol"}]
    for col in numeric_cols:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    result = merged[AGGTRADE_COLUMNS].sort_values("timestamp").reset_index(drop=True)
    errors = validate_aggtrade_frame(result, expected_symbol=expected_symbol)
    if errors and strict:
        raise ValueError(f"invalid aggtrade bars: {errors}")
    return result


def read_aggtrade_table(
    path: str | Path,
    *,
    symbol: str = "SOL",
    strict: bool = True,
) -> pd.DataFrame:
    item = Path(path)
    if not item.exists():
        return pd.DataFrame(columns=AGGTRADE_COLUMNS)
    df = pd.read_parquet(item) if item.suffix.lower() == ".parquet" else pd.read_csv(item)
    return merge_aggtrade_frames(df, symbol=symbol, strict=strict)


def validate_aggtrade_frame(
    df: pd.DataFrame,
    *,
    expected_symbol: str | None = None,
) -> list[str]:
    errors: list[str] = []
    missing = [col for col in AGGTRADE_COLUMNS if col not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if df.empty:
        return ["dataset is empty"]
    ts = normalize_timestamp_series(df["timestamp"])
    if ts.isna().any():
        errors.append("timestamp contains NaT")
    symbols = df["symbol"].astype("string")
    if pd.DataFrame({"timestamp": ts, "symbol": symbols}).duplicated().any():
        errors.append("duplicate timestamp/symbol rows")
    if symbols.isna().any() or symbols.str.strip().eq("").any():
        errors.append("symbol contains missing values")
    if expected_symbol is not None:
        try:
            normalized = _normalize_input_symbols(symbols)
            expected = normalize_symbol(expected_symbol)
            if set(normalized) != {expected}:
                errors.append(
                    f"symbol mismatch; expected {expected}, got {sorted(set(normalized))}"
                )
        except ValueError as exc:
            errors.append(str(exc))
    numeric = df[[col for col in AGGTRADE_COLUMNS if col not in {"timestamp", "symbol"}]].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        errors.append("numeric columns contain NaN")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        errors.append("numeric columns contain non-finite values")
    non_negative = [
        "agg_trade_count",
        "agg_trade_volume",
        "agg_trade_quote_volume",
        "agg_taker_buy_volume",
        "agg_taker_buy_quote_volume",
        "agg_taker_sell_volume",
        "agg_taker_sell_quote_volume",
        "agg_large_trade_count_10k",
        "agg_large_buy_quote_10k",
        "agg_large_sell_quote_10k",
        "agg_large_trade_count_50k",
        "agg_large_buy_quote_50k",
        "agg_large_sell_quote_50k",
        "agg_max_trade_quote",
        "agg_avg_trade_quote",
        "agg_buyer_maker_trade_ratio",
    ]
    if (numeric[non_negative] < 0).any().any():
        errors.append("non-negative columns contain negative values")
    if (
        ~np.isclose(
            numeric["agg_taker_buy_volume"] + numeric["agg_taker_sell_volume"],
            numeric["agg_trade_volume"],
            rtol=1e-9,
            atol=1e-9,
        )
    ).any():
        errors.append("taker volume components do not sum to agg_trade_volume")
    if (
        ~np.isclose(
            numeric["agg_taker_buy_quote_volume"] + numeric["agg_taker_sell_quote_volume"],
            numeric["agg_trade_quote_volume"],
            rtol=1e-9,
            atol=1e-9,
        )
    ).any():
        errors.append("taker quote components do not sum to agg_trade_quote_volume")
    if (
        ~np.isclose(
            numeric["agg_taker_buy_volume"] - numeric["agg_taker_sell_volume"],
            numeric["agg_delta_volume"],
            rtol=1e-9,
            atol=1e-9,
        )
    ).any():
        errors.append("agg_delta_volume is inconsistent with taker volumes")
    if (
        ~np.isclose(
            numeric["agg_taker_buy_quote_volume"] - numeric["agg_taker_sell_quote_volume"],
            numeric["agg_delta_quote_volume"],
            rtol=1e-9,
            atol=1e-9,
        )
    ).any():
        errors.append("agg_delta_quote_volume is inconsistent with taker quotes")
    if (
        numeric["agg_buyer_maker_trade_ratio"].lt(0)
        | numeric["agg_buyer_maker_trade_ratio"].gt(1)
    ).any():
        errors.append("agg_buyer_maker_trade_ratio outside [0, 1]")
    if numeric["agg_delta_ratio"].lt(-1).any() or numeric["agg_delta_ratio"].gt(1).any():
        errors.append("agg_delta_ratio outside [-1, 1]")
    return errors


def atomic_write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        df.to_parquet(tmp, index=False)
        tmp.replace(target)
    finally:
        if tmp.exists():
            tmp.unlink()


def coverage_report(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"rows": 0, "coverage_days": 0.0, "warning": "EMPTY_MICROSTRUCTURE"}
    ts = normalize_timestamp_series(df["timestamp"]).dropna()
    coverage_days = float((ts.max() - ts.min()) / pd.to_timedelta(1, unit="D")) if len(ts) > 1 else 0.0
    return {
        "rows": int(len(df)),
        "start": ts.min().isoformat() if len(ts) else None,
        "end": ts.max().isoformat() if len(ts) else None,
        "coverage_days": coverage_days,
        "warning": None,
    }
