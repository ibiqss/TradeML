# -*- coding: utf-8 -*-
"""Historical COIN-M liquidation labels used for mechanism supervision only."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data.microstructure import atomic_write_parquet


LIQUIDATION_LABEL_DIR = Path("data/liquidation_labels")
CONTRACT_SIZES_USD = {
    "BTCUSD_PERP": 100.0,
    "ETHUSD_PERP": 10.0,
    "SOLUSD_PERP": 10.0,
}
LIQUIDATION_COLUMNS = [
    "timestamp",
    "symbol",
    "liquidation_event_count",
    "long_liquidation_event_count",
    "short_liquidation_event_count",
    "long_liquidation_usd",
    "short_liquidation_usd",
    "liquidation_net_usd",
    "liquidation_total_usd",
    "liquidation_max_event_usd",
]


def normalize_coinm_symbol(symbol: str) -> str:
    raw = str(symbol).upper().replace("/", "").replace("-", "")
    for suffix in ("USDT", "USD_PERP"):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)]
            break
    return f"{raw}USD_PERP"


def liquidation_output_path(
    symbol: str,
    *,
    timeframe: str = "1h",
    context_dir: str | Path = LIQUIDATION_LABEL_DIR,
) -> Path:
    key = normalize_coinm_symbol(symbol)
    return Path(context_dir) / f"{key}_liquidations_{timeframe}.parquet"


def liquidation_partition_path(
    symbol: str,
    date: str | pd.Timestamp,
    *,
    timeframe: str = "1h",
    context_dir: str | Path = LIQUIDATION_LABEL_DIR,
) -> Path:
    day = pd.Timestamp(date).strftime("%Y-%m-%d")
    key = normalize_coinm_symbol(symbol)
    return (
        Path(context_dir)
        / f"daily_liquidations_{timeframe}"
        / key
        / f"{key}_liquidations_{timeframe}_{day}.parquet"
    )


def read_liquidation_zip(zip_bytes: bytes) -> pd.DataFrame:
    with ZipFile(BytesIO(zip_bytes)) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not names:
            return pd.DataFrame()
        with archive.open(names[0]) as handle:
            return pd.read_csv(handle)


def normalize_liquidation_frame(
    rows: pd.DataFrame,
    *,
    symbol: str,
) -> tuple[pd.DataFrame, dict[str, int]]:
    required = (
        "time",
        "side",
        "original_quantity",
        "average_price",
        "accumulated_fill_quantity",
    )
    if rows is None or rows.empty:
        return pd.DataFrame(
            columns=["timestamp", "symbol", "side", "filled_contracts", "event_notional_usd"]
        ), {"raw_rows": 0, "duplicate_rows_removed": 0}
    missing = [col for col in required if col not in rows.columns]
    if missing:
        raise ValueError(f"liquidationSnapshot missing columns: {missing}")

    raw = rows.copy()
    raw_rows = len(raw)
    raw = raw.drop_duplicates(keep="first")
    duplicate_rows_removed = raw_rows - len(raw)
    key = normalize_coinm_symbol(symbol)
    contract_size = CONTRACT_SIZES_USD.get(key)
    if contract_size is None:
        raise ValueError(f"unknown COIN-M contract size for {key}")

    out = pd.DataFrame()
    out["timestamp"] = pd.to_datetime(
        pd.to_numeric(raw["time"], errors="coerce"),
        unit="ms",
        errors="coerce",
        utc=True,
    ).dt.tz_localize(None)
    out["symbol"] = key
    out["side"] = raw["side"].astype(str).str.upper()
    out["filled_contracts"] = pd.to_numeric(
        raw["accumulated_fill_quantity"], errors="coerce"
    )
    original = pd.to_numeric(raw["original_quantity"], errors="coerce")
    out["filled_contracts"] = out["filled_contracts"].where(
        out["filled_contracts"].gt(0.0),
        original,
    )
    out["event_notional_usd"] = out["filled_contracts"] * float(contract_size)
    out = out.dropna(
        subset=["timestamp", "side", "filled_contracts", "event_notional_usd"]
    )
    out = out[
        out["side"].isin(("BUY", "SELL"))
        & out["filled_contracts"].gt(0.0)
        & out["event_notional_usd"].gt(0.0)
    ]
    return out.sort_values("timestamp").reset_index(drop=True), {
        "raw_rows": int(raw_rows),
        "duplicate_rows_removed": int(duplicate_rows_removed),
    }


def aggregate_liquidations(
    rows: pd.DataFrame,
    *,
    symbol: str,
    timeframe: str = "1h",
) -> tuple[pd.DataFrame, dict[str, int]]:
    events, quality = normalize_liquidation_frame(rows, symbol=symbol)
    if events.empty:
        return pd.DataFrame(columns=LIQUIDATION_COLUMNS), quality
    events["bar_timestamp"] = events["timestamp"].dt.floor(timeframe)
    events["long_liquidation"] = events["side"].eq("SELL")
    events["short_liquidation"] = events["side"].eq("BUY")
    events["long_notional"] = np.where(
        events["long_liquidation"], events["event_notional_usd"], 0.0
    )
    events["short_notional"] = np.where(
        events["short_liquidation"], events["event_notional_usd"], 0.0
    )
    grouped = events.groupby("bar_timestamp", sort=True)
    out = pd.DataFrame(index=grouped.size().index)
    out["timestamp"] = out.index
    out["symbol"] = normalize_coinm_symbol(symbol)
    out["liquidation_event_count"] = grouped.size().astype(int)
    out["long_liquidation_event_count"] = grouped["long_liquidation"].sum().astype(int)
    out["short_liquidation_event_count"] = grouped["short_liquidation"].sum().astype(int)
    out["long_liquidation_usd"] = grouped["long_notional"].sum()
    out["short_liquidation_usd"] = grouped["short_notional"].sum()
    out["liquidation_net_usd"] = (
        out["short_liquidation_usd"] - out["long_liquidation_usd"]
    )
    out["liquidation_total_usd"] = (
        out["short_liquidation_usd"] + out["long_liquidation_usd"]
    )
    out["liquidation_max_event_usd"] = grouped["event_notional_usd"].max()
    return out.reset_index(drop=True)[LIQUIDATION_COLUMNS], quality


def aggregate_liquidation_zip(
    zip_bytes: bytes,
    *,
    symbol: str,
    timeframe: str = "1h",
) -> tuple[pd.DataFrame, dict[str, int]]:
    return aggregate_liquidations(
        read_liquidation_zip(zip_bytes),
        symbol=symbol,
        timeframe=timeframe,
    )


def merge_liquidation_frames(
    frames: list[pd.DataFrame] | pd.DataFrame,
    *,
    symbol: str,
) -> pd.DataFrame:
    if isinstance(frames, pd.DataFrame):
        merged = frames.copy()
    else:
        usable = [frame for frame in frames if frame is not None and not frame.empty]
        if not usable:
            return pd.DataFrame(columns=LIQUIDATION_COLUMNS)
        merged = pd.concat(usable, ignore_index=True)
    for col in LIQUIDATION_COLUMNS:
        if col not in merged.columns:
            merged[col] = pd.NA
    merged["timestamp"] = pd.to_datetime(
        merged["timestamp"], errors="coerce", utc=True
    ).dt.tz_localize(None)
    merged["symbol"] = normalize_coinm_symbol(symbol)
    merged = merged.dropna(subset=["timestamp"])
    merged = merged.drop_duplicates(subset=["timestamp", "symbol"], keep="last")
    numeric_cols = [col for col in LIQUIDATION_COLUMNS if col not in {"timestamp", "symbol"}]
    merged[numeric_cols] = merged[numeric_cols].apply(
        pd.to_numeric, errors="coerce"
    ).fillna(0.0)
    return merged[LIQUIDATION_COLUMNS].sort_values("timestamp").reset_index(drop=True)


def read_liquidation_table(path: str | Path, *, symbol: str = "SOL") -> pd.DataFrame:
    item = Path(path)
    if not item.exists():
        return pd.DataFrame(columns=LIQUIDATION_COLUMNS)
    frame = (
        pd.read_parquet(item)
        if item.suffix.lower() == ".parquet"
        else pd.read_csv(item, parse_dates=["timestamp"])
    )
    return merge_liquidation_frames(frame, symbol=symbol)


def validate_liquidation_frame(frame: pd.DataFrame) -> list[str]:
    missing = [col for col in LIQUIDATION_COLUMNS if col not in frame.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if frame.empty:
        return ["dataset is empty"]
    errors: list[str] = []
    if pd.to_datetime(frame["timestamp"], errors="coerce").isna().any():
        errors.append("timestamp contains NaT")
    if frame.duplicated(subset=["timestamp", "symbol"]).any():
        errors.append("duplicate timestamp/symbol rows")
    numeric = frame[
        [col for col in LIQUIDATION_COLUMNS if col not in {"timestamp", "symbol"}]
    ].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        errors.append("numeric columns contain NaN")
    non_negative = [col for col in numeric.columns if col != "liquidation_net_usd"]
    if numeric[non_negative].lt(0.0).any().any():
        errors.append("non-negative liquidation fields contain negative values")
    return errors


def liquidation_coverage_report(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {
            "rows": 0,
            "coverage_days": 0.0,
            "teacher_label_ready": False,
            "current_signal_ready": False,
            "warning": "EMPTY_LIQUIDATION_LABELS",
        }
    ts = pd.to_datetime(frame["timestamp"], errors="coerce").dropna()
    coverage_days = float((ts.max() - ts.min()) / pd.Timedelta(days=1)) if len(ts) > 1 else 0.0
    return {
        "rows": int(len(frame)),
        "start": ts.min().isoformat(),
        "end": ts.max().isoformat(),
        "coverage_days": coverage_days,
        "teacher_label_ready": bool(coverage_days >= 365.0),
        "current_signal_ready": False,
        "warning": "STALE_HISTORICAL_TEACHER_LABEL_ONLY",
    }


__all__ = [
    "CONTRACT_SIZES_USD",
    "LIQUIDATION_COLUMNS",
    "LIQUIDATION_LABEL_DIR",
    "aggregate_liquidation_zip",
    "aggregate_liquidations",
    "atomic_write_parquet",
    "liquidation_coverage_report",
    "liquidation_output_path",
    "liquidation_partition_path",
    "merge_liquidation_frames",
    "normalize_coinm_symbol",
    "normalize_liquidation_frame",
    "read_liquidation_table",
    "read_liquidation_zip",
    "validate_liquidation_frame",
]
