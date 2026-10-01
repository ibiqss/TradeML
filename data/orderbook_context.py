# -*- coding: utf-8 -*-
"""Storage helpers for Binance Vision USD-M cumulative book-depth snapshots."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd

from data.microstructure import atomic_write_parquet, normalize_symbol


ORDERBOOK_CONTEXT_DIR = Path("data/orderbook_context")
DEPTH_BANDS = (0.2, 1.0, 2.0, 5.0)


def _band_key(value: float) -> str:
    return str(float(value)).replace(".", "_")


BOOKDEPTH_COLUMNS = [
    "timestamp",
    "symbol",
    "book_snapshot_count",
    "book_max_gap_seconds",
]
for _band in DEPTH_BANDS:
    _key = _band_key(_band)
    BOOKDEPTH_COLUMNS.extend(
        [
            f"book_bid_notional_{_key}_first",
            f"book_bid_notional_{_key}_min",
            f"book_bid_notional_{_key}_mean",
            f"book_bid_notional_{_key}_last",
            f"book_ask_notional_{_key}_first",
            f"book_ask_notional_{_key}_min",
            f"book_ask_notional_{_key}_mean",
            f"book_ask_notional_{_key}_last",
            f"book_imbalance_{_key}_mean",
            f"book_imbalance_{_key}_last",
            f"book_imbalance_{_key}_p10",
            f"book_imbalance_{_key}_p90",
            f"book_bid_depletion_{_key}",
            f"book_bid_replenishment_{_key}",
            f"book_ask_withdrawal_{_key}",
        ]
    )


def bookdepth_output_path(
    symbol: str,
    *,
    timeframe: str = "1h",
    context_dir: str | Path = ORDERBOOK_CONTEXT_DIR,
) -> Path:
    return Path(context_dir) / f"{normalize_symbol(symbol)}_bookdepth_{timeframe}.parquet"


def bookdepth_partition_path(
    symbol: str,
    date: str | pd.Timestamp,
    *,
    timeframe: str = "1h",
    context_dir: str | Path = ORDERBOOK_CONTEXT_DIR,
) -> Path:
    day = pd.Timestamp(date).strftime("%Y-%m-%d")
    key = normalize_symbol(symbol)
    return (
        Path(context_dir)
        / f"daily_bookdepth_{timeframe}"
        / key
        / f"{key}_bookdepth_{timeframe}_{day}.parquet"
    )


def read_bookdepth_zip(zip_bytes: bytes) -> pd.DataFrame:
    with ZipFile(BytesIO(zip_bytes)) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not names:
            return pd.DataFrame(columns=["timestamp", "percentage", "depth", "notional"])
        with archive.open(names[0]) as handle:
            raw = pd.read_csv(handle)
    return normalize_bookdepth_frame(raw)


def normalize_bookdepth_frame(rows: pd.DataFrame) -> pd.DataFrame:
    required = ("timestamp", "percentage", "depth", "notional")
    if rows is None or rows.empty:
        return pd.DataFrame(columns=required)
    missing = [col for col in required if col not in rows.columns]
    if missing:
        raise ValueError(f"bookDepth missing columns: {missing}")
    out = rows.loc[:, required].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce", utc=True).dt.tz_localize(None)
    for col in ("percentage", "depth", "notional"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=list(required))
    out = out[out["percentage"].abs().isin(DEPTH_BANDS)]
    return out.sort_values(["timestamp", "percentage"]).reset_index(drop=True)


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return (
        pd.to_numeric(num, errors="coerce")
        / pd.to_numeric(den, errors="coerce").replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan)


def _snapshot_frame(rows: pd.DataFrame) -> pd.DataFrame:
    raw = normalize_bookdepth_frame(rows)
    if raw.empty:
        return pd.DataFrame()
    pivot = raw.pivot_table(
        index="timestamp",
        columns="percentage",
        values="notional",
        aggfunc="last",
    ).sort_index()
    out = pd.DataFrame(index=pivot.index)
    for band in DEPTH_BANDS:
        key = _band_key(band)
        bid = (
            pd.to_numeric(pivot[-band], errors="coerce")
            if -band in pivot.columns
            else pd.Series(np.nan, index=pivot.index, dtype=float)
        )
        ask = (
            pd.to_numeric(pivot[band], errors="coerce")
            if band in pivot.columns
            else pd.Series(np.nan, index=pivot.index, dtype=float)
        )
        out[f"book_bid_notional_{key}"] = bid
        out[f"book_ask_notional_{key}"] = ask
        out[f"book_imbalance_{key}"] = _safe_ratio(bid - ask, bid + ask)
    return out.dropna(how="all")


def aggregate_bookdepth(
    rows: pd.DataFrame,
    *,
    symbol: str,
    timeframe: str = "1h",
) -> pd.DataFrame:
    snapshots = _snapshot_frame(rows)
    if snapshots.empty:
        return pd.DataFrame(columns=BOOKDEPTH_COLUMNS)

    snapshots["bar_timestamp"] = snapshots.index.floor(timeframe)
    grouped = snapshots.groupby("bar_timestamp", sort=True)
    out = pd.DataFrame(index=grouped.size().index)
    out["timestamp"] = out.index
    out["symbol"] = normalize_symbol(symbol)
    out["book_snapshot_count"] = grouped.size().astype(int)

    gap_rows: dict[pd.Timestamp, float] = {}
    for bar_timestamp, group in grouped:
        gaps = group.index.to_series().diff().dt.total_seconds().dropna()
        gap_rows[bar_timestamp] = float(gaps.max()) if len(gaps) else 0.0
    out["book_max_gap_seconds"] = pd.Series(gap_rows)

    for band in DEPTH_BANDS:
        key = _band_key(band)
        bid_col = f"book_bid_notional_{key}"
        ask_col = f"book_ask_notional_{key}"
        imbalance_col = f"book_imbalance_{key}"

        bid = grouped[bid_col]
        ask = grouped[ask_col]
        imbalance = grouped[imbalance_col]
        out[f"{bid_col}_first"] = bid.first()
        out[f"{bid_col}_min"] = bid.min()
        out[f"{bid_col}_mean"] = bid.mean()
        out[f"{bid_col}_last"] = bid.last()
        out[f"{ask_col}_first"] = ask.first()
        out[f"{ask_col}_min"] = ask.min()
        out[f"{ask_col}_mean"] = ask.mean()
        out[f"{ask_col}_last"] = ask.last()
        out[f"{imbalance_col}_mean"] = imbalance.mean()
        out[f"{imbalance_col}_last"] = imbalance.last()
        out[f"{imbalance_col}_p10"] = imbalance.quantile(0.10)
        out[f"{imbalance_col}_p90"] = imbalance.quantile(0.90)
        out[f"book_bid_depletion_{key}"] = _safe_ratio(
            out[f"{bid_col}_min"] - out[f"{bid_col}_first"],
            out[f"{bid_col}_first"],
        )
        out[f"book_bid_replenishment_{key}"] = _safe_ratio(
            out[f"{bid_col}_last"] - out[f"{bid_col}_min"],
            out[f"{bid_col}_mean"],
        )
        out[f"book_ask_withdrawal_{key}"] = _safe_ratio(
            out[f"{ask_col}_first"] - out[f"{ask_col}_last"],
            out[f"{ask_col}_mean"],
        )

    return out.reset_index(drop=True)[BOOKDEPTH_COLUMNS]


def aggregate_bookdepth_zip(
    zip_bytes: bytes,
    *,
    symbol: str,
    timeframe: str = "1h",
) -> pd.DataFrame:
    return aggregate_bookdepth(read_bookdepth_zip(zip_bytes), symbol=symbol, timeframe=timeframe)


def merge_bookdepth_frames(
    frames: list[pd.DataFrame] | pd.DataFrame,
    *,
    symbol: str,
) -> pd.DataFrame:
    if isinstance(frames, pd.DataFrame):
        merged = frames.copy()
    else:
        usable = [frame for frame in frames if frame is not None and not frame.empty]
        if not usable:
            return pd.DataFrame(columns=BOOKDEPTH_COLUMNS)
        merged = pd.concat(usable, ignore_index=True)
    for col in BOOKDEPTH_COLUMNS:
        if col not in merged.columns:
            merged[col] = pd.NA
    merged["timestamp"] = pd.to_datetime(merged["timestamp"], errors="coerce", utc=True).dt.tz_localize(None)
    merged["symbol"] = normalize_symbol(symbol)
    merged = merged.dropna(subset=["timestamp"])
    merged = merged.drop_duplicates(subset=["timestamp", "symbol"], keep="last")
    numeric_cols = [col for col in BOOKDEPTH_COLUMNS if col not in {"timestamp", "symbol"}]
    merged[numeric_cols] = merged[numeric_cols].apply(pd.to_numeric, errors="coerce")
    return merged[BOOKDEPTH_COLUMNS].sort_values("timestamp").reset_index(drop=True)


def read_bookdepth_table(path: str | Path, *, symbol: str = "SOL") -> pd.DataFrame:
    item = Path(path)
    if not item.exists():
        return pd.DataFrame(columns=BOOKDEPTH_COLUMNS)
    frame = (
        pd.read_parquet(item)
        if item.suffix.lower() == ".parquet"
        else pd.read_csv(item, parse_dates=["timestamp"])
    )
    return merge_bookdepth_frames(frame, symbol=symbol)


def validate_bookdepth_frame(frame: pd.DataFrame) -> list[str]:
    missing = [col for col in BOOKDEPTH_COLUMNS if col not in frame.columns]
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
        [col for col in BOOKDEPTH_COLUMNS if col not in {"timestamp", "symbol"}]
    ].apply(pd.to_numeric, errors="coerce")
    if np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any():
        errors.append("numeric columns contain inf")
    if numeric["book_snapshot_count"].lt(1).any():
        errors.append("book_snapshot_count below 1")
    for band in DEPTH_BANDS:
        key = _band_key(band)
        for side in ("bid", "ask"):
            cols = [
                f"book_{side}_notional_{key}_{stat}"
                for stat in ("first", "min", "mean", "last")
            ]
            if numeric[cols].lt(0).any().any():
                errors.append(f"negative notional at band {band} side {side}")
    return errors


def bookdepth_coverage_report(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {
            "rows": 0,
            "coverage_days": 0.0,
            "ready": False,
            "warning": "EMPTY_BOOKDEPTH",
        }
    ts = pd.to_datetime(frame["timestamp"], errors="coerce").dropna()
    coverage_days = float((ts.max() - ts.min()) / pd.Timedelta(days=1)) if len(ts) > 1 else 0.0
    expected = max(1, int(round(coverage_days * 24.0)) + 1)
    completeness = float(len(ts) / expected)
    return {
        "rows": int(len(frame)),
        "start": ts.min().isoformat(),
        "end": ts.max().isoformat(),
        "coverage_days": coverage_days,
        "hourly_completeness": completeness,
        "ready": bool(coverage_days >= 365.0 and completeness >= 0.95),
        "warning": None if completeness >= 0.95 else "BOOKDEPTH_GAPS_PRESENT",
    }


__all__ = [
    "BOOKDEPTH_COLUMNS",
    "DEPTH_BANDS",
    "ORDERBOOK_CONTEXT_DIR",
    "aggregate_bookdepth",
    "aggregate_bookdepth_zip",
    "atomic_write_parquet",
    "bookdepth_coverage_report",
    "bookdepth_output_path",
    "bookdepth_partition_path",
    "merge_bookdepth_frames",
    "normalize_bookdepth_frame",
    "read_bookdepth_table",
    "read_bookdepth_zip",
    "validate_bookdepth_frame",
]
