# -*- coding: utf-8 -*-
"""Causal runtime joins for depth-state features and liquidation teacher labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data.liquidation_labels import (
    LIQUIDATION_COLUMNS,
    liquidation_output_path,
    read_liquidation_table,
)
from data.orderbook_context import (
    BOOKDEPTH_COLUMNS,
    bookdepth_output_path,
    read_bookdepth_table,
)


def _ensure_index(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.dropna(subset=["timestamp"]).set_index("timestamp")
    out.index = pd.to_datetime(out.index, errors="coerce")
    out = out[~out.index.isna()]
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    out.index = pd.DatetimeIndex(out.index.to_numpy(), name="timestamp")
    return out.sort_index()


def _rolling_z(series: pd.Series, window: int = 96) -> pd.Series:
    clean = pd.to_numeric(series, errors="coerce")
    minimum = max(24, window // 2)
    mean = clean.rolling(window, min_periods=minimum).mean().shift(1)
    std = clean.rolling(window, min_periods=minimum).std().shift(1)
    return ((clean - mean) / std.replace(0.0, np.nan)).replace(
        [np.inf, -np.inf],
        np.nan,
    )


def add_orderbook_context(
    frame: pd.DataFrame,
    symbol: str,
    *,
    context_dir: str | Path = "data/orderbook_context",
) -> pd.DataFrame:
    out = _ensure_index(frame)
    path = bookdepth_output_path(symbol, context_dir=context_dir)
    depth = read_bookdepth_table(path, symbol=symbol)
    if not depth.empty:
        depth = _ensure_index(depth)

    for col in BOOKDEPTH_COLUMNS:
        if col in {"timestamp", "symbol"}:
            continue
        out[col] = (
            pd.to_numeric(depth[col], errors="coerce").reindex(out.index)
            if not depth.empty and col in depth.columns
            else np.nan
        )

    # The 0.2% band was added after the archive began. The 1% band is the
    # narrowest stable definition across the full 2023-2026 history.
    out["book_near_imbalance"] = out["book_imbalance_1_0_last"]
    out["book_near_imbalance_mean"] = out["book_imbalance_1_0_mean"]
    out["book_mid_imbalance"] = out["book_imbalance_2_0_last"]
    out["book_bid_replenishment"] = out["book_bid_replenishment_1_0"]
    out["book_bid_depletion"] = out["book_bid_depletion_1_0"]
    out["book_ask_withdrawal"] = out["book_ask_withdrawal_1_0"]
    out["book_near_imbalance_z96"] = _rolling_z(out["book_near_imbalance"], 96)
    out["book_bid_replenishment_z96"] = _rolling_z(
        out["book_bid_replenishment"],
        96,
    )
    out["book_depth_recovery_delta"] = (
        out["book_imbalance_1_0_last"] - out["book_imbalance_1_0_mean"]
    )
    out["book_depth_context_ready"] = (
        out["book_snapshot_count"].ge(60)
        & out["book_max_gap_seconds"].le(300.0)
        & out[
            [
                "book_bid_notional_1_0_last",
                "book_ask_notional_1_0_last",
                "book_near_imbalance",
                "book_bid_replenishment",
            ]
        ].notna().all(axis=1)
    )
    out["book_depth_warning"] = np.where(
        out["book_depth_context_ready"],
        "",
        "BOOKDEPTH_MISSING_OR_LOW_QUALITY",
    )
    return out


def add_liquidation_teacher_labels(
    frame: pd.DataFrame,
    symbol: str,
    *,
    context_dir: str | Path = "data/liquidation_labels",
) -> pd.DataFrame:
    out = _ensure_index(frame)
    path = liquidation_output_path(symbol, context_dir=context_dir)
    labels = read_liquidation_table(path, symbol=symbol)
    if labels.empty:
        for col in LIQUIDATION_COLUMNS:
            if col not in {"timestamp", "symbol"}:
                out[col] = np.nan
        out["liquidation_teacher_available"] = False
        out["liquidation_teacher_only"] = True
        return out

    labels = _ensure_index(labels)
    start = labels.index.min().floor("D")
    end = labels.index.max().floor("D") + pd.Timedelta(days=1)
    coverage = out.index.to_series().between(start, end, inclusive="left")
    for col in LIQUIDATION_COLUMNS:
        if col in {"timestamp", "symbol"}:
            continue
        joined = pd.to_numeric(labels[col], errors="coerce").reindex(out.index)
        out[col] = joined.where(~coverage, joined.fillna(0.0))
    out["liquidation_teacher_available"] = coverage
    out["liquidation_teacher_only"] = True
    return out


__all__ = [
    "add_liquidation_teacher_labels",
    "add_orderbook_context",
]
