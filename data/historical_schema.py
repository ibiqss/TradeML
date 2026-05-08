# -*- coding: utf-8 -*-
"""Canonical historical OHLCV schema helpers.

This module is intentionally exchange-client free so offline research tooling can
read and normalize stored datasets without requiring CCXT or network packages.
"""

from __future__ import annotations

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


def normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    out = df.copy()
    if "timestamp" not in out.columns:
        raise ValueError("dataset missing timestamp column")
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    required = ["open", "high", "low", "close", "volume", "taker_buy_volume"]
    for col in required:
        if col not in out.columns:
            raise ValueError(f"dataset missing {col} column")

    for col in [c for c in OUTPUT_COLUMNS if c != "timestamp"]:
        if col not in out.columns:
            out[col] = pd.NA
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = enrich_frame(out)
    out = out[OUTPUT_COLUMNS]
    out = out.dropna(subset=BASE_COLUMNS)
    out = out.drop_duplicates(subset=["timestamp"], keep="last")
    return out.sort_values("timestamp").reset_index(drop=True)


# Backward-compatible aliases for existing imports/tests.
_enrich_frame = enrich_frame
_normalize_frame = normalize_frame
