# -*- coding: utf-8 -*-
"""Historical OHLCV loader with parquet-first fallback semantics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from data.historical_schema import OUTPUT_COLUMNS, normalize_frame


def historical_file_candidates(symbol: str, data_dir: Path, timeframe: str = "15m") -> list[Path]:
    symbol_key = symbol.upper().replace("/USDT", "").replace("USDT", "")
    stem = f"{symbol_key}USDT_{timeframe}"
    return [data_dir / f"{stem}.parquet", data_dir / f"{stem}.csv"]


def resolve_historical_path(symbol: str, data_dir: Path, timeframe: str = "15m") -> Path:
    for path in historical_file_candidates(symbol, data_dir, timeframe):
        if path.exists():
            return path
    candidates = ", ".join(str(p) for p in historical_file_candidates(symbol, data_dir, timeframe))
    raise FileNotFoundError(f"historical data not found; tried: {candidates}")


def read_historical_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        try:
            df = pd.read_parquet(path)
        except ImportError:
            csv_fallback = path.with_suffix(".csv")
            if not csv_fallback.exists():
                raise
            df = pd.read_csv(csv_fallback, parse_dates=["timestamp"])
    else:
        df = pd.read_csv(path, parse_dates=["timestamp"])
    return normalize_frame(df)


def load_historical_ohlcv(
    symbol: str,
    data_dir: Path,
    timeframe: str = "15m",
    *,
    index: bool = True,
) -> pd.DataFrame:
    path = resolve_historical_path(symbol, data_dir, timeframe)
    df = read_historical_table(path)
    if index:
        return df.set_index("timestamp").sort_index()
    return df[OUTPUT_COLUMNS].copy()
