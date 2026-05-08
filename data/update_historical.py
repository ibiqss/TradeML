# -*- coding: utf-8 -*-
"""Historical Data Updater - Binance Futures OHLCV + taker context.

The updater is incremental by default: it keeps existing history, fetches from
the last saved candle minus one overlap candle, de-duplicates, validates, and
atomically replaces the file only after the merged dataset passes checks.

Usage:
    py data/update_historical.py                      # SOL+BTC+ETH 15m incremental
    py data/update_historical.py --symbol SOL
    py data/update_historical.py --days 900 --full    # rebuild last 900 days
    py data/update_historical.py --format both       # parquet + legacy CSV export
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import ccxt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.historical_schema import (
    BASE_COLUMNS,
    CANONICAL_RAW_COLUMNS,
    OUTPUT_COLUMNS,
    enrich_frame,
    normalize_frame,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

SYMBOLS = {
    "SOL": "SOL/USDT",
    "BTC": "BTC/USDT",
    "ETH": "ETH/USDT",
}

KLINES_COLUMNS = [
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "_close_time",
    "_quote_vol",
    "_num_trades",
    "taker_buy_volume",
    "_taker_buy_quote_vol",
    "_ignore",
]

TIMEFRAME_MS = {
    "1m": 60_000,
    "3m": 3 * 60_000,
    "5m": 5 * 60_000,
    "15m": 15 * 60_000,
    "30m": 30 * 60_000,
    "1h": 60 * 60_000,
    "4h": 4 * 60 * 60_000,
}


def _timeframe_ms(timeframe: str) -> int:
    if timeframe not in TIMEFRAME_MS:
        raise ValueError(f"unsupported timeframe: {timeframe}. Supported: {sorted(TIMEFRAME_MS)}")
    return TIMEFRAME_MS[timeframe]


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def _last_closed_open_ms(timeframe: str) -> int:
    tf_ms = _timeframe_ms(timeframe)
    return ((_now_ms() // tf_ms) - 1) * tf_ms


def _output_path(symbol_key: str, timeframe: str, file_format: str = "parquet") -> Path:
    output_dir = Path(__file__).parent / "historical"
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "csv" if file_format == "csv" else "parquet"
    return output_dir / f"{symbol_key.upper()}USDT_{timeframe}.{suffix}"


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, parse_dates=["timestamp"])


def _read_existing(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    df = _read_table(path)
    return _normalize_frame(df)


def _has_canonical_raw_columns(df: pd.DataFrame) -> bool:
    if df is None or df.empty:
        return True
    return all(col in df.columns and df[col].notna().all() for col in CANONICAL_RAW_COLUMNS)


def _read_existing_for_update(symbol_key: str, timeframe: str, output_format: str) -> pd.DataFrame:
    formats = ["parquet", "csv"] if output_format in {"parquet", "both"} else ["csv"]
    for fmt in formats:
        path = _output_path(symbol_key, timeframe, fmt)
        if not path.exists():
            continue
        df = _read_existing(path)
        if fmt == "csv" and not _has_canonical_raw_columns(df):
            logger.info(
                f"Existing {path.name} uses legacy schema; rebuilding canonical dataset from --days window"
            )
            return pd.DataFrame(columns=OUTPUT_COLUMNS)
        return df
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return (numerator / denominator.where(denominator != 0)).fillna(0.0)


def _enrich_frame(df: pd.DataFrame) -> pd.DataFrame:
    return enrich_frame(df)


def _normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    return normalize_frame(df)


def _raw_to_frame(raw: list[list[Any]]) -> pd.DataFrame:
    if not raw:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    df = pd.DataFrame(raw, columns=KLINES_COLUMNS)
    df = df.rename(
        columns={
            "_quote_vol": "quote_volume",
            "_num_trades": "num_trades",
            "_taker_buy_quote_vol": "taker_buy_quote_volume",
        }
    )
    df = df[
        [
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "num_trades",
            "taker_buy_volume",
            "taker_buy_quote_volume",
        ]
    ].copy()
    df["timestamp"] = pd.to_datetime(pd.to_numeric(df["timestamp"], errors="coerce"), unit="ms")
    for col in [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "num_trades",
        "taker_buy_volume",
        "taker_buy_quote_volume",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return _normalize_frame(df)


def _validate_frame(df: pd.DataFrame, timeframe: str) -> list[str]:
    errors: list[str] = []
    if df.empty:
        return ["dataset is empty"]

    if df["timestamp"].isna().any():
        errors.append("timestamp contains NaT")
    if int(df["timestamp"].duplicated().sum()) > 0:
        errors.append("duplicate timestamps remain after merge")

    numeric_cols = [c for c in OUTPUT_COLUMNS if c != "timestamp"]
    if df[numeric_cols].isna().any().any():
        errors.append("numeric OHLCV columns contain NaN")

    if ((df[["open", "high", "low", "close"]] <= 0).any().any()):
        errors.append("price columns contain non-positive values")

    high = df["high"]
    low = df["low"]
    if ((high < df[["open", "close"]].max(axis=1)) | (low > df[["open", "close"]].min(axis=1)) | (high < low)).any():
        errors.append("OHLC high/low invariant violation")

    if (df["volume"] < 0).any():
        errors.append("negative volume detected")
    if (df["quote_volume"] < 0).any():
        errors.append("negative quote_volume detected")
    if (df["num_trades"] < 0).any():
        errors.append("negative num_trades detected")
    if ((df["taker_buy_volume"] < 0) | (df["taker_buy_volume"] > df["volume"])).any():
        errors.append("taker_buy_volume outside [0, volume]")
    if ((df["taker_buy_quote_volume"] < 0) | (df["taker_buy_quote_volume"] > df["quote_volume"])).any():
        errors.append("taker_buy_quote_volume outside [0, quote_volume]")
    if ((df["taker_sell_volume"] < 0) | (df["taker_sell_quote_volume"] < 0)).any():
        errors.append("derived taker sell volumes contain negative values")
    if ((df["taker_buy_ratio"] < 0) | (df["taker_buy_ratio"] > 1)).any():
        errors.append("taker_buy_ratio outside [0, 1]")
    if ((df["delta_ratio"] < -1) | (df["delta_ratio"] > 1)).any():
        errors.append("delta_ratio outside [-1, 1]")

    expected_delta = pd.Timedelta(milliseconds=_timeframe_ms(timeframe))
    diffs = df["timestamp"].diff().dropna()
    bad_intervals = int((diffs != expected_delta).sum())
    if bad_intervals:
        errors.append(f"timestamp continuity has {bad_intervals} non-{timeframe} intervals")

    return errors


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _write_outputs(df: pd.DataFrame, symbol_key: str, timeframe: str, output_format: str) -> list[Path]:
    written: list[Path] = []
    if output_format in {"parquet", "both"}:
        path = _output_path(symbol_key, timeframe, "parquet")
        _atomic_write_parquet(df, path)
        written.append(path)
    if output_format in {"csv", "both"}:
        path = _output_path(symbol_key, timeframe, "csv")
        _atomic_write_csv(df, path)
        written.append(path)
    return written


def _fetch_raw_klines(
    exchange: ccxt.Exchange,
    binance_symbol: str,
    timeframe: str,
    start_ms: int,
    end_ms: int,
) -> list[list[Any]]:
    all_candles: list[list[Any]] = []
    current_since = int(start_ms)
    tf_ms = _timeframe_ms(timeframe)

    while current_since <= end_ms:
        params = {
            "symbol": binance_symbol,
            "interval": timeframe,
            "startTime": current_since,
            "endTime": end_ms + tf_ms - 1,
            "limit": 1500,
        }
        raw = None
        for attempt in range(4):
            try:
                raw = exchange.fapiPublicGetKlines(params)
                break
            except (ccxt.RequestTimeout, ccxt.NetworkError, ccxt.ExchangeNotAvailable) as exc:
                if attempt >= 3:
                    raise
                delay = 1.5 * (2**attempt)
                logger.warning(
                    f"  kline fetch timeout/network error ({type(exc).__name__}); "
                    f"retry {attempt + 1}/3 in {delay:.1f}s"
                )
                time.sleep(delay)
        if not raw:
            break

        all_candles.extend(raw)
        last_open_time = int(raw[-1][0])
        next_since = last_open_time + tf_ms
        if next_since <= current_since:
            break
        current_since = next_since

        if len(raw) < 1500:
            break
        if len(all_candles) % 15000 < 1500:
            logger.info(f"  fetched {len(all_candles):,} candles...")
        time.sleep(0.08)

    return all_candles


def update_symbol(
    symbol_key: str,
    days: int = 900,
    timeframe: str = "15m",
    full: bool = False,
    output_format: str = "parquet",
    dry_run: bool = False,
) -> pd.DataFrame | None:
    symbol_key = symbol_key.upper()
    ccxt_symbol = SYMBOLS.get(symbol_key)
    if not ccxt_symbol:
        logger.error(f"unknown symbol: {symbol_key}. Supported: {list(SYMBOLS)}")
        return None

    tf_ms = _timeframe_ms(timeframe)
    if output_format not in {"parquet", "csv", "both"}:
        raise ValueError("output_format must be one of: parquet, csv, both")
    existing = _read_existing_for_update(symbol_key, timeframe, output_format)

    if full or existing.empty:
        start_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
        start_reason = f"full rebuild, last {days} days"
    else:
        last_ts = pd.Timestamp(existing["timestamp"].iloc[-1])
        start_ms = int(last_ts.timestamp() * 1000) - tf_ms
        start_reason = f"incremental from {last_ts} with one-candle overlap"

    end_ms = _last_closed_open_ms(timeframe)
    if start_ms > end_ms:
        logger.info(f"{symbol_key}USDT {timeframe}: already up to date ({existing['timestamp'].iloc[-1]})")
        return existing

    exchange = ccxt.binance(
        {"enableRateLimit": True, "timeout": 30_000, "options": {"defaultType": "future"}}
    )
    binance_symbol = ccxt_symbol.replace("/", "")

    logger.info(f"Fetching {symbol_key}USDT {timeframe}: {start_reason}")
    try:
        raw = _fetch_raw_klines(exchange, binance_symbol, timeframe, start_ms, end_ms)
    except (ccxt.RequestTimeout, ccxt.NetworkError, ccxt.ExchangeNotAvailable) as exc:
        logger.error(
            f"Binance Futures data fetch failed for {symbol_key}USDT {timeframe}: "
            f"{type(exc).__name__}. Existing data was not modified."
        )
        return None
    if not raw:
        logger.error(f"no candles fetched for {symbol_key}USDT {timeframe}")
        return None

    fetched = _raw_to_frame(raw)
    fetched = fetched[fetched["timestamp"] <= pd.to_datetime(end_ms, unit="ms")]
    if full or existing.empty:
        merged = fetched
    else:
        merged = pd.concat([existing, fetched], ignore_index=True)
        merged = _normalize_frame(merged)

    validation_errors = _validate_frame(merged, timeframe)
    if validation_errors:
        logger.error(f"validation failed for {symbol_key}USDT {timeframe}:")
        for err in validation_errors:
            logger.error(f"  - {err}")
        return None

    added_rows = max(0, len(merged) - len(existing))
    if dry_run:
        logger.info("=" * 60)
        logger.info(f"Dry-run validated {symbol_key}USDT {timeframe}; no files were written")
        logger.info(f"Rows after merge: {len(merged):,} ({added_rows:+,})")
        logger.info(f"Fetched rows: {len(fetched):,}")
        logger.info(f"Start: {merged['timestamp'].iloc[0]}")
        logger.info(f"End:   {merged['timestamp'].iloc[-1]}")
        logger.info(f"Close range: {merged['close'].min():.4f} - {merged['close'].max():.4f}")
        logger.info(f"taker_buy_volume NaN: {int(merged['taker_buy_volume'].isna().sum())}")
        logger.info(
            f"delta_ratio range: {merged['delta_ratio'].min():.4f} - {merged['delta_ratio'].max():.4f}"
        )
        logger.info("=" * 60)
        return merged

    written = _write_outputs(merged, symbol_key, timeframe, output_format)

    logger.info("=" * 60)
    logger.info(f"Updated {symbol_key}USDT {timeframe}")
    logger.info(f"Files: {', '.join(str(p) for p in written)}")
    logger.info(f"Rows: {len(merged):,} ({added_rows:+,})")
    logger.info(f"Start: {merged['timestamp'].iloc[0]}")
    logger.info(f"End:   {merged['timestamp'].iloc[-1]}")
    logger.info(f"Close range: {merged['close'].min():.4f} - {merged['close'].max():.4f}")
    logger.info(f"taker_buy_volume NaN: {int(merged['taker_buy_volume'].isna().sum())}")
    logger.info(
        f"delta_ratio range: {merged['delta_ratio'].min():.4f} - {merged['delta_ratio'].max():.4f}"
    )
    logger.info("=" * 60)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Historical Data Updater (Binance Futures raw klines)")
    parser.add_argument("--symbol", type=str, default="ALL", help="SOL, BTC, ETH or ALL")
    parser.add_argument("--days", type=int, default=900, help="Days to fetch on full rebuild or empty file")
    parser.add_argument("--timeframe", type=str, default="15m", help="Timeframe, e.g. 15m")
    parser.add_argument("--full", action="store_true", help="Rebuild file from --days instead of incremental update")
    parser.add_argument("--format", choices=["parquet", "csv", "both"], default="parquet", help="Output format")
    parser.add_argument("--dry-run", action="store_true", help="Fetch, merge, and validate without writing files")
    args = parser.parse_args()

    symbols = list(SYMBOLS) if args.symbol.upper() == "ALL" else [args.symbol.upper()]
    failures = 0
    for sym in symbols:
        if update_symbol(
            sym,
            days=args.days,
            timeframe=args.timeframe,
            full=args.full,
            output_format=args.format,
            dry_run=args.dry_run,
        ) is None:
            failures += 1
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
