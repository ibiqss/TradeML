# -*- coding: utf-8 -*-
"""Historical Data Updater - Binance Futures OHLCV + taker context.

The updater is incremental by default: it keeps existing history, fetches from
the last saved candle minus one overlap candle, de-duplicates, validates, and
archives both dataset versions before atomically replacing canonical files.

Usage:
    py data/update_historical.py                      # SOL+BTC+ETH 1h incremental
    py data/update_historical.py --symbol SOL
    py data/update_historical.py --days 900 --full    # rebuild last 900 days
    py data/update_historical.py --format both       # parquet + legacy CSV export
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import sys
import time
import json
from uuid import uuid4
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

import pandas as pd

try:  # pragma: no cover - exercised indirectly when ccxt is installed
    import ccxt
except ModuleNotFoundError:  # pragma: no cover - direct REST fallback is runtime-dependent
    ccxt = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.historical_schema import (
    BASE_COLUMNS,
    CANONICAL_RAW_COLUMNS,
    OUTPUT_COLUMNS,
    enrich_frame,
    normalize_frame,
    normalize_timestamp_series,
    validate_frame,
)
from data.historical_snapshot_store import (
    assert_snapshot_transaction_clear,
    archive_snapshot,
    clear_snapshot_transaction_marker,
    durable_replace,
    sha256_bytes,
    snapshot_writer_lock,
    write_snapshot_transaction_marker,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


class HistoricalOutputPublicationError(RuntimeError):
    """A canonical publication failed; report any outputs already changed."""

    def __init__(
        self,
        failed_path: Path,
        published_paths: list[Path],
        uncertain_paths: list[Path],
        reason: str,
        rollback_succeeded: bool = False,
        rollback_error: Exception | None = None,
    ) -> None:
        self.failed_path = failed_path
        self.published_paths = tuple(published_paths)
        self.uncertain_paths = tuple(uncertain_paths)
        if rollback_succeeded:
            state = "the prior canonical bytes were restored and verified"
        elif rollback_error is not None:
            state = (
                "partial or uncertain canonical state; rollback failed: "
                f"{type(rollback_error).__name__}: {rollback_error}"
            )
        elif self.published_paths or self.uncertain_paths:
            state = "partial or uncertain canonical state"
            if self.published_paths:
                state += "; new bytes are present at " + ", ".join(map(str, self.published_paths))
            if self.uncertain_paths:
                state += "; state could not be confirmed for " + ", ".join(map(str, self.uncertain_paths))
            state += ". Automatic rollback was not attempted."
        else:
            state = "No canonical output was changed by this publication attempt."
        super().__init__(f"Failed to publish historical output {failed_path}: {reason}. {state}")


SYMBOLS = {
    "SOL": "SOL/USDT",
    "BTC": "BTC/USDT",
    "ETH": "ETH/USDT",
    "BNB": "BNB/USDT",
    "XRP": "XRP/USDT",
    "ADA": "ADA/USDT",
    "DOGE": "DOGE/USDT",
    "AVAX": "AVAX/USDT",
    "LINK": "LINK/USDT",
    "DOT": "DOT/USDT",
    "LTC": "LTC/USDT",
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
        try:
            return pd.read_parquet(path)
        except ImportError:
            csv_fallback = path.with_suffix(".csv")
            if not csv_fallback.exists():
                raise
            return pd.read_csv(csv_fallback)
    return pd.read_csv(path)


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
    assert_snapshot_transaction_clear(_output_path(symbol_key, timeframe, formats[0]))
    for fmt in formats:
        path = _output_path(symbol_key, timeframe, fmt)
        if not path.exists():
            continue
        df = _read_existing(path)
        assert_snapshot_transaction_clear(path)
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
    df["timestamp"] = normalize_timestamp_series(df["timestamp"])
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
    return validate_frame(df, timeframe)


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        df.to_csv(tmp, index=False)
        with tmp.open("r+b") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        _fsync_directory(path.parent)
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        df.to_parquet(tmp, index=False)
        with tmp.open("r+b") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        _fsync_directory(path.parent)
    finally:
        if tmp.exists():
            tmp.unlink()


def _fsync_directory(directory: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _stage_output(df: pd.DataFrame, path: Path, file_format: str) -> tuple[Path, bytes]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        if file_format == "csv":
            df.to_csv(tmp, index=False)
        else:
            df.to_parquet(tmp, index=False)
        with tmp.open("r+b") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        return tmp, tmp.read_bytes()
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def _snapshot_frame_metadata(df: pd.DataFrame) -> dict[str, Any]:
    if "timestamp" not in df.columns:
        raise ValueError("historical snapshot is missing timestamp column")
    timestamps = normalize_timestamp_series(df["timestamp"])
    if timestamps.isna().any():
        raise ValueError("historical snapshot contains an invalid bar-open timestamp")
    if timestamps.empty:
        min_bar_open = max_bar_open = None
    else:
        min_bar_open = timestamps.min().isoformat()
        max_bar_open = timestamps.max().isoformat()
    return {
        "row_count": int(len(df)),
        "min_bar_open": min_bar_open,
        "max_bar_open": max_bar_open,
    }


def _snapshot_frame_from_bytes(payload: bytes, file_format: str) -> pd.DataFrame:
    stream = io.BytesIO(payload)
    if file_format == "csv":
        return pd.read_csv(stream)
    return pd.read_parquet(stream)


def _assert_canonical_unchanged(path: Path, expected_bytes: bytes | None) -> None:
    current_bytes = path.read_bytes() if path.exists() else None
    if current_bytes != expected_bytes:
        raise RuntimeError(f"canonical historical file changed during snapshot publication: {path}")


def _publish_staged_output(tmp: Path, path: Path, expected_bytes: bytes | None) -> None:
    _assert_canonical_unchanged(path, expected_bytes)
    durable_replace(tmp, path)


def _restore_archived_output(output: dict[str, Any]) -> None:
    path: Path = output["path"]
    prior_bytes: bytes | None = output["prior_bytes"]
    current_bytes = path.read_bytes() if path.exists() else None
    if current_bytes == prior_bytes:
        return
    if current_bytes != output["new_bytes"]:
        raise RuntimeError(f"canonical historical file has unexpected bytes; refusing rollback: {path}")

    if prior_bytes is None:
        path.unlink()
        _fsync_directory(path.parent)
    else:
        archived_path = output.get("prior_archive_path")
        if archived_path is None:
            raise RuntimeError(f"prior snapshot archive is unavailable for rollback: {path}")
        archived_bytes = Path(archived_path).read_bytes()
        if sha256_bytes(archived_bytes) != sha256_bytes(prior_bytes) or archived_bytes != prior_bytes:
            raise RuntimeError(f"prior snapshot archive failed byte verification: {archived_path}")
        tmp = path.with_name(f".{path.name}.{uuid4().hex}.rollback.tmp")
        try:
            with tmp.open("wb") as stream:
                stream.write(archived_bytes)
                stream.flush()
                os.fsync(stream.fileno())
            durable_replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()

    restored = path.read_bytes() if path.exists() else None
    if restored != prior_bytes:
        raise RuntimeError(f"restored canonical historical bytes failed verification: {path}")


def _rollback_staged_outputs(staged: list[dict[str, Any]]) -> None:
    for output in reversed(staged):
        _restore_archived_output(output)
    for output in staged:
        current_bytes = output["path"].read_bytes() if output["path"].exists() else None
        if current_bytes != output["prior_bytes"]:
            raise RuntimeError(f"canonical historical rollback verification failed: {output['path']}")


def _filter_closed_candles(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    if df.empty:
        return df
    tf = pd.to_timedelta(_timeframe_ms(timeframe), unit="ms")
    now_floor = pd.Timestamp(datetime.now(timezone.utc)).floor(tf).tz_localize(None)
    out = df.copy()
    out["timestamp"] = normalize_timestamp_series(out["timestamp"])
    return out[out["timestamp"] + tf <= now_floor].reset_index(drop=True)


def _write_outputs(df: pd.DataFrame, symbol_key: str, timeframe: str, output_format: str) -> list[Path]:
    formats = []
    if output_format in {"parquet", "both"}:
        formats.append("parquet")
    if output_format in {"csv", "both"}:
        formats.append("csv")
    if not formats:
        return []

    lock_path = _output_path(symbol_key, timeframe, formats[0])
    with snapshot_writer_lock(lock_path):
        return _write_outputs_locked(df, symbol_key, timeframe, output_format)


def _write_outputs_locked(df: pd.DataFrame, symbol_key: str, timeframe: str, output_format: str) -> list[Path]:
    formats = []
    if output_format in {"parquet", "both"}:
        formats.append("parquet")
    if output_format in {"csv", "both"}:
        formats.append("csv")
    if not formats:
        return []

    staged: list[dict[str, Any]] = []
    symbol = f"{symbol_key.upper()}USDT"
    new_frame_metadata = _snapshot_frame_metadata(df)
    try:
        for file_format in formats:
            path = _output_path(symbol_key, timeframe, file_format)
            assert_snapshot_transaction_clear(path)
            tmp, new_bytes = _stage_output(df, path, file_format)
            try:
                prior_bytes = path.read_bytes() if path.exists() else None
            except BaseException:
                if tmp.exists():
                    tmp.unlink()
                raise
            staged.append(
                {
                    "format": file_format,
                    "path": path,
                    "tmp": tmp,
                    "new_bytes": new_bytes,
                    "prior_bytes": prior_bytes,
                    "prior_archive_path": None,
                }
            )

        # Archive every old and new version before publishing any canonical
        # output. This keeps all canonical files intact if any archive fails.
        for output in staged:
            file_format = output["format"]
            path = output["path"]
            prior_bytes = output["prior_bytes"]
            new_bytes = output["new_bytes"]
            old_hash = sha256_bytes(prior_bytes) if prior_bytes is not None else None
            new_hash = sha256_bytes(new_bytes)

            if prior_bytes is not None and prior_bytes != new_bytes:
                old_frame = _snapshot_frame_from_bytes(prior_bytes, file_format)
                old_artifact = archive_snapshot(
                    path.parent,
                    prior_bytes,
                    symbol=symbol,
                    timeframe=timeframe,
                    file_format=file_format,
                    **_snapshot_frame_metadata(old_frame),
                    parent_hash=None,
                )
                output["prior_archive_path"] = old_artifact.content_path

            archive_snapshot(
                path.parent,
                new_bytes,
                symbol=symbol,
                timeframe=timeframe,
                file_format=file_format,
                **new_frame_metadata,
                parent_hash=old_hash if old_hash is not None and old_hash != new_hash else None,
            )

        needs_publication = any(output["prior_bytes"] != output["new_bytes"] for output in staged)
        marker_path: Path | None = None
        if output_format == "both" and needs_publication:
            transaction_outputs = []
            for output in staged:
                prior_bytes = output["prior_bytes"]
                archived_path = output["prior_archive_path"]
                transaction_outputs.append(
                    {
                        "canonical_name": output["path"].name,
                        "format": output["format"],
                        "prior_sha256": sha256_bytes(prior_bytes) if prior_bytes is not None else None,
                        "prior_snapshot": (
                            str(Path(archived_path).relative_to(output["path"].parent)).replace("\\", "/")
                            if archived_path is not None
                            else None
                        ),
                        "new_sha256": sha256_bytes(output["new_bytes"]),
                    }
                )
            marker_path = write_snapshot_transaction_marker(
                staged[0]["path"],
                {
                    "version": 1,
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "outputs": transaction_outputs,
                },
            )

        written: list[Path] = []
        published_paths: list[Path] = []
        failed_path = staged[0]["path"]
        try:
            for output in staged:
                path = output["path"]
                failed_path = path
                if output["prior_bytes"] != output["new_bytes"]:
                    _publish_staged_output(output["tmp"], path, output["prior_bytes"])
                    published_paths.append(path)
                written.append(path)

            for output in staged:
                actual_bytes = output["path"].read_bytes() if output["path"].exists() else None
                if actual_bytes != output["new_bytes"]:
                    failed_path = output["path"]
                    raise RuntimeError(f"published historical bytes failed verification: {failed_path}")
        except Exception as exc:
            if marker_path is not None:
                try:
                    _rollback_staged_outputs(staged)
                except Exception as rollback_error:
                    published_now: list[Path] = []
                    uncertain_paths: list[Path] = []
                    for output in staged:
                        try:
                            current_bytes = output["path"].read_bytes() if output["path"].exists() else None
                        except OSError:
                            uncertain_paths.append(output["path"])
                        else:
                            if current_bytes not in (output["prior_bytes"], output["new_bytes"]):
                                uncertain_paths.append(output["path"])
                            elif current_bytes == output["new_bytes"] and current_bytes != output["prior_bytes"]:
                                published_now.append(output["path"])
                    raise HistoricalOutputPublicationError(
                        failed_path=failed_path,
                        published_paths=published_now,
                        uncertain_paths=uncertain_paths,
                        reason=f"{type(exc).__name__}: {exc}",
                        rollback_error=rollback_error,
                    ) from exc
                clear_snapshot_transaction_marker(staged[0]["path"])
                raise HistoricalOutputPublicationError(
                    failed_path=failed_path,
                    published_paths=[],
                    uncertain_paths=[],
                    reason=f"{type(exc).__name__}: {exc}",
                    rollback_succeeded=True,
                ) from exc

            uncertain_paths = []
            try:
                current_bytes = failed_path.read_bytes() if failed_path.exists() else None
            except OSError:
                current_bytes = None
                uncertain_paths.append(failed_path)
            else:
                for output in staged:
                    path = output["path"]
                    try:
                        candidate_bytes = path.read_bytes() if path.exists() else None
                    except OSError:
                        uncertain_paths.append(path)
                        continue
                    if candidate_bytes not in (output["prior_bytes"], output["new_bytes"]):
                        uncertain_paths.append(path)
                    elif candidate_bytes == output["new_bytes"] and candidate_bytes != output["prior_bytes"]:
                        published_paths.append(path)
            raise HistoricalOutputPublicationError(
                failed_path=failed_path,
                published_paths=published_paths,
                uncertain_paths=uncertain_paths,
                reason=f"{type(exc).__name__}: {exc}",
            ) from exc

        if marker_path is not None:
            clear_snapshot_transaction_marker(staged[0]["path"])
        return written
    finally:
        for output in staged:
            tmp = output["tmp"]
            if tmp.exists():
                tmp.unlink()


def _direct_rest_klines(params: dict[str, Any]) -> list[list[Any]]:
    query = urllib_parse.urlencode(params)
    req = urllib_request.Request(
        f"https://fapi.binance.com/fapi/v1/klines?{query}",
        headers={"User-Agent": "TradeBOTU/1.0"},
    )
    with urllib_request.urlopen(req, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, list):
        raise RuntimeError(f"unexpected Binance response for klines: {payload}")
    return payload


def _fetch_raw_klines(
    exchange,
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
                raw = _direct_rest_klines(params) if exchange is None else exchange.fapiPublicGetKlines(params)
                break
            except tuple(
                item
                for item in (
                    getattr(ccxt, "RequestTimeout", None) if ccxt is not None else None,
                    getattr(ccxt, "NetworkError", None) if ccxt is not None else None,
                    getattr(ccxt, "ExchangeNotAvailable", None) if ccxt is not None else None,
                    urllib_error.URLError,
                    TimeoutError,
                )
                if item is not None
            ) as exc:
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
    timeframe: str = "1h",
    full: bool = False,
    output_format: str = "parquet",
    dry_run: bool = False,
) -> pd.DataFrame | None:
    symbol_key = symbol_key.upper()
    if symbol_key not in SYMBOLS:
        logger.error(f"unknown symbol: {symbol_key}. Supported: {list(SYMBOLS)}")
        return None
    _timeframe_ms(timeframe)
    if output_format not in {"parquet", "csv", "both"}:
        raise ValueError("output_format must be one of: parquet, csv, both")
    lock_path = _output_path(symbol_key, timeframe, "parquet")
    with snapshot_writer_lock(lock_path):
        return _update_symbol_locked(
            symbol_key,
            days=days,
            timeframe=timeframe,
            full=full,
            output_format=output_format,
            dry_run=dry_run,
        )


def _update_symbol_locked(
    symbol_key: str,
    days: int = 900,
    timeframe: str = "1h",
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

    exchange = None if ccxt is None else ccxt.binance(
        {"enableRateLimit": True, "timeout": 30_000, "options": {"defaultType": "future"}}
    )
    binance_symbol = ccxt_symbol.replace("/", "")

    logger.info(f"Fetching {symbol_key}USDT {timeframe}: {start_reason}")
    try:
        raw = _fetch_raw_klines(exchange, binance_symbol, timeframe, start_ms, end_ms)
    except tuple(
        item
        for item in (
            getattr(ccxt, "RequestTimeout", None) if ccxt is not None else None,
            getattr(ccxt, "NetworkError", None) if ccxt is not None else None,
            getattr(ccxt, "ExchangeNotAvailable", None) if ccxt is not None else None,
            urllib_error.URLError,
        )
        if item is not None
    ) as exc:
        logger.error(
            f"Binance Futures data fetch failed for {symbol_key}USDT {timeframe}: "
            f"{type(exc).__name__}. Existing data was not modified."
        )
        return None
    if not raw:
        logger.error(f"no candles fetched for {symbol_key}USDT {timeframe}")
        return None

    try:
        fetched = _filter_closed_candles(_raw_to_frame(raw), timeframe)
        if not fetched.empty and fetched["timestamp"].max() >= pd.Timestamp(datetime.now(timezone.utc)).floor(pd.to_timedelta(tf_ms, unit="ms")).tz_localize(None):
            logger.error("open/incomplete candle detected after closed-candle filtering")
            return None
        if full or existing.empty:
            merged = fetched
        else:
            merged = pd.concat([existing, fetched], ignore_index=True)
            merged = _normalize_frame(merged)
    except (TypeError, ValueError) as exc:
        logger.error(
            f"historical normalization failed for {symbol_key}USDT {timeframe}: "
            f"{type(exc).__name__}: {exc}. Existing data was not modified."
        )
        return None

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

    written = _write_outputs_locked(merged, symbol_key, timeframe, output_format)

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
    parser.add_argument("--timeframe", type=str, default="1h", help="Timeframe, e.g. 1h")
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
