# -*- coding: utf-8 -*-
"""Historical OHLCV loader with parquet-first fallback semantics."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import re

import pandas as pd

from data.candle_clock import validate_candle_clock
from data.historical_snapshot_store import (
    assert_snapshot_transaction_clear,
    snapshot_writer_lock,
)
from data.historical_schema import OUTPUT_COLUMNS, normalize_frame, validate_frame


def historical_file_candidates(symbol: str, data_dir: Path, timeframe: str = "1h") -> list[Path]:
    symbol_key = symbol.upper().replace("/USDT", "").replace("USDT", "")
    stem = f"{symbol_key}USDT_{timeframe}"
    return [data_dir / f"{stem}.parquet", data_dir / f"{stem}.csv"]


def resolve_historical_path(symbol: str, data_dir: Path, timeframe: str = "1h") -> Path:
    candidates = historical_file_candidates(symbol, data_dir, timeframe)
    if candidates:
        assert_snapshot_transaction_clear(candidates[0])
    for path in candidates:
        if path.exists():
            return path
    candidates = ", ".join(str(p) for p in historical_file_candidates(symbol, data_dir, timeframe))
    raise FileNotFoundError(f"historical data not found; tried: {candidates}")


def read_historical_table(
    path: Path,
    *,
    timeframe: str | None = None,
    strict: bool = True,
    decision_at=None,
    as_of=None,
    observed_available_at_column: str | None = None,
    verified_bytes: bytes | None = None,
    expected_sha256: str | None = None,
) -> pd.DataFrame:
    # A marker check alone is not enough: a writer could publish and roll
    # back a rejected generation entirely between two reader checks. Hold
    # the same per-symbol/timeframe interprocess lock across the full read.
    with snapshot_writer_lock(path):
        return _read_historical_table_locked(
            path,
            timeframe=timeframe,
            strict=strict,
            decision_at=decision_at,
            as_of=as_of,
            observed_available_at_column=observed_available_at_column,
            verified_bytes=verified_bytes,
            expected_sha256=expected_sha256,
        )


def _read_historical_table_locked(
    path: Path,
    *,
    timeframe: str | None,
    strict: bool,
    decision_at,
    as_of,
    observed_available_at_column: str | None,
    verified_bytes: bytes | None,
    expected_sha256: str | None,
) -> pd.DataFrame:
    assert_snapshot_transaction_clear(path)
    if verified_bytes is not None:
        if not isinstance(verified_bytes, bytes):
            raise TypeError("verified historical input must be bytes")
        if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
            raise ValueError("verified historical input requires a lowercase SHA-256 digest")
        if hashlib.sha256(verified_bytes).hexdigest() != expected_sha256:
            raise ValueError("verified historical input SHA-256 mismatch")
    elif expected_sha256 is not None:
        raise ValueError("expected_sha256 requires verified historical bytes")
    if not strict and (
        decision_at is not None
        or as_of is not None
        or observed_available_at_column is not None
    ):
        raise ValueError("decision/availability clock requires strict historical loading")

    if path.suffix.lower() == ".parquet":
        if verified_bytes is not None:
            # Never fall back to a different path when the caller supplied a
            # hash-bound snapshot; parse precisely those verified bytes.
            df = pd.read_parquet(io.BytesIO(verified_bytes))
        else:
            try:
                df = pd.read_parquet(path)
            except ImportError:
                csv_fallback = path.with_suffix(".csv")
                if not csv_fallback.exists():
                    raise
                df = pd.read_csv(csv_fallback)
    else:
        df = (
            pd.read_csv(io.BytesIO(verified_bytes))
            if verified_bytes is not None
            else pd.read_csv(path)
        )

    # Recheck after I/O so a reader that overlapped publication cannot return
    # data while the multi-format transaction is still marked incomplete.
    assert_snapshot_transaction_clear(path)

    clock = None
    if strict and timeframe is not None:
        # Validate the raw timestamp sequence before normalize_frame can sort it.
        if (
            observed_available_at_column is not None
            and observed_available_at_column not in df.columns
        ):
            raise ValueError(
                f"historical dataset {path} is missing observed availability column "
                f"{observed_available_at_column!r}"
            )
        clock = validate_candle_clock(
            df,
            timeframe,
            decision_at=decision_at,
            as_of=as_of,
            observed_available_at=(
                df[observed_available_at_column]
                if observed_available_at_column is not None
                else None
            ),
        )
    elif (
        decision_at is not None
        or as_of is not None
        or observed_available_at_column is not None
    ):
        raise ValueError("timeframe is required for decision/availability clock validation")

    normalized = normalize_frame(df, strict=strict)
    if strict:
        errors = validate_frame(normalized, timeframe)
        if errors:
            raise ValueError(f"invalid historical dataset {path}: {errors}")
        if clock is not None:
            # DataFrame columns/index stay unchanged; attrs carry scalar-safe
            # provenance. Store receipt times as an immutable tuple in candle
            # order: a Series in DataFrame.attrs breaks pandas equality-based
            # metadata propagation (for example, pd.concat).
            normalized.attrs["availability_basis"] = clock.availability_basis
            normalized.attrs["observed_available_at"] = (
                None
                if clock.observed_available_at_utc is None
                else tuple(
                    stamp.isoformat()
                    for stamp in clock.observed_available_at_utc
                )
            )
    return normalized


def load_historical_ohlcv(
    symbol: str,
    data_dir: Path,
    timeframe: str = "1h",
    *,
    index: bool = True,
    strict: bool = True,
    decision_at=None,
    as_of=None,
    observed_available_at_column: str | None = None,
) -> pd.DataFrame:
    path = resolve_historical_path(symbol, data_dir, timeframe)
    df = read_historical_table(
        path,
        timeframe=timeframe,
        strict=strict,
        decision_at=decision_at,
        as_of=as_of,
        observed_available_at_column=observed_available_at_column,
    )
    if index:
        return df.set_index("timestamp").sort_index()
    return df[OUTPUT_COLUMNS].copy()
