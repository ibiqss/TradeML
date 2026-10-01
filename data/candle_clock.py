"""Shared UTC candle clock validation for historical and future live adapters.

Historical candle files contain bar-open timestamps.  Naive timestamps in
those files are explicitly interpreted as UTC.  Their close time is derived
from the declared timeframe; this is an availability assumption, not an
observed receipt timestamp or proof of point-in-time availability.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from numbers import Real
from typing import Any

import pandas as pd

from data.historical_schema import normalize_timestamp_series


HISTORICAL_AVAILABILITY_BASIS = "bar-close-assumed"
OBSERVED_AVAILABILITY_BASIS = "observed-receipt"


@dataclass(frozen=True)
class CandleClock:
    """UTC-aware candle times and availability provenance."""

    timeframe: str
    bar_open_utc: pd.DatetimeIndex
    bar_close_utc: pd.DatetimeIndex
    decision_at_utc: pd.Timestamp | None
    availability_basis: str
    observed_available_at_utc: pd.DatetimeIndex | None


def _timeframe_duration(timeframe: str) -> tuple[str, pd.Timedelta]:
    if not isinstance(timeframe, str):
        raise ValueError("timeframe is required for candle clock validation")

    normalized = timeframe.strip().lower()
    match = re.fullmatch(r"([1-9]\d*)(m|h|d|w)", normalized)
    if match is None:
        raise ValueError(f"invalid or unsupported candle timeframe: {timeframe!r}")

    amount = int(match.group(1))
    seconds_per_unit = {"m": 60, "h": 3_600, "d": 86_400, "w": 604_800}
    try:
        duration = pd.Timedelta(amount * seconds_per_unit[match.group(2)], unit="s")
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"invalid or unsupported candle timeframe: {timeframe!r}") from exc
    return normalized, duration


def _utc_index(values: Any, *, label: str) -> pd.DatetimeIndex:
    try:
        # Use the repository's magnitude-aware epoch adapter: exchange CSVs
        # may store milliseconds, which pd.to_datetime would otherwise read
        # as nanoseconds when no unit is supplied.
        normalized = normalize_timestamp_series(values)
        parsed = pd.to_datetime(normalized, errors="coerce", utc=True)
        result = pd.DatetimeIndex(parsed)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} contains an invalid timestamp") from exc
    if result.isna().any():
        raise ValueError(f"{label} contains a missing timestamp")
    return result


def _observed_utc_index(values: Any, *, label: str) -> pd.DatetimeIndex:
    """Parse observed timestamps without applying the legacy naive-UTC adapter.

    Historical candle-open columns may be UTC-naive for compatibility. A
    receipt timestamp is evidence about when a source actually arrived, so a
    naive wall clock cannot be promoted to observed UTC availability.
    Numeric exchange epochs remain unambiguous and use the magnitude-aware
    parser shared with historical inputs.
    """

    source = values.copy() if isinstance(values, pd.Series) else pd.Series(values)
    for value in source.tolist():
        if pd.isna(value) or (isinstance(value, Real) and not isinstance(value, bool)):
            continue
        try:
            parsed = pd.Timestamp(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label} contains an invalid timestamp") from exc
        if parsed.tzinfo is None:
            raise ValueError(f"{label} must be timezone-aware; naive receipt time is not evidence")
    return _utc_index(source, label=label)


def _decision_timestamp(decision_at: Any, as_of: Any) -> pd.Timestamp | None:
    if decision_at is not None and as_of is not None:
        raise ValueError("provide only one of decision_at or as_of")
    raw = decision_at if decision_at is not None else as_of
    if raw is None:
        return None

    try:
        result = pd.Timestamp(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("decision_at must be a valid timezone-aware timestamp") from exc
    if pd.isna(result) or result.tzinfo is None:
        raise ValueError("decision_at must be a valid timezone-aware timestamp")
    return result.tz_convert("UTC")


def validate_candle_clock(
    frame: pd.DataFrame,
    timeframe: str,
    *,
    timestamp_column: str | None = "timestamp",
    decision_at: Any = None,
    as_of: Any = None,
    observed_available_at: Any = None,
) -> CandleClock:
    """Validate raw candle order/spacing and return its UTC-aware clock.

    ``timestamp_column=None`` reads candle opens from a ``DatetimeIndex``.
    Naive candle opens are interpreted as UTC.  The function never sorts the
    input: raw order, uniqueness, and continuity are checked as supplied.

    ``decision_at`` (or its ``as_of`` alias) must be timezone-aware.  Every
    candle close must be at or before it; rows are rejected rather than
    truncated.  Historical callers should omit ``observed_available_at``:
    the close-derived availability basis is then labeled
    ``bar-close-assumed`` and no receipt time is fabricated.
    """

    if not isinstance(frame, pd.DataFrame):
        raise ValueError("candle clock requires a pandas DataFrame")
    if frame.empty:
        raise ValueError("candle clock cannot validate an empty dataset")

    normalized_timeframe, duration = _timeframe_duration(timeframe)
    if timestamp_column is None:
        if not isinstance(frame.index, pd.DatetimeIndex):
            raise ValueError("candle clock requires a DatetimeIndex")
        raw_opens = frame.index
    else:
        if timestamp_column not in frame.columns:
            raise ValueError(f"candle clock is missing timestamp column {timestamp_column!r}")
        raw_opens = frame[timestamp_column]

    opens = _utc_index(raw_opens, label="candle open timestamps")
    if opens.has_duplicates:
        raise ValueError("candle open timestamps contain duplicates")
    if not opens.is_monotonic_increasing:
        raise ValueError("candle open timestamps are out of order")
    # Binance minute/hour/day candles start on UTC timeframe boundaries.  A
    # perfectly spaced series shifted by half a bar is still not canonical.
    # Weekly exchange anchors vary, so weekly alignment is left to its source
    # contract rather than assuming Unix-epoch alignment here.
    if not normalized_timeframe.endswith("w") and (opens.asi8 % duration.value != 0).any():
        raise ValueError("candle open timestamps are not aligned to timeframe")

    if len(opens) > 1:
        intervals = opens[1:] - opens[:-1]
        discontinuities = int((intervals != duration).sum())
        if discontinuities:
            raise ValueError(
                f"candle timestamp continuity has {discontinuities} non-{normalized_timeframe} intervals"
            )

    closes = opens + duration
    decision = _decision_timestamp(decision_at, as_of)

    observed = None
    availability_basis = HISTORICAL_AVAILABILITY_BASIS
    if observed_available_at is not None:
        observed = _observed_utc_index(
            observed_available_at, label="observed availability timestamps"
        )
        if len(observed) != len(opens):
            raise ValueError("observed availability timestamps must match the candle count")
        early_receipts = observed < closes
        if early_receipts.any():
            raise ValueError(
                f"{int(early_receipts.sum())} observed availability timestamp(s) precede bar_close_utc"
            )
        availability_basis = OBSERVED_AVAILABILITY_BASIS

    if decision is not None:
        future_closes = closes > decision
        if future_closes.any():
            raise ValueError(
                f"{int(future_closes.sum())} candle(s) close after decision_at"
            )
        if observed is not None:
            future_receipts = observed > decision
            if future_receipts.any():
                raise ValueError(
                    f"{int(future_receipts.sum())} candle(s) were received after decision_at"
                )

    return CandleClock(
        timeframe=normalized_timeframe,
        bar_open_utc=opens,
        bar_close_utc=closes,
        decision_at_utc=decision,
        availability_basis=availability_basis,
        observed_available_at_utc=observed,
    )
