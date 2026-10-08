"""Hash-bound, read-only access to inputs registered for a research trial."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from io import BytesIO, TextIOWrapper
import csv
import hashlib
import json
import ntpath
from pathlib import Path, PurePosixPath
import re
from numbers import Real
from typing import Any

import pandas as pd

from analysis.strategy_factory import research_governance
from data.historical_loader import read_historical_table


_SYMBOL_FILENAME_RE = re.compile(
    r"(?:^|_)([A-Z0-9]+)USDT_([1-9][0-9]*[MHDW])(?:_|$)",
    re.IGNORECASE,
)
_TIMEFRAME_RE = re.compile(r"([1-9][0-9]*)([mhdw])", re.IGNORECASE)


def _snapshot_reference(reference: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if not isinstance(reference, Mapping):
        raise ValueError("registered input reference must be an object")
    snapshot = dict(reference)
    if any(not isinstance(key, str) for key in snapshot):
        raise ValueError("registered input reference keys must be strings")
    try:
        encoded = json.dumps(
            snapshot,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("registered input reference must contain JSON values") from exc
    return json.loads(encoded), encoded


def _reference_path_key(reference: Mapping[str, Any]) -> str | None:
    relative = reference.get("path")
    if not isinstance(relative, str) or not relative:
        return None
    # Governance accepts slash and backslash spellings for registered paths.
    # Compare them as Windows paths because this workspace is Windows based and
    # case-only path variants must not create ambiguous input identities.
    return ntpath.normcase(ntpath.normpath(relative.replace("/", "\\")))


@dataclass(frozen=True)
class VerifiedRegisteredInput:
    """One registered ref paired with the exact bytes verified for that ref."""

    _reference_json: str = field(repr=False)
    path: Path
    verified_bytes: bytes = field(repr=False)

    @property
    def reference(self) -> dict[str, Any]:
        """Return a copy of the complete registered reference."""

        return json.loads(self._reference_json)

    @property
    def sha256(self) -> str:
        return self.reference["sha256"]


@dataclass(frozen=True)
class ContextTableResult:
    """A parsed registered context table and its point-in-time evidence state."""

    frame: pd.DataFrame
    point_in_time_status: str
    point_in_time_eligible: bool
    available_at: pd.Series | None = None
    decision_at: pd.Series | None = None


@dataclass(frozen=True)
class RegisteredTrialInputs:
    """Verified trial inputs with exact-reference lookup and no path fallback."""

    _entries: tuple[VerifiedRegisteredInput, ...] = field(repr=False)

    @property
    def verified_inputs(self) -> tuple[VerifiedRegisteredInput, ...]:
        """Inputs in registration order, each exposing its ref and verified bytes."""

        return self._entries

    def require(self, exact_reference: Mapping[str, Any]) -> VerifiedRegisteredInput:
        """Resolve only a complete registered reference, never a path alone."""

        _, identity = _snapshot_reference(exact_reference)
        matches = [entry for entry in self._entries if entry._reference_json == identity]
        if len(matches) != 1:
            raise ValueError("reference is not one exact registered input")
        return matches[0]

    def load_ohlcv(
        self,
        exact_reference: Mapping[str, Any],
        *,
        timeframe: str,
        naive_timezone: str | None = None,
        decision_at: Any = None,
        as_of: Any = None,
        observed_available_at_column: str | None = None,
        expected_symbol: str | None = None,
        scope_start: Any = None,
        scope_end: Any = None,
        decision_clock_policy: str = "nominal_close_v1",
    ) -> pd.DataFrame:
        """Strictly load one exact registered OHLCV ref from its verified bytes.

        When both scope bounds are supplied, the returned frame is the exact
        half-open ``[scope_start, scope_end)`` candle grid.  The registered file
        may contain additional rows outside that interval.
        """

        if decision_clock_policy not in {"nominal_close_v1", "observed_receipt_next_open_v1"}:
            raise ValueError("unsupported registered decision clock policy")
        entry = self.require(exact_reference)
        if entry.path.suffix.lower() not in {".csv", ".parquet"}:
            raise ValueError("registered OHLCV input must be CSV or Parquet")
        if not isinstance(timeframe, str) or not timeframe.strip():
            raise ValueError("timeframe is required for registered OHLCV input")
        if hashlib.sha256(entry.verified_bytes).hexdigest() != entry.sha256:
            raise ValueError("registered OHLCV captured input SHA-256 mismatch")
        if naive_timezone is not None and naive_timezone != "UTC":
            raise ValueError("registered OHLCV naive timestamps support only explicit UTC")

        if _raw_ohlcv_has_naive_timestamps(entry):
            if naive_timezone is None:
                raise ValueError(
                    "registered OHLCV timezone-naive timestamps require an explicit "
                    "naive_timezone='UTC' policy"
                )

        declared_availability = entry.reference.get("availability_column")
        if declared_availability is not None and (
            not isinstance(declared_availability, str) or not declared_availability.strip()
        ):
            raise ValueError("registered OHLCV availability_column metadata is malformed")
        if observed_available_at_column is None:
            observed_available_at_column = declared_availability
        elif (
            declared_availability is not None
            and observed_available_at_column != declared_availability
        ):
            raise ValueError("registered OHLCV availability column conflicts with reference metadata")

        _verify_expected_symbol(entry.reference, expected_symbol)
        frame = read_historical_table(
            entry.path,
            timeframe=timeframe,
            strict=True,
            decision_at=decision_at,
            as_of=as_of,
            observed_available_at_column=observed_available_at_column,
            verified_bytes=entry.verified_bytes,
            expected_sha256=entry.sha256,
        )

        if observed_available_at_column is not None:
            raw_observed = frame.attrs.get("observed_available_at")
            if raw_observed is None:
                raise ValueError("registered OHLCV observed availability evidence is missing")
            if "timestamp" in frame.columns:
                candle_opens = pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], utc=True))
            else:
                candle_opens = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True))
            observed = pd.DatetimeIndex(pd.to_datetime(raw_observed, utc=True))
            if len(observed) != len(candle_opens):
                raise ValueError("registered OHLCV observed availability is not row-aligned")
            row_decisions = candle_opens + _context_delta(timeframe)
            if decision_clock_policy == "nominal_close_v1" and (observed > row_decisions).any():
                raise ValueError(
                    "registered OHLCV observed availability is after decision_at for its row"
                )
            frame.attrs["registered_decision_at"] = tuple(
                stamp.isoformat() for stamp in (observed if decision_clock_policy == "observed_receipt_next_open_v1" else row_decisions)
            )

        if (scope_start is None) != (scope_end is None):
            raise ValueError("scope_start and scope_end must be provided together")
        if scope_start is not None:
            frame = _exact_scope_frame(
                frame,
                timeframe=timeframe,
                scope_start=scope_start,
                scope_end=scope_end,
            )
        return frame

    def load_context_table(
        self,
        exact_reference: Mapping[str, Any],
        *,
        timestamp_column: str,
        expected_symbol: str | None = None,
        availability_column: str | None = None,
        decision_at: Any = None,
        naive_timezone: str | None = None,
        scope_start: Any = None,
        scope_end: Any = None,
        expected_delta: Any = None,
        require_point_in_time: bool = False,
    ) -> ContextTableResult:
        """Load a generic context table only from its captured, verified bytes.

        Scope bounds are half-open. When ``expected_delta`` is supplied, the
        selected table must exactly cover that scope without gaps (or, without
        a scope, have no gaps between adjacent rows).
        """

        entry = self.require(exact_reference)
        suffix = entry.path.suffix.lower()
        if suffix not in {".csv", ".parquet"}:
            raise ValueError("registered context input must be CSV or Parquet")
        if not isinstance(timestamp_column, str) or not timestamp_column.strip():
            raise ValueError("timestamp_column is required for registered context input")
        if (scope_start is None) != (scope_end is None):
            raise ValueError("scope_start and scope_end must be provided together")
        if not isinstance(require_point_in_time, bool):
            raise ValueError("require_point_in_time must be a boolean")
        if naive_timezone is not None and (
            not isinstance(naive_timezone, str) or not naive_timezone.strip()
        ):
            raise ValueError("naive_timezone must be a non-empty timezone name")

        try:
            if suffix == ".csv":
                header_stream = TextIOWrapper(
                    BytesIO(entry.verified_bytes), encoding="utf-8-sig", newline=""
                )
                try:
                    header = next(csv.reader(header_stream), None)
                    if not header:
                        raise ValueError("registered context CSV has no header")
                    _validate_context_columns(header)
                    for row_number, row in enumerate(csv.reader(header_stream), start=2):
                        if not row:
                            continue
                        if len(row) != len(header):
                            raise ValueError(
                                "registered context CSV row width differs from its header "
                                f"at row {row_number}"
                            )
                finally:
                    header_stream.close()
                frame = pd.read_csv(BytesIO(entry.verified_bytes))
            else:
                frame = pd.read_parquet(BytesIO(entry.verified_bytes))
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("registered context table could not be parsed") from exc

        _validate_context_columns(list(frame.columns))
        if timestamp_column not in frame.columns:
            raise ValueError(f"registered context table is missing {timestamp_column!r}")
        if availability_column is not None and (
            not isinstance(availability_column, str) or not availability_column.strip()
        ):
            raise ValueError("availability_column must be a non-empty column name")
        if availability_column is not None and availability_column not in frame.columns:
            raise ValueError(
                f"registered context table is missing {availability_column!r}"
            )
        if frame.empty:
            raise ValueError("registered context table has no timestamp rows")

        frame = frame.copy()
        frame[timestamp_column] = _parse_context_timestamps(
            frame[timestamp_column],
            label=timestamp_column,
            naive_timezone=naive_timezone,
        )
        timestamps = pd.DatetimeIndex(frame[timestamp_column])
        if timestamps.has_duplicates:
            raise ValueError(f"registered context table has duplicate {timestamp_column}")
        if not timestamps.is_monotonic_increasing:
            raise ValueError(f"registered context table has out of order {timestamp_column}")

        _verify_context_symbol(entry.reference, frame, expected_symbol)

        available_clocks = None
        if availability_column is not None:
            frame[availability_column] = _parse_context_timestamps(
                frame[availability_column],
                label=availability_column,
                naive_timezone=naive_timezone,
            )
            available_clocks = frame[availability_column].copy()
        decision_clocks = _context_decision_clocks(
            decision_at,
            frame,
            timestamp_column=timestamp_column,
            availability_column=availability_column,
            naive_timezone=naive_timezone,
        )
        if available_clocks is not None and decision_clocks is not None and (
            available_clocks.array > decision_clocks.array
        ).any():
            raise ValueError(
                "registered context availability is after decision_at for its row"
            )

        start = end = None
        if scope_start is not None:
            start = _context_timestamp(
                scope_start, "scope_start", naive_timezone=naive_timezone
            )
            end = _context_timestamp(scope_end, "scope_end", naive_timezone=naive_timezone)
            if end <= start:
                raise ValueError("scope_end must be later than scope_start")
            keep = (frame[timestamp_column] >= start) & (frame[timestamp_column] < end)
            frame = frame.loc[keep].copy()
            if available_clocks is not None:
                available_clocks = available_clocks.loc[keep]
            if decision_clocks is not None:
                decision_clocks = decision_clocks.loc[keep]
            if frame.empty:
                raise ValueError("registered context table has no rows in the requested scope")

        delta = _context_delta(expected_delta) if expected_delta is not None else None
        if delta is not None:
            _verify_context_continuity(
                frame,
                timestamp_column=timestamp_column,
                expected_delta=delta,
                scope_start=start,
                scope_end=end,
            )

        if availability_column is None:
            point_in_time_status = "UNKNOWN"
            point_in_time_eligible = False
        else:
            if decision_clocks is None:
                point_in_time_status = "NOT_CHECKED"
                point_in_time_eligible = False
            else:
                point_in_time_status = "VERIFIED"
                point_in_time_eligible = True

        if require_point_in_time and not point_in_time_eligible:
            raise ValueError(
                "registered context table is not point-in-time eligible "
                f"({point_in_time_status})"
            )

        return ContextTableResult(
            frame=frame.reset_index(drop=True),
            point_in_time_status=point_in_time_status,
            point_in_time_eligible=point_in_time_eligible,
            available_at=(
                available_clocks.reset_index(drop=True)
                if available_clocks is not None
                else None
            ),
            decision_at=(
                decision_clocks.reset_index(drop=True)
                if decision_clocks is not None
                else None
            ),
        )


def verify_registered_inputs(
    project_root: str | Path,
    registered_refs: Iterable[Mapping[str, Any]],
) -> RegisteredTrialInputs:
    """Capture all registered input bytes after governance root/hash checks."""

    if isinstance(registered_refs, (str, bytes, Mapping)):
        raise ValueError("registered input references must be a non-empty sequence")
    try:
        references = list(registered_refs)
    except TypeError as exc:
        raise ValueError("registered input references must be iterable") from exc
    if not references:
        raise ValueError("at least one registered input reference is required")

    snapshots: list[tuple[dict[str, Any], str]] = []
    path_hashes: dict[str, str] = {}
    for reference in references:
        if not isinstance(reference, Mapping):
            raise ValueError("registered input reference must be an object")
        snapshot, identity = _snapshot_reference(reference)
        path_key = _reference_path_key(snapshot)
        if path_key is not None:
            digest = snapshot.get("sha256")
            if path_key in path_hashes:
                if path_hashes[path_key] != digest:
                    raise ValueError("conflicting SHA-256 values for a registered input path")
                raise ValueError("duplicate registered input path")
            path_hashes[path_key] = digest
        snapshots.append((snapshot, identity))

    entries: list[VerifiedRegisteredInput] = []
    root = Path(project_root)
    for snapshot, identity in snapshots:
        path, raw = research_governance._read_verified_bytes(
            root,
            snapshot,
            "registered trial input",
        )
        entries.append(
            VerifiedRegisteredInput(
                _reference_json=identity,
                path=path,
                verified_bytes=raw,
            )
        )
    return RegisteredTrialInputs(_entries=tuple(entries))


def _canonical_symbol(value: str) -> str:
    symbol = value.strip().upper()
    if symbol.endswith("/USDT"):
        symbol = symbol[:-5]
    elif symbol.endswith("USDT"):
        symbol = symbol[:-4]
    if not symbol:
        raise ValueError("expected symbol must be non-empty")
    return symbol


def _raw_ohlcv_has_naive_timestamps(entry: VerifiedRegisteredInput) -> bool:
    """Detect legacy naive candle timestamps before the historical loader UTC-normalizes them."""

    try:
        if entry.path.suffix.lower() == ".csv":
            table = pd.read_csv(BytesIO(entry.verified_bytes))
        else:
            table = pd.read_parquet(BytesIO(entry.verified_bytes))
    except Exception as exc:
        raise ValueError("registered OHLCV input could not be inspected for timestamp policy") from exc
    if "timestamp" not in table.columns:
        return False  # The strict historical loader reports the missing column.

    for value in table["timestamp"]:
        if pd.isna(value):
            continue  # The strict historical loader rejects missing timestamps.
        if isinstance(value, Real) and not isinstance(value, bool):
            continue  # Exchange epoch timestamps are absolute, not timezone-naive.
        try:
            stamp = pd.Timestamp(value)
        except (TypeError, ValueError, OverflowError):
            continue  # The strict historical loader reports malformed timestamps.
        if stamp.tzinfo is None:
            return True
    return False


def _verify_expected_symbol(
    reference: Mapping[str, Any],
    expected_symbol: str | None,
) -> None:
    declared_symbol = reference.get("symbol")
    if declared_symbol is not None and (
        not isinstance(declared_symbol, str) or not declared_symbol.strip()
    ):
        raise ValueError("registered input symbol metadata is malformed")

    requested = (
        _canonical_symbol(expected_symbol)
        if expected_symbol is not None
        else None
    )
    declared = (
        _canonical_symbol(declared_symbol)
        if isinstance(declared_symbol, str)
        else None
    )
    if requested is not None and declared is not None and requested != declared:
        raise ValueError("registered input symbol does not match expected symbol")

    relative = reference.get("path")
    if not isinstance(relative, str):
        if requested is not None and declared is None:
            raise ValueError("registered OHLCV symbol cannot be verified from reference metadata or path")
        return
    filename = PurePosixPath(relative.replace("\\", "/")).stem.upper()
    encoded = _SYMBOL_FILENAME_RE.search(filename)
    if encoded is None:
        if requested is not None and declared is None:
            raise ValueError("registered OHLCV symbol cannot be verified from reference metadata or path")
        return
    filename_symbol = encoded.group(1).upper()
    for expected in (requested, declared):
        if expected is not None and filename_symbol != expected:
            raise ValueError("registered OHLCV path symbol does not match expected symbol")


def _validate_context_columns(columns: list[Any]) -> None:
    if any(not isinstance(column, str) or not column.strip() for column in columns):
        raise ValueError("registered context table has missing or invalid column names")
    if len(set(columns)) != len(columns):
        raise ValueError("registered context table has duplicate columns")


def _path_context_symbol(reference: Mapping[str, Any]) -> str | None:
    relative = reference.get("path")
    if not isinstance(relative, str) or not relative:
        return None
    filename = PurePosixPath(relative.replace("\\", "/")).stem.upper()
    encoded = _SYMBOL_FILENAME_RE.search(filename)
    if encoded is not None:
        return encoded.group(1).upper()

    # Context files do not always include a timeframe suffix, but a quote
    # currency suffix still gives an unambiguous asset token (for example,
    # ``SOLUSDT_context``).
    candidates = {
        token[:-4]
        for token in re.findall(r"[A-Z0-9]+", filename)
        if token.endswith("USDT") and len(token) > 4
    }
    if len(candidates) > 1:
        raise ValueError("registered context path contains ambiguous symbols")
    return next(iter(candidates), None)


def _verify_context_symbol(
    reference: Mapping[str, Any],
    frame: pd.DataFrame,
    expected_symbol: str | None,
) -> None:
    declared_value = reference.get("symbol")
    if declared_value is not None and (
        not isinstance(declared_value, str) or not declared_value.strip()
    ):
        raise ValueError("registered input symbol metadata is malformed")

    requested = _canonical_symbol(expected_symbol) if expected_symbol is not None else None
    declared = (
        _canonical_symbol(declared_value)
        if isinstance(declared_value, str)
        else None
    )
    path_symbol = _path_context_symbol(reference)
    if declared is not None and path_symbol is not None and declared != path_symbol:
        raise ValueError("registered context path symbol does not match reference symbol")

    target = requested if requested is not None else declared
    if target is None:
        target = path_symbol
    if target is not None and path_symbol is not None and target != path_symbol:
        raise ValueError("registered context path symbol does not match expected symbol")
    if requested is not None and declared is not None and requested != declared:
        raise ValueError("registered input symbol does not match expected symbol")

    has_symbol_column = "symbol" in frame.columns
    if has_symbol_column:
        values: list[str] = []
        for value in frame["symbol"]:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("registered context symbol column has invalid values")
            values.append(_canonical_symbol(value))
        if target is not None and any(value != target for value in values):
            raise ValueError("registered context symbol column does not match expected symbol")
        if declared is None and path_symbol is None and len(set(values)) == 1:
            target = values[0]

    if requested is not None and declared is None and path_symbol is None and not has_symbol_column:
        raise ValueError(
            "registered context symbol cannot be verified from column, reference, or path"
        )


def _context_timestamp(
    value: Any,
    label: str,
    *,
    naive_timezone: str | None,
) -> pd.Timestamp:
    if value is None or isinstance(value, (int, float, bool)):
        raise ValueError(f"{label} must be a valid timestamp")
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a valid timestamp") from exc
    if pd.isna(timestamp):
        raise ValueError(f"{label} must be a valid timestamp")
    if timestamp.tzinfo is None:
        if naive_timezone is None:
            raise ValueError(f"{label} is timezone-naive; supply naive_timezone explicitly")
        try:
            timestamp = timestamp.tz_localize(naive_timezone)
        except Exception as exc:
            # pandas delegates timezone localization to pytz/zoneinfo; DST
            # ambiguity and nonexistent local times use backend-specific
            # exception types, all of which must fail under one contract.
            raise ValueError(f"{label} has an invalid timezone-naive timestamp") from exc
    return timestamp.tz_convert("UTC")


def _parse_context_timestamps(
    values: pd.Series,
    *,
    label: str,
    naive_timezone: str | None,
) -> pd.Series:
    parsed: list[pd.Timestamp] = []
    for index, value in values.items():
        try:
            timestamp = _context_timestamp(
                value,
                f"{label}[{index}]",
                naive_timezone=naive_timezone,
            )
        except ValueError as exc:
            raise ValueError(
                f"registered context table has missing or invalid {label}: {exc}"
            ) from exc
        parsed.append(timestamp)
    return pd.Series(pd.DatetimeIndex(parsed), index=values.index, name=values.name)


def _context_decision_clocks(
    value: Any,
    frame: pd.DataFrame,
    *,
    timestamp_column: str,
    availability_column: str | None,
    naive_timezone: str | None,
) -> pd.Series | None:
    if value is None:
        return None

    if isinstance(value, str) and value in frame.columns:
        if value == timestamp_column or value == availability_column:
            raise ValueError("decision_at column must be distinct from event and availability columns")
        raw_values = frame[value]
        return _parse_context_timestamps(
            raw_values,
            label=value,
            naive_timezone=naive_timezone,
        )

    if isinstance(value, pd.Series):
        if len(value) != len(frame) or not value.index.equals(frame.index):
            raise ValueError("decision_at Series must be row-aligned with the context table")
        raw_values = value
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if len(value) != len(frame):
            raise ValueError("decision_at sequence must have one value per context row")
        raw_values = pd.Series(value, index=frame.index, name="decision_at")
    else:
        scalar_clock = _context_timestamp(
            value,
            "decision_at",
            naive_timezone=naive_timezone,
        )
        if len(frame) != 1:
            return None
        return pd.Series([scalar_clock], index=frame.index, name="decision_at")

    return _parse_context_timestamps(
        raw_values,
        label="decision_at",
        naive_timezone=naive_timezone,
    )


def _context_delta(value: Any) -> pd.Timedelta:
    try:
        if isinstance(value, str):
            fixed_offset = pd.tseries.frequencies.to_offset(value)
            delta = pd.Timedelta(fixed_offset.nanos, unit="ns")
        else:
            delta = pd.Timedelta(value)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("expected_delta must be a positive timedelta") from exc
    if pd.isna(delta) or delta <= pd.Timedelta(0):
        raise ValueError("expected_delta must be a positive timedelta")
    return delta


def _verify_context_continuity(
    frame: pd.DataFrame,
    *,
    timestamp_column: str,
    expected_delta: pd.Timedelta,
    scope_start: pd.Timestamp | None,
    scope_end: pd.Timestamp | None,
) -> None:
    timestamps = pd.DatetimeIndex(frame[timestamp_column])
    if scope_start is None:
        if len(timestamps) < 2:
            return
        if not (timestamps[1:] - timestamps[:-1] == expected_delta).all():
            raise ValueError("registered context table has a continuity gap")
        return

    span = scope_end - scope_start
    if span % expected_delta:
        raise ValueError("context scope is not an exact multiple of expected_delta")
    expected_count = int(span / expected_delta)
    expected = pd.date_range(
        start=scope_start,
        periods=expected_count,
        freq=expected_delta,
    )
    if not timestamps.equals(expected):
        raise ValueError("registered context table does not provide exact scope continuity")


def _scope_timestamp(value: Any, label: str) -> pd.Timestamp:
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a timezone-aware timestamp") from exc
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError(f"{label} must be a timezone-aware timestamp")
    return timestamp.tz_convert("UTC").tz_localize(None)


def _timeframe_delta(timeframe: str) -> pd.Timedelta:
    match = _TIMEFRAME_RE.fullmatch(timeframe.strip().lower())
    if match is None:
        raise ValueError(f"invalid timeframe for exact scope coverage: {timeframe!r}")
    amount = int(match.group(1))
    seconds = {"m": 60, "h": 3600, "d": 86400, "w": 604800}[match.group(2)]
    try:
        return pd.Timedelta(amount * seconds, unit="s")
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"invalid timeframe for exact scope coverage: {timeframe!r}") from exc


def _exact_scope_frame(
    frame: pd.DataFrame,
    *,
    timeframe: str,
    scope_start: Any,
    scope_end: Any,
) -> pd.DataFrame:
    start = _scope_timestamp(scope_start, "scope_start")
    end = _scope_timestamp(scope_end, "scope_end")
    if end <= start:
        raise ValueError("scope_end must be later than scope_start")

    delta = _timeframe_delta(timeframe)
    span_ns = end.value - start.value
    if span_ns % delta.value:
        raise ValueError("scope range is not an exact multiple of timeframe")
    if not timeframe.strip().lower().endswith("w") and start.value % delta.value:
        raise ValueError("scope_start is not aligned to timeframe")

    timestamps = frame["timestamp"]
    scoped = frame.loc[(timestamps >= start) & (timestamps < end)].copy()
    expected_count = span_ns // delta.value
    if len(scoped) != expected_count:
        raise ValueError(
            "registered OHLCV input does not provide exact continuous scope coverage"
        )
    expected = pd.date_range(start=start, periods=expected_count, freq=delta)
    actual = pd.DatetimeIndex(scoped["timestamp"])
    if not actual.equals(expected):
        raise ValueError(
            "registered OHLCV input does not provide exact continuous scope coverage"
        )
    return scoped.reset_index(drop=True)
