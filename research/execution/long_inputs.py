"""Prepare frozen LONG inputs from a registered, hash-verified byte snapshot.

This is an input adapter only. It does not execute a trial, validate economics,
or establish point-in-time availability for historical context feeds.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import hashlib
from io import BytesIO
from typing import Any, Mapping

import numpy as np
import pandas as pd

from analysis.strategy_factory.registered_trial_inputs import RegisteredTrialInputs
from analysis.strategy_factory import research_governance as gov
from research.features.hourly import _fast_asset_frame_from_frames
from research.features.context import _join_context_from_tables
from research.features.regimes import classify_regimes
from research.strategies.identities import IDS, SYMBOLS
from research.strategies.long_core import prepare_long_frames as prepare_long


TIMEFRAME = "1h"
_KIND_TO_TIMESTAMP_COLUMNS = {
    "flow_1h": ("timestamp",),
    "oi_metrics_5m": ("create_time", "timestamp"),
    "oi_1h": ("timestamp", "create_time"),
    "funding": ("timestamp",),
}
_KIND_TO_DELTA = {
    "flow_1h": "1h",
    "oi_metrics_5m": "5min",
    "oi_1h": "1h",
    "funding": "8h",
}
_GRID_SNAP_TOLERANCE = {
    "oi_metrics_5m": pd.Timedelta(seconds=5),
    "funding": pd.Timedelta(seconds=2),
}
_OI_METRICS_MAX_AGE = pd.Timedelta(minutes=5)
_KIND_TO_ROLE = {
    "ohlcv_1h": "data",
    "flow_1h": "context",
    "oi_metrics_5m": "context",
    "oi_1h": "context",
    "funding": "context",
    "long_signal_source": "context",
    "long_exit_gates": "context",
    "short_signal_source": "context",
}


@dataclass(frozen=True)
class RegisteredLongInputs:
    """Prepared frames plus explicit lineage/availability caveats."""

    engine_frames: Mapping[str, pd.DataFrame]
    input_hashes: Mapping[str, str]
    point_in_time_status: str
    context_point_in_time: Mapping[str, str]
    decision_at: Mapping[str, pd.Series]
    observed_available_at: Mapping[str, pd.Series]
    context_source_clocks: Mapping[str, Mapping[str, pd.DataFrame]]
    peer_basket_returns_24: Mapping[str, pd.Series]
    relative_strength_24: Mapping[str, pd.Series]


@dataclass(frozen=True)
class RegisteredMarketFrames:
    """Shared market frames prepared exclusively from registered byte snapshots."""

    raw_frames: Mapping[str, pd.DataFrame]
    input_hashes: Mapping[str, str]
    context_point_in_time: Mapping[str, str]
    decision_at: Mapping[str, pd.Series]
    observed_available_at: Mapping[str, pd.Series]
    context_source_clocks: Mapping[str, Mapping[str, pd.DataFrame]]
    peer_basket_returns_24: Mapping[str, pd.Series]
    relative_strength_24: Mapping[str, pd.Series]
    scope_start: pd.Timestamp
    scope_end: pd.Timestamp
    expected_scope: pd.DatetimeIndex


@dataclass(frozen=True)
class _RegisteredMarketScope:
    refs: list[Mapping[str, Any]]
    naive_timezone: str | None
    unknown_ohlcv_availability: str
    unknown_context_availability: str
    scope_start: pd.Timestamp
    scope_end: pd.Timestamp
    expected_scope: pd.DatetimeIndex
    label: str


def _utc_boundary(value: Any, label: str, adapter: str = "LONG") -> pd.Timestamp:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"registered {adapter} {label} must be an aware UTC timestamp")
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"registered {adapter} {label} must be an aware UTC timestamp") from exc
    if pd.isna(stamp) or stamp.tzinfo is None or stamp.utcoffset() != timedelta(0):
        raise ValueError(f"registered {adapter} {label} must be an aware UTC timestamp")
    stamp = stamp.tz_convert("UTC")
    if stamp != stamp.floor("h"):
        raise ValueError(f"registered {adapter} {label} must align to the hourly candle grid")
    return stamp


def _registered_refs(plan: Mapping[str, Any], adapter: str = "LONG") -> list[Mapping[str, Any]]:
    refs = plan.get("inputs")
    if not isinstance(refs, list) or not refs or any(not isinstance(ref, Mapping) for ref in refs):
        raise ValueError(f"registered {adapter} plan inputs must be a non-empty reference list")
    return refs


def _find_ref(
    refs: list[Mapping[str, Any]],
    *,
    input_kind: str,
    symbol: str | None = None,
    required: bool = True,
    adapter: str = "LONG",
) -> Mapping[str, Any] | None:
    def same_symbol(value: Any) -> bool:
        if value is None:
            return True
        if not isinstance(value, str) or not value.strip():
            return False
        normalized = value.strip().upper().replace("/", "").replace("-", "")
        if normalized.endswith("USDT"):
            normalized = normalized[:-4]
        return normalized == symbol

    matches = [
        ref for ref in refs
        if ref.get("input_kind") == input_kind
        and ref.get("role") == _KIND_TO_ROLE[input_kind]
        and (symbol is None or same_symbol(ref.get("symbol")))
        and (symbol is None or symbol.upper() + "USDT" in str(ref.get("path", "")).upper())
    ]
    if len(matches) > 1 or (required and len(matches) != 1):
        qualifier = f" for {symbol}" if symbol is not None else ""
        raise ValueError(f"registered {adapter} input role {input_kind}{qualifier} is missing or ambiguous")
    return matches[0] if matches else None


def _json_payload(
    inputs: RegisteredTrialInputs,
    reference: Mapping[str, Any],
    label: str,
    adapter: str = "LONG",
) -> dict[str, Any]:
    entry = _captured_entry(inputs, reference)
    if entry.path.suffix.lower() != ".json":
        raise ValueError(f"registered {adapter} {label} must be a JSON artifact")
    try:
        value = gov._parse_json_bytes(entry.verified_bytes, f"registered {adapter} {label}")
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"registered {adapter} {label} bytes are not valid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"registered {adapter} {label} must be a JSON object")
    return value


def _captured_entry(
    inputs: RegisteredTrialInputs,
    reference: Mapping[str, Any],
    adapter: str = "LONG",
):
    """Recheck the captured bytes even if a caller forged the input container."""

    entry = inputs.require(reference)
    actual_hash = hashlib.sha256(entry.verified_bytes).hexdigest()
    if actual_hash != entry.sha256 or actual_hash != reference.get("sha256"):
        raise ValueError(f"registered {adapter} captured input bytes do not match their registered hash")
    return entry


def _context_timestamp_column(
    inputs: RegisteredTrialInputs,
    reference: Mapping[str, Any],
    input_kind: str,
    adapter: str = "LONG",
) -> str:
    entry = _captured_entry(inputs, reference, adapter)
    if entry.path.suffix.lower() != ".parquet":
        raise ValueError(f"registered {adapter} {input_kind} must be Parquet")
    # Inspect only the captured bytes. The actual validated read below also
    # comes from RegisteredTrialInputs and the same immutable byte snapshot.
    try:
        columns = set(pd.read_parquet(BytesIO(entry.verified_bytes)).columns)
    except Exception as exc:
        raise ValueError(f"registered {adapter} {input_kind} bytes are not readable Parquet") from exc
    declared = reference.get("timestamp_column")
    if "timestamp_column" in reference and (
        not isinstance(declared, str) or not declared.strip()
    ):
        raise ValueError(f"registered {adapter} {input_kind} timestamp_column metadata is malformed")
    candidates = (declared,) if isinstance(declared, str) else _KIND_TO_TIMESTAMP_COLUMNS[input_kind]
    found = [name for name in candidates if name in columns]
    if len(found) != 1:
        raise ValueError(f"registered {adapter} {input_kind} timestamp column is missing or ambiguous")
    return found[0]


def _load_context(
    inputs: RegisteredTrialInputs,
    reference: Mapping[str, Any],
    *,
    input_kind: str,
    symbol: str,
    naive_timezone: str | None,
    scope_start: pd.Timestamp,
    scope_end: pd.Timestamp,
    consumed_start: pd.Timestamp | None = None,
    unknown_context_availability: str = "require_observed",
    adapter: str = "LONG",
) -> tuple[pd.DataFrame, str, pd.DataFrame]:
    timestamp_column = _context_timestamp_column(inputs, reference, input_kind, adapter)
    availability_column = reference.get("availability_column")
    decision_at_column = reference.get("decision_at_column")
    try:
        columns = set(
            pd.read_parquet(
                BytesIO(_captured_entry(inputs, reference, adapter).verified_bytes)
            ).columns
        )
    except Exception as exc:
        raise ValueError(f"registered {adapter} {input_kind} bytes are not readable Parquet") from exc
    if availability_column is None and "available_at" in columns:
        availability_column = "available_at"
    if decision_at_column is None and "decision_at" in columns:
        decision_at_column = "decision_at"
    if unknown_context_availability not in {
        "require_observed",
        "event_time_diagnostic_only",
    }:
        raise ValueError(f"registered {adapter} unknown context availability policy is unsupported")
    event_time_diagnostic = (
        unknown_context_availability == "event_time_diagnostic_only"
        and availability_column is None
        and decision_at_column is None
    )
    expected_delta = pd.Timedelta(_KIND_TO_DELTA[input_kind])
    context_scope_start = scope_start.floor(expected_delta)
    context_scope_end = scope_end.ceil(expected_delta)
    for label, column in (
        ("availability_column", availability_column),
        ("decision_at_column", decision_at_column),
    ):
        if column is not None and (not isinstance(column, str) or not column.strip()):
            raise ValueError(f"registered {adapter} {input_kind} {label} metadata is malformed")
    # Keep the complete registered history available: LONG feature warm-up and
    # SHORT rolling train/calibration folds precede the measured scope. Funding
    # must remain continuous; missing OI metrics are carried as unavailable
    # decisions and cannot silently become filled features.
    loaded = inputs.load_context_table(
        reference,
        timestamp_column=timestamp_column,
        expected_symbol=symbol,
        availability_column=availability_column,
        decision_at=decision_at_column,
        # Historical UTC-naive exports require an explicit registered policy;
        # local timezone inference is never allowed.
        naive_timezone=naive_timezone,
        require_point_in_time=not event_time_diagnostic,
    )
    table = loaded.frame
    alternate_clocks = [
        name for name in ("timestamp", "create_time")
        if name != timestamp_column and name in table.columns
    ]
    for alternate in alternate_clocks:
        alternate_loaded = inputs.load_context_table(
            reference,
            timestamp_column=alternate,
            expected_symbol=symbol,
            availability_column=availability_column,
            decision_at=decision_at_column,
            naive_timezone=naive_timezone,
            require_point_in_time=not event_time_diagnostic,
        )
        if not pd.DatetimeIndex(table[timestamp_column]).equals(
            pd.DatetimeIndex(alternate_loaded.frame[alternate])
        ):
            raise ValueError(f"registered {adapter} {input_kind} clock columns disagree")
        table = table.drop(columns=[alternate])
    table = table.rename(columns={timestamp_column: "timestamp"})
    delta = pd.Timedelta(_KIND_TO_DELTA[input_kind])
    source_clock = pd.DatetimeIndex(table["timestamp"])
    source_row_indices = table.index
    if input_kind == "funding":
        # Funding after the last consumed eight-hour bucket cannot affect
        # this historical execution. Later exchange cadence changes must not
        # invalidate an earlier registered scope. Include warm-up/training,
        # not just the measured scope, but exclude events before the first
        # shared OHLCV/flow bar when the caller supplies that boundary.
        retained = source_clock < context_scope_end
        if consumed_start is not None:
            history_start = pd.Timestamp(consumed_start)
            if history_start.tzinfo is None or history_start > scope_start:
                raise ValueError("registered funding consumed_start must be aware and not after scope_start")
            retained &= source_clock >= history_start.floor(delta) - _GRID_SNAP_TOLERANCE["funding"]
        source_row_indices = table.index[retained]
        table = table.loc[retained].reset_index(drop=True).copy()
        source_clock = pd.DatetimeIndex(table["timestamp"])
    if input_kind in {"oi_metrics_5m", "funding"}:
        # Historical Binance context exports can carry sub-second timestamp
        # jitter around their canonical source grids. Normalize only in this
        # captured in-memory view, using an explicit per-source tolerance;
        # registered source bytes and hashes remain untouched.
        canonical_clock = source_clock.round(_KIND_TO_DELTA[input_kind])
        jitter = (source_clock - canonical_clock).asi8
        tolerance = _GRID_SNAP_TOLERANCE[input_kind]
        if (abs(jitter) > tolerance.value).any():
            raise ValueError(
                f"registered {adapter} {input_kind} timestamps exceed the "
                f"{int(tolerance.total_seconds())}s UTC-grid tolerance"
            )
        if canonical_clock.has_duplicates or not canonical_clock.is_monotonic_increasing:
            raise ValueError(
                f"registered {adapter} {input_kind} clock is duplicate after UTC-grid normalization"
            )
        table["timestamp"] = canonical_clock
        source_clock = canonical_clock
    scoped_clock = source_clock[
        (source_clock >= context_scope_start) & (source_clock < context_scope_end)
    ]
    if (scoped_clock.asi8 % delta.value != 0).any():
        raise ValueError(
            f"registered {adapter} {input_kind} timestamps are not aligned to the UTC source grid"
        )
    if input_kind == "funding":
        expected_context_clock = pd.date_range(
            context_scope_start,
            context_scope_end,
            freq=expected_delta,
            inclusive="left",
        )
        if not scoped_clock.equals(expected_context_clock):
            raise ValueError(
                f"registered {adapter} {input_kind} does not provide exact "
                "continuity over the registered scope"
            )
        scope_point_in_time_status = loaded.point_in_time_status
    elif input_kind == "oi_metrics_5m":
        # A missing five-minute OI row is represented by the per-hour
        # freshness mask below, not by a fabricated value or global abort.
        scope_point_in_time_status = loaded.point_in_time_status
    else:
        scoped = inputs.load_context_table(
            reference,
            timestamp_column=timestamp_column,
            expected_symbol=symbol,
            availability_column=availability_column,
            decision_at=decision_at_column,
            naive_timezone=naive_timezone,
            scope_start=context_scope_start,
            scope_end=context_scope_end,
            expected_delta=expected_delta,
            require_point_in_time=not event_time_diagnostic,
        )
        scope_point_in_time_status = scoped.point_in_time_status
    unknown_clock = pd.Series(
        pd.NaT,
        index=table.index,
        dtype="datetime64[ns, UTC]",
    )
    source_clocks = pd.DataFrame(
        {
            "timestamp": pd.DatetimeIndex(table["timestamp"]),
            "available_at": (
                pd.DatetimeIndex(loaded.available_at.loc[source_row_indices])
                if loaded.available_at is not None
                else unknown_clock.copy()
            ),
            "decision_at": (
                pd.DatetimeIndex(loaded.decision_at.loc[source_row_indices])
                if loaded.decision_at is not None
                else unknown_clock.copy()
            ),
        }
    )
    return table, scope_point_in_time_status, source_clocks


def _validate_context_availability_for_hourly_decisions(
    input_kind: str,
    source_clocks: pd.DataFrame,
    hourly_opens: pd.DatetimeIndex,
) -> pd.Series:
    """Validate source availability and report decisions with fresh OI context."""

    events = pd.DatetimeIndex(source_clocks["timestamp"])
    available = pd.DatetimeIndex(source_clocks["available_at"])
    decisions = hourly_opens + pd.Timedelta(hours=1)
    if input_kind == "funding":
        positions = events.searchsorted(hourly_opens, side="right") - 1
    elif input_kind == "oi_metrics_5m":
        positions = np.asarray(
            [
                events.searchsorted(stamp + pd.Timedelta(hours=1), side="left") - 1
                for stamp in hourly_opens
            ],
            dtype=int,
        )
    else:
        positions = events.get_indexer(hourly_opens)
    missing_positions = positions < 0
    if missing_positions.any() and input_kind != "oi_metrics_5m":
        raise ValueError(
            f"registered {input_kind} does not provide a source row for every hourly decision"
        )
    present_positions = positions[~missing_positions]
    if len(present_positions) and (available.take(present_positions) > decisions[~missing_positions]).any():
        raise ValueError(
            f"registered {input_kind} source availability is after its hourly decision_at"
        )
    usable = ~missing_positions
    if input_kind == "oi_metrics_5m":
        # A five-minute source clock can have isolated missing rows without
        # invalidating every hourly decision. Use only the latest observation
        # strictly before the close, and explicitly block the decision when it
        # is more than the explicitly preregistered maximum age stale.
        matched = events.take(np.maximum(positions, 0))
        age = decisions - matched
        usable &= (age >= pd.Timedelta(0)) & (age <= _OI_METRICS_MAX_AGE)
    return pd.Series(usable, index=hourly_opens, dtype=bool, name="context_available")


def _validate_consumed_context_continuity(
    table: pd.DataFrame,
    *,
    input_kind: str,
    symbol: str,
    hourly_opens: pd.DatetimeIndex,
    adapter: str,
) -> None:
    """Require complete source cadence throughout the strategy's consumed history.

    The registered evaluation scope alone is insufficient: all market context
    before it may feed LONG feature warm-up or SHORT model training. Start at
    the first common market bar, not before it: the feature join itself begins
    there, so earlier OI/funding values are not consumed by its rolling windows.
    Funding additionally needs the most recent event at/before that first bar
    for the initial as-of join.
    """

    if hourly_opens.empty:
        raise ValueError(f"registered {adapter} {symbol} context clock is empty")
    delta = pd.Timedelta(_KIND_TO_DELTA[input_kind])
    if input_kind == "funding":
        start = hourly_opens[0].floor(delta)
        last_event = hourly_opens[-1].floor(delta)
        end_exclusive = last_event + delta
    elif input_kind == "oi_metrics_5m":
        start = hourly_opens[0].floor(delta)
        end_exclusive = hourly_opens[-1] + pd.Timedelta(hours=1)
    else:
        start = hourly_opens[0]
        end_exclusive = hourly_opens[-1] + pd.Timedelta(hours=1)

    expected = pd.date_range(start, end_exclusive, freq=delta, inclusive="left")
    events = pd.DatetimeIndex(table["timestamp"])
    actual = events[(events >= start) & (events < end_exclusive)]
    if not actual.equals(expected):
        missing = len(expected.difference(actual))
        extra = len(actual.difference(expected))
        raise ValueError(
            f"registered {adapter} {symbol} {input_kind} has incomplete continuity "
            f"in consumed warm-up/training history (missing={missing}, extra={extra})"
        )


def _validate_oi_observations(
    table: pd.DataFrame,
    *,
    symbol: str,
    input_kind: str,
    allow_missing: bool = False,
    adapter: str = "LONG",
) -> None:
    """Sanitize invalid 5m OI values so affected hourly decisions are blocked.

    Malformed text and invalid native hourly context remain hard errors. Raw
    5m OI is allowed to contain missing, non-finite, or non-positive numeric
    samples; those samples become NaN in this in-memory view and must be
    reflected in the per-hour context-availability mask.
    """

    value_column = next(
        (name for name in ("sum_open_interest", "open_interest") if name in table.columns),
        None,
    )
    if value_column is None:
        raise ValueError(f"registered {adapter} {symbol} {input_kind} is missing open-interest values")
    raw = table[value_column]
    numeric = pd.to_numeric(raw, errors="coerce")
    values = numeric.to_numpy(dtype="float64", na_value=float("nan"))
    if (raw.notna() & numeric.isna()).any():
        raise ValueError(f"registered {adapter} {symbol} {input_kind} has malformed open-interest values")
    if input_kind == "oi_metrics_5m":
        values = numeric.to_numpy(dtype="float64", na_value=np.nan)
        usable = np.isfinite(values) & (values > 0.0)
        table[value_column] = numeric.where(usable)
        return
    if not allow_missing and raw.isna().any():
        raise ValueError(f"registered {adapter} {symbol} {input_kind} has missing open-interest observations")
    present = values[~pd.isna(values)]
    if not len(present) or not np.isfinite(present).all() or not (present > 0).all():
        raise ValueError(f"registered {adapter} {symbol} {input_kind} has non-finite or non-positive open-interest values")
    if not allow_missing and len(present) != len(values):
        raise ValueError(f"registered {adapter} {symbol} {input_kind} has missing open-interest observations")


def _validate_oi_metric_value_availability(
    metrics: pd.DataFrame,
    source_clocks: pd.DataFrame,
    hourly_opens: pd.DatetimeIndex,
) -> pd.Series:
    """Return bars whose latest pre-close 5m OI event contains a valid value."""

    value_column = next(
        (name for name in ("sum_open_interest", "open_interest") if name in metrics.columns),
        None,
    )
    if value_column is None:
        raise ValueError("registered 5m OI metrics are missing open-interest values")
    events = pd.DatetimeIndex(source_clocks["timestamp"])
    values = pd.to_numeric(metrics[value_column], errors="coerce").to_numpy(
        dtype="float64", na_value=np.nan
    )
    if len(events) != len(values):
        raise ValueError("registered 5m OI values do not align with their verified source clock")
    decisions = hourly_opens + pd.Timedelta(hours=1)
    positions = np.asarray(
        [events.searchsorted(stamp, side="left") - 1 for stamp in decisions],
        dtype=int,
    )
    has_event = positions >= 0
    latest_values = values[np.maximum(positions, 0)]
    available = has_event & np.isfinite(latest_values) & (latest_values > 0.0)
    return pd.Series(available, index=hourly_opens, dtype=bool, name="valid_oi_value")


def _registered_market_scope(
    plan: Mapping[str, Any],
    inputs: RegisteredTrialInputs,
    *,
    adapter: str,
) -> _RegisteredMarketScope:
    if not isinstance(plan, Mapping) or not isinstance(inputs, RegisteredTrialInputs):
        raise TypeError(f"registered {adapter} preparation requires a plan and RegisteredTrialInputs")
    scope = plan.get("scope")
    if not isinstance(scope, Mapping) or scope.get("timeframe") != TIMEFRAME:
        raise ValueError(f"registered {adapter} adapter requires an explicit 1h scope")
    symbols = scope.get("symbols")
    if not isinstance(symbols, list) or tuple(symbols) != SYMBOLS:
        raise ValueError(f"registered {adapter} adapter requires the frozen BTC/ETH/SOL symbol order")
    time_policy = plan.get("input_time_policy", {})
    if not isinstance(time_policy, Mapping):
        raise ValueError(f"registered {adapter} input_time_policy must be an object")
    naive_timezone = time_policy.get("naive_timezone")
    if naive_timezone not in (None, "UTC"):
        if adapter == "LONG":
            raise ValueError("registered LONG legacy naive timestamps support only explicit UTC")
        raise ValueError(f"registered {adapter} legacy naive timestamps support only explicit UTC")
    unknown_ohlcv_availability = time_policy.get(
        "unknown_ohlcv_availability", "require_observed"
    )
    if unknown_ohlcv_availability not in {
        "require_observed",
        "bar_close_assumed_diagnostic_only",
    }:
        raise ValueError(f"registered {adapter} unknown OHLCV availability policy is unsupported")
    unknown_context_availability = time_policy.get(
        "unknown_context_availability", "require_observed"
    )
    if unknown_context_availability not in {
        "require_observed",
        "event_time_diagnostic_only",
    }:
        raise ValueError(f"registered {adapter} unknown context availability policy is unsupported")
    if time_policy.get("oi_metrics_5m_max_age_seconds") != int(
        _OI_METRICS_MAX_AGE.total_seconds()
    ):
        raise ValueError(
            f"registered {adapter} plan must explicitly preregister the "
            "300-second OI metrics freshness limit"
        )
    scope_start = _utc_boundary(scope.get("start"), "scope.start", adapter)
    scope_end = _utc_boundary(scope.get("end"), "scope.end", adapter)
    if scope_end <= scope_start:
        raise ValueError(f"registered {adapter} scope is not chronological")
    expected_scope = pd.date_range(scope_start, scope_end, freq=TIMEFRAME, inclusive="left")
    if expected_scope.empty:
        raise ValueError(f"registered {adapter} scope has no candle decisions")
    refs = _registered_refs(plan, adapter)
    return _RegisteredMarketScope(
        refs=refs,
        naive_timezone=naive_timezone,
        unknown_ohlcv_availability=unknown_ohlcv_availability,
        unknown_context_availability=unknown_context_availability,
        scope_start=scope_start,
        scope_end=scope_end,
        expected_scope=expected_scope,
        label=adapter,
    )


def _prepare_registered_market_frames(
    inputs: RegisteredTrialInputs,
    scope: _RegisteredMarketScope,
) -> RegisteredMarketFrames:
    adapter = scope.label
    raw: dict[str, pd.DataFrame] = {}
    input_hashes: dict[str, str] = {}
    context_status: dict[str, str] = {}
    decision_at_by_symbol: dict[str, pd.Series] = {}
    observed_available_at: dict[str, pd.Series] = {}
    source_clocks_by_symbol: dict[str, dict[str, pd.DataFrame]] = {}
    for symbol in SYMBOLS:
        ohlcv_ref = _find_ref(scope.refs, input_kind="ohlcv_1h", symbol=symbol, adapter=adapter)
        flow_ref = _find_ref(scope.refs, input_kind="flow_1h", symbol=symbol, adapter=adapter)
        metrics_ref = _find_ref(scope.refs, input_kind="oi_metrics_5m", symbol=symbol, adapter=adapter)
        native_ref = _find_ref(scope.refs, input_kind="oi_1h", symbol=symbol, required=False, adapter=adapter)
        funding_ref = _find_ref(scope.refs, input_kind="funding", symbol=symbol, adapter=adapter)
        assert ohlcv_ref is not None and flow_ref is not None and metrics_ref is not None and funding_ref is not None

        ohlcv = inputs.load_ohlcv(
            ohlcv_ref,
            timeframe=TIMEFRAME,
            naive_timezone=scope.naive_timezone,
            expected_symbol=symbol,
            observed_available_at_column=ohlcv_ref.get("availability_column"),
        )
        observed_values = ohlcv.attrs.get("observed_available_at")
        if observed_values is not None:
            normalized_index = pd.DatetimeIndex(
                pd.to_datetime(observed_values, utc=True)
            )
            if len(normalized_index) != len(ohlcv.index):
                raise ValueError(
                    f"registered {adapter} {symbol} OHLCV observed availability is not row-aligned"
                )
            normalized_observed = pd.Series(
                normalized_index,
                index=ohlcv.index,
                name="available_at",
            )
            if normalized_observed.isna().any():
                if not normalized_observed.isna().all():
                    raise ValueError(
                        f"registered {adapter} {symbol} OHLCV observed availability is partially missing"
                    )
                if scope.unknown_ohlcv_availability == "require_observed":
                    raise ValueError(
                        f"registered {adapter} {symbol} OHLCV lacks observed source availability"
                    )
                observed_values = None
            else:
                observed_values = normalized_observed
        if (
            observed_values is None
            and scope.unknown_ohlcv_availability == "require_observed"
        ):
            raise ValueError(
                f"registered {adapter} {symbol} OHLCV lacks observed source availability"
            )
        ohlcv_availability_status = (
            "OBSERVED" if observed_values is not None else "UNKNOWN_BAR_CLOSE_ASSUMED_DIAGNOSTIC_ONLY"
        )
        if "timestamp" in ohlcv.columns:
            ohlcv = ohlcv.set_index("timestamp")
        ohlcv.index = pd.DatetimeIndex(pd.to_datetime(ohlcv.index, utc=True))
        if not ohlcv.index.is_unique or not ohlcv.index.is_monotonic_increasing:
            raise ValueError(f"registered {adapter} {symbol} OHLCV clock is duplicate or unordered")
        scoped = ohlcv.index[(ohlcv.index >= scope.scope_start) & (ohlcv.index < scope.scope_end)]
        if not scoped.equals(scope.expected_scope):
            raise ValueError(f"registered {adapter} {symbol} OHLCV does not exactly cover the registered scope")

        decision_clock = pd.Series(
            scope.expected_scope + pd.Timedelta(hours=1),
            index=scope.expected_scope,
            name="decision_at",
        )
        decision_clock.index = pd.DatetimeIndex(
            decision_clock.index.to_numpy(copy=True),
            tz="UTC",
            name=ohlcv.index.name,
        )
        decision_at_by_symbol[symbol] = decision_clock
        if observed_values is None:
            observed_clock = pd.Series(
                pd.NaT,
                index=scope.expected_scope,
                dtype="datetime64[ns, UTC]",
                name="available_at",
            )
        else:
            full_observed = pd.Series(
                pd.DatetimeIndex(pd.to_datetime(observed_values, utc=True)),
                index=ohlcv.index,
                name="available_at",
            )
            observed_clock = full_observed.reindex(scope.expected_scope)
            observed_clock.name = "available_at"
        observed_available_at[symbol] = observed_clock

        flow, flow_status, flow_clocks = _load_context(
            inputs, flow_ref, input_kind="flow_1h", symbol=symbol,
            naive_timezone=scope.naive_timezone,
            scope_start=scope.scope_start,
            scope_end=scope.scope_end,
            unknown_context_availability=scope.unknown_context_availability,
            adapter=adapter,
        )
        flow_index = pd.DatetimeIndex(flow["timestamp"])
        scope_flow_index = flow_index[
            (flow_index >= scope.scope_start) & (flow_index < scope.scope_end)
        ]
        if not scope_flow_index.equals(scope.expected_scope):
            raise ValueError(
                f"registered {adapter} {symbol} flow does not exactly cover the registered scope"
            )
        context_start = max(ohlcv.index[0], flow_index[0])
        context_end = min(ohlcv.index[-1], flow_index[-1], scope.expected_scope[-1])
        context_clock = pd.date_range(
            context_start,
            context_end,
            freq=TIMEFRAME,
        )
        ohlcv_context_clock = ohlcv.index[
            (ohlcv.index >= context_start) & (ohlcv.index <= context_end)
        ]
        flow_context_clock = flow_index[
            (flow_index >= context_start) & (flow_index <= context_end)
        ]
        if (
            context_end < scope.expected_scope[-1]
            or not ohlcv_context_clock.equals(context_clock)
            or not flow_context_clock.equals(context_clock)
            or not scope.expected_scope.isin(context_clock).all()
        ):
            raise ValueError(
                f"registered {adapter} {symbol} flow and OHLCV do not share a continuous "
                "context clock covering the registered scope"
            )
        ohlcv_context = ohlcv.loc[context_clock]
        flow = flow.loc[
            (flow_index >= context_start) & (flow_index <= context_end)
        ].copy()
        metrics, metrics_status, metrics_clocks = _load_context(
            inputs, metrics_ref, input_kind="oi_metrics_5m", symbol=symbol,
            naive_timezone=scope.naive_timezone,
            scope_start=scope.scope_start,
            scope_end=scope.scope_end,
            unknown_context_availability=scope.unknown_context_availability,
            adapter=adapter,
        )
        _validate_oi_observations(
            metrics,
            symbol=symbol,
            input_kind="oi_metrics_5m",
            adapter=adapter,
        )
        funding, funding_status, funding_clocks = _load_context(
            inputs, funding_ref, input_kind="funding", symbol=symbol,
            naive_timezone=scope.naive_timezone,
            scope_start=scope.scope_start,
            scope_end=scope.scope_end,
            consumed_start=context_clock[0],
            unknown_context_availability=scope.unknown_context_availability,
            adapter=adapter,
        )
        _validate_consumed_context_continuity(
            funding,
            input_kind="funding",
            symbol=symbol,
            hourly_opens=context_clock,
            adapter=adapter,
        )
        _validate_context_availability_for_hourly_decisions(
            "flow_1h", flow_clocks, context_clock
        )
        oi_context_available = _validate_context_availability_for_hourly_decisions(
            "oi_metrics_5m", metrics_clocks, context_clock
        )
        oi_context_available &= _validate_oi_metric_value_availability(
            metrics, metrics_clocks, context_clock
        )
        _validate_context_availability_for_hourly_decisions(
            "funding", funding_clocks, context_clock
        )
        funding_delta = pd.Timedelta(_KIND_TO_DELTA["funding"])
        if (
            pd.Timestamp(funding["timestamp"].iloc[0]) > context_clock[0]
            or pd.Timestamp(funding["timestamp"].iloc[-1]) + funding_delta
            <= context_clock[-1]
        ):
            raise ValueError(f"registered {adapter} {symbol} funding does not cover the context decision clock")
        native_oi = None
        native_status = "MISSING_OPTIONAL"
        native_clocks = None
        if native_ref is not None:
            native_oi, native_status, native_clocks = _load_context(
                inputs, native_ref, input_kind="oi_1h", symbol=symbol,
                naive_timezone=scope.naive_timezone,
                scope_start=scope.scope_start,
                scope_end=scope.scope_end,
                unknown_context_availability=scope.unknown_context_availability,
                adapter=adapter,
            )
            _validate_context_availability_for_hourly_decisions(
                "oi_1h", native_clocks, context_clock
            )
            _validate_oi_observations(
                native_oi,
                symbol=symbol,
                input_kind="oi_1h",
                allow_missing=True,
                adapter=adapter,
            )
            _validate_consumed_context_continuity(
                native_oi,
                input_kind="oi_1h",
                symbol=symbol,
                hourly_opens=context_clock,
                adapter=adapter,
            )

        base = _fast_asset_frame_from_frames(ohlcv_context, flow, symbol)
        # The hourly feature contract samples Binance's final 5-minute OI
        # observation (:55) only. If that event is missing, an earlier :50
        # row must not masquerade as the hourly close observation; keeping
        # only :55 rows also makes derived 6h/24h changes unavailable wherever
        # the missing hourly OI would enter their numerator or denominator.
        metrics_for_feature_join = metrics.loc[
            pd.DatetimeIndex(metrics["timestamp"]).minute == 55
        ].copy()
        joined = _join_context_from_tables(
            base,
            symbol,
            metrics_5m=metrics_for_feature_join,
            open_interest_1h=native_oi,
            funding=funding,
            allow_derived_oi=True,
        )
        oi_feature_ready = joined[
            ["open_interest", "oi_pct_6", "oi_pct_24"]
        ].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
        joined["context_available"] = (
            oi_context_available.reindex(joined.index).fillna(False)
            & oi_feature_ready
        ).astype(bool)
        raw[symbol] = joined
        context_status[symbol] = ";".join(
            f"{kind}={status}" for kind, status in (
                ("ohlcv_1h_availability", ohlcv_availability_status),
                ("flow_1h", flow_status),
                ("oi_metrics_5m", metrics_status),
                ("oi_1h", native_status),
                ("funding", funding_status),
            )
        )
        source_clocks_by_symbol[symbol] = {
            "flow_1h": flow_clocks,
            "oi_metrics_5m": metrics_clocks,
            "funding": funding_clocks,
        }
        if native_clocks is not None:
            source_clocks_by_symbol[symbol]["oi_1h"] = native_clocks
        for kind, reference in (
            ("ohlcv_1h", ohlcv_ref),
            ("flow_1h", flow_ref),
            ("oi_metrics_5m", metrics_ref),
            ("funding", funding_ref),
        ):
            input_hashes[f"{symbol}:{kind}"] = _captured_entry(inputs, reference, adapter).sha256
        if native_ref is not None:
            input_hashes[f"{symbol}:oi_1h"] = _captured_entry(inputs, native_ref, adapter).sha256

    # Regime features are attached per asset, then the three-symbol peer
    # basket is formed on the shared UTC index.
    for symbol, frame in raw.items():
        regime_table = classify_regimes(frame, timeframe=TIMEFRAME)
        for column in ("efficiency_96", "atr_14", "atr_rank_240", "shock_ratio"):
            frame[column] = regime_table[column]
        frame.attrs["_contract_regime_table"] = regime_table
        frame.attrs["symbol"] = symbol
        frame.attrs["timeframe"] = TIMEFRAME
    returns = pd.DataFrame({
        symbol: frame["close"].pct_change(24)
        for symbol, frame in raw.items()
    })
    if not returns.empty:
        basket = returns.median(axis=1, skipna=True)
        for symbol, frame in raw.items():
            peer = basket.reindex(frame.index)
            own = returns[symbol].reindex(frame.index)
            frame["peer_basket_return_24"] = peer
            frame["relative_strength_24"] = own - peer
            frame["peer_count"] = returns.notna().sum(axis=1).reindex(frame.index)
    peer_basket_returns = {
        symbol: frame["peer_basket_return_24"].copy()
        for symbol, frame in raw.items()
    }
    relative_strength = {
        symbol: frame["relative_strength_24"].copy()
        for symbol, frame in raw.items()
    }

    return RegisteredMarketFrames(
        raw_frames=raw,
        input_hashes=input_hashes,
        context_point_in_time=context_status,
        decision_at=decision_at_by_symbol,
        observed_available_at=observed_available_at,
        context_source_clocks=source_clocks_by_symbol,
        peer_basket_returns_24=peer_basket_returns,
        relative_strength_24=relative_strength,
        scope_start=scope.scope_start,
        scope_end=scope.scope_end,
        expected_scope=scope.expected_scope,
    )


def prepare_registered_market_frames(
    plan: Mapping[str, Any],
    inputs: RegisteredTrialInputs,
    *,
    adapter: str = "SHORT",
) -> RegisteredMarketFrames:
    """Build peer/context-enriched hourly frames from captured registered bytes."""

    scope = _registered_market_scope(plan, inputs, adapter=adapter)
    return _prepare_registered_market_frames(inputs, scope)


def prepare_registered_long_inputs(
    plan: Mapping[str, Any],
    inputs: RegisteredTrialInputs,
) -> RegisteredLongInputs:
    """Build LONG engine frames using only exact registered captured bytes.

    The returned trace status is deliberately unresolved when any context feed
    lacks row-level availability evidence. This function does not run the
    execution engine and cannot produce a validation or shadow PASS.
    """

    if not isinstance(plan, Mapping) or not isinstance(inputs, RegisteredTrialInputs):
        raise TypeError("registered LONG preparation requires a plan and RegisteredTrialInputs")
    if plan.get("candidate_id") != IDS[0]:
        raise ValueError("registered LONG adapter candidate identity mismatch")
    market_scope = _registered_market_scope(plan, inputs, adapter="LONG")
    source_ref = _find_ref(market_scope.refs, input_kind="long_signal_source", adapter="LONG")
    gates_ref = _find_ref(market_scope.refs, input_kind="long_exit_gates", adapter="LONG")
    assert source_ref is not None and gates_ref is not None
    source_payload = _json_payload(inputs, source_ref, "signal source")
    gates_payload = _json_payload(inputs, gates_ref, "exit gates")
    from research.strategies.long_core import validate_long_recipe
    validate_long_recipe(source_payload, gates_payload)
    if "strategy_identity" in plan:
        from analysis.pipeline_contracts import validate_strategy_definition_binding
        validate_strategy_definition_binding(plan)
    market = _prepare_registered_market_frames(inputs, market_scope)
    input_hashes = dict(market.input_hashes)
    input_hashes["long_signal_source"] = _captured_entry(inputs, source_ref).sha256
    input_hashes["long_exit_gates"] = _captured_entry(inputs, gates_ref).sha256
    engine_frames = prepare_long(
        market.raw_frames,
        source_payload=source_payload,
        gates_payload=gates_payload,
        start=market.scope_start,
        end=market.scope_end - pd.Timedelta(hours=1),
        signal_start=None,
    )
    for symbol in SYMBOLS:
        context_available = market.raw_frames[symbol][
            "context_available"
        ].reindex(engine_frames[symbol].index)
        if context_available.isna().any():
            raise ValueError(
                f"registered LONG {symbol} context availability does not cover the engine clock"
            )
        engine_frames[symbol]["context_available"] = context_available.astype(bool)
        if not engine_frames[symbol].index.equals(market.expected_scope):
            raise ValueError(f"registered LONG {symbol} prepared frame differs from registered scope")
    return RegisteredLongInputs(
        engine_frames=engine_frames,
        input_hashes=input_hashes,
        point_in_time_status="NOT_VALIDATED",
        context_point_in_time=market.context_point_in_time,
        decision_at=market.decision_at,
        observed_available_at=market.observed_available_at,
        context_source_clocks=market.context_source_clocks,
        peer_basket_returns_24=market.peer_basket_returns_24,
        relative_strength_24=market.relative_strength_24,
    )


__all__ = [
    "RegisteredLongInputs",
    "RegisteredMarketFrames",
    "prepare_registered_long_inputs",
    "prepare_registered_market_frames",
]
