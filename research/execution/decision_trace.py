"""Strict binding from reference-engine decisions to typed pipeline records.

The reference engine labels availability as ``bar-close-assumed``. Callers may
also pass a complete per-symbol observed receipt clock. Observed timestamps
that arrive after the engine's close-time decision are rejected: this engine
does not model late decisions or missed next-open execution.

Trace binding is structural evidence only.  It does not evaluate scientific
quality, validation gates, or permission to observe a strategy.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from numbers import Real
import re
from typing import Any

import numpy as np
import pandas as pd

from analysis.pipeline_contracts import (
    DecisionRecord,
    StrategyIdentity,
    canonical_hash,
)
from analysis.strategy_factory.backtrader_reference_strategy import hash_engine_inputs


DECISION_TRACE_SCHEMA_VERSION = "tradebotu_decision_trace_v1"
AVAILABILITY_BASIS = "bar-close-assumed"
OBSERVED_AVAILABILITY_BASIS = "observed-receipt"
TIMEFRAME = "1h"
BAR_DURATION = timedelta(hours=1)

_ENGINE_DECISION_FIELDS = frozenset(
    {
        "symbol",
        "bar_open",
        "bar_close",
        "decision_at",
        "decision",
        "reason",
        "setup",
        "availability_basis",
    }
)
_ENGINE_INPUT_COLUMNS = frozenset(
    {"open", "high", "low", "close", "volume", "setup", "oi6", "shock"}
)
_BLOCK_REASONS = frozenset(
    {
        "scheduler_cooldown",
        "position_occupied",
        "loss_pause",
        "required_context_unavailable",
        "before_preregistered_portfolio_start",
        "common_wallet_position_limit",
        "risk_halt",
    }
)


def _utc_timestamp(value: Any, field_name: str) -> datetime:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{field_name}_must_be_utc_aware_timestamp_text")
    parse_value = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
    try:
        parsed = pd.Timestamp(parse_value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name}_must_be_utc_aware_timestamp_text") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError(f"{field_name}_must_be_utc_timestamp")
    # DecisionRecord currently serializes through Python datetime, which only
    # preserves microseconds. Refuse sub-microsecond receipts instead of
    # silently rounding a late arrival back onto the decision boundary.
    if parsed.nanosecond != 0:
        raise ValueError(f"{field_name}_submicrosecond_timestamp_precision_unsupported")
    return parsed.to_pydatetime().astimezone(timezone.utc)


def _frame_setup(value: Any, symbol: str, stamp: pd.Timestamp) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, Real) and not pd.isna(value) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{symbol}: invalid setup input at {stamp.isoformat()}")


def _validated_frame_clocks(
    engine_frames: Mapping[str, pd.DataFrame], *, now: datetime
) -> dict[tuple[str, str], tuple[bool, bool]]:
    if not isinstance(engine_frames, Mapping) or not engine_frames:
        raise ValueError("engine_frames_must_be_a_non_empty_mapping")

    expected: dict[tuple[str, str], tuple[bool, bool]] = {}
    for symbol, frame in sorted(engine_frames.items()):
        if not isinstance(symbol, str) or not symbol.strip() or symbol != symbol.strip():
            raise ValueError("engine_frame_symbol_must_be_non_empty_text")
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"{symbol}: engine frame must be a DataFrame")
        if not frame.columns.is_unique:
            raise ValueError(f"{symbol}: engine frame columns must be unique")
        missing = sorted(_ENGINE_INPUT_COLUMNS - set(frame.columns))
        if missing:
            raise ValueError(f"{symbol}: engine frame missing columns: {missing}")

        index = frame.index
        if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
            raise ValueError(f"{symbol}: index must be a timezone-aware UTC DatetimeIndex")
        if str(index.tz) != "UTC":
            raise ValueError(f"{symbol}: index must be UTC-normalized")
        if index.empty or index.hasnans:
            raise ValueError(f"{symbol}: engine frame clock must be non-empty and valid")
        if not index.is_unique or not index.is_monotonic_increasing:
            raise ValueError(f"{symbol}: unordered/duplicate candles")
        if not (index == index.floor("h")).all():
            raise ValueError(f"{symbol}: index is not hourly-normalized")
        if len(index) > 1 and not (
            index.to_series().diff().dropna() == pd.Timedelta(hours=1)
        ).all():
            raise ValueError(f"{symbol}: candle gap")

        context_values = (
            frame["context_available"].tolist()
            if "context_available" in frame.columns
            else [True] * len(frame)
        )
        for stamp, setup_value, context_value in zip(
            index, frame["setup"].tolist(), context_values, strict=True
        ):
            bar_open = stamp.to_pydatetime()
            bar_close = bar_open + BAR_DURATION
            if bar_close >= now:
                raise ValueError(
                    f"{symbol}: input contains a future or not-yet-closed candle "
                    f"at {stamp.isoformat()}"
                )
            key = (symbol, stamp.isoformat())
            if key in expected:
                raise ValueError(f"duplicate_engine_input_decision_key: {key}")
            if not isinstance(context_value, (bool, np.bool_)):
                raise ValueError(
                    f"{symbol}: context_available must contain only non-null bool values"
                )
            expected[key] = (
                _frame_setup(setup_value, symbol, stamp),
                bool(context_value),
            )
    return expected


def _validate_setup_decision(
    setup: bool,
    decision: Any,
    reason: Any,
    *,
    context_available: bool | None = None,
) -> None:
    if not isinstance(decision, str):
        raise ValueError("engine_decision_must_be_text")
    if not isinstance(reason, str) or not reason or reason != reason.strip():
        raise ValueError("engine_decision_reason_must_be_non_empty_text")

    if context_available is False:
        if decision != "BLOCKED" or reason != "required_context_unavailable":
            raise ValueError(
                "context_unavailable_must_be_BLOCKED_with_required_context_unavailable_reason"
            )
        return

    if context_available is True and reason == "required_context_unavailable":
        raise ValueError("context_available_cannot_claim_required_context_unavailable")

    if (
        context_available is None
        and decision == "BLOCKED"
        and reason == "required_context_unavailable"
    ):
        return

    if not setup:
        if decision != "NO_SIGNAL" or reason != "setup_false":
            raise ValueError("setup_false_must_be_NO_SIGNAL_with_setup_false_reason")
        return

    if decision == "SIGNAL" and reason == "scheduled":
        return
    if decision == "BLOCKED" and reason in _BLOCK_REASONS:
        return
    raise ValueError("setup_true_must_be_SIGNAL_or_BLOCKED_with_matching_reason")


@dataclass(frozen=True)
class DecisionTraceRow:
    """A typed decision plus source fields omitted by DecisionRecord."""

    record: DecisionRecord
    setup: bool
    availability_basis: str = AVAILABILITY_BASIS

    def __post_init__(self) -> None:
        if not isinstance(self.record, DecisionRecord):
            raise TypeError("decision_trace_row_requires_DecisionRecord")
        if type(self.setup) is not bool:
            raise TypeError("decision_trace_setup_must_be_bool")
        if self.availability_basis == AVAILABILITY_BASIS:
            if self.record.available_at is not None:
                raise ValueError("assumed_availability_must_not_claim_observed_available_at")
        elif self.availability_basis == OBSERVED_AVAILABILITY_BASIS:
            if self.record.available_at is None:
                raise ValueError("observed_availability_requires_available_at")
            if _utc_timestamp(self.record.available_at, "available_at") < _utc_timestamp(
                self.record.bar_close, "bar_close"
            ):
                raise ValueError("observed_available_at_precedes_bar_close")
            if _utc_timestamp(self.record.available_at, "available_at") > _utc_timestamp(
                self.record.decision_at, "decision_at"
            ):
                raise ValueError("observed_available_at_after_decision_at")
        else:
            raise ValueError("decision_trace_availability_basis_unsupported")
        _validate_setup_decision(self.setup, self.record.decision, self.record.reason)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record": self.record.to_dict(),
            "setup": self.setup,
            "availability_basis": self.availability_basis,
        }


@dataclass(frozen=True)
class BoundDecisionTrace:
    """Deterministic, identity-bound typed trace; this is not a quality gate."""

    strategy_identity: StrategyIdentity
    rows: tuple[DecisionTraceRow, ...]
    engine_input_hash: str
    schema_version: str = DECISION_TRACE_SCHEMA_VERSION
    trace_hash: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.strategy_identity, StrategyIdentity):
            raise TypeError("decision_trace_requires_StrategyIdentity")
        rows = tuple(self.rows)
        if not rows or any(not isinstance(row, DecisionTraceRow) for row in rows):
            raise ValueError("decision_trace_rows_must_be_non_empty_typed_rows")
        if self.schema_version != DECISION_TRACE_SCHEMA_VERSION:
            raise ValueError("decision_trace_schema_version_unsupported")
        if not isinstance(self.engine_input_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", self.engine_input_hash):
            raise ValueError("decision_trace_engine_input_hash_invalid")

        keys = [
            (row.record.symbol, row.record.bar_open)
            for row in rows
        ]
        if keys != sorted(keys) or len(keys) != len(set(keys)):
            raise ValueError("decision_trace_rows_must_be_unique_and_deterministically_ordered")
        bases = {row.availability_basis for row in rows}
        if len(bases) != 1:
            raise ValueError("decision_trace_availability_basis_must_be_uniform")
        for row in rows:
            record = row.record
            if (
                record.candidate_id != self.strategy_identity.candidate_id
                or record.strategy_identity_hash != self.strategy_identity.identity_hash
                or record.timeframe != TIMEFRAME
            ):
                raise ValueError("decision_trace_record_identity_or_timeframe_mismatch")
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "trace_hash", canonical_hash(self._hash_payload()))

    @property
    def records(self) -> tuple[DecisionRecord, ...]:
        return tuple(row.record for row in self.rows)

    @property
    def availability_basis(self) -> str:
        return self.rows[0].availability_basis

    def _hash_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "strategy_identity": self.strategy_identity.to_dict(),
            "engine_input_hash": self.engine_input_hash,
            "rows": [row.to_dict() for row in self.rows],
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._hash_payload()
        payload["trace_hash"] = self.trace_hash
        return payload


def _trace_payload_fields(
    payload: Any, expected: set[str], contract_name: str
) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{contract_name}_payload_must_be_a_mapping")
    if any(not isinstance(key, str) for key in payload):
        raise ValueError(f"{contract_name}_payload_keys_must_be_text")
    actual = set(payload)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise ValueError(
            f"{contract_name}_payload_fields_invalid: missing={missing}; extra={extra}"
        )
    return payload


def deserialize_decision_trace(
    payload: Mapping[str, Any],
    *,
    expected_strategy_identity_hash: str | None = None,
    expected_engine_input_hash: str | None = None,
) -> BoundDecisionTrace:
    """Deserialize and structurally verify a serialized decision trace.

    The returned object is canonical; call ``to_dict()`` for its canonical
    serialized form. Hash checks establish internal structural consistency,
    not authenticity, raw-input correctness, or signal correctness.
    """

    value = _trace_payload_fields(
        payload,
        {"schema_version", "strategy_identity", "engine_input_hash", "rows", "trace_hash"},
        "decision_trace",
    )
    identity = StrategyIdentity.from_dict(value["strategy_identity"])
    raw_rows = value["rows"]
    if not isinstance(raw_rows, list):
        raise TypeError("decision_trace_rows_must_be_a_list")

    rows: list[DecisionTraceRow] = []
    row_fields = {"record", "setup", "availability_basis"}
    for ordinal, raw_row in enumerate(raw_rows):
        row = _trace_payload_fields(raw_row, row_fields, f"decision_trace_row_{ordinal}")
        record = DecisionRecord.from_dict(row["record"])
        parsed_open = _utc_timestamp(record.bar_open, "bar_open")
        parsed_close = _utc_timestamp(record.bar_close, "bar_close")
        parsed_decision = _utc_timestamp(record.decision_at, "decision_at")
        if (
            parsed_open.minute != 0
            or parsed_open.second != 0
            or parsed_open.microsecond != 0
            or parsed_close != parsed_open + BAR_DURATION
        ):
            raise ValueError(f"decision_trace_row_{ordinal}_bar_clock_invalid")
        if parsed_decision != parsed_close:
            raise ValueError(f"decision_trace_row_{ordinal}_decision_at_must_equal_bar_close")
        rows.append(
            DecisionTraceRow(
                record=record,
                setup=row["setup"],
                availability_basis=row["availability_basis"],
            )
        )

    trace = BoundDecisionTrace(
        strategy_identity=identity,
        rows=tuple(rows),
        engine_input_hash=value["engine_input_hash"],
        schema_version=value["schema_version"],
    )
    supplied_trace_hash = value["trace_hash"]
    if not isinstance(supplied_trace_hash, str) or not re.fullmatch(
        r"[0-9a-f]{64}", supplied_trace_hash
    ):
        raise ValueError("decision_trace_hash_invalid")
    if supplied_trace_hash != trace.trace_hash:
        raise ValueError("decision_trace_hash_mismatch")
    if (
        expected_strategy_identity_hash is not None
        and identity.identity_hash != expected_strategy_identity_hash
    ):
        raise ValueError("expected_strategy_identity_hash_mismatch")
    if (
        expected_engine_input_hash is not None
        and trace.engine_input_hash != expected_engine_input_hash
    ):
        raise ValueError("expected_engine_input_hash_mismatch")
    return trace


def _validated_identity(identity: StrategyIdentity | Mapping[str, Any]) -> StrategyIdentity:
    if isinstance(identity, StrategyIdentity):
        return identity
    if isinstance(identity, Mapping):
        return StrategyIdentity.from_dict(identity)
    raise TypeError("strategy_identity_must_be_StrategyIdentity_or_serialized_mapping")


def _observed_availability_by_key(
    engine_frames: Mapping[str, pd.DataFrame],
    observed_available_at: Mapping[str, pd.Series] | None,
) -> dict[tuple[str, str], str] | None:
    if observed_available_at is None:
        return None
    if not isinstance(observed_available_at, Mapping) or set(observed_available_at) != set(engine_frames):
        raise ValueError("observed_available_at_must_cover_exactly_all_engine_symbols")

    result: dict[tuple[str, str], str] = {}
    for symbol, frame in sorted(engine_frames.items()):
        values = observed_available_at[symbol]
        if not isinstance(values, pd.Series) or not values.index.equals(frame.index):
            raise ValueError(f"{symbol}: observed availability clock must exactly match engine candles")
        for stamp, raw_value in zip(frame.index, values.tolist(), strict=True):
            if pd.isna(raw_value):
                raise ValueError(f"{symbol}: observed availability clock contains a missing value")
            if isinstance(raw_value, str):
                text = raw_value
            elif isinstance(raw_value, (datetime, pd.Timestamp)):
                if raw_value.tzinfo is None:
                    raise ValueError(f"{symbol}: observed availability must be timezone-aware")
                text = raw_value.isoformat()
            else:
                raise ValueError(f"{symbol}: observed availability values must be aware timestamps")
            parsed = _utc_timestamp(text, "available_at")
            key = (symbol, stamp.isoformat())
            if key in result:
                raise ValueError(f"{symbol}: duplicate observed availability key")
            result[key] = parsed.isoformat()
    return result


def _observed_availability_for_trace(
    engine_frames: Mapping[str, pd.DataFrame],
    observed_available_at: Mapping[str, pd.Series] | None,
    *,
    unknown_ohlcv_availability: str = "require_observed",
) -> Mapping[str, pd.Series] | None:
    """Use observed clocks only when the entire registered scope has them.

    A fully unknown clock is represented as an assumed bar-close trace, never
    as observed availability. Partially populated clocks remain invalid: they
    cannot be downgraded to an assumed clock and then appear complete at a
    downstream gate. Callers must separately ensure that their registered plan
    explicitly permits diagnostic-only fallback before using this adapter.
    """

    if unknown_ohlcv_availability not in {
        "require_observed",
        "bar_close_assumed_diagnostic_only",
    }:
        raise ValueError("registered unknown OHLCV availability policy is unsupported")
    if observed_available_at is None:
        raise ValueError("registered decision trace requires observed source availability")
    if not isinstance(observed_available_at, Mapping) or set(observed_available_at) != set(engine_frames):
        raise ValueError("observed_available_at_must_cover_exactly_all_engine_symbols")

    saw_observed = False
    saw_missing = False
    for symbol, frame in engine_frames.items():
        values = observed_available_at[symbol]
        if not isinstance(values, pd.Series) or not values.index.equals(frame.index):
            raise ValueError(f"{symbol}: observed availability clock must exactly match engine candles")
        missing = values.isna()
        saw_missing = saw_missing or bool(missing.any())
        saw_observed = saw_observed or bool((~missing).any())

    if saw_observed and saw_missing:
        raise ValueError("observed_available_at_must_be_complete_or_entirely_unknown")
    if saw_missing:
        if unknown_ohlcv_availability == "require_observed":
            raise ValueError("registered decision trace requires observed source availability")
        return None
    return observed_available_at


def bind_decision_trace(
    engine_result: Mapping[str, Any],
    engine_frames: Mapping[str, pd.DataFrame],
    strategy_identity: StrategyIdentity | Mapping[str, Any],
    *,
    observed_available_at: Mapping[str, pd.Series] | None = None,
) -> BoundDecisionTrace:
    """Bind an actual reference-engine result to its exact 1h input clocks.

    The binder requires callers to pass the same frame mapping supplied to
    ``run_engine``. The engine's input hash covers the normalized OHLCV, setup,
    context, context-availability mask, and candle clocks consumed by
    Backtrader. This is an in-process integrity binding, not independent
    scientific verification.
    """

    if not isinstance(engine_result, Mapping):
        raise TypeError("engine_result_must_be_a_mapping")
    if "decisions" not in engine_result or not isinstance(engine_result["decisions"], list):
        raise ValueError("engine_result_decisions_must_be_a_list")

    identity = _validated_identity(strategy_identity)
    now = datetime.now(timezone.utc)
    expected = _validated_frame_clocks(engine_frames, now=now)
    observed_by_key = _observed_availability_by_key(engine_frames, observed_available_at)
    supplied_input_hash = engine_result.get("engine_input_hash")
    if not isinstance(supplied_input_hash, str):
        raise ValueError("engine_input_hash_missing")
    if supplied_input_hash != hash_engine_inputs(engine_frames):
        raise ValueError("engine_input_hash_does_not_match_frames")
    decisions = engine_result["decisions"]
    if len(decisions) != len(expected):
        raise ValueError("engine_decision_count_does_not_match_input_coverage")

    seen: set[tuple[str, str]] = set()
    bound: list[DecisionTraceRow] = []
    for ordinal, raw in enumerate(decisions):
        if not isinstance(raw, Mapping):
            raise ValueError(f"engine_decision_row_{ordinal}_must_be_a_mapping")
        if any(not isinstance(key, str) for key in raw):
            raise ValueError(f"engine_decision_row_{ordinal}_keys_must_be_text")
        actual_fields = set(raw)
        if actual_fields != _ENGINE_DECISION_FIELDS:
            missing = sorted(_ENGINE_DECISION_FIELDS - actual_fields)
            extra = sorted(actual_fields - _ENGINE_DECISION_FIELDS)
            raise ValueError(
                f"engine_decision_row_{ordinal}_fields_invalid: "
                f"missing={missing}; extra={extra}"
            )

        symbol = raw["symbol"]
        if not isinstance(symbol, str) or not symbol or symbol != symbol.strip():
            raise ValueError(f"engine_decision_row_{ordinal}_symbol_invalid")
        bar_open_dt = _utc_timestamp(raw["bar_open"], "bar_open")
        bar_open = bar_open_dt.isoformat()
        key = (symbol, bar_open)
        if key not in expected:
            raise ValueError(f"engine_decision_row_{ordinal}_has_extra_key: {key}")
        if key in seen:
            raise ValueError(f"engine_decision_row_{ordinal}_duplicates_key: {key}")
        seen.add(key)

        bar_close_dt = _utc_timestamp(raw["bar_close"], "bar_close")
        decision_at_dt = _utc_timestamp(raw["decision_at"], "decision_at")
        if bar_close_dt != bar_open_dt + BAR_DURATION:
            raise ValueError(f"engine_decision_row_{ordinal}_bar_close_is_not_one_hour_after_open")
        if decision_at_dt != bar_close_dt:
            raise ValueError(f"engine_decision_row_{ordinal}_decision_at_must_equal_bar_close")
        if decision_at_dt >= now:
            raise ValueError(f"engine_decision_row_{ordinal}_is_future_or_unclosed")

        setup = raw["setup"]
        if type(setup) is not bool:
            raise ValueError(f"engine_decision_row_{ordinal}_setup_must_be_bool")
        expected_setup, context_available = expected[key]
        if setup != expected_setup:
            raise ValueError(f"engine_decision_row_{ordinal}_setup_does_not_match_input")
        if raw["availability_basis"] != AVAILABILITY_BASIS:
            raise ValueError(
                f"engine_decision_row_{ordinal}_availability_basis_must_be_bar_close_assumed"
            )
        _validate_setup_decision(
            setup,
            raw["decision"],
            raw["reason"],
            context_available=context_available,
        )

        available_at = None
        availability_basis = AVAILABILITY_BASIS
        if observed_by_key is not None:
            available_at = observed_by_key[key]
            available_at_dt = _utc_timestamp(available_at, "available_at")
            if available_at_dt < bar_close_dt:
                raise ValueError(
                    f"engine_decision_row_{ordinal}_observed_available_at_precedes_bar_close"
                )
            if available_at_dt > decision_at_dt:
                raise ValueError(
                    f"engine_decision_row_{ordinal}_observed_available_at_after_decision_at"
                )
            availability_basis = OBSERVED_AVAILABILITY_BASIS

        record = DecisionRecord(
            candidate_id=identity.candidate_id,
            symbol=symbol,
            timeframe=TIMEFRAME,
            decision=raw["decision"],
            reason=raw["reason"],
            bar_open=bar_open_dt.isoformat(),
            bar_close=bar_close_dt.isoformat(),
            decision_at=decision_at_dt.isoformat(),
            strategy_identity_hash=identity.identity_hash,
            available_at=available_at,
        )
        bound.append(
            DecisionTraceRow(
                record=record,
                setup=setup,
                availability_basis=availability_basis,
            )
        )

    if seen != set(expected):
        missing = sorted(set(expected) - seen)
        raise ValueError(f"engine_decision_trace_missing_keys: {missing}")

    bound.sort(key=lambda row: (row.record.symbol, row.record.bar_open))
    return BoundDecisionTrace(
        strategy_identity=identity,
        rows=tuple(bound),
        engine_input_hash=supplied_input_hash,
    )


__all__ = [
    "AVAILABILITY_BASIS",
    "OBSERVED_AVAILABILITY_BASIS",
    "DECISION_TRACE_SCHEMA_VERSION",
    "BoundDecisionTrace",
    "DecisionTraceRow",
    "bind_decision_trace",
    "deserialize_decision_trace",
]
