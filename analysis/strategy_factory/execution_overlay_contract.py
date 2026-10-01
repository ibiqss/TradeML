"""Contracts for the research-only five-minute execution overlay.

The overlay is intentionally downstream of a frozen hourly parent signal.  It
does not discover signals, fit models, choose stops, size positions, or alter
the shadow registry.  This module contains only immutable metadata and
causality/timing helpers shared by the offline runner and its tests.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from typing import Any, Mapping


OVERLAY_SCHEMA_VERSION = "execution_overlay_v1"
OVERLAY_ID = "five_minute_execution_overlay_v1"
OVERLAY_VERSION = "five_minute_execution_overlay_v1"
OVERLAY_SIGNAL_TIMEFRAME = "1h"
OVERLAY_EXECUTION_TIMEFRAME = "5m"
WINDOW_BARS = 12
TIMING_OFFSETS = (0, 1, 3, 6, 12)
QUOTE_MAX_AGE_SECONDS = 2.0
ENTRY_DEADLINE_SECONDS = 60.0


PARENT_CONTRACTS: dict[str, dict[str, Any]] = {
    "LONG_FROZEN_CORE_69K": {
        "side": "LONG",
        "planned_entry_offset_hours": 5,
        "horizon_hours": 48,
        "extension_symbols": ("BTC", "SOL"),
        "extension_horizon_hours": 96,
    },
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96": {
        "side": "SHORT",
        "planned_entry_offset_hours": 1,
        "horizon_hours": 96,
        "extension_symbols": (),
        "extension_horizon_hours": None,
    },
    "SHORT_CAUSAL_RANKER_TRANSITION_H96": {
        "side": "SHORT",
        "planned_entry_offset_hours": 1,
        "horizon_hours": 96,
        "extension_symbols": (),
        "extension_horizon_hours": None,
    },
}


def canonical_hash(value: Any) -> str:
    """Return a deterministic SHA-256 for JSON-compatible evidence."""

    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def utc_timestamp(value: Any) -> datetime:
    """Parse an aware UTC timestamp and reject naive values."""

    if isinstance(value, datetime):
        stamp = value
    else:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("timestamp must include timezone")
    return stamp.astimezone(timezone.utc)


def timestamp_iso(value: Any) -> str:
    return utc_timestamp(value).isoformat()


def parent_contract(candidate_id: str) -> dict[str, Any]:
    try:
        value = dict(PARENT_CONTRACTS[str(candidate_id)])
    except KeyError as exc:
        raise ValueError(f"unsupported frozen parent: {candidate_id}") from exc
    value["candidate_id"] = str(candidate_id)
    value["extension_symbols"] = list(value["extension_symbols"])
    return value


def planned_entry_time(candidate_id: str, signal_time: Any) -> datetime:
    contract = parent_contract(candidate_id)
    return utc_timestamp(signal_time) + timedelta(hours=int(contract["planned_entry_offset_hours"]))


def validate_parent_event(event: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one frozen-parent event without inferring missing fields."""

    candidate_id = str(event.get("candidate_id", ""))
    contract = parent_contract(candidate_id)
    version = str(event.get("candidate_version", "")).strip()
    if not version:
        raise ValueError("candidate_version is required")
    symbol = str(event.get("symbol", "")).upper().replace("/USDT", "").replace("USDT", "")
    if symbol not in {"BTC", "ETH", "SOL"}:
        raise ValueError(f"unsupported symbol: {symbol}")
    side = str(event.get("side", "")).upper()
    if side != contract["side"]:
        raise ValueError(f"parent side mismatch for {candidate_id}: {side}")
    signal_time = utc_timestamp(event.get("signal_time"))
    expected_plan = planned_entry_time(candidate_id, signal_time)
    supplied_plan = event.get("planned_entry_time") or event.get("entry_time")
    if supplied_plan is not None:
        actual_plan = utc_timestamp(supplied_plan)
        if actual_plan != expected_plan:
            raise ValueError(
                f"planned entry mismatch for {candidate_id}: "
                f"expected {expected_plan.isoformat()}, got {actual_plan.isoformat()}"
            )
    return {
        "candidate_id": candidate_id,
        "candidate_version": version,
        "symbol": symbol,
        "side": side,
        "signal_time": signal_time,
        "planned_entry_time": expected_plan,
        "horizon_hours": int(contract["horizon_hours"]),
        "extension_horizon_hours": (
            int(contract["extension_horizon_hours"])
            if symbol in contract["extension_symbols"] and contract["extension_horizon_hours"]
            else None
        ),
    }


def event_id(
    *,
    candidate_id: str,
    candidate_version: str,
    symbol: str,
    signal_time: Any,
    mode: str,
    timing_variant: str,
) -> str:
    """Stable event identity used for retry/replay deduplication."""

    return canonical_hash(
        {
            "overlay_id": OVERLAY_ID,
            "candidate_id": candidate_id,
            "candidate_version": candidate_version,
            "symbol": symbol,
            "signal_time": timestamp_iso(signal_time),
            "mode": mode,
            "timing_variant": timing_variant,
        }
    )


@dataclass(frozen=True)
class ExecutionOverlaySpec:
    """Immutable first-version overlay policy.

    The explicit booleans make it impossible for a caller to quietly turn
    this timing study into a stop, profit, leverage, or sizing experiment.
    """

    schema_version: str = OVERLAY_SCHEMA_VERSION
    overlay_id: str = OVERLAY_ID
    overlay_version: str = OVERLAY_VERSION
    signal_timeframe: str = OVERLAY_SIGNAL_TIMEFRAME
    execution_timeframe: str = OVERLAY_EXECUTION_TIMEFRAME
    window_bars: int = WINDOW_BARS
    timing_offsets: tuple[int, ...] = TIMING_OFFSETS
    quote_max_age_seconds: float = QUOTE_MAX_AGE_SECONDS
    entry_deadline_seconds: float = ENTRY_DEADLINE_SECONDS
    entry_rule: str = "closed_5m_decision_then_next_5m_open"
    exit_rule: str = "inherit_parent_horizon_reanchored_to_actual_fill"
    stop_policy: str = "none_in_overlay_inherit_parent_reference_only"
    profit_exit_enabled: bool = False
    leverage_enabled: bool = False
    sizing_enabled: bool = False
    live_execution_enabled: bool = False
    parent_ids: tuple[str, ...] = tuple(PARENT_CONTRACTS)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> tuple[bool, list[str]]:
        errors: list[str] = []
        if self.schema_version != OVERLAY_SCHEMA_VERSION:
            errors.append("schema_version_mismatch")
        if self.overlay_id != OVERLAY_ID or self.overlay_version != OVERLAY_VERSION:
            errors.append("overlay_identity_mismatch")
        if self.signal_timeframe != "1h" or self.execution_timeframe != "5m":
            errors.append("timeframe_contract_mismatch")
        if self.window_bars != WINDOW_BARS:
            errors.append("window_bars_must_equal_12")
        if tuple(self.timing_offsets) != TIMING_OFFSETS:
            errors.append("timing_offsets_mismatch")
        if not math.isfinite(float(self.quote_max_age_seconds)) or self.quote_max_age_seconds <= 0:
            errors.append("quote_max_age_invalid")
        if not math.isfinite(float(self.entry_deadline_seconds)) or self.entry_deadline_seconds <= 0:
            errors.append("entry_deadline_invalid")
        if self.entry_rule != "closed_5m_decision_then_next_5m_open":
            errors.append("entry_rule_mismatch")
        if self.exit_rule != "inherit_parent_horizon_reanchored_to_actual_fill":
            errors.append("exit_rule_mismatch")
        if self.profit_exit_enabled or self.leverage_enabled or self.sizing_enabled:
            errors.append("alpha_risk_or_profit_overlay_forbidden")
        if self.live_execution_enabled:
            errors.append("live_execution_forbidden")
        if not self.parent_ids or set(self.parent_ids) != set(PARENT_CONTRACTS):
            errors.append("parent_roster_mismatch")
        return not errors, errors

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["timing_offsets"] = list(self.timing_offsets)
        value["parent_ids"] = list(self.parent_ids)
        value["metadata"] = dict(self.metadata)
        value["spec_hash"] = canonical_hash(value)
        return value


def normalize_symbol(value: Any) -> str:
    return str(value).upper().replace("/USDT", "").replace("USDT", "")


def five_minute_index(frame: Any) -> Any:
    """Validate and normalize a 5m pandas frame index lazily."""

    import pandas as pd

    out = frame.copy()
    if "timestamp" in out.columns and not isinstance(out.index, pd.DatetimeIndex):
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="raise")
        out = out.set_index("timestamp")
    if not isinstance(out.index, pd.DatetimeIndex):
        raise ValueError("5m frame requires a DatetimeIndex or timestamp column")
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")
    out = out.sort_index()
    if out.index.has_duplicates or not out.index.is_monotonic_increasing:
        raise ValueError("5m frame index must be unique and increasing")
    required = {"open", "high", "low", "close"}
    missing = sorted(required - set(out.columns))
    if missing:
        raise ValueError(f"5m frame missing OHLC columns: {missing}")
    return out


def contiguous_slice(frame: Any, start: int, end: int) -> bool:
    """Return whether [start, end] is a complete 5m path."""

    import pandas as pd

    if start < 0 or end < start or end >= len(frame):
        return False
    index = frame.index[start : end + 1]
    if len(index) <= 1:
        return True
    return bool((index[1:] - index[:-1] == pd.Timedelta(minutes=5)).all())

