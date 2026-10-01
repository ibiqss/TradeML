"""Read-only matcher for three-reference shadow events and frozen ledgers.

This module compares a SQLite *snapshot* of ``runtime_events`` with the
three immutable Backtrader trade ledgers.  It is deliberately an audit tool:
it never opens a writable SQLite connection, writes to the input directory,
or contacts an exchange/server.

Usage::

    python -m analysis.strategy_factory.three_reference_live_trade_match \
        --runtime-db path/to/runtime.sqlite3 \
        --backtest-dir analysis/reports/three_reference_backtrader_20260912_v1

The default output is a timestamped directory below ``analysis/reports`` with
``report.json`` and ``report.md``.  A match is event-level evidence only; it
does not certify strategy quality, shadow permission, or live eligibility.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import quote

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BACKTEST_DIR = ROOT / "analysis/reports/three_reference_backtrader_20260912_v1"
DEFAULT_REPORT_ROOT = ROOT / "analysis/reports"

FROZEN_CANDIDATES = (
    "LONG_FROZEN_CORE_69K",
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
    "SHORT_CAUSAL_RANKER_TRANSITION_H96",
)
EXPECTED_CANDIDATE_VERSION = "three_reference_runtime_prepare_v1"
BACKTEST_STEMS = {
    "LONG_FROZEN_CORE_69K": "long_frozen_core_69k",
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96": "short_causal_ranker_sideways_h96",
    "SHORT_CAUSAL_RANKER_TRANSITION_H96": "short_causal_ranker_transition_h96",
}
EVENT_TYPES = {
    "research_paper_signal_queued",
    "research_paper_entry",
    "research_paper_exit",
    "research_paper_cost_reconciled",
}
OBSERVED_EVENT_TYPES = {"research_paper_entry", "research_paper_exit"}
COST_EVENT_TYPE = "research_paper_cost_reconciled"
LEGACY_CANDIDATE_HINTS = {
    "LONG_FROZEN_CORE_69K",
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
    "SHORT_CAUSAL_RANKER_TRANSITION_H96",
    "SHORT_70K_SIDEWAYS_FEATURE_GUARD",
    "SHORT_70K_TARGETED_CAUSAL_RANKER",
}

# Price equality is intentionally strict enough to identify a changed fill,
# while allowing JSON/parquet float round trips.  Timestamps are always exact
# after UTC canonicalisation.
PRICE_REL_TOL = 1e-9
PRICE_ABS_TOL = 1e-8
NUMERIC_REL_TOL = 1e-9
NUMERIC_ABS_TOL = 1e-7
COST_FIELD_ALIASES = {
    "cost_status": ("cost_status",),
    "fee_bps": ("fee_bps_round_trip", "fee_bps", "fees_bps", "entry_fee_bps", "exit_fee_bps"),
    "entry_fee_bps": ("entry_fee_bps",),
    "entry_fee_status": ("entry_fee_status",),
    "exit_fee_bps": ("exit_fee_bps",),
    "exit_fee_status": ("exit_fee_status",),
    "slippage_bps": ("slippage_bps_round_trip", "slippage_bps", "entry_slippage_bps", "exit_slippage_bps"),
    "execution_stress_bps": ("execution_stress_bps", "stress_bps"),
    "total_cost_bps": ("total_cost_bps", "cost_bps", "cost_bps_round_trip", "execution_cost_bps"),
    "gross_return_bps": ("gross_return_bps",),
    "net_return_bps": ("net_return_bps",),
}


def _is_mapping(value: Any) -> bool:
    return isinstance(value, Mapping)


def normalize_symbol(value: Any) -> str | None:
    """Return a canonical USDT symbol (for example ``SOLUSDT``).

    Backtest rows use bare base symbols while runtime events commonly use
    ``SOL/USDT``, ``SOLUSDT`` or ``SOL/USDT:USDT``.  Treating a bare known
    base as a USDT market keeps those forms comparable without accepting a
    different quote market accidentally.
    """

    if value is None:
        return None
    raw = str(value).strip().upper()
    if not raw:
        return None
    raw = raw.replace(" ", "")
    if ":" in raw:
        raw = raw.split(":", 1)[0]
    if "/" in raw:
        base, quote_part = raw.split("/", 1)
        quote_part = quote_part.split(":", 1)[0]
        if quote_part:
            return f"{base}{quote_part}"
        raw = base
    raw = raw.replace("-", "").replace("_", "")
    if raw in {"BTC", "ETH", "SOL"}:
        return f"{raw}USDT"
    if raw.endswith("USDT"):
        return raw
    # ``BTCUSD`` is not silently treated as BTCUSDT.  Unknown/other quote
    # symbols remain visible and therefore fail identity matching.
    return raw


# A descriptive alias makes call sites/tests that use the project wording
# discoverable without importing live runtime code.
canonical_symbol = normalize_symbol


def normalize_side(value: Any) -> str | None:
    if value is None:
        return None
    side = str(value).strip().upper()
    if side in {"LONG", "BUY"}:
        return "LONG"
    if side in {"SHORT", "SELL"}:
        return "SHORT"
    return side or None


def normalize_candidate_id(value: Any) -> str | None:
    if value is None:
        return None
    candidate = str(value).strip().upper()
    return candidate or None


def canonical_time(value: Any) -> str | None:
    """Canonicalise an event/ledger timestamp to a UTC ISO string.

    Runtime contracts require UTC.  A naive timestamp is interpreted as UTC
    for compatibility with older parquet exports; the report records the
    canonical value and never changes the source artifact.
    """

    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if pd.isna(stamp):
        return None
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.isoformat()


def _time_key(value: Any) -> int | None:
    canonical = canonical_time(value)
    if canonical is None:
        return None
    try:
        return int(pd.Timestamp(canonical).value)
    except (TypeError, ValueError, OverflowError):
        return None


def _normalize_signal_window(start: Any = None, end: Any = None) -> tuple[str | None, str | None, int | None, int | None]:
    start_time = canonical_time(start) if start is not None else None
    end_time = canonical_time(end) if end is not None else None
    if start is not None and start_time is None:
        raise ValueError("signal_window_start must be a valid timestamp")
    if end is not None and end_time is None:
        raise ValueError("signal_window_end must be a valid timestamp")
    start_key = _time_key(start_time)
    end_key = _time_key(end_time)
    if start_key is not None and end_key is not None and start_key >= end_key:
        raise ValueError("signal window start must be earlier than its exclusive end")
    return start_time, end_time, start_key, end_key


def _in_signal_window(value: Any, start_key: int | None, end_key: int | None) -> bool:
    if start_key is None and end_key is None:
        return True
    signal_key = _time_key(value)
    if signal_key is None:
        return False
    return (start_key is None or signal_key >= start_key) and (end_key is None or signal_key < end_key)


def _finite_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _first(mapping_sources: Sequence[Mapping[str, Any]], *keys: str) -> Any:
    for source in mapping_sources:
        for key in keys:
            if key in source and source[key] is not None:
                return source[key]
    return None


def _nested_fill(sources: Sequence[Mapping[str, Any]], key: str) -> Any:
    for source in sources:
        for name in ("observed_entry_fill", "observed_exit_fill", "entry_fill", "exit_fill"):
            value = source.get(name)
            if isinstance(value, Mapping) and value.get(key) is not None:
                return value[key]
    return None


def _parse_payload(value: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(value, Mapping):
        return dict(value), None
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError as exc:
            return None, f"payload_decode_error:{exc.__class__.__name__}"
    if not isinstance(value, str):
        return None, "payload_not_json"
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        return None, f"payload_json_error:{exc.__class__.__name__}"
    if not isinstance(parsed, Mapping):
        return None, "payload_not_object"
    return dict(parsed), None


def _recovered_marker(sources: Sequence[Mapping[str, Any]], kind: str | None) -> bool:
    values: list[Any] = [kind]
    for source in sources:
        values.extend(
            source.get(name)
            for name in (
                "fill_quality",
                "fill_type",
                "recovery_status",
                "recovered_at",
                "recovery_reason",
                "reason",
            )
        )
        for name in ("observed_entry_fill", "observed_exit_fill", "entry_fill", "exit_fill"):
            nested = source.get(name)
            if isinstance(nested, Mapping):
                values.extend(nested.get(key) for key in ("fill_quality", "fill_type", "recovered_at", "status", "reason"))
    for value in values:
        if value is None:
            continue
        text = str(value).upper()
        if "RECOVER" in text:
            return True
    return False


def _nested_fill_for(sources: Sequence[Mapping[str, Any]], side: str) -> Mapping[str, Any] | None:
    names = (
        ("observed_entry_fill", "entry_fill")
        if side == "entry"
        else ("observed_exit_fill", "exit_fill")
    )
    for source in sources:
        for name in names:
            fill = source.get(name)
            if isinstance(fill, Mapping):
                return fill
    return None


def _fill_provenance(fill: Mapping[str, Any] | None, sources: Sequence[Mapping[str, Any]]) -> str:
    """Classify fill evidence without inferring quote observation from absence."""

    if fill is not None:
        if fill.get("status") == "FILLED" and fill.get("fill_type") == "OBSERVED_QUOTE_PAPER":
            return "QUOTE_PAPER"
        fill_values = (fill.get("fill_type"), fill.get("fill_quality"), fill.get("status"), fill.get("reason"))
        if any(value is not None and "RECOVER" in str(value).upper() for value in fill_values):
            return "RECOVERED_ESTIMATE"
        markers = [value for value in fill_values if value is not None]
    else:
        markers = []

    for source in sources:
        markers.extend(
            source.get(name)
            for name in ("execution_mode", "fill_type", "fill_quality", "execution_source")
            if source.get(name) is not None
        )
    normalized = {str(value).strip().upper() for value in markers}
    if any("RECOVER" in value for value in normalized):
        return "RECOVERED_ESTIMATE"
    if any(
        value in {"CANDLE_REPLAY", "REFERENCE_CANDLE_REPLAY", "OHLC_NEXT_OPEN_REFERENCE"}
        or "CANDLE_REPLAY" in value
        for value in normalized
    ):
        return "CANDLE_REPLAY"
    return "UNKNOWN"


def _event_fill_provenance(kind: str | None, sources: Sequence[Mapping[str, Any]]) -> tuple[str, bool, dict[str, str]]:
    entry_fill = _nested_fill_for(sources, "entry")
    exit_fill = _nested_fill_for(sources, "exit")
    entry_provenance = _fill_provenance(entry_fill, sources)
    exit_provenance = _fill_provenance(exit_fill, sources)
    per_fill = {"entry": entry_provenance, "exit": exit_provenance}
    active_fill = entry_provenance if kind == "research_paper_entry" else exit_provenance
    return active_fill, active_fill == "QUOTE_PAPER", per_fill


def _sequence_number(event: Mapping[str, Any]) -> int | None:
    value = event.get("monotonic_sequence")
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _lifecycle_key(event: Mapping[str, Any]) -> str | None:
    value = event.get("lifecycle_key")
    if value is None:
        return None
    key = str(value).strip()
    return key or None


def _event_order_key(event: Mapping[str, Any]) -> tuple[int, int, str]:
    sequence = _sequence_number(event)
    timestamp = _time_key(event.get("event_time"))
    return (
        sequence if sequence is not None else (timestamp if timestamp is not None else 2**63 - 1),
        int(event.get("row_number") or 0),
        str(event.get("event_id") or ""),
    )


def _lifecycle_group_key(event: Mapping[str, Any]) -> tuple[str | None, str] | None:
    lifecycle = _lifecycle_key(event)
    if lifecycle is None:
        return None
    runtime_id = event.get("runtime_id")
    return (str(runtime_id) if runtime_id is not None else None, lifecycle)


def _event_key(event: Mapping[str, Any]) -> tuple[Any, ...] | None:
    candidate = normalize_candidate_id(event.get("candidate_id"))
    symbol = normalize_symbol(event.get("symbol"))
    side = normalize_side(event.get("side"))
    signal = _time_key(event.get("signal_time"))
    if not candidate or not symbol or not side or signal is None:
        return None
    return candidate, symbol, side, signal


def _event_identity(event: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": normalize_candidate_id(event.get("candidate_id")),
        "symbol": normalize_symbol(event.get("symbol")),
        "side": normalize_side(event.get("side")),
        "signal_time": canonical_time(event.get("signal_time")),
    }


def parse_runtime_event(row: Mapping[str, Any], row_number: int = 0) -> dict[str, Any]:
    """Parse one SQLite row without treating lifecycle snapshots as fills.

    New lifecycle rows persist ``{pending, open, event}``; older rows persist
    the event payload directly.  The nested ``event`` wins over context,
    while context fills in omitted identity/fill fields.  An envelope with no
    concrete nested event is marked ``snapshot_only`` and is never counted as
    an observed entry/exit.
    """

    row_dict = dict(row)
    payload, payload_error = _parse_payload(row_dict.get("payload_json"))
    if payload is None:
        return {
            "row_number": int(row_number),
            "event_id": row_dict.get("event_id"),
            "runtime_id": row_dict.get("runtime_id"),
            "run_id": row_dict.get("run_id"),
            "lifecycle_key": row_dict.get("lifecycle_key"),
            "monotonic_sequence": row_dict.get("monotonic_sequence"),
            "event_type": str(row_dict.get("event_type") or "").strip().lower() or None,
            "parse_status": "INVALID_PAYLOAD",
            "parse_error": payload_error,
            "snapshot_only": False,
            "observed": False,
            "identity": {"candidate_id": None, "symbol": None, "side": None, "signal_time": None},
        }

    nested_event = payload.get("event")
    pending = payload.get("pending")
    open_position = payload.get("open")
    has_envelope = any(key in payload for key in ("pending", "open", "event"))
    event_body = dict(nested_event) if isinstance(nested_event, Mapping) else {}
    # Precedence is event > direct payload > open > pending > SQLite columns.
    sources: list[Mapping[str, Any]] = [event_body]
    sources.append(payload)
    if isinstance(open_position, Mapping):
        sources.append(open_position)
    if isinstance(pending, Mapping):
        sources.append(pending)
    sources.append(row_dict)

    kind_value = _first(sources, "event_type")
    kind = str(kind_value).strip().lower() if kind_value is not None else None
    # A nested event is concrete only when it has content.  A row whose
    # payload is merely current open/pending lifecycle state must remain a
    # snapshot even if the SQL column says ``research_paper_entry``.
    concrete_event = bool(event_body) or (
        not has_envelope
        and kind in EVENT_TYPES
    )
    snapshot_only = bool(kind in EVENT_TYPES and has_envelope and not concrete_event)
    candidate_id = normalize_candidate_id(_first(sources, "candidate_id"))
    candidate_version_value = _first(sources, "candidate_version", "version")
    raw_symbol = _first(sources, "symbol")
    symbol = normalize_symbol(raw_symbol)
    side = normalize_side(_first(sources, "side"))
    signal_value = _first(sources, "signal_time", "signal_candle_time", "candle_time")
    planned_entry_value = _first(sources, "planned_entry_time", "entry_due_at", "planned_entry_at")
    actual_entry_value = _first(sources, "actual_entry_time", "entry_time", "filled_entry_time")
    planned_exit_value = _first(sources, "planned_exit_time", "expected_exit_time", "scheduled_exit_time")
    actual_exit_value = _first(sources, "actual_exit_time", "exit_time", "filled_exit_time")

    entry_price_value = _first(sources, "entry_price", "actual_entry_price")
    if entry_price_value is None:
        entry_price_value = _nested_fill(sources, "vwap")
    exit_price_value = _first(sources, "exit_price", "actual_exit_price")
    if exit_price_value is None:
        # Do not use an entry fill as an exit price.  ``_nested_fill`` checks
        # both names, so inspect exit fill objects explicitly here.
        for source in sources:
            for name in ("observed_exit_fill", "exit_fill"):
                nested = source.get(name)
                if isinstance(nested, Mapping) and nested.get("vwap") is not None:
                    exit_price_value = nested["vwap"]
                    break
            if exit_price_value is not None:
                break

    raw_cost_status = _first(sources, "cost_status")
    cost_status = str(raw_cost_status).strip() if raw_cost_status is not None else None
    cost_incomplete = bool(
        cost_status
        and cost_status.upper() in {
            "COST_INCOMPLETE",
            "INCOMPLETE",
            "UNKNOWN",
            "NON_COMPARABLE",
            "MISSING",
        }
    )
    # Preserve component fee observations independently.  Some runtime exits
    # intentionally write zero into the aggregate fee field while costs are
    # unresolved; that zero is a placeholder, not evidence of a free fill.
    entry_fee = _finite_number(_first(sources, "entry_fee_bps"))
    exit_fee = _finite_number(_first(sources, "exit_fee_bps"))
    fee = None if cost_incomplete else _finite_number(
        _first(sources, "fee_bps_round_trip", "fee_bps", "fees_bps")
    )
    if fee is None and not cost_incomplete:
        if entry_fee is not None or exit_fee is not None:
            fee = (entry_fee or 0.0) + (exit_fee or 0.0)
    slippage = _finite_number(_first(sources, "slippage_bps_round_trip", "slippage_bps"))
    if slippage is None:
        entry_slip = _finite_number(_first(sources, "entry_slippage_bps"))
        exit_slip = _finite_number(_first(sources, "exit_slippage_bps"))
        if entry_slip is not None or exit_slip is not None:
            slippage = (entry_slip or 0.0) + (exit_slip or 0.0)
    stress = _finite_number(_first(sources, "execution_stress_bps", "stress_bps"))
    total_cost = None if cost_incomplete else _finite_number(
        _first(sources, "total_cost_bps", "cost_bps", "cost_bps_round_trip", "execution_cost_bps")
    )
    if total_cost is None and not cost_incomplete and any(value is not None for value in (fee, slippage, stress)):
        total_cost = (fee or 0.0) + (slippage or 0.0) + (stress or 0.0)

    recovered = _recovered_marker(sources, kind)
    fill_provenance, quote_observed, nested_fill_provenance = _event_fill_provenance(kind, sources)
    cost_fields_present = sorted({
        field
        for field, aliases in COST_FIELD_ALIASES.items()
        if any(name in source for source in sources for name in aliases)
    })
    parsed: dict[str, Any] = {
        "row_number": int(row_number),
        "event_id": row_dict.get("event_id"),
        "runtime_id": row_dict.get("runtime_id") or _first(sources, "runtime_id"),
        "run_id": _first(sources, "run_id"),
        "lifecycle_key": row_dict.get("lifecycle_key") or _first(sources, "lifecycle_key"),
        "monotonic_sequence": row_dict.get("monotonic_sequence"),
        "event_time": canonical_time(_first(sources, "event_time", "ingested_at")),
        "event_type": kind,
        "candidate_id": candidate_id,
        "candidate_version": str(candidate_version_value).strip() if candidate_version_value is not None else None,
        "raw_symbol": str(raw_symbol) if raw_symbol is not None else None,
        "symbol": symbol,
        "side": side,
        "signal_time": canonical_time(signal_value),
        "planned_entry_time": canonical_time(planned_entry_value),
        "actual_entry_time": canonical_time(actual_entry_value),
        "planned_exit_time": canonical_time(planned_exit_value),
        "actual_exit_time": canonical_time(actual_exit_value),
        "entry_price": _finite_number(entry_price_value),
        "exit_price": _finite_number(exit_price_value),
        "cost_status": cost_status,
        "cost_fields_present": cost_fields_present,
        "fee_bps": fee,
        "entry_fee_bps": entry_fee,
        "entry_fee_status": _first(sources, "entry_fee_status"),
        "exit_fee_bps": exit_fee,
        "exit_fee_status": _first(sources, "exit_fee_status"),
        "slippage_bps": slippage,
        "execution_stress_bps": stress,
        "total_cost_bps": total_cost,
        "gross_return_bps": _finite_number(_first(sources, "gross_return_bps")),
        "net_return_bps": _finite_number(_first(sources, "net_return_bps")),
        "exit_reason": _first(sources, "exit_reason"),
        "bars_held": _finite_number(_first(sources, "bars_held", "holding_bars")),
        "fill_quality": _first(sources, "fill_quality", "fill_type"),
        "fill_provenance": fill_provenance,
        "nested_fill_provenance": nested_fill_provenance,
        "quote_observed": bool(quote_observed),
        "recovered": bool(recovered),
        "snapshot_only": bool(snapshot_only),
        "parse_status": "OK",
        # ``observed`` is the historical broad event-level flag.  Quote-paper
        # evidence is stricter and is reported independently above.
        "observed": bool(kind in OBSERVED_EVENT_TYPES and concrete_event and not recovered),
        "source": "event_envelope" if isinstance(nested_event, Mapping) else "direct_payload",
    }
    parsed["identity"] = _event_identity(parsed)
    parsed["identity_key"] = _event_key(parsed)
    if parsed["event_type"] not in EVENT_TYPES:
        parsed["observed"] = False
    return parsed


def _resolve_runtime_db(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    if resolved.is_dir():
        resolved = resolved / "runtime.sqlite3"
    return resolved


def _readonly_connection(path: str | Path) -> sqlite3.Connection:
    """Open SQLite using URI ``mode=ro``; this function cannot create files."""

    resolved = _resolve_runtime_db(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"runtime SQLite snapshot not found: {resolved}")
    # SQLite URI paths use forward slashes.  Keep the drive colon unescaped;
    # quote spaces and other URI characters so Windows paths work reliably.
    uri_path = quote(resolved.as_posix(), safe="/:\\")
    connection = sqlite3.connect(f"file:{uri_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def load_runtime_events(runtime_db: str | Path) -> list[dict[str, Any]]:
    """Read and parse all recognized/runtime rows in monotonic order."""

    connection = _readonly_connection(runtime_db)
    try:
        try:
            rows = connection.execute(
                "SELECT * FROM runtime_events ORDER BY monotonic_sequence, event_time, event_id"
            ).fetchall()
        except sqlite3.OperationalError as exc:
            raise ValueError("runtime SQLite snapshot has no readable runtime_events table") from exc
    finally:
        connection.close()
    return [parse_runtime_event(row, index) for index, row in enumerate(rows)]


# Backward/discoverability aliases for callers that describe the operation as
# an event export reader rather than a loader.
read_runtime_events = load_runtime_events
parse_event = parse_runtime_event


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


def _serializable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serializable(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return canonical_time(value)
    if isinstance(value, (int, str, bool)) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _load_backtest_ledger(path: Path, candidate_id: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "candidate_id": candidate_id,
        "path": _relative(path),
        "sha256": _sha256(path) if path.is_file() else None,
        "rows": [],
        "row_count": 0,
        "invalid_rows": [],
        "duplicate_identity_count": 0,
        "status": "OK",
    }
    if not path.is_file():
        result.update(status="NON_COMPARABLE", reason="backtest_ledger_missing")
        return result
    try:
        frame = pd.read_parquet(path)
    except Exception as exc:  # pragma: no cover - adapter-specific errors
        result.update(status="NON_COMPARABLE", reason="backtest_ledger_unreadable", error=str(exc))
        return result
    required = {"signal_time", "entry_time", "entry_price", "symbol", "side", "exit_time", "exit_price", "cost_bps"}
    missing = sorted(required - set(frame.columns))
    if missing:
        result.update(status="NON_COMPARABLE", reason="backtest_ledger_missing_columns", missing_columns=missing)
        return result
    rows: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []
    for index, raw in enumerate(frame.to_dict(orient="records")):
        row = _serializable(raw)
        # The frozen files are candidate-specific and intentionally do not
        # repeat candidate_id on every parquet row.  Bind identity to the
        # filename mapping, while retaining a mismatching explicit field as
        # an invalid row instead of silently rewriting it.
        explicit_candidate = normalize_candidate_id(row.get("candidate_id"))
        row_candidate = explicit_candidate or candidate_id
        row_symbol = normalize_symbol(row.get("symbol"))
        row_side = normalize_side(row.get("side"))
        signal_key = _time_key(row.get("signal_time"))
        row["candidate_id"] = row_candidate
        row["symbol"] = row_symbol
        row["side"] = row_side
        row["signal_time"] = canonical_time(row.get("signal_time"))
        row["entry_time"] = canonical_time(row.get("entry_time"))
        row["exit_time"] = canonical_time(row.get("exit_time"))
        row["_row_number"] = index
        row["_identity_key"] = (
            row_candidate,
            row_symbol,
            row_side,
            signal_key,
        ) if row_candidate and row_symbol and row_side and signal_key is not None else None
        errors: list[str] = []
        if explicit_candidate and explicit_candidate != candidate_id:
            errors.append("candidate_id_mismatch_to_ledger_file")
        if row_symbol is None:
            errors.append("symbol_missing_or_invalid")
        if row_side not in {"LONG", "SHORT"}:
            errors.append("side_missing_or_invalid")
        if signal_key is None:
            errors.append("signal_time_missing_or_invalid")
        for name in ("entry_time", "exit_time"):
            if row.get(name) is None:
                errors.append(f"{name}_missing_or_invalid")
        for name in ("entry_price", "exit_price", "cost_bps"):
            if _finite_number(raw.get(name)) is None:
                errors.append(f"{name}_missing_or_invalid")
        if errors:
            invalid_rows.append({"row_number": index, "reasons": errors, "row": row})
        else:
            rows.append(row)
    counts = Counter(row["_identity_key"] for row in rows)
    duplicate_count = sum(max(0, count - 1) for count in counts.values())
    result.update(
        rows=rows,
        row_count=int(len(frame)),
        valid_row_count=len(rows),
        invalid_rows=invalid_rows,
        duplicate_identity_count=int(duplicate_count),
        symbols=sorted({str(row["symbol"]) for row in rows}),
        sides=sorted({str(row["side"]) for row in rows}),
        signal_time_min=min((row["signal_time"] for row in rows), default=None),
        signal_time_max=max((row["signal_time"] for row in rows), default=None),
    )
    if invalid_rows:
        result["status"] = "NON_COMPARABLE"
        result["reason"] = "backtest_ledger_invalid_rows"
    return result


def load_backtest_ledgers(backtest_dir: str | Path = DEFAULT_BACKTEST_DIR) -> dict[str, dict[str, Any]]:
    """Load the exact three candidate-specific parquet ledgers read-only."""

    directory = Path(backtest_dir).expanduser().resolve()
    return {
        candidate: _load_backtest_ledger(directory / f"{stem}_trades.parquet", candidate)
        for candidate, stem in BACKTEST_STEMS.items()
    }


def load_backtest_ledgers_from_paths(
    ledger_paths: Mapping[str, str | Path],
) -> dict[str, dict[str, Any]]:
    """Load candidate ledgers from immutable bundle artifact paths.

    The deployed three-reference release stores one ``artifacts/trades.parquet``
    beside each signed bundle rather than in one flat report directory.  This
    helper keeps the matcher identity-bound to the candidate id supplied by
    the caller and never searches by filename or falls back to a generic
    historical ledger.
    """

    return {
        candidate: _load_backtest_ledger(Path(path).expanduser().resolve(), candidate)
        for candidate, path in ledger_paths.items()
    }


def _compare_time(actual: Any, expected: Any) -> dict[str, Any]:
    actual_canonical = canonical_time(actual)
    expected_canonical = canonical_time(expected)
    if actual_canonical is None:
        return {"status": "MISSING", "actual": None, "expected": expected_canonical, "delta_seconds": None}
    if expected_canonical is None:
        return {"status": "MISSING_EXPECTED", "actual": actual_canonical, "expected": None, "delta_seconds": None}
    delta = (pd.Timestamp(actual_canonical) - pd.Timestamp(expected_canonical)).total_seconds()
    return {
        "status": "MATCH" if delta == 0.0 else "MISMATCH",
        "actual": actual_canonical,
        "expected": expected_canonical,
        "delta_seconds": float(delta),
    }


def _compare_number(actual: Any, expected: Any, *, label: str) -> dict[str, Any]:
    actual_number = _finite_number(actual)
    expected_number = _finite_number(expected)
    if actual_number is None:
        return {"status": "MISSING", "actual": None, "expected": expected_number, "delta": None, "field": label}
    if expected_number is None:
        return {"status": "MISSING_EXPECTED", "actual": actual_number, "expected": None, "delta": None, "field": label}
    delta = actual_number - expected_number
    tolerance = NUMERIC_ABS_TOL + NUMERIC_REL_TOL * abs(expected_number)
    if label.endswith("price"):
        tolerance = PRICE_ABS_TOL + PRICE_REL_TOL * abs(expected_number)
    return {
        "status": "MATCH" if abs(delta) <= tolerance else "MISMATCH",
        "actual": actual_number,
        "expected": expected_number,
        "delta": float(delta),
        "tolerance": float(tolerance),
        "field": label,
    }


def _comparison_for(entry: Mapping[str, Any], exit_event: Mapping[str, Any] | None, backtest: Mapping[str, Any]) -> dict[str, Any]:
    exit_event = exit_event or {}
    # Planned entry is stored on the queued/open lifecycle; the entry event
    # carries it in normal runtime exports.  Planned exit may appear only on
    # the exit event for recovered/legacy rows.
    planned_entry = entry.get("planned_entry_time")
    planned_exit = exit_event.get("planned_exit_time") or entry.get("planned_exit_time")
    fields = {
        "entry": {
            "planned": _compare_time(planned_entry, backtest.get("entry_time")),
            "actual": _compare_time(entry.get("actual_entry_time"), backtest.get("entry_time")),
            "price": _compare_number(entry.get("entry_price"), backtest.get("entry_price"), label="entry_price"),
        },
        "exit": {
            "planned": _compare_time(planned_exit, backtest.get("exit_time")),
            "actual": _compare_time(exit_event.get("actual_exit_time"), backtest.get("exit_time")),
            "price": _compare_number(exit_event.get("exit_price"), backtest.get("exit_price"), label="exit_price"),
            "cost": _compare_number(exit_event.get("total_cost_bps"), backtest.get("cost_bps"), label="cost_bps"),
        },
    }
    # Planned timestamps are optional in older exports.  They are still
    # compared when present (a mismatch is material), but their absence must
    # not downgrade an otherwise complete observed entry/exit comparison.
    statuses = [
        fields["entry"][name]["status"]
        for name in ("actual", "price")
    ] + [
        fields["exit"][name]["status"]
        for name in ("actual", "price", "cost")
    ]
    for optional in (fields["entry"]["planned"], fields["exit"]["planned"]):
        if optional["status"] == "MISMATCH":
            statuses.append(optional["status"])
    if all(status == "MATCH" for status in statuses):
        status = "MATCH"
    elif any(status == "MISMATCH" for status in statuses):
        status = "MISMATCH"
    else:
        status = "INCOMPLETE"
    return {
        "status": status,
        "fields": fields,
        "runtime_entry_event_id": entry.get("event_id"),
        "runtime_exit_event_id": exit_event.get("event_id") if exit_event else None,
        "runtime_id": entry.get("runtime_id"),
        "run_id": entry.get("run_id"),
        "lifecycle_key": _lifecycle_key(entry),
        "runtime_entry_fill_provenance": entry.get("fill_provenance", "UNKNOWN"),
        "runtime_exit_fill_provenance": exit_event.get("fill_provenance", "UNKNOWN") if exit_event else "UNKNOWN",
        "quote_observed_trade": bool(
            entry.get("quote_observed") and exit_event and exit_event.get("quote_observed")
        ),
        "backtest_row_number": backtest.get("_row_number"),
        "identity": {
            "candidate_id": backtest.get("candidate_id"),
            "symbol": backtest.get("symbol"),
            "side": backtest.get("side"),
            "signal_time": backtest.get("signal_time"),
        },
    }


def _public_backtest_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        str(key): _serializable(value)
        for key, value in row.items()
        if not str(key).startswith("_")
    }


def _public_runtime_row(row: Mapping[str, Any]) -> dict[str, Any]:
    # Keep the report auditable but do not copy arbitrary payload/secret
    # metadata from runtime rows into a generated artifact.
    keys = (
        "row_number", "event_id", "runtime_id", "run_id", "lifecycle_key",
        "monotonic_sequence", "event_time", "event_type",
        "candidate_id", "raw_symbol", "symbol", "side", "signal_time",
        "candidate_version",
        "planned_entry_time", "actual_entry_time", "planned_exit_time", "actual_exit_time",
        "entry_price", "exit_price", "cost_status", "fee_bps", "entry_fee_bps", "entry_fee_status",
        "exit_fee_bps", "exit_fee_status",
        "slippage_bps", "execution_stress_bps",
        "total_cost_bps", "gross_return_bps", "net_return_bps", "exit_reason", "bars_held",
        "fill_quality", "fill_provenance", "nested_fill_provenance", "quote_observed",
        "cost_fields_present", "recovered", "snapshot_only", "observed", "parse_status", "parse_error",
    )
    return {key: _serializable(row.get(key)) for key in keys if key in row}


def _candidate_match(
    candidate_id: str,
    runtime_events: Sequence[Mapping[str, Any]],
    ledger: Mapping[str, Any],
) -> dict[str, Any]:
    relevant = [
        event for event in runtime_events
        if normalize_candidate_id(event.get("candidate_id")) == candidate_id
        and event.get("candidate_version") == EXPECTED_CANDIDATE_VERSION
    ]
    queues = [event for event in relevant if event.get("event_type") == "research_paper_signal_queued" and not event.get("snapshot_only")]
    entries = [event for event in relevant if event.get("event_type") == "research_paper_entry" and event.get("observed")]
    exits = [event for event in relevant if event.get("event_type") == "research_paper_exit" and event.get("observed")]
    cost_reconciliations = [event for event in relevant if event.get("event_type") == COST_EVENT_TYPE]
    recovered_entries = [event for event in relevant if event.get("event_type") == "research_paper_entry" and event.get("recovered")]
    recovered_exits = [event for event in relevant if event.get("event_type") == "research_paper_exit" and event.get("recovered")]
    snapshots = [event for event in relevant if event.get("snapshot_only")]

    target_rows = list(ledger.get("rows", []) or [])
    target_by_key: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in target_rows:
        key = row.get("_identity_key")
        if key is not None:
            target_by_key[key].append(row)

    queue_by_key: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    malformed_runtime: list[dict[str, Any]] = []
    non_comparable_runtime: list[dict[str, Any]] = []
    unmatched_runtime_entries: list[dict[str, Any]] = []
    unmatched_runtime_exits: list[dict[str, Any]] = []
    duplicate_runtime: list[dict[str, Any]] = []
    unapplied_cost_reconciliations: list[dict[str, Any]] = []
    lifecycle_events: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    legacy_events_by_identity: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for event in [*entries, *exits]:
        lifecycle = _lifecycle_group_key(event)
        identity_key = event.get("identity_key")
        if lifecycle is not None:
            # A persisted lifecycle key names the candidate/symbol lane and
            # may be reused for later signals.  Signal identity scopes each
            # individual trade within that lane.
            lifecycle_events[(*lifecycle, identity_key)].append(event)
        elif identity_key is None:
            malformed_runtime.append(_public_runtime_row(event))
            non_comparable_runtime.append({
                "reason": "runtime_trade_event_missing_lifecycle_and_identity",
                "event": _public_runtime_row(event),
            })
            if event.get("event_type") == "research_paper_entry":
                unmatched_runtime_entries.append(_public_runtime_row(event))
            else:
                unmatched_runtime_exits.append(_public_runtime_row(event))
        else:
            legacy_events_by_identity[identity_key].append(event)
    for event in queues:
        key = event.get("identity_key")
        if key is not None:
            queue_by_key[key].append(event)

    backtest_duplicate_count = sum(max(0, len(values) - 1) for values in target_by_key.values())
    matches: list[dict[str, Any]] = []
    unmatched_backtest: list[dict[str, Any]] = []
    duplicate_backtest: list[dict[str, Any]] = []
    assigned_rows: set[int] = set()

    trade_groups: list[dict[str, Any]] = []
    for lifecycle_trade_key, values in lifecycle_events.items():
        lifecycle = lifecycle_trade_key[:2]
        lifecycle_entries = sorted(
            (event for event in values if event.get("event_type") == "research_paper_entry"),
            key=_event_order_key,
        )
        lifecycle_exits = sorted(
            (event for event in values if event.get("event_type") == "research_paper_exit"),
            key=_event_order_key,
        )
        if len(lifecycle_entries) > 1 or len(lifecycle_exits) > 1:
            for event in values:
                non_comparable_runtime.append({
                    "reason": "duplicate_event_within_runtime_lifecycle",
                    "event": _public_runtime_row(event),
                })
                duplicate_runtime.append(_public_runtime_row(event))
                if event.get("event_type") == "research_paper_entry":
                    unmatched_runtime_entries.append(_public_runtime_row(event))
                else:
                    unmatched_runtime_exits.append(_public_runtime_row(event))
            continue
        if not lifecycle_entries:
            unmatched_runtime_exits.extend(_public_runtime_row(event) for event in lifecycle_exits)
            continue
        entry = lifecycle_entries[0]
        key = entry.get("identity_key")
        other_keys = {
            event.get("identity_key")
            for event in values
            if event.get("identity_key") is not None
        }
        if key is None or any(other_key != key for other_key in other_keys):
            for event in values:
                malformed_runtime.append(_public_runtime_row(event))
                non_comparable_runtime.append({
                    "reason": "runtime_lifecycle_identity_missing_or_conflicting",
                    "event": _public_runtime_row(event),
                })
                if event.get("event_type") == "research_paper_entry":
                    unmatched_runtime_entries.append(_public_runtime_row(event))
                else:
                    unmatched_runtime_exits.append(_public_runtime_row(event))
            continue
        trade_groups.append({
            "entry": entry,
            "exit": lifecycle_exits[0] if lifecycle_exits else None,
            "identity_key": key,
            "lifecycle_group_key": lifecycle,
            "lifecycle_key": _lifecycle_key(entry),
            "cost_reconciliation": None,
        })

    explicit_lifecycle_keys_by_identity: dict[
        tuple[Any, ...], set[tuple[str | None, str]]
    ] = defaultdict(set)
    for lifecycle_trade_key, values in lifecycle_events.items():
        lifecycle = lifecycle_trade_key[:2]
        for event in values:
            identity_key = event.get("identity_key")
            if identity_key is not None:
                explicit_lifecycle_keys_by_identity[identity_key].add(lifecycle)
    for key, values in legacy_events_by_identity.items():
        legacy_entries = sorted(
            (event for event in values if event.get("event_type") == "research_paper_entry"),
            key=_event_order_key,
        )
        legacy_exits = sorted(
            (event for event in values if event.get("event_type") == "research_paper_exit"),
            key=_event_order_key,
        )
        targets = target_by_key.get(key, [])
        unambiguous = (
            not explicit_lifecycle_keys_by_identity.get(key)
            and len(legacy_entries) == 1
            and len(legacy_exits) <= 1
            and len(targets) <= 1
        )
        if unambiguous:
            trade_groups.append({
                "entry": legacy_entries[0],
                "exit": legacy_exits[0] if legacy_exits else None,
                "identity_key": key,
                "lifecycle_group_key": None,
                "lifecycle_key": None,
                "cost_reconciliation": None,
            })
            continue
        reason = "legacy_runtime_identity_ambiguous"
        for event in values:
            public_event = _public_runtime_row(event)
            non_comparable_runtime.append({"reason": reason, "event": public_event})
            if event.get("event_type") == "research_paper_entry":
                unmatched_runtime_entries.append(public_event)
            else:
                unmatched_runtime_exits.append(public_event)

    groups_by_identity: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    groups_by_lifecycle: dict[tuple[str | None, str], list[dict[str, Any]]] = defaultdict(list)
    for group in trade_groups:
        groups_by_identity[group["identity_key"]].append(group)
        if group["lifecycle_group_key"] is not None:
            groups_by_lifecycle[group["lifecycle_group_key"]].append(group)

    applied_cost_reconciliation_ids: set[int] = set()
    reported_unapplied_cost_reconciliation_ids: set[int] = set()
    for group in trade_groups:
        exit_event = group.get("exit")
        if exit_event is None:
            continue
        exit_sequence = _sequence_number(exit_event)
        if exit_sequence is None:
            continue
        candidate_corrections: list[Mapping[str, Any]] = []
        if group["lifecycle_group_key"] is not None:
            candidate_corrections = [
                event for event in cost_reconciliations
                if _lifecycle_group_key(event) == group["lifecycle_group_key"]
                and (
                    event.get("identity_key") == group["identity_key"]
                    or (
                        event.get("identity_key") is None
                        and len(groups_by_lifecycle[group["lifecycle_group_key"]]) == 1
                    )
                )
            ]
        elif (
            len(groups_by_identity[group["identity_key"]]) == 1
            and len(explicit_lifecycle_keys_by_identity.get(group["identity_key"], ())) <= 1
        ):
            candidate_corrections = [
                event for event in cost_reconciliations
                if _lifecycle_group_key(event) is None
                and event.get("identity_key") == group["identity_key"]
            ]
        later = [
            event for event in candidate_corrections
            if _sequence_number(event) is not None and _sequence_number(event) > exit_sequence
        ]
        if not later:
            continue
        latest_sequence = max(_sequence_number(event) for event in later)
        latest = [event for event in later if _sequence_number(event) == latest_sequence]
        if len(latest) != 1:
            for event in latest:
                unapplied_cost_reconciliations.append({
                    "reason": "cost_reconciliation_sequence_tie",
                    "event": _public_runtime_row(event),
                })
                reported_unapplied_cost_reconciliation_ids.add(id(event))
            continue
        correction = latest[0]
        present = set(correction.get("cost_fields_present") or ())
        if not present:
            unapplied_cost_reconciliations.append({
                "reason": "cost_reconciliation_has_no_cost_fields",
                "event": _public_runtime_row(correction),
            })
            reported_unapplied_cost_reconciliation_ids.add(id(correction))
            continue
        effective_exit = dict(exit_event)
        for field in present:
            if field in COST_FIELD_ALIASES:
                effective_exit[field] = correction.get(field)
        group["effective_exit"] = effective_exit
        group["cost_reconciliation"] = correction
        applied_cost_reconciliation_ids.add(id(correction))

    for correction in cost_reconciliations:
        if (
            id(correction) not in applied_cost_reconciliation_ids
            and id(correction) not in reported_unapplied_cost_reconciliation_ids
        ):
            unapplied_cost_reconciliations.append({
                "reason": "cost_reconciliation_not_unambiguously_after_matching_exit",
                "event": _public_runtime_row(correction),
            })
            reported_unapplied_cost_reconciliation_ids.add(id(correction))

    for key, groups in groups_by_identity.items():
        groups.sort(key=lambda group: _event_order_key(group["entry"]))
        targets = target_by_key.get(key, [])
        if not targets:
            for group in groups:
                unmatched_runtime_entries.append(_public_runtime_row(group["entry"]))
                if group.get("exit") is not None:
                    unmatched_runtime_exits.append(_public_runtime_row(group["exit"]))
            continue
        for index, group in enumerate(groups):
            if index >= len(targets):
                entry_public = _public_runtime_row(group["entry"])
                unmatched_runtime_entries.append(entry_public)
                duplicate_runtime.append(entry_public)
                if group.get("exit") is not None:
                    unmatched_runtime_exits.append(_public_runtime_row(group["exit"]))
                continue
            target = targets[index]
            assigned_rows.add(int(target.get("_row_number", -1)))
            original_exit = group.get("exit")
            effective_exit = group.get("effective_exit", original_exit)
            comparison = _comparison_for(group["entry"], effective_exit, target)
            comparison["runtime_entry"] = _public_runtime_row(group["entry"])
            comparison["runtime_exit"] = _public_runtime_row(effective_exit) if effective_exit else None
            comparison["runtime_cost_reconciliation"] = (
                _public_runtime_row(group["cost_reconciliation"])
                if group.get("cost_reconciliation") else None
            )
            matches.append(comparison)

    for row in target_rows:
        if int(row.get("_row_number", -1)) not in assigned_rows:
            unmatched_backtest.append(_public_backtest_row(row))
    for key, values in target_by_key.items():
        if len(values) > 1:
            duplicate_backtest.extend(_public_backtest_row(target) for target in values)

    queued_without_entry = []
    runtime_entry_identity_keys = {
        event.get("identity_key") for event in entries if event.get("identity_key") is not None
    }
    for key, values in queue_by_key.items():
        if key not in runtime_entry_identity_keys:
            queued_without_entry.extend(_public_runtime_row(value) for value in values)
    queue_duplicate_count = sum(max(0, len(values) - 1) for values in queue_by_key.values())

    matched_count = len(matches)
    complete_match_count = sum(item.get("status") == "MATCH" for item in matches)
    if not entries:
        status = "NON_COMPARABLE"
        reason = "no_observed_entry_overlap"
    elif not matched_count:
        status = "NON_COMPARABLE"
        reason = "no_overlap_with_backtest_ledger"
    elif complete_match_count == matched_count and not unmatched_runtime_entries and not unmatched_runtime_exits and not duplicate_runtime and not duplicate_backtest and not non_comparable_runtime:
        status = "COMPARABLE_MATCH"
        reason = "all_observed_entries_match_identity_and_fields"
    elif any(item.get("status") == "MISMATCH" for item in matches):
        status = "COMPARABLE_MISMATCH"
        reason = "identity_overlap_but_event_fields_differ"
    else:
        status = "COMPARABLE_INCOMPLETE"
        reason = "identity_overlap_but_exit_or_comparison_evidence_missing"

    return {
        "candidate_id": candidate_id,
        "status": status,
        "reason": reason,
        "runtime_signal_time_min": min(
            (event.get("signal_time") for event in relevant if event.get("signal_time")),
            default=None,
        ),
        "runtime_signal_time_max": max(
            (event.get("signal_time") for event in relevant if event.get("signal_time")),
            default=None,
        ),
        "ledger": {
            key: value
            for key, value in ledger.items()
            if key not in {"rows"}
        },
        "counts": {
            "runtime_queued": len(queues),
            "runtime_observed_entries": len(entries),
            "runtime_observed_exits": len(exits),
            "runtime_recovered_only_entries": len(recovered_entries),
            "runtime_recovered_only_exits": len(recovered_exits),
            "runtime_cost_reconciliations": len(cost_reconciliations),
            "applied_cost_reconciliations": sum(group.get("cost_reconciliation") is not None for group in trade_groups),
            "quote_observed_entries": sum(bool(event.get("quote_observed")) for event in entries),
            "quote_observed_exits": sum(bool(event.get("quote_observed")) for event in exits),
            "runtime_lifecycle_snapshots": len(snapshots),
            "backtest_rows": len(target_rows),
            "matched_rows": matched_count,
            "complete_field_matches": complete_match_count,
            "unmatched_runtime_entries": len(unmatched_runtime_entries),
            "unmatched_runtime_exits": len(unmatched_runtime_exits),
            "unmatched_backtest_rows": len(unmatched_backtest),
            "queued_without_observed_entry": len(queued_without_entry),
            "duplicate_runtime_rows": int(len(duplicate_runtime) + queue_duplicate_count),
            "duplicate_backtest_rows": int(backtest_duplicate_count),
            "malformed_runtime_rows": len(malformed_runtime),
            "non_comparable_runtime_rows": len(non_comparable_runtime),
        },
        "matches": matches,
        "unmatched_runtime_entries": unmatched_runtime_entries,
        "unmatched_runtime_exits": unmatched_runtime_exits,
        "unmatched_backtest_rows": unmatched_backtest,
        "queued_without_observed_entry": queued_without_entry,
        "duplicates": {
            "runtime_rows": duplicate_runtime,
            "backtest_rows": duplicate_backtest,
        },
        "malformed_runtime_rows": malformed_runtime,
        "non_comparable_runtime_rows": non_comparable_runtime,
        "excluded": {
            "recovered_only_entries": [_public_runtime_row(value) for value in recovered_entries],
            "recovered_only_exits": [_public_runtime_row(value) for value in recovered_exits],
            "lifecycle_snapshots": [_public_runtime_row(value) for value in snapshots],
            "unapplied_cost_reconciliations": unapplied_cost_reconciliations,
        },
    }


def _legacy_or_unknown_events(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for event in events:
        kind = event.get("event_type")
        if kind not in EVENT_TYPES:
            continue
        candidate = normalize_candidate_id(event.get("candidate_id"))
        if candidate in FROZEN_CANDIDATES:
            version = event.get("candidate_version")
            if version == EXPECTED_CANDIDATE_VERSION:
                continue
            reason = (
                "candidate_version_missing"
                if not version
                else "candidate_version_mismatch"
            )
        else:
            reason = "legacy_identity" if candidate in LEGACY_CANDIDATE_HINTS or candidate else "missing_candidate_id"
        result.append({"reason": reason, "event": _public_runtime_row(event)})
    return result


def _build_match_report(
    runtime_events: Sequence[Mapping[str, Any]],
    ledgers: Mapping[str, Mapping[str, Any]],
    *,
    runtime_db: str | Path | None = None,
    backtest_dir: str | Path = DEFAULT_BACKTEST_DIR,
    backtest_sources: Mapping[str, str | Path] | None = None,
    signal_window_start: Any = None,
    signal_window_end: Any = None,
) -> dict[str, Any]:
    window_start, window_end, start_key, end_key = _normalize_signal_window(
        signal_window_start, signal_window_end
    )
    filtered_events = [
        event for event in runtime_events
        if _in_signal_window(event.get("signal_time"), start_key, end_key)
    ]
    filtered_ledgers: dict[str, dict[str, Any]] = {}
    for candidate, ledger in ledgers.items():
        filtered_ledger = dict(ledger)
        original_rows = list(ledger.get("rows", []) or [])
        selected_rows = [
            row for row in original_rows
            if _in_signal_window(row.get("signal_time"), start_key, end_key)
        ]
        filtered_ledger["rows"] = selected_rows
        if start_key is not None or end_key is not None:
            filtered_ledger["window_row_count"] = len(selected_rows)
            filtered_ledger["window_excluded_row_count"] = len(original_rows) - len(selected_rows)
        filtered_ledgers[candidate] = filtered_ledger

    known_events = [event for event in filtered_events if event.get("event_type") in EVENT_TYPES]
    candidate_reports = {
        candidate: _candidate_match(candidate, filtered_events, filtered_ledgers[candidate])
        for candidate in FROZEN_CANDIDATES
    }
    legacy_events = _legacy_or_unknown_events(known_events)
    invalid_payloads = [
        _public_runtime_row(event)
        for event in filtered_events
        if event.get("parse_status") != "OK"
    ]
    event_counts = Counter(str(event.get("event_type")) for event in filtered_events if event.get("event_type"))
    summary_counts = {
        "runtime_rows": len(runtime_events),
        "window_runtime_rows": len(filtered_events),
        "window_excluded_runtime_rows": len(runtime_events) - len(filtered_events),
        "recognized_rows": len(known_events),
        "signal_queued": int(event_counts.get("research_paper_signal_queued", 0)),
        "entry_rows": int(event_counts.get("research_paper_entry", 0)),
        "exit_rows": int(event_counts.get("research_paper_exit", 0)),
        "cost_reconciliation_rows": int(event_counts.get(COST_EVENT_TYPE, 0)),
        "observed_entries": sum(report["counts"]["runtime_observed_entries"] for report in candidate_reports.values()),
        "observed_exits": sum(report["counts"]["runtime_observed_exits"] for report in candidate_reports.values()),
        "recovered_only_entries": sum(report["counts"]["runtime_recovered_only_entries"] for report in candidate_reports.values()),
        "lifecycle_snapshots": sum(report["counts"]["runtime_lifecycle_snapshots"] for report in candidate_reports.values()),
        "legacy_or_unknown_identity_rows": len(legacy_events),
        "invalid_payload_rows": len(invalid_payloads),
        "backtest_rows": sum(report["counts"]["backtest_rows"] for report in candidate_reports.values()),
        "matched_rows": sum(report["counts"]["matched_rows"] for report in candidate_reports.values()),
        "unmatched_runtime_rows": sum(
            report["counts"]["unmatched_runtime_entries"] + report["counts"]["unmatched_runtime_exits"]
            for report in candidate_reports.values()
        ),
        "unmatched_backtest_rows": sum(report["counts"]["unmatched_backtest_rows"] for report in candidate_reports.values()),
        "duplicate_runtime_rows": sum(report["counts"]["duplicate_runtime_rows"] for report in candidate_reports.values()),
        "duplicate_backtest_rows": sum(report["counts"]["duplicate_backtest_rows"] for report in candidate_reports.values()),
        "applied_cost_reconciliations": sum(report["counts"]["applied_cost_reconciliations"] for report in candidate_reports.values()),
    }
    statuses = [report["status"] for report in candidate_reports.values()]
    if legacy_events or any(status == "NON_COMPARABLE" for status in statuses):
        overall_status = "NON_COMPARABLE"
        overall_reason = "one_or_more_candidates_have_no_comparable_observed_overlap_or_legacy_identity"
    elif any(status == "COMPARABLE_MISMATCH" for status in statuses):
        overall_status = "COMPARABLE_MISMATCH"
        overall_reason = "at_least_one_identity_match_has_field_or_duplicate_mismatch"
    elif any(status == "COMPARABLE_INCOMPLETE" for status in statuses):
        overall_status = "COMPARABLE_INCOMPLETE"
        overall_reason = "at_least_one_identity_match_lacks_complete_exit_evidence"
    else:
        overall_status = "COMPARABLE_MATCH"
        overall_reason = "all_three_candidates_have_comparable_observed_matches"

    report: dict[str, Any] = {
        "schema_version": "three_reference_live_trade_match_v1",
        "report": "THREE_REFERENCE_LIVE_TRADE_MATCH",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": overall_status,
        "reason": overall_reason,
        "read_only": True,
        "server_contacted": False,
        "sqlite_write": False,
        "scope": {
            "candidates": list(FROZEN_CANDIDATES),
            "symbols": ["BTC", "ETH", "SOL"],
            "matching_identity": ["candidate_id", "symbol", "side", "signal_time"],
            "signal_window": {
                "start_inclusive": window_start,
                "end_exclusive": window_end,
            },
            "backtest_dir": _relative(Path(backtest_dir)),
            "backtest_sources": {
                candidate: _relative(Path(path))
                for candidate, path in (backtest_sources or {}).items()
            },
        },
        "inputs": {
            "runtime_db": _relative(_resolve_runtime_db(runtime_db)) if runtime_db is not None else None,
            "runtime_db_sha256": _sha256(_resolve_runtime_db(runtime_db)) if runtime_db is not None and _resolve_runtime_db(runtime_db).is_file() else None,
            "backtest_dir": _relative(Path(backtest_dir)),
            "backtest_sources": {
                candidate: {
                    "path": _relative(Path(path)),
                    "sha256": _sha256(Path(path)) if Path(path).is_file() else None,
                }
                for candidate, path in (backtest_sources or {}).items()
            },
        },
        "summary": summary_counts,
        "candidates": candidate_reports,
        "non_comparable": legacy_events,
        "invalid_payload_rows": invalid_payloads,
        "interpretation": "Event-level membership evidence only; no strategy-quality, shadow-permission, or live-eligibility claim.",
    }
    return _serializable(report)


def match_runtime_events(
    runtime_events: Sequence[Mapping[str, Any]],
    backtest_dir: str | Path = DEFAULT_BACKTEST_DIR,
    *,
    signal_window_start: Any = None,
    signal_window_end: Any = None,
) -> dict[str, Any]:
    """Match already parsed runtime events against frozen backtest ledgers."""

    ledgers = load_backtest_ledgers(backtest_dir)
    return _build_match_report(
        runtime_events,
        ledgers,
        backtest_dir=backtest_dir,
        signal_window_start=signal_window_start,
        signal_window_end=signal_window_end,
    )


def build_report(
    runtime_db: str | Path,
    backtest_dir: str | Path = DEFAULT_BACKTEST_DIR,
    *,
    candidate_ledger_paths: Mapping[str, str | Path] | None = None,
    signal_window_start: Any = None,
    signal_window_end: Any = None,
) -> dict[str, Any]:
    """Build a report from a read-only SQLite snapshot, without writing it."""

    events = load_runtime_events(runtime_db)
    ledgers = (
        load_backtest_ledgers_from_paths(candidate_ledger_paths)
        if candidate_ledger_paths
        else load_backtest_ledgers(backtest_dir)
    )
    return _build_match_report(
        events,
        ledgers,
        runtime_db=runtime_db,
        backtest_dir=backtest_dir,
        backtest_sources=candidate_ledger_paths,
        signal_window_start=signal_window_start,
        signal_window_end=signal_window_end,
    )


def run(
    runtime_db: str | Path,
    backtest_dir: str | Path = DEFAULT_BACKTEST_DIR,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    candidate_ledger_paths: Mapping[str, str | Path] | None = None,
    signal_window_start: Any = None,
    signal_window_end: Any = None,
) -> dict[str, Any]:
    """Build and write ``report.json``/``report.md`` to a run directory."""

    report = build_report(
        runtime_db,
        backtest_dir,
        candidate_ledger_paths=candidate_ledger_paths,
        signal_window_start=signal_window_start,
        signal_window_end=signal_window_end,
    )
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_path = DEFAULT_REPORT_ROOT / f"three_reference_live_trade_match_{stamp}"
    else:
        output_path = Path(output_dir).expanduser()
        if not output_path.is_absolute():
            output_path = ROOT / output_path
    if run_id:
        safe_run_id = str(run_id).strip()
        if not safe_run_id or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in safe_run_id):
            raise ValueError("run_id may contain only letters, numbers, '_' and '-'")
        if output_dir is None:
            output_path = DEFAULT_REPORT_ROOT / safe_run_id
    output_path.mkdir(parents=True, exist_ok=True)
    json_path = output_path / "report.json"
    markdown_path = output_path / "report.md"
    report["output"] = {
        "directory": _relative(output_path),
        "json": _relative(json_path),
        "markdown": _relative(markdown_path),
    }
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    report["output"]["json"] = _relative(json_path)
    report["output"]["markdown"] = _relative(markdown_path)
    return report


def render_markdown(report: Mapping[str, Any]) -> str:
    summary = report.get("summary") or {}
    lines = [
        "# Three-reference live trade match",
        "",
        "Read-only event-level comparison. This is membership evidence, not a strategy-quality or live-eligibility decision.",
        "",
        f"- Overall status: **{report.get('status')}**",
        f"- Runtime rows: {summary.get('runtime_rows', 0)}; recognized: {summary.get('recognized_rows', 0)}",
        f"- Signal window: {report.get('scope', {}).get('signal_window', {})}",
        f"- Observed entries/exits: {summary.get('observed_entries', 0)}/{summary.get('observed_exits', 0)}",
        f"- Matched backtest rows: {summary.get('matched_rows', 0)} / {summary.get('backtest_rows', 0)}",
        f"- Unmatched or not-evaluated runtime/backtest rows: {summary.get('unmatched_runtime_rows', 0)} / {summary.get('unmatched_backtest_rows', 0)}",
        f"- Legacy/unknown identity rows: {summary.get('legacy_or_unknown_identity_rows', 0)}",
        "",
        "| Candidate | Status | Queued | Observed entries | Observed exits | Matched | Unmatched BT | Duplicates |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for candidate in FROZEN_CANDIDATES:
        item = report.get("candidates", {}).get(candidate, {})
        counts = item.get("counts", {})
        lines.append(
            f"| `{candidate}` | **{item.get('status')}** | {counts.get('runtime_queued', 0)} | "
            f"{counts.get('runtime_observed_entries', 0)} | {counts.get('runtime_observed_exits', 0)} | "
            f"{counts.get('matched_rows', 0)} | {counts.get('unmatched_backtest_rows', 0)} | "
            f"{counts.get('duplicate_runtime_rows', 0) + counts.get('duplicate_backtest_rows', 0)} |"
        )
    lines.extend(["", "## Evidence time ranges", "", "| Candidate | Runtime signal range | Backtest signal range |", "| --- | --- | --- |"])
    for candidate in FROZEN_CANDIDATES:
        item = report.get("candidates", {}).get(candidate, {})
        ledger = item.get("ledger", {})
        runtime_range = f"{item.get('runtime_signal_time_min') or '—'} → {item.get('runtime_signal_time_max') or '—'}"
        backtest_range = f"{ledger.get('signal_time_min') or '—'} → {ledger.get('signal_time_max') or '—'}"
        lines.append(f"| `{candidate}` | {runtime_range} | {backtest_range} |")
    lines.extend(
        [
            "",
            "## Exclusion rules",
            "",
            "- Pending/open lifecycle snapshots are retained as evidence but are not observed entries.",
            "- Recovered-only fills are retained separately and are not observed entries.",
            "- Missing overlap or legacy/unknown candidate identities are explicitly **NON_COMPARABLE**.",
            "- No SQLite write and no server/exchange contact are performed.",
        ]
    )
    legacy = report.get("non_comparable") or []
    if legacy:
        lines.extend(["", "## Non-comparable identity rows", ""])
        for item in legacy[:50]:
            event = item.get("event") or {}
            lines.append(
                f"- `{item.get('reason')}`: candidate={event.get('candidate_id')!r}, "
                f"symbol={event.get('symbol')!r}, signal_time={event.get('signal_time')!r}"
            )
        if len(legacy) > 50:
            lines.append(f"- … {len(legacy) - 50} additional rows are listed in `report.json`.")
    return "\n".join(lines) + "\n"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-db", required=True, help="Read-only SQLite snapshot (or its runtime directory).")
    parser.add_argument("--backtest-dir", default=str(DEFAULT_BACKTEST_DIR), help="Frozen three-ledger directory.")
    parser.add_argument(
        "--candidate-ledger",
        action="append",
        default=[],
        metavar="CANDIDATE=PATH",
        help="Candidate-specific immutable trades.parquet path; may be repeated for the three frozen candidates.",
    )
    parser.add_argument("--output-dir", help="Run-specific output directory; defaults below analysis/reports.")
    parser.add_argument("--run-id", help="Output run directory name when --output-dir is omitted.")
    parser.add_argument("--signal-window-start", help="Inclusive UTC signal-time window start.")
    parser.add_argument("--signal-window-end", help="Exclusive UTC signal-time window end.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    candidate_ledgers: dict[str, str] = {}
    for item in args.candidate_ledger:
        candidate, separator, path = str(item).partition("=")
        candidate = normalize_candidate_id(candidate)
        if not separator or not candidate or not path.strip():
            raise SystemExit("--candidate-ledger must be CANDIDATE=PATH")
        if candidate not in FROZEN_CANDIDATES:
            raise SystemExit(f"unknown frozen candidate for --candidate-ledger: {candidate}")
        if candidate in candidate_ledgers:
            raise SystemExit(f"duplicate --candidate-ledger: {candidate}")
        candidate_ledgers[candidate] = path.strip()
    if candidate_ledgers and set(candidate_ledgers) != set(FROZEN_CANDIDATES):
        raise SystemExit("--candidate-ledger must specify all three frozen candidates")
    report = run(
        args.runtime_db,
        args.backtest_dir,
        output_dir=args.output_dir,
        run_id=args.run_id,
        candidate_ledger_paths=candidate_ledgers or None,
        signal_window_start=args.signal_window_start,
        signal_window_end=args.signal_window_end,
    )
    print(
        json.dumps(
            {
                "status": report.get("status"),
                "report": report.get("output", {}).get("json"),
                "markdown": report.get("output", {}).get("markdown"),
            },
            ensure_ascii=False,
        )
    )
    # NON_COMPARABLE is an expected, informative result when no remote event
    # overlap exists; input/IO failures still raise and produce a non-zero CLI
    # exit through the normal Python exception path.
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
