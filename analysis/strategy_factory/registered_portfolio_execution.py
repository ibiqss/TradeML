"""Hash-bound portfolio evidence assembly and economic replay for raw fills.

The builder binds the execution, ledger, synchronized marks, funding rates,
depth capacity, and cash-timed funding to the immutable plan. Economic
completeness and portfolio limit results are reported separately from strategy
quality and shadow observation permission.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from numbers import Real
from typing import Any, Mapping

import pandas as pd

from analysis.strategy_factory.registered_portfolio_replay import replay_registered_portfolio


SCHEMA_VERSION = "registered_portfolio_execution_evidence_v1"
_MARK_SNAPSHOT_SCHEMA = "registered_portfolio_mark_snapshot_v1"
_FUNDING_SNAPSHOT_SCHEMA = "registered_portfolio_funding_snapshot_v1"
_FUNDING_SCHEDULE_SCHEMA = "registered_portfolio_funding_schedule_snapshot_v1"
_MARK_SOURCE_SCHEMA = "registered_mark_price_rows_v1"
_ACTUAL_FUNDING_SOURCE_SCHEMA = "registered_actual_funding_events_v1"
_EXPECTED_FUNDING_SOURCE_SCHEMA = "registered_expected_funding_schedule_rows_v1"
_TIMEFRAME_FREQUENCIES = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
}


def _digest(value: Any) -> str:
    raw = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _artifact_content_hash(payload: Mapping[str, Any]) -> str:
    """Hash the exact JSON encoding used by the registered artifact publisher."""
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8") + b"\n"
    return hashlib.sha256(raw).hexdigest()


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def decode_registered_portfolio_snapshot_source(
    source_bytes: bytes,
    *,
    source_artifact_ref: Mapping[str, Any],
    registered_source_artifacts: list[Mapping[str, Any]],
    source_kind: str,
    source_schema: str,
    availability: str,
    symbols: list[str],
) -> dict[str, Any]:
    """Decode exact registered bytes into canonical mark or actual-funding rows.

    The supported source payload is strict UTF-8 JSON with exactly
    ``schema_version`` and ``rows`` at the top level. Only the explicit mark
    price, actual funding event, and explicitly registered expected-schedule
    schemas below are decoded. Actual funding events are never reinterpreted
    as a future or expected schedule.

    Unsupported availability, source kinds, and schemas return no rows with
    ``NOT_VALIDATED`` provenance. A source reference that is not registered or
    whose digest does not match the supplied bytes raises ``ValueError``.
    """
    if not isinstance(source_bytes, bytes):
        raise ValueError("registered portfolio source must be supplied as exact bytes")
    if not _artifact_ref(source_artifact_ref):
        raise ValueError("registered portfolio source requires a valid artifact reference")
    registered_refs = {
        (item.get("path"), item.get("sha256"))
        for item in registered_source_artifacts
        if isinstance(item, Mapping)
        and isinstance(item.get("path"), str)
        and _valid_sha256(item.get("sha256"))
    }
    ref_key = (source_artifact_ref["path"], source_artifact_ref["sha256"])
    if ref_key not in registered_refs:
        raise ValueError("registered portfolio source reference is not in the immutable plan")
    byte_digest = hashlib.sha256(source_bytes).hexdigest()
    if byte_digest != source_artifact_ref["sha256"]:
        raise ValueError("registered portfolio source bytes do not match the registered digest")

    provenance: dict[str, Any] = {
        "status": "NOT_VALIDATED",
        "source_artifact": {"path": ref_key[0], "sha256": ref_key[1]},
        "source_bytes_sha256": byte_digest,
        "source_kind": source_kind,
        "source_schema": source_schema,
        "availability": availability,
        "verified_registered_source_bytes": True,
        "derived_row_kind": None,
        "row_count": 0,
        "reason": None,
    }

    def not_validated(reason: str) -> dict[str, Any]:
        provenance["reason"] = reason
        return {"rows": [], "provenance": provenance}

    if not isinstance(availability, str) or availability not in {"available", "unavailable"}:
        return not_validated("source_availability_unknown")
    if availability == "unavailable":
        reason = "source_unavailable"
        return not_validated(reason)
    if not isinstance(source_kind, str) or not isinstance(source_schema, str):
        return not_validated("source_kind_or_schema_unknown")
    schema_by_kind = {
        "mark_price": _MARK_SOURCE_SCHEMA,
        "actual_funding": _ACTUAL_FUNDING_SOURCE_SCHEMA,
        "expected_funding_schedule": _EXPECTED_FUNDING_SOURCE_SCHEMA,
    }
    if source_kind not in schema_by_kind:
        return not_validated("source_kind_unsupported")
    if source_schema != schema_by_kind[source_kind]:
        return not_validated("source_schema_unsupported_for_kind")
    allowed_roles = {
        "mark_price": {"data"},
        "actual_funding": {"data", "context"},
        "expected_funding_schedule": {"data", "context"},
    }[source_kind]
    matching_registered_roles = {
        item.get("role")
        for item in registered_source_artifacts
        if isinstance(item, Mapping)
        and (item.get("path"), item.get("sha256")) == ref_key
    }
    if not matching_registered_roles.intersection(allowed_roles):
        return not_validated("source_role_not_allowed_for_kind")

    if (
        not isinstance(symbols, list)
        or not symbols
        or any(
            not isinstance(symbol, str)
            or not symbol
            or not symbol.isascii()
            or not symbol.isalnum()
            or symbol != symbol.strip()
            or symbol != symbol.upper()
            or any(character.isspace() for character in symbol)
            for symbol in symbols
        )
    ):
        return not_validated("registered_symbols_malformed")
    if len(set(symbols)) != len(symbols):
        return not_validated("registered_symbols_duplicated")

    def reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON object key")
            result[key] = value
        return result

    try:
        payload = json.loads(
            source_bytes.decode("utf-8"),
            object_pairs_hook=reject_duplicate_json_keys,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError):
        return not_validated("source_bytes_not_valid_json")
    if not isinstance(payload, Mapping) or set(payload) != {"schema_version", "rows"}:
        return not_validated("source_payload_fields_mismatch")
    if payload.get("schema_version") != source_schema:
        return not_validated("source_payload_schema_mismatch")
    source_rows = payload.get("rows")
    if not isinstance(source_rows, list) or not source_rows:
        return not_validated("source_rows_malformed")

    value_key = "mark_price" if source_kind == "mark_price" else "funding_rate"
    expected_fields = {"symbol", "time", value_key}
    allowed_symbols = set(symbols)
    normalized: list[dict[str, Any]] = []
    seen_clocks: set[tuple[str, pd.Timestamp]] = set()
    for index, row in enumerate(source_rows):
        if not isinstance(row, Mapping) or set(row) != expected_fields:
            return not_validated(f"source_row_{index}_fields_mismatch")
        symbol = row.get("symbol")
        stamp = _utc_timestamp(row.get("time"))
        if (
            not isinstance(symbol, str)
            or not symbol
            or not symbol.isascii()
            or not symbol.isalnum()
            or symbol != symbol.strip()
            or symbol != symbol.upper()
            or any(character.isspace() for character in symbol)
        ):
            return not_validated(f"source_row_{index}_symbol_invalid")
        if symbol not in allowed_symbols:
            return not_validated(f"source_row_{index}_symbol_conflicts_with_registered_scope")
        if stamp is None:
            return not_validated(f"source_row_{index}_timestamp_invalid")
        clock_key = (symbol, stamp)
        if clock_key in seen_clocks:
            return not_validated(f"source_row_{index}_timestamp_duplicated")
        seen_clocks.add(clock_key)
        value = row.get(value_key)
        if not _finite_number(value) or (source_kind == "mark_price" and float(value) <= 0.0):
            return not_validated(f"source_row_{index}_{value_key}_invalid")
        normalized.append(
            {"symbol": symbol, "time": stamp.isoformat(), value_key: float(value)}
        )

    # Keep the same time-major ordering required by the portfolio snapshot
    # contract.  A deterministic but different ordering would still fail the
    # byte-derived-row comparison at the governance boundary.
    normalized.sort(key=lambda row: (row["time"], row["symbol"]))
    provenance.update(
        {
            "status": "DERIVED",
            "derived_row_kind": source_kind,
            "row_count": len(normalized),
        }
    )
    return {"rows": normalized, "provenance": provenance}


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _artifact_ref(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value) == {"path", "sha256"}
        and isinstance(value.get("path"), str)
        and bool(value["path"])
        and _valid_sha256(value.get("sha256"))
    )


def _utc_timestamp(value: Any) -> pd.Timestamp | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if pd.isna(stamp) or stamp.tzinfo is None or stamp.utcoffset() != timedelta(0):
        return None
    return stamp.tz_convert("UTC")


def _registered_source_refs(plan: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
    refs = plan.get("inputs")
    if not isinstance(refs, list):
        return {}
    result: dict[tuple[str, str], Mapping[str, Any]] = {}
    for ref in refs:
        if (
            isinstance(ref, Mapping)
            and ref.get("role") in {"data", "context"}
            and isinstance(ref.get("path"), str)
            and _valid_sha256(ref.get("sha256"))
        ):
            result[(ref["path"], ref["sha256"])] = ref
    return result


def _snapshot_rows(
    snapshot: Any,
    *,
    expected_schema: str,
    strategy_identity_hash: str,
    engine_input_hash: str,
    registered_sources: Mapping[tuple[str, str], Mapping[str, Any]],
    label: str,
    source_roles: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Return normalized rows, missing fields, and comparability defects."""
    if snapshot is None:
        return [], [f"{label}_snapshot"], []
    if not isinstance(snapshot, Mapping):
        return [], [], [f"{label}_snapshot_malformed"]

    missing: list[str] = []
    defects: list[str] = []
    expected_fields = {
        "schema_version", "strategy_identity_hash", "engine_input_hash",
        "source_artifacts", "rows", "snapshot_sha256",
    }
    if set(snapshot) != expected_fields:
        defects.append(f"{label}_snapshot_fields_mismatch")
    if snapshot.get("schema_version") != expected_schema:
        defects.append(f"{label}_snapshot_schema_mismatch")
    if snapshot.get("strategy_identity_hash") != strategy_identity_hash:
        defects.append(f"{label}_snapshot_strategy_identity_mismatch")
    if snapshot.get("engine_input_hash") != engine_input_hash:
        defects.append(f"{label}_snapshot_engine_input_hash_mismatch")

    supplied_hash = snapshot.get("snapshot_sha256")
    expected_hash = _digest(
        {key: value for key, value in snapshot.items() if key != "snapshot_sha256"}
    )
    if not _valid_sha256(supplied_hash):
        missing.append(f"{label}_snapshot_sha256")
    elif supplied_hash != expected_hash:
        defects.append(f"{label}_snapshot_hash_mismatch")

    sources = snapshot.get("source_artifacts")
    if not isinstance(sources, list) or not sources:
        missing.append(f"{label}_registered_source_artifacts")
    else:
        seen_sources: set[tuple[str, str]] = set()
        for index, source in enumerate(sources):
            if not _artifact_ref(source):
                defects.append(f"{label}_source_artifact_{index}_malformed")
                continue
            key = (source["path"], source["sha256"])
            registered = registered_sources.get(key)
            if registered is None or (
                source_roles is not None and registered.get("role") not in source_roles
            ):
                defects.append(f"{label}_source_artifact_{index}_not_registered")
                continue
            if key in seen_sources:
                defects.append(f"{label}_source_artifact_{index}_duplicated")
            seen_sources.add(key)

    rows = snapshot.get("rows")
    if not isinstance(rows, list):
        return [], missing + [f"{label}_snapshot_rows"], defects
    normalized: list[dict[str, Any]] = []
    clocks_by_symbol: dict[str, list[pd.Timestamp]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            defects.append(f"{label}_row_{index}_malformed")
            continue
        symbol = row.get("symbol")
        stamp = _utc_timestamp(row.get("time"))
        if not isinstance(symbol, str) or not symbol.strip() or stamp is None:
            defects.append(f"{label}_row_{index}_symbol_or_utc_time_invalid")
            continue
        item: dict[str, Any] = {"symbol": symbol, "time": stamp.isoformat()}
        value_key = "mark_price" if label == "marks" else "funding_rate"
        value = row.get(value_key)
        if not _finite_number(value) or (label == "marks" and float(value) <= 0.0):
            defects.append(f"{label}_row_{index}_{value_key}_invalid")
            continue
        item[value_key] = float(value)
        normalized.append(item)
        clocks_by_symbol.setdefault(symbol, []).append(stamp)

    for symbol, clocks in clocks_by_symbol.items():
        if len(set(clocks)) != len(clocks):
            defects.append(f"{label}_{symbol}_clock_duplicate")
        if clocks != sorted(clocks):
            defects.append(f"{label}_{symbol}_clock_unordered")
    if normalized != rows:
        # Requiring canonical row ordering keeps the snapshot hash deterministic
        # and prevents an unordered clock from being silently repaired.
        if not defects:
            defects.append(f"{label}_snapshot_rows_not_canonical")
    return normalized, missing, defects


def _expected_mark_clock(plan: Mapping[str, Any]) -> tuple[list[pd.Timestamp], list[str]]:
    scope = plan.get("scope")
    if not isinstance(scope, Mapping):
        return [], ["registered_scope"]
    start = _utc_timestamp(scope.get("start"))
    end = _utc_timestamp(scope.get("end"))
    timeframe = scope.get("timeframe")
    frequency = _TIMEFRAME_FREQUENCIES.get(timeframe)
    symbols = scope.get("symbols")
    if start is None or end is None or start >= end:
        return [], ["registered_scope_start_end_utc"]
    if frequency is None:
        return [], ["registered_scope_timeframe"]
    if not isinstance(symbols, list) or not symbols or any(not isinstance(item, str) for item in symbols):
        return [], ["registered_scope_symbols"]
    try:
        # Governance's portfolio verifier marks the end boundary as well as
        # every bar start, so the bridge uses that same inclusive grid.
        clock = list(pd.date_range(start, end, freq=frequency, inclusive="both"))
    except (TypeError, ValueError, OverflowError):
        return [], ["registered_scope_mark_clock"]
    return clock, []


def _coverage(
    rows: list[dict[str, Any]],
    symbols: list[str],
    expected_clock: list[pd.Timestamp],
    *,
    value_key: str,
) -> dict[str, Any]:
    observed = {
        (row["symbol"], pd.Timestamp(row["time"]))
        for row in rows
        if row.get("symbol") in symbols
    }
    expected = {(symbol, stamp) for symbol in symbols for stamp in expected_clock}
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    return {
        "expected_rows": len(expected),
        "observed_rows": len(observed),
        "missing_rows": len(missing),
        "extra_rows": len(extra),
        "missing_clock_sha256": _digest(
            [{"symbol": symbol, "time": stamp.isoformat()} for symbol, stamp in missing]
        ),
        "first_missing": (
            {"symbol": missing[0][0], "time": missing[0][1].isoformat()}
            if missing else None
        ),
        "last_missing": (
            {"symbol": missing[-1][0], "time": missing[-1][1].isoformat()}
            if missing else None
        ),
        "coverage_valid": not missing and not extra and len(rows) == len(expected),
        "value_field": value_key,
    }


def _missing_fill_fields(ledger: Mapping[str, Any]) -> list[str]:
    rows = ledger.get("rows")
    required = (
        "trade_id",
        "candidate_id",
        "symbol",
        "side",
        "entry_time",
        "exit_time",
        "entry_price",
        "exit_price",
        "quantity",
        "leverage",
        "stop_price",
        "entry_fee_usd",
        "exit_fee_usd",
        "close_cost_reserve_usd",
    )
    if not isinstance(rows, list) or not rows:
        return ["ledger.rows"]
    missing = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            missing.append(f"ledger.rows[{index}]")
            continue
        trade_label = row.get("trade_id", str(index))
        for field in required:
            value = row.get(field)
            if value is None:
                missing.append(f"ledger.trade[{trade_label}].{field}")
            elif field in {
                "entry_price", "exit_price", "quantity", "leverage", "stop_price",
                "entry_fee_usd", "exit_fee_usd", "close_cost_reserve_usd",
            } and not _finite_number(value):
                missing.append(f"ledger.trade[{trade_label}].{field}:finite_numeric_value")
    return missing


def _execution_ledger_fill_binding(
    execution: Mapping[str, Any], ledger: Mapping[str, Any]
) -> dict[str, Any]:
    """Verify that replay ledger fills are the fills emitted by the engine.

    Hashes establish byte integrity only relative to their supplied references;
    they do not establish that two separately hashed artifacts describe the
    same fills. The engine output is the execution-side witness, and every
    field it emits must be preserved exactly in the corresponding ledger row.
    """
    engine_trades = execution.get("engine_trades")
    ledger_rows = ledger.get("rows")
    reasons: list[str] = []
    if not isinstance(engine_trades, list):
        reasons.append("execution.engine_trades:required_list")
        engine_trades = []
    if not isinstance(ledger_rows, list):
        reasons.append("ledger.rows:required_list")
        ledger_rows = []
    if len(engine_trades) != len(ledger_rows):
        reasons.append("execution.engine_trades_and_ledger.rows:count_mismatch")
    trade_count = execution.get("trade_count")
    if isinstance(trade_count, bool) or not isinstance(trade_count, int) or trade_count != len(engine_trades):
        reasons.append("execution.trade_count:does_not_match_engine_trades")

    fill_fields = {
        "symbol", "side", "entry_time", "exit_time", "entry_price", "exit_price",
    }
    matched = 0
    seen_trade_ids: set[str] = set()
    for index, (engine_trade, ledger_row) in enumerate(zip(engine_trades, ledger_rows)):
        if not isinstance(engine_trade, Mapping) or not isinstance(ledger_row, Mapping):
            reasons.append(f"execution.trade[{index}]:engine_or_ledger_row_not_object")
            continue
        if not fill_fields.issubset(engine_trade):
            reasons.append(f"execution.trade[{index}]:required_fill_fields_missing")
            continue
        if any(ledger_row.get(key) != value for key, value in engine_trade.items()):
            reasons.append(f"ledger.trade[{ledger_row.get('trade_id', index)}]:differs_from_execution.engine_trades")
            continue
        trade_id = ledger_row.get("trade_id")
        if not isinstance(trade_id, str) or not trade_id or trade_id in seen_trade_ids:
            reasons.append(f"ledger.trade[{index}]:trade_id_missing_or_duplicated")
            continue
        seen_trade_ids.add(trade_id)
        matched += 1

    return {
        "status": "PASS" if not reasons and matched == len(ledger_rows) else "NOT_VALIDATED",
        "matched_trade_count": matched,
        "engine_trade_count": len(engine_trades),
        "ledger_trade_count": len(ledger_rows),
        "reasons": sorted(set(reasons)),
    }


def _validate_registered_artifact(
    label: str,
    payload: Mapping[str, Any],
    reference: Any,
) -> None:
    if not _artifact_ref(reference):
        raise ValueError(f"registered portfolio evidence requires a valid {label} artifact reference")
    if not isinstance(payload, Mapping):
        raise ValueError(f"registered portfolio evidence requires a {label} object")


def _validate_registered_artifact_content(
    label: str,
    payload: Mapping[str, Any],
    reference: Mapping[str, Any],
) -> None:
    try:
        content_hash = _artifact_content_hash(payload)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"registered portfolio {label} artifact is not canonical JSON") from exc
    if reference["sha256"] != content_hash:
        raise ValueError(f"registered portfolio {label} reference content hash mismatch")


def _derive_snapshot_rows_from_registered_bytes(
    plan: Mapping[str, Any],
    snapshot: Mapping[str, Any] | None,
    *,
    label: str,
    source_bytes_by_ref: Mapping[tuple[str, str], bytes] | None,
) -> dict[str, Any]:
    """Derive snapshot rows inside the trusted builder from hash-pinned bytes.

    Caller-supplied ``DERIVED`` flags or row lists are intentionally not an
    input to this function. The plan must pin both the exact source bytes and
    the allowlisted source schema before rows can be considered derived.
    """
    if snapshot is None:
        return {"source_artifacts": [], "rows": [], "provenance": []}
    sources = snapshot.get("source_artifacts")
    if not isinstance(sources, list):
        return {"source_artifacts": [], "rows": [], "provenance": []}

    expected_kind = {
        "marks": "mark_price",
        "funding": "actual_funding",
        "expected_funding_schedule": "expected_funding_schedule",
    }[label]
    allowed_roles = {
        "marks": {"data"},
        "funding": {"data", "context"},
        "expected_funding_schedule": {"data", "context"},
    }[label]
    plan_inputs = plan.get("inputs")
    if not isinstance(plan_inputs, list):
        plan_inputs = []
    bytes_by_ref = source_bytes_by_ref if isinstance(source_bytes_by_ref, Mapping) else {}

    all_derived_rows: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    all_sources_valid = bool(sources)
    for source in sources:
        if not _artifact_ref(source):
            all_sources_valid = False
            provenance_rows.append({"status": "NOT_VALIDATED", "reason": "source_reference_malformed"})
            continue
        key = (source["path"], source["sha256"])
        matching_inputs = [
            item for item in plan_inputs
            if isinstance(item, Mapping)
            and item.get("role") in allowed_roles
            and (item.get("path"), item.get("sha256")) == key
        ]
        if len(matching_inputs) != 1:
            all_sources_valid = False
            provenance_rows.append({
                "status": "NOT_VALIDATED",
                "source_artifact": dict(source),
                "reason": "source_not_uniquely_registered_for_snapshot_kind",
            })
            continue
        source_bytes = bytes_by_ref.get(key)
        if not isinstance(source_bytes, bytes):
            all_sources_valid = False
            provenance_rows.append({
                "status": "NOT_VALIDATED",
                "source_artifact": dict(source),
                "source_bytes_sha256": None,
                "verified_registered_source_bytes": False,
                "source_kind": expected_kind,
                "source_schema": matching_inputs[0].get("portfolio_source_schema"),
                "availability": matching_inputs[0].get("portfolio_source_availability", "unknown"),
                "reason": "registered_source_bytes_not_supplied_to_builder",
            })
            continue

        source_input = matching_inputs[0]
        declared_kind = source_input.get("portfolio_source_kind")
        source_schema = source_input.get("portfolio_source_schema")
        availability = source_input.get("portfolio_source_availability", "unknown")
        if declared_kind != expected_kind:
            source_schema = None
        decoded = decode_registered_portfolio_snapshot_source(
            source_bytes,
            source_artifact_ref=source,
            registered_source_artifacts=plan_inputs,
            source_kind=expected_kind,
            source_schema=source_schema,
            availability=availability,
            symbols=list((plan.get("scope") or {}).get("symbols", [])),
        )
        provenance = decoded["provenance"]
        provenance_rows.append(provenance)
        if provenance.get("status") != "DERIVED":
            all_sources_valid = False
        else:
            all_derived_rows.extend(decoded["rows"])

    row_keys = [
        (row.get("symbol"), row.get("time"))
        for row in all_derived_rows
        if isinstance(row, Mapping)
    ]
    if len(row_keys) != len(all_derived_rows) or len(set(row_keys)) != len(row_keys):
        all_sources_valid = False
        provenance_rows.append({
            "status": "NOT_VALIDATED",
            "reason": "duplicate_or_malformed_rows_across_registered_sources",
        })
    canonical_rows = (
        sorted(all_derived_rows, key=lambda row: (row["time"], row["symbol"]))
        if all_sources_valid
        else []
    )
    return {
        "source_artifacts": [dict(item) for item in sources if isinstance(item, Mapping)],
        "rows": canonical_rows,
        "provenance": provenance_rows,
    }


def build_registered_portfolio_execution_evidence(
    plan: Mapping[str, Any],
    receipt: Mapping[str, Any],
    execution: Mapping[str, Any],
    ledger: Mapping[str, Any],
    *,
    execution_artifact_ref: Mapping[str, Any],
    ledger_artifact_ref: Mapping[str, Any],
    mark_snapshot: Mapping[str, Any] | None = None,
    funding_snapshot: Mapping[str, Any] | None = None,
    expected_funding_schedule: Mapping[str, Any] | None = None,
    registered_source_bytes: Mapping[tuple[str, str], bytes] | None = None,
) -> dict[str, Any]:
    """Assemble an identity/hash-bound portfolio evidence artifact.

    Snapshot payloads carry ``source_artifacts``, their own
    ``snapshot_sha256``, the bound strategy identity and execution engine-input
    hash, and normalized rows. Exact registered bytes are decoded against the
    immutable plan's allowlisted schema here and must reproduce every snapshot
    row before provenance can pass. The callsite must publish this returned
    object as its own immutable JSON artifact. This function reports evidence
    completeness only; it does not grant portfolio_risk PASS.
    """
    if not all(isinstance(item, Mapping) for item in (plan, receipt, execution, ledger)):
        raise ValueError("registered portfolio evidence requires plan, receipt, execution, and ledger objects")
    _validate_registered_artifact("execution", execution, execution_artifact_ref)
    _validate_registered_artifact("ledger", ledger, ledger_artifact_ref)

    identity = plan.get("strategy_identity")
    if not isinstance(identity, Mapping):
        raise ValueError("registered portfolio evidence requires StrategyIdentity")
    identity_hash = identity.get("identity_hash")
    trial_id = receipt.get("trial_id")
    identity_fields = {
        "experiment_id": plan.get("experiment_id"),
        "trial_id": trial_id,
        "receipt_hash": receipt.get("receipt_hash"),
        "parameter_hash": receipt.get("parameter_hash"),
        "candidate_id": plan.get("candidate_id"),
        "candidate_version": plan.get("candidate_version"),
        "strategy_identity_hash": identity_hash,
    }
    if not _valid_sha256(identity_hash) or not isinstance(trial_id, str) or not trial_id:
        raise ValueError("registered portfolio evidence identity or trial receipt is malformed")
    for label, payload in (("execution", execution), ("ledger", ledger)):
        if any(payload.get(key) != value for key, value in identity_fields.items()):
            raise ValueError(f"registered portfolio {label} identity does not match plan/receipt")

    execution_hash = execution.get("execution_hash")
    if not _valid_sha256(execution_hash) or execution_hash != _digest(
        {key: value for key, value in execution.items() if key != "execution_hash"}
    ):
        raise ValueError("registered portfolio execution hash is invalid")
    ledger_hash = ledger.get("ledger_hash")
    if not _valid_sha256(ledger_hash) or ledger_hash != _digest(
        {key: value for key, value in ledger.items() if key != "ledger_hash"}
    ):
        raise ValueError("registered portfolio ledger hash is invalid")
    if execution.get("ledger_artifact") != dict(ledger_artifact_ref):
        raise ValueError("registered portfolio execution does not bind the supplied ledger artifact")
    _validate_registered_artifact_content("ledger", ledger, ledger_artifact_ref)
    _validate_registered_artifact_content("execution", execution, execution_artifact_ref)
    if not _valid_sha256(execution.get("engine_input_hash")):
        raise ValueError("registered portfolio execution lacks its engine input hash")
    if not _valid_sha256(execution.get("decision_trace_hash")):
        raise ValueError("registered portfolio execution lacks its decision trace hash")

    expected_inputs = sorted(
        ({"path": item["path"], "sha256": item["sha256"]} for item in plan.get("inputs", [])
         if isinstance(item, Mapping) and isinstance(item.get("path"), str) and _valid_sha256(item.get("sha256"))),
        key=lambda item: (item["path"], item["sha256"]),
    )
    if execution.get("input_artifacts") != expected_inputs:
        raise ValueError("registered portfolio execution inputs differ from the immutable plan")

    registered_sources = _registered_source_refs(plan)
    missing_fields = _missing_fill_fields(ledger)
    non_comparable_reasons: list[str] = []
    execution_ledger_fill_binding = _execution_ledger_fill_binding(execution, ledger)
    if execution_ledger_fill_binding["status"] != "PASS":
        non_comparable_reasons.extend(execution_ledger_fill_binding["reasons"])

    marks, mark_missing, mark_defects = _snapshot_rows(
        mark_snapshot,
        expected_schema=_MARK_SNAPSHOT_SCHEMA,
        strategy_identity_hash=identity_hash,
        engine_input_hash=execution["engine_input_hash"],
        registered_sources=registered_sources,
        label="marks",
        source_roles={"data"},
    )
    funding, funding_missing, funding_defects = _snapshot_rows(
        funding_snapshot,
        expected_schema=_FUNDING_SNAPSHOT_SCHEMA,
        strategy_identity_hash=identity_hash,
        engine_input_hash=execution["engine_input_hash"],
        registered_sources=registered_sources,
        label="funding",
        source_roles={"context", "data"},
    )
    schedule_rows, schedule_missing, schedule_defects = _snapshot_rows(
        expected_funding_schedule,
        expected_schema=_FUNDING_SCHEDULE_SCHEMA,
        strategy_identity_hash=identity_hash,
        engine_input_hash=execution["engine_input_hash"],
        registered_sources=registered_sources,
        label="expected_funding_schedule",
        source_roles={"context", "data"},
    )
    missing_fields.extend(mark_missing + funding_missing + schedule_missing)
    non_comparable_reasons.extend(mark_defects + funding_defects + schedule_defects)

    mark_clock, scope_missing = _expected_mark_clock(plan)
    missing_fields.extend(scope_missing)
    scope = plan.get("scope") if isinstance(plan.get("scope"), Mapping) else {}
    symbols = scope.get("symbols", []) if isinstance(scope, Mapping) else []
    mark_coverage = _coverage(marks, symbols, mark_clock, value_key="mark_price") if mark_clock and symbols else None
    if mark_coverage is not None and not mark_coverage["coverage_valid"]:
        non_comparable_reasons.append("marks_snapshot_incomplete_or_extra_clock_coverage")

    limits = (plan.get("execution", {}).get("portfolio_risk_limits")
              if isinstance(plan.get("execution"), Mapping) else None)
    if not isinstance(limits, Mapping):
        missing_fields.append("plan.execution.portfolio_risk_limits")
        missing_fields.append("plan.execution.portfolio_risk_limits.maintenance_rates")
        missing_fields.append("plan.execution.portfolio_risk_limits.expected_funding_schedule_artifact")
    else:
        if not isinstance(limits.get("maintenance_rates"), Mapping):
            missing_fields.append("plan.execution.portfolio_risk_limits.maintenance_rates")
        expected_schedule_ref = limits.get("expected_funding_schedule_artifact")
        if not _artifact_ref(expected_schedule_ref):
            missing_fields.append("plan.execution.portfolio_risk_limits.expected_funding_schedule_artifact")
        elif not any(
            (expected_schedule_ref["path"], expected_schedule_ref["sha256"]) in registered_sources
            for _ in (0,)
        ):
            non_comparable_reasons.append("expected_funding_schedule_not_a_registered_data_or_context_input")

    if expected_funding_schedule is not None and isinstance(limits, Mapping):
        expected_ref = limits.get("expected_funding_schedule_artifact")
        schedule_source_refs = expected_funding_schedule.get("source_artifacts", [])
        if _artifact_ref(expected_ref) and not any(
            isinstance(item, Mapping)
            and item.get("path") == expected_ref.get("path")
            and item.get("sha256") == expected_ref.get("sha256")
            for item in schedule_source_refs
        ):
            non_comparable_reasons.append("funding_schedule_snapshot_does_not_match_registered_schedule")

    if funding_snapshot is not None and expected_funding_schedule is not None:
        expected_funding = {
            (row["symbol"], row["time"]): row["funding_rate"] for row in schedule_rows
        }
        actual_funding = {
            (row["symbol"], row["time"]): row["funding_rate"] for row in funding
        }
        if set(actual_funding) != set(expected_funding):
            non_comparable_reasons.append("funding_snapshot_clock_differs_from_registered_schedule")
        elif any(
            not math.isclose(actual_funding[key], expected_funding[key], rel_tol=0.0, abs_tol=1e-15)
            for key in expected_funding
        ):
            non_comparable_reasons.append("funding_snapshot_rates_differ_from_registered_schedule")

    supplied_snapshots = any(
        snapshot is not None
        for snapshot in (mark_snapshot, funding_snapshot, expected_funding_schedule)
    )
    snapshot_by_label = {
        "marks": (mark_snapshot, marks),
        "funding": (funding_snapshot, funding),
        "expected_funding_schedule": (expected_funding_schedule, schedule_rows),
    }
    source_provenance_details: dict[str, Any] = {}
    source_row_provenance_verified = supplied_snapshots
    for label, (snapshot, normalized_rows) in snapshot_by_label.items():
        if snapshot is None:
            continue
        supplied = _derive_snapshot_rows_from_registered_bytes(
            plan,
            snapshot,
            label=label,
            source_bytes_by_ref=registered_source_bytes,
        )
        sources = snapshot.get("source_artifacts") if isinstance(snapshot, Mapping) else None
        source_provenance = supplied.get("provenance") if isinstance(supplied, Mapping) else None
        derived_rows = supplied.get("rows") if isinstance(supplied, Mapping) else None
        derived_refs = supplied.get("source_artifacts") if isinstance(supplied, Mapping) else None
        provenance_rows = source_provenance if isinstance(source_provenance, list) else []
        expected_kind = {
            "marks": "mark_price",
            "funding": "actual_funding",
            "expected_funding_schedule": "expected_funding_schedule",
        }[label]
        provenance_valid = (
            isinstance(sources, list)
            and bool(sources)
            and isinstance(derived_refs, list)
            and derived_refs == sources
            and isinstance(derived_rows, list)
            and derived_rows == normalized_rows
            and len(provenance_rows) == len(sources)
            and all(
                isinstance(item, Mapping)
                and item.get("status") == "DERIVED"
                and item.get("verified_registered_source_bytes") is True
                and isinstance(item.get("source_bytes_sha256"), str)
                and isinstance(item.get("source_artifact"), Mapping)
                and _artifact_ref(item.get("source_artifact"))
                and item.get("source_bytes_sha256") == item["source_artifact"].get("sha256")
                and item.get("source_artifact") == source
                and item.get("source_kind") == expected_kind
                and item.get("availability") == "available"
                for item, source in zip(provenance_rows, sources, strict=True)
            )
        )
        source_provenance_details[label] = {
            "status": "PASS" if provenance_valid else "NOT_VALIDATED",
            "source_artifacts": sources if isinstance(sources, list) else [],
            "source_provenance": provenance_rows,
            "row_count": len(derived_rows) if isinstance(derived_rows, list) else 0,
        }
        source_row_provenance_verified = source_row_provenance_verified and provenance_valid
    if supplied_snapshots and not source_row_provenance_verified:
        non_comparable_reasons.append(
            "snapshot_rows_not_derived_from_verified_registered_source_bytes"
        )

    snapshots_comparable = (
        source_row_provenance_verified
        and not mark_missing
        and not funding_missing
        and not schedule_missing
        and not mark_defects
        and not funding_defects
        and not schedule_defects
        and not non_comparable_reasons
        and mark_coverage is not None
        and mark_coverage.get("coverage_valid") is True
    )
    replay = replay_registered_portfolio(
        plan,
        ledger,
        marks,
        funding,
        schedule_rows,
        snapshots_comparable=snapshots_comparable,
        snapshot_reasons=(
            mark_missing
            + funding_missing
            + schedule_missing
            + mark_defects
            + funding_defects
            + schedule_defects
            + non_comparable_reasons
            + ([] if mark_coverage is not None and mark_coverage.get("coverage_valid") else [
                "marks_snapshot_incomplete_or_extra_clock_coverage"
            ])
        ),
        registered_artifacts_verified=(
            snapshots_comparable
            and execution_ledger_fill_binding["status"] == "PASS"
        ),
        registered_execution=execution,
    )

    execution_contract = execution.get("execution_contract")
    if not isinstance(execution_contract, Mapping):
        missing_fields.append("execution.execution_contract")
    elif (
        execution_contract.get("funding_model") in {None, "excluded_raw_diagnostic"}
        and not _artifact_ref(execution.get("actual_cash_timed_funding_events_artifact"))
    ):
        missing_fields.append("execution.execution_contract.cash_timed_funding_model")

    plan_execution = plan.get("execution") if isinstance(plan.get("execution"), Mapping) else {}
    for key, label in {
        "sizing_policy": "plan.execution.sizing_policy",
        "stop_model": "plan.execution.stop_model",
        "leverage_policy": "plan.execution.leverage_policy",
        "cost_policy": "plan.execution.cost_policy",
        "depth_capacity_source": "plan.execution.depth_capacity_source",
        "market_impact_model": "plan.execution.market_impact_model",
        "exchange_liquidation_model": "plan.execution.exchange_liquidation_model",
    }.items():
        if plan_execution.get(key) is None:
            missing_fields.append(label)
    for key, label in {
        "depth_capacity_artifact": "execution.depth_capacity_artifact",
        "actual_cash_timed_funding_events_artifact": "execution.actual_cash_timed_funding_events_artifact",
        "actual_cash_timed_funding_events_payload": "execution.actual_cash_timed_funding_events_payload",
    }.items():
        if execution.get(key) is None:
            missing_fields.append(label)

    if replay["replay_status"] == "PASS" and missing_fields:
        replay["status"] = "NOT_VALIDATED"
        replay["replay_status"] = "NOT_VALIDATED"
        replay["model_outcome"] = None
        replay["reasons"] = sorted(set(replay.get("reasons", [])) | {
            "registered_portfolio_evidence:required_contract_fields_missing",
        })

    if non_comparable_reasons:
        artifact_status = "NON_COMPARABLE"
    elif replay["replay_status"] in {"PASS", "FAIL"}:
        artifact_status = replay["replay_status"]
    else:
        artifact_status = "NOT_VALIDATED"

    artifact: dict[str, Any] = {
        "artifact_kind": "registered_portfolio_execution_evidence",
        "schema_version": SCHEMA_VERSION,
        "status": artifact_status,
        "identity": identity_fields,
        "execution_binding": {
            "execution_artifact": dict(execution_artifact_ref),
            "execution_hash": execution_hash,
            "engine_input_hash": execution["engine_input_hash"],
            "decision_trace_hash": execution["decision_trace_hash"],
            "ledger_artifact": dict(ledger_artifact_ref),
            "ledger_hash": ledger_hash,
            "registered_input_artifacts": expected_inputs,
        },
        "snapshots": {
            "marks": {
                "snapshot_sha256": (mark_snapshot or {}).get("snapshot_sha256") if isinstance(mark_snapshot, Mapping) else None,
                "source_artifacts": (mark_snapshot or {}).get("source_artifacts", []) if isinstance(mark_snapshot, Mapping) else [],
                "coverage": mark_coverage,
                "row_count": len(marks),
            },
            "funding": {
                "snapshot_sha256": (funding_snapshot or {}).get("snapshot_sha256") if isinstance(funding_snapshot, Mapping) else None,
                "source_artifacts": (funding_snapshot or {}).get("source_artifacts", []) if isinstance(funding_snapshot, Mapping) else [],
                "row_count": len(funding),
            },
            "expected_funding_schedule": {
                "snapshot_sha256": (expected_funding_schedule or {}).get("snapshot_sha256") if isinstance(expected_funding_schedule, Mapping) else None,
                "source_artifacts": (expected_funding_schedule or {}).get("source_artifacts", []) if isinstance(expected_funding_schedule, Mapping) else [],
                "row_count": len(schedule_rows),
            },
        },
        "snapshot_row_provenance": {
            "status": "PASS" if source_row_provenance_verified else "NOT_VALIDATED",
            "verified_from_registered_source_bytes": source_row_provenance_verified,
            "snapshots": source_provenance_details,
            "reason": None if source_row_provenance_verified or not supplied_snapshots else (
                "snapshot_rows_not_derived_from_verified_registered_source_bytes"
            ),
        },
        "execution_ledger_fill_binding": execution_ledger_fill_binding,
        "sizing_stop_cost_maintenance_funding_contract": {
            "missing_fields": sorted(set(missing_fields)),
            "quantity_source": "ledger.quantity recomputed against registered shared-wallet stop-risk sizing",
            "maintenance_model": limits.get("model") if isinstance(limits, Mapping) else None,
            "maintenance_rates": limits.get("maintenance_rates") if isinstance(limits, Mapping) else None,
            "exchange_liquidation_model": plan_execution.get("exchange_liquidation_model"),
            "depth_capacity_model": plan_execution.get("depth_capacity_source"),
            "impact_model": plan_execution.get("market_impact_model"),
        },
        "economic_input_provenance": {
            "depth_capacity_artifact": plan_execution.get("depth_capacity_source"),
            "actual_cash_timed_funding_events_artifact": execution.get(
                "actual_cash_timed_funding_events_artifact"
            ),
            "status": (
                "PASS" if replay["replay_status"] in {"PASS", "FAIL"}
                else "NOT_VALIDATED"
            ),
        },
        "coverage_defects": sorted(set(non_comparable_reasons)),
        "replay_status": replay["replay_status"],
        "replay_reason": (
            "Registered common-wallet economic replay passed every declared portfolio limit."
            if replay["replay_status"] == "PASS"
            else "Registered common-wallet economic replay completed with portfolio breaches."
            if replay["replay_status"] == "FAIL"
            else "; ".join(replay.get("reasons", []))
        ),
        "replay": replay,
        "warnings": [
            "Portfolio replay status covers only its declared economic models and limits; it is not a strategy quality or shadow observation decision.",
        ],
    }
    artifact["evidence_hash"] = _digest(artifact)
    return artifact


__all__ = [
    "SCHEMA_VERSION",
    "build_registered_portfolio_execution_evidence",
    "decode_registered_portfolio_snapshot_source",
]
