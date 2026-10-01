"""Read-only, phase-1 feature-lineage diagnostic for three-reference shadow.

This module verifies the lossless feature snapshots stored in the runtime
ledger and compares only their final rows with caller-supplied local replay
frames at the exact same symbol and candle timestamp.  It does not reconstruct
raw exchange feeds, replay strategy signals, or validate scientific/economic
performance.  A value match is not comparable unless the local frame includes
explicit receipt-bounded, as-of provenance.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
import binascii
import json
import math
import numbers
from pathlib import Path
import sqlite3
from typing import Any, Iterator, Mapping, Sequence
import zlib

import pandas as pd

from live_trading.core.reference_decision_evidence import decode as _decode_feature_evidence


SCHEMA_VERSION = "three_reference_source_lineage_v1"
PROVENANCE_SCHEMA_VERSION = "three_reference_asof_provenance_v1"
CANDIDATE_IDS = (
    "LONG_FROZEN_CORE_69K",
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
    "SHORT_CAUSAL_RANKER_TRANSITION_H96",
)
REQUIRED_SOURCES = ("ohlcv", "flow", "oi", "funding")
DEFAULT_REL_TOL = 1e-9
DEFAULT_ABS_TOL = 1e-12


class SnapshotPayloadError(ValueError):
    """A persisted feature snapshot is malformed or its hashes do not match."""


@dataclass(frozen=True)
class Snapshot:
    snapshot_id: str
    runtime_id: str
    symbol: str
    candle_time: pd.Timestamp
    input_hash: str
    created_at: str
    frame: pd.DataFrame
    feature_contract: dict[str, Any]
    payload_verified: bool = False


def _timestamp(value: Any) -> pd.Timestamp:
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError("timestamp is missing")
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("timestamp is missing")
    if stamp.tzinfo is None:
        raise ValueError("timestamp timezone is required")
    return stamp.tz_convert("UTC")


def _iso(value: Any) -> str:
    return _timestamp(value).isoformat()


def normalize_symbol(value: Any) -> str:
    """Normalize common Binance/runtime symbol spellings to BTCUSDT form."""
    symbol = str(value or "").upper().replace("/", "").replace(":USDT", "")
    if symbol.endswith("USDT"):
        return symbol
    return symbol + "USDT" if symbol in {"BTC", "ETH", "SOL"} else symbol


def decode_snapshot_payload(
    payload_json: str | Mapping[str, Any],
    *,
    input_hash: str,
    snapshot_id: str = "",
    runtime_id: str = "",
    symbol: str = "",
    candle_time: Any,
    created_at: str = "",
) -> Snapshot:
    """Decode the runtime's actual zlib+base64 envelope and verify its hashes.

    ``reference_decision_evidence.decode`` applies the persisted envelope's
    size bound, strict base64 decoding, zlib completeness checks, byte length,
    and SHA-256 check.  The SQLite ``input_hash`` must independently equal the
    envelope SHA-256; a mismatch is rejected rather than reported as a normal
    feature difference.
    """
    try:
        envelope = json.loads(payload_json) if isinstance(payload_json, str) else dict(payload_json)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SnapshotPayloadError(f"{snapshot_id or '<unknown>'}: invalid payload JSON") from exc
    if not isinstance(envelope, dict):
        raise SnapshotPayloadError(f"{snapshot_id or '<unknown>'}: payload envelope is not an object")
    envelope_hash = envelope.get("sha256")
    if not isinstance(envelope_hash, str) or not envelope_hash:
        raise SnapshotPayloadError(f"{snapshot_id or '<unknown>'}: payload SHA-256 is absent")
    if not isinstance(input_hash, str) or input_hash != envelope_hash:
        raise SnapshotPayloadError(f"{snapshot_id or '<unknown>'}: SQLite input_hash does not match payload SHA-256")
    try:
        decoded = _decode_feature_evidence(envelope)
    except (KeyError, TypeError, ValueError, OSError, binascii.Error, zlib.error) as exc:
        raise SnapshotPayloadError(f"{snapshot_id or '<unknown>'}: compressed feature payload failed verification") from exc
    if not isinstance(decoded, dict):
        raise SnapshotPayloadError(f"{snapshot_id or '<unknown>'}: decoded feature data is not an object")
    columns = decoded.get("columns")
    index = decoded.get("index")
    rows = decoded.get("data")
    if (
        not isinstance(columns, list)
        or not columns
        or len(columns) != len(set(map(str, columns)))
        or not isinstance(index, list)
        or not index
        or not isinstance(rows, list)
        or len(index) != len(rows)
        or any(not isinstance(row, list) or len(row) != len(columns) for row in rows)
    ):
        raise SnapshotPayloadError(f"{snapshot_id or '<unknown>'}: decoded split-frame shape is invalid")
    try:
        stamps = pd.DatetimeIndex([_timestamp(value) for value in index])
        frame = pd.DataFrame(rows, columns=[str(column) for column in columns], index=stamps)
        candle_stamp = _timestamp(candle_time)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SnapshotPayloadError(f"{snapshot_id or '<unknown>'}: decoded timestamp/frame is invalid") from exc
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise SnapshotPayloadError(f"{snapshot_id or '<unknown>'}: feature timestamps are duplicate or unordered")
    if frame.index[-1] != candle_stamp:
        raise SnapshotPayloadError(f"{snapshot_id or '<unknown>'}: final feature row does not match candle_time")
    contract = envelope.get("feature_contract")
    if not isinstance(contract, dict):
        contract = {}
    return Snapshot(
        snapshot_id=str(snapshot_id),
        runtime_id=str(runtime_id),
        symbol=normalize_symbol(symbol),
        candle_time=candle_stamp,
        input_hash=input_hash,
        created_at=str(created_at or ""),
        frame=frame,
        feature_contract=contract,
        payload_verified=True,
    )


@contextmanager
def open_snapshot_db_readonly(path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open a runtime SQLite database with URI read-only and query-only guards."""
    resolved = Path(path).expanduser().resolve(strict=True)
    connection = sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True, timeout=5.0)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only=ON")
        if int(connection.execute("PRAGMA query_only").fetchone()[0]) != 1:
            raise RuntimeError("SQLite query_only could not be enabled")
        yield connection
    finally:
        connection.close()


def iter_snapshots(
    runtime_db: str | Path,
    *,
    start: Any | None = None,
    end: Any | None = None,
) -> Iterator[Snapshot]:
    """Stream verified immutable snapshots without retaining feature windows."""
    start_at = _timestamp(start) if start is not None else None
    end_at = _timestamp(end) if end is not None else None
    if start_at is not None and end_at is not None and start_at >= end_at:
        raise ValueError("start must precede end")
    with open_snapshot_db_readonly(runtime_db) as connection:
        try:
            cursor = connection.execute(
                "SELECT snapshot_id,runtime_id,symbol,candle_time,input_hash,payload_json,created_at "
                "FROM candle_input_snapshots ORDER BY candle_time,symbol,snapshot_id"
            )
        except sqlite3.Error as exc:
            raise RuntimeError("runtime DB has no readable candle_input_snapshots contract") from exc
        for row in cursor:
            candle_stamp = _timestamp(row["candle_time"])
            if start_at is not None and candle_stamp < start_at:
                continue
            if end_at is not None and candle_stamp >= end_at:
                continue
            yield decode_snapshot_payload(
                row["payload_json"],
                input_hash=str(row["input_hash"]),
                snapshot_id=str(row["snapshot_id"]),
                runtime_id=str(row["runtime_id"]),
                symbol=str(row["symbol"]),
                candle_time=row["candle_time"],
                created_at=str(row["created_at"]),
            )


def read_snapshots(
    runtime_db: str | Path,
    *,
    start: Any | None = None,
    end: Any | None = None,
) -> list[Snapshot]:
    """Read and verify selected snapshots; prefer iter_snapshots for large runs."""
    return list(iter_snapshots(runtime_db, start=start, end=end))


def feature_group(feature: str) -> str:
    """Assign a stable diagnostic source family without guessing provenance."""
    name = str(feature).lower()
    if (
        name in {"oi", "open_interest", "openinterest"}
        or name.startswith("oi_")
        or "_oi_" in name
        or name.endswith("_oi")
    ):
        return "oi"
    if "funding" in name:
        return "funding"
    if any(token in name for token in (
        "agg_", "aggtrade", "agg_trade", "flow", "large_delta", "large_sell",
        "large_buy", "buy_delta", "sell_delta",
    )):
        return "flow"
    if any(token in name for token in ("regime", "peer_", "relative_strength", "cross_asset", "btc_", "eth_", "sol_")):
        return "cross_asset_regime"
    if name in {
        "open", "high", "low", "close", "volume", "quote_volume", "num_trades",
        "taker_buy_volume", "taker_sell_volume", "taker_buy_quote_volume",
        "taker_sell_quote_volume", "taker_buy_ratio", "taker_buy_base_volume",
        "delta_volume", "delta_ratio", "bar_open", "bar_close", "exchange_event_time",
        "ohlcv_available_at",
    } or any(token in name for token in ("atr", "range", "rvol", "ema", "return", "efficiency", "compression", "close_location", "shock")):
        return "candle"
    return "other"


def _json_scalar(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, TypeError):
            pass
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value
    if isinstance(value, (pd.Timestamp, datetime)):
        return _iso(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        result = pd.isna(value)
        return False if hasattr(result, "__len__") else bool(result)
    except (TypeError, ValueError):
        return False


def _unwrap_scalar(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return value


def _values_equal(
    captured: Any,
    local: Any,
    feature: str,
    *,
    rel_tol: float,
    abs_tol: float,
) -> tuple[bool, str | None]:
    captured = _unwrap_scalar(captured)
    local = _unwrap_scalar(local)
    captured_missing = _missing(captured)
    local_missing = _missing(local)
    if captured_missing or local_missing:
        return (captured_missing and local_missing, "missingness" if captured_missing != local_missing else None)
    if feature.endswith(("_at", "_time")) or feature in {"bar_open", "bar_close", "exchange_event_time"}:
        try:
            return _timestamp(captured) == _timestamp(local), "value" if _timestamp(captured) != _timestamp(local) else None
        except (TypeError, ValueError, OverflowError):
            pass
    if isinstance(captured, bool) or isinstance(local, bool):
        same = type(captured) is type(local) and captured == local
        return same, "value" if not same else None
    if isinstance(captured, numbers.Real) and isinstance(local, numbers.Real):
        left, right = float(captured), float(local)
        same = math.isclose(left, right, rel_tol=rel_tol, abs_tol=abs_tol)
        return same, "value" if not same else None
    same = captured == local
    return bool(same), "value" if not same else None


def _local_row(frame: pd.DataFrame, symbol: str, candle_time: pd.Timestamp) -> tuple[pd.Series | None, str | None]:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None, "LOCAL_FRAME_EMPTY"
    if not frame.columns.is_unique:
        return None, "LOCAL_DUPLICATE_FEATURE_COLUMNS"
    frame_symbol = frame.attrs.get("symbol")
    if frame_symbol and normalize_symbol(frame_symbol) != symbol:
        return None, "LOCAL_SYMBOL_IDENTITY_MISMATCH"
    if isinstance(frame.index, pd.DatetimeIndex):
        if frame.index.tz is None:
            return None, "LOCAL_TIMESTAMP_TIMEZONE_MISSING"
        try:
            index = pd.DatetimeIndex([_timestamp(value) for value in frame.index])
        except (TypeError, ValueError, OverflowError):
            return None, "LOCAL_TIMESTAMP_INVALID"
        matches = [i for i, stamp in enumerate(index) if stamp == candle_time]
        if not index.is_unique:
            return None, "LOCAL_DUPLICATE_TIMESTAMP"
        if not matches:
            return None, "LOCAL_EXACT_TIMESTAMP_MISSING"
        return frame.iloc[matches[0]], None
    if "timestamp" in frame.columns:
        try:
            timestamps = pd.DatetimeIndex([_timestamp(value) for value in frame["timestamp"]])
        except (TypeError, ValueError, OverflowError):
            return None, "LOCAL_TIMESTAMP_INVALID"
        matches = [i for i, stamp in enumerate(timestamps) if stamp == candle_time]
        if timestamps.duplicated().any():
            return None, "LOCAL_DUPLICATE_TIMESTAMP"
        if not matches:
            return None, "LOCAL_EXACT_TIMESTAMP_MISSING"
        return frame.iloc[matches[0]].drop(labels="timestamp"), None
    return None, "LOCAL_TIMESTAMP_INDEX_MISSING"


def _captured_causality(snapshot: Snapshot) -> tuple[str, list[str], pd.Timestamp | None]:
    row = snapshot.frame.iloc[-1]
    contract = snapshot.feature_contract
    raw_decision = contract.get("decision_available_at") or row.get("decision_available_at")
    reasons: list[str] = []
    try:
        decision = _timestamp(raw_decision)
    except (TypeError, ValueError, OverflowError):
        return "NON_COMPARABLE", ["CAPTURED_DECISION_TIME_MISSING"], None
    policy = row.get("source_context_policy")
    if not isinstance(policy, str) or policy not in {
        "close_asof_v1", "live_asof_v1", "frozen_bucket_v1", "frozen_archive_end_v2",
    }:
        reasons.append("CAPTURED_ASOF_POLICY_MISSING")
    expected_close = snapshot.candle_time + timedelta(hours=1)
    if decision < expected_close:
        reasons.append("CAPTURED_DECISION_BEFORE_CANDLE_CLOSE")
    if decision > expected_close + timedelta(seconds=60):
        reasons.append("CAPTURED_DECISION_WINDOW_EXCEEDED")
    source_columns = {
        "ohlcv": "ohlcv_available_at",
        "flow": "flow_available_at",
        "oi": "oi_available_at",
        "funding": "funding_available_at",
    }
    for source, column in source_columns.items():
        try:
            received = _timestamp(row.get(column))
        except (TypeError, ValueError, OverflowError):
            reasons.append(f"CAPTURED_{source.upper()}_RECEIPT_MISSING")
            continue
        if received > decision:
            reasons.append(f"CAPTURED_{source.upper()}_RECEIPT_AFTER_DECISION")
        if source in {"ohlcv", "flow"} and received < expected_close:
            reasons.append(f"CAPTURED_{source.upper()}_RECEIPT_BEFORE_CANDLE_CLOSE")
    health = contract.get("source_health")
    if not isinstance(health, dict) or any(
        health.get(name) != "fresh"
        for name in ("ohlcv", "aggtrade_large_flow", "oi", "funding")
    ):
        reasons.append("CAPTURED_SOURCE_HEALTH_NOT_FRESH")
    return ("PASS" if not reasons else "NON_COMPARABLE"), reasons, decision


def _local_provenance_for(
    frame: pd.DataFrame,
    symbol: str,
    candle_time: pd.Timestamp,
    supplied: Mapping[Any, Any] | None,
) -> Mapping[str, Any] | None:
    key = (symbol, candle_time.isoformat())
    if supplied is not None:
        if key in supplied:
            return supplied[key]
        nested = supplied.get(symbol)
        if isinstance(nested, Mapping):
            return nested.get(candle_time.isoformat()) or nested.get(str(candle_time))
    by_time = frame.attrs.get("source_provenance_by_time")
    if isinstance(by_time, Mapping):
        return by_time.get(candle_time.isoformat()) or by_time.get(str(candle_time))
    return None


def _validate_local_provenance(
    provenance: Mapping[str, Any] | None,
    *,
    candle_time: pd.Timestamp,
    captured_decision: pd.Timestamp | None,
) -> tuple[str, list[str], dict[str, Any]]:
    reasons: list[str] = []
    lineage: dict[str, Any] = {"unit": None, "source": None, "status": "UNKNOWN"}
    if not isinstance(provenance, Mapping):
        return "NON_COMPARABLE", ["LOCAL_RECEIPT_BOUNDED_PROVENANCE_MISSING"], lineage
    if provenance.get("schema_version") != PROVENANCE_SCHEMA_VERSION or provenance.get("asof_verified") is not True:
        reasons.append("LOCAL_ASOF_PROVENANCE_UNVERIFIED")
    try:
        decision = _timestamp(provenance.get("decision_available_at"))
    except (TypeError, ValueError, OverflowError):
        decision = None
        reasons.append("LOCAL_DECISION_AVAILABLE_AT_MISSING")
    if captured_decision is not None and decision != captured_decision:
        reasons.append("LOCAL_DECISION_CUTOFF_MISMATCH")
    close_at = candle_time + timedelta(hours=1)
    if decision is not None and (decision < close_at or decision > close_at + timedelta(seconds=60)):
        reasons.append("LOCAL_DECISION_WINDOW_INVALID")
    sources = provenance.get("sources")
    if not isinstance(sources, Mapping):
        sources = {}
    for source in REQUIRED_SOURCES:
        evidence = sources.get(source)
        if not isinstance(evidence, Mapping):
            reasons.append(f"LOCAL_{source.upper()}_PROVENANCE_MISSING")
            continue
        try:
            event_time = _timestamp(evidence.get("event_time"))
        except (TypeError, ValueError, OverflowError):
            reasons.append(f"LOCAL_{source.upper()}_EVENT_TIME_MISSING")
            continue
        receipt_value = evidence.get("first_received_at")
        if receipt_value is None:
            reasons.append(f"LOCAL_{source.upper()}_RECEIPT_TIME_MISSING")
            continue
        try:
            received = _timestamp(receipt_value)
        except (TypeError, ValueError, OverflowError):
            reasons.append(f"LOCAL_{source.upper()}_RECEIPT_TIME_INVALID")
            continue
        if event_time > close_at:
            reasons.append(f"LOCAL_{source.upper()}_EVENT_AFTER_CANDLE_CLOSE")
        if decision is None or received > decision:
            reasons.append(f"LOCAL_{source.upper()}_RECEIPT_AFTER_DECISION")
    oi = sources.get("oi")
    if isinstance(oi, Mapping):
        lineage = {
            "unit": oi.get("unit"),
            "source": oi.get("source"),
            "status": "UNKNOWN",
        }
    status = "PASS" if not reasons else "NON_COMPARABLE"
    return status, reasons, lineage


def _oi_metadata(
    snapshot: Snapshot,
    local_provenance: Mapping[str, Any] | None,
) -> dict[str, Any]:
    captured_row = snapshot.frame.iloc[-1]
    contract = snapshot.feature_contract
    captured_sources = contract.get("sources") if isinstance(contract.get("sources"), Mapping) else {}
    captured_oi = captured_sources.get("oi") if isinstance(captured_sources, Mapping) else None
    captured_oi = captured_oi if isinstance(captured_oi, Mapping) else {}
    captured_unit = captured_oi.get("unit") or contract.get("oi_unit") or captured_row.get("oi_unit")
    captured_source = captured_oi.get("source") or contract.get("oi_source") or captured_row.get("oi_source")
    sources = local_provenance.get("sources") if isinstance(local_provenance, Mapping) else None
    local_oi = sources.get("oi") if isinstance(sources, Mapping) else None
    local_oi = local_oi if isinstance(local_oi, Mapping) else {}
    local_unit = local_oi.get("unit")
    local_source = local_oi.get("source")
    unknown = not all((captured_unit, captured_source, local_unit, local_source))
    mismatches = []
    if captured_unit and local_unit and str(captured_unit) != str(local_unit):
        mismatches.append("unit")
    if captured_source and local_source and str(captured_source) != str(local_source):
        mismatches.append("source")
    status = "UNKNOWN" if unknown else ("MISMATCH" if mismatches else "MATCH")
    return {
        "captured": {"unit": _json_scalar(captured_unit), "source": _json_scalar(captured_source)},
        "local": {"unit": _json_scalar(local_unit), "source": _json_scalar(local_source)},
        "mismatch_fields": mismatches,
        "status": status,
    }


def _first_feature_difference(
    captured: pd.Series,
    local: pd.Series,
    *,
    rel_tol: float,
    abs_tol: float,
) -> tuple[dict[str, Any] | None, int, int, dict[str, int]]:
    captured_names = [str(name) for name in captured.index]
    local_names = [str(name) for name in local.index]
    names = captured_names + sorted(set(local_names) - set(captured_names))
    first: dict[str, Any] | None = None
    difference_count = 0
    missingness_count = 0
    groups: dict[str, int] = {}
    for feature in names:
        in_captured, in_local = feature in captured.index, feature in local.index
        left = captured[feature] if in_captured else None
        right = local[feature] if in_local else None
        if not in_captured or not in_local:
            reason = "feature_missing_from_capture" if not in_captured else "feature_missing_from_local"
            missingness_count += 1
        else:
            same, reason = _values_equal(left, right, feature, rel_tol=rel_tol, abs_tol=abs_tol)
            if same:
                continue
        difference_count += 1
        if reason == "missingness":
            missingness_count += 1
        group = feature_group(feature)
        groups[group] = groups.get(group, 0) + 1
        if first is None:
            first = {
                "feature": feature,
                "group": group,
                "reason": reason or "value",
                "captured": _json_scalar(left) if in_captured else None,
                "local": _json_scalar(right) if in_local else None,
            }
    return first, difference_count, missingness_count, dict(sorted(groups.items()))


def compare_snapshot(
    snapshot: Snapshot,
    local_frames: Mapping[str, pd.DataFrame],
    *,
    local_provenance: Mapping[Any, Any] | None = None,
    candidate_ids: Sequence[str] = CANDIDATE_IDS,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> list[dict[str, Any]]:
    """Compare one captured final feature row at the exact local bar timestamp."""
    if rel_tol < 0 or abs_tol < 0 or not math.isfinite(rel_tol) or not math.isfinite(abs_tol):
        raise ValueError("numeric tolerances must be finite and non-negative")
    by_symbol: dict[str, pd.DataFrame] = {}
    for key, value in local_frames.items():
        normalized = normalize_symbol(key)
        if normalized in by_symbol:
            raise ValueError(f"ambiguous local frame keys normalize to {normalized}")
        by_symbol[normalized] = value
    local_frame = by_symbol.get(snapshot.symbol)
    captured_causality, captured_reasons, captured_decision = _captured_causality(snapshot)
    local = None
    local_row = None
    local_row_reason = "LOCAL_FRAME_MISSING" if local_frame is None else None
    proof = None
    local_causality = "NON_COMPARABLE"
    local_reasons: list[str] = []
    if local_frame is not None:
        local_row, local_row_reason = _local_row(local_frame, snapshot.symbol, snapshot.candle_time)
        proof = _local_provenance_for(local_frame, snapshot.symbol, snapshot.candle_time, local_provenance)
        local_causality, local_reasons, _ = _validate_local_provenance(
            proof, candle_time=snapshot.candle_time, captured_decision=captured_decision,
        )
    if local_row is not None:
        first, diff_count, missing_count, grouped = _first_feature_difference(
            snapshot.frame.iloc[-1], local_row,
            rel_tol=rel_tol, abs_tol=abs_tol,
        )
        value_status = "MISMATCH" if diff_count else "MATCH"
    else:
        first, diff_count, missing_count, grouped = None, 0, 0, {}
        value_status = "NOT_COMPUTED"
    oi = _oi_metadata(snapshot, proof)
    if oi["status"] == "UNKNOWN":
        local_reasons = [*local_reasons, "OI_SOURCE_OR_UNIT_METADATA_UNKNOWN"]
    elif oi["status"] == "MISMATCH":
        local_reasons = [*local_reasons, "OI_SOURCE_OR_UNIT_MISMATCH"]
    if oi["status"] == "MISMATCH" and first is None:
        first = {
            "feature": "__oi_source_metadata__",
            "group": "oi",
            "reason": "source_or_unit_mismatch",
            "captured": oi["captured"],
            "local": oi["local"],
        }
        diff_count = 1
        grouped["oi"] = grouped.get("oi", 0) + 1
    reasons = list(dict.fromkeys([*captured_reasons, *local_reasons]))
    if not snapshot.payload_verified:
        reasons.append("SNAPSHOT_HASH_NOT_VERIFIED")
    asserted_comparable = (
        snapshot.payload_verified
        and captured_causality == "PASS"
        and local_causality == "PASS"
        and oi["status"] == "MATCH"
        and local_row is not None
    )
    # Phase 1 intentionally does not reconstruct the raw source rows.  The
    # envelope hash authenticates the encoded feature frame, but it does not
    # bind ``feature_contract`` and caller-supplied provenance to those rows.
    # Consequently even an exact value match with plausible timestamps is a
    # useful diagnostic only; it must never become a causality/parity PASS.
    reasons = list(dict.fromkeys([
        *reasons,
        "RAW_SOURCE_RECONSTRUCTION_NOT_PERFORMED",
        "HASH_BOUND_SOURCE_PROVENANCE_MISSING",
    ]))
    status = "NON_COMPARABLE"
    contract_hashes = snapshot.feature_contract.get("feature_schema_hashes")
    records: list[dict[str, Any]] = []
    for candidate in candidate_ids:
        contract_hash = contract_hashes.get(candidate) if isinstance(contract_hashes, Mapping) else None
        candidate_known = bool(contract_hash)
        candidate_status = status if candidate_known else "NON_COMPARABLE"
        candidate_reasons = reasons if candidate_known else list(dict.fromkeys([*reasons, "CANDIDATE_SCHEMA_HASH_MISSING"]))
        records.append({
            "candidate_id": str(candidate),
            "symbol": snapshot.symbol,
            "candle_time": snapshot.candle_time.isoformat(),
            "snapshot_id": snapshot.snapshot_id,
            "input_hash": snapshot.input_hash,
            "feature_schema_hash": contract_hash,
            "status": candidate_status,
            "feature_value_status": value_status,
            "captured_causality_status": captured_causality,
            "local_causality_status": local_causality,
            "unbound_provenance_assertions_consistent": asserted_comparable,
            "comparability_reasons": candidate_reasons,
            "first_differing_feature": first,
            "differing_feature_count": diff_count,
            "missingness_difference_count": missing_count,
            "differing_features_by_group": grouped,
            "oi_lineage": oi,
            "local_match_status": "MATCHED_EXACT_TIMESTAMP" if local_row is not None else local_row_reason,
            "numeric_tolerance": {"rel_tol": rel_tol, "abs_tol": abs_tol},
        })
    return records


def build_report(
    snapshots: Sequence[Snapshot],
    local_frames: Mapping[str, pd.DataFrame],
    *,
    local_provenance: Mapping[Any, Any] | None = None,
    candidate_ids: Sequence[str] = CANDIDATE_IDS,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> dict[str, Any]:
    """Build deterministic diagnostic evidence; never implies strategy validity."""
    snapshots = list(snapshots)
    records: list[dict[str, Any]] = []
    for snapshot in snapshots:
        records.extend(compare_snapshot(
            snapshot, local_frames, local_provenance=local_provenance,
            candidate_ids=candidate_ids, rel_tol=rel_tol, abs_tol=abs_tol,
        ))
    return _assemble_report(
        records,
        hashes_verified=bool(snapshots) and all(snapshot.payload_verified for snapshot in snapshots),
        rel_tol=rel_tol,
        abs_tol=abs_tol,
    )


def _assemble_report(
    records: list[dict[str, Any]],
    *,
    hashes_verified: bool,
    rel_tol: float,
    abs_tol: float,
) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for record in records:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    # This diagnostic has no raw-source reconstruction or hash-bound source
    # provenance contract.  Preserve value MATCH/MISMATCH at record level,
    # while the evidence status remains fail-closed.
    overall = "NON_COMPARABLE"
    return {
        "schema_version": SCHEMA_VERSION,
        "diagnostic_scope": "exact_symbol_candle_final_row_feature_values_only",
        "status": overall,
        "row_status_counts": dict(sorted(counts.items())),
        "claim_limits": {
            "raw_source_reconstruction": "NOT_PERFORMED",
            "scientific_status": "NOT_VALIDATED",
            "economic_status": "NOT_VALIDATED",
            "feature_parity_is_independent_signal_validation": False,
        },
        "method": {
            "snapshot_encoding": "zlib+base64",
            "snapshot_payload_sha256_verified": hashes_verified,
            "sqlite_input_hash_matches_payload_sha256": hashes_verified,
            "exact_timestamp_match_required": True,
            "missingness_compared_explicitly": True,
            "local_receipt_bounded_asof_provenance_required_for_pass": True,
            "unavailable_or_unknown_provenance_never_counts_as_pass": True,
            "numeric_tolerance": {"rel_tol": rel_tol, "abs_tol": abs_tol},
        },
        "records": records,
    }


def run_diagnostic(
    runtime_db: str | Path,
    local_frames: Mapping[str, pd.DataFrame],
    *,
    local_provenance: Mapping[Any, Any] | None = None,
    start: Any | None = None,
    end: Any | None = None,
    candidate_ids: Sequence[str] = CANDIDATE_IDS,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> dict[str, Any]:
    """Read-only SQLite ingestion followed by exact-row local comparison."""
    records: list[dict[str, Any]] = []
    count = 0
    for snapshot in iter_snapshots(runtime_db, start=start, end=end):
        count += 1
        records.extend(compare_snapshot(
            snapshot, local_frames, local_provenance=local_provenance,
            candidate_ids=candidate_ids, rel_tol=rel_tol, abs_tol=abs_tol,
        ))
    return _assemble_report(
        records,
        hashes_verified=count > 0,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
    )


def write_report_new(path: str | Path, report: Mapping[str, Any]) -> Path:
    """Write JSON evidence only if the destination does not already exist."""
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True)
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(serialized + "\n")
    return target
