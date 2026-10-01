"""Localhost-only, read-only operational console for the reference shadow."""
import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import sqlite3
from urllib.parse import parse_qs, urlsplit

from .core.sqlite_connection import ClosingConnection

FIELDS = (
    "candidate_id", "candidate_version", "symbol", "side", "signal_time",
    "decision_available_at", "planned_entry_time", "entry_due_at", "entry_time",
    "entry_price", "exit_time", "exit_price", "exit_bars", "bars_held",
    "extension_passed", "planned_exit_time", "deferred_exit_reason",
    "observation_mode", "cost_status", "gross_pnl_usdt", "taker_fee_usdt",
    "funding_pnl_usdt", "pnl_usdt", "net_return_bps", "mfe_pct", "mae_pct",
    "fill_quality", "valuation_status", "mark_time", "mark_price",
    "mark_received_at", "mark_source", "unrealized_gross_pnl_usdt",
)
REFERENCE_CANDIDATES = (
    "LONG_FROZEN_CORE_69K",
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
    "SHORT_CAUSAL_RANKER_TRANSITION_H96",
)
REFERENCE_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
DECISION_TYPES = {"reference_setup_decision", "reference_recovered_decision"}
TRADE_TYPES = {"research_paper_entry", "research_paper_exit"}
SAFE_EVENT_FIELDS = {
    "candidate_id", "candidate_version", "component", "symbol", "side", "signal",
    "reason", "signal_time", "decision_available_at", "recovery_mode",
    "hypothetical_signal", "recovered_at", "entry_time", "entry_price",
    "exit_time", "exit_price", "exit_reason", "fill_quality", "pnl_usdt",
    "cost_status", "valuation_status", "status", "blockers", "source_health",
}


def read_connection(path):
    path = Path(path)
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True,
                         timeout=2, factory=ClosingConnection)
    db.execute("PRAGMA query_only=ON")
    return db


def _event_payload(raw):
    """Normalize direct events and durable {pending, open, event} envelopes."""
    try:
        value = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    if isinstance(value, dict) and isinstance(value.get("event"), dict):
        return value["event"]
    return value if isinstance(value, dict) else {}


def _safe_json(raw):
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _symbol_key(value):
    return str(value or "").upper().replace("/", "").replace(":USDT", "")


def native_binance_url(symbol):
    symbol = _symbol_key(symbol)
    if symbol not in REFERENCE_SYMBOLS:
        return None
    return "https://www.binance.com/en/futures/" + symbol.replace("USDT", "_USDT")


def _iso_or_none(value):
    if value in (None, ""):
        return None
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone.utc).isoformat()
    except (TypeError, ValueError):
        return None


def _age_seconds(value, now=None):
    stamp = _iso_or_none(value)
    if not stamp:
        return None
    now = now or datetime.now(timezone.utc)
    try:
        # Preserve negative ages so future-dated receipts cannot masquerade
        # as fresh health.  Callers classify these as INVALID/FUTURE_*.
        return round((now - datetime.fromisoformat(stamp)).total_seconds(), 3)
    except (TypeError, ValueError):
        return None


def _runtime_path(root):
    return Path(root) / "worker" / "runtime.sqlite3"


def _portfolio_read_model(state):
    """Return the persisted portfolio plus a truthful open gross-PnL total.

    The broker persists realized/accounting fields, while live mark-to-market
    values live on each open lifecycle.  Keep the persisted object untouched
    and expose the aggregate only in the read model.  A missing mark remains
    unknown instead of being silently converted to zero.
    """
    portfolio = dict(state.get("portfolio") or {})
    open_subjects = []
    for lifecycle in (state.get("lifecycles") or {}).values():
        if isinstance(lifecycle, dict) and isinstance(lifecycle.get("open"), dict):
            open_subjects.append(lifecycle["open"])
    values = []
    for subject in open_subjects:
        try:
            value = float(subject.get("unrealized_gross_pnl_usdt"))
        except (TypeError, ValueError, OverflowError):
            values = []
            break
        if not math.isfinite(value):
            values = []
            break
        values.append(value)
    portfolio["unrealized_gross_pnl_usdt"] = (
        round(sum(values), 12) if open_subjects and len(values) == len(open_subjects)
        else None if open_subjects else 0.0
    )
    return portfolio


def _trade_view(subject, *, lifecycle_key, status):
    trade = {field: subject.get(field) for field in FIELDS if field in subject}
    # Open/pending lifecycle records may not have a settled cost_status yet.
    # Surface that explicitly when valuation already proves costs are pending.
    if "cost_status" not in trade and "COSTS_NOT_RECONCILED" in str(trade.get("valuation_status") or ""):
        trade["cost_status"] = "COST_INCOMPLETE"
    trade.update({"lifecycle_key": lifecycle_key, "status": status,
                  "native_url": native_binance_url(subject.get("symbol"))})
    return trade


def _event_rows(root, limit=100, event_types=None):
    runtime = _runtime_path(root)
    if not runtime.exists():
        return []
    limit = max(1, min(500, int(limit)))
    clauses, values = [], []
    if event_types:
        event_types = tuple(event_types)
        clauses.append("event_type IN (" + ",".join("?" for _ in event_types) + ")")
        values.extend(event_types)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    with read_connection(runtime) as db:
        return db.execute(
            "SELECT event_id,event_type,event_time,ingested_at,monotonic_sequence,"
            "lifecycle_key,candidate_version,payload_json FROM runtime_events" + where +
            " ORDER BY monotonic_sequence DESC,event_time DESC,event_id DESC LIMIT ?",
            (*values, limit),
        ).fetchall()


def _normalize_event(row):
    event_id, event_type, event_time, ingested_at, sequence, lifecycle_key, version, raw = row
    payload = _event_payload(raw)
    safe = {key: payload.get(key) for key in SAFE_EVENT_FIELDS if key in payload}
    safe["symbol"] = _symbol_key(safe.get("symbol")) or None
    return {
        "event_id": event_id, "event_type": event_type, "event_time": event_time,
        "ingested_at": ingested_at, "monotonic_sequence": sequence,
        "lifecycle_key": lifecycle_key, "candidate_version": version,
        "payload": safe,
    }


def _events_payload(root, limit=100):
    events=[_normalize_event(row) for row in _event_rows(root, max(100,int(limit)*4))]
    events.extend(_diagnostic_events(root))
    events.extend(_notification_events(root))
    events.sort(key=lambda item: (_iso_or_none(item.get("event_time")) or "",
                                  int(item.get("monotonic_sequence") or -1),
                                  str(item.get("event_id") or "")), reverse=True)
    cap=max(1,min(500,int(limit)))
    selected=events[:cap]
    # Keep operational evidence visible even when a busy runtime event stream
    # fills the requested window.  Replace only the oldest selected item and
    # never duplicate an event already present.
    selected_ids={item.get("event_id") for item in selected}
    replacement_index=-1
    for predicate in (
        lambda item: str(item.get("event_type","")).startswith("WORKER_") or
                     str(item.get("event_type","")).startswith("RECOVERY_") or
                     str(item.get("event_type","")).startswith("SOCKET_"),
        lambda item: item.get("event_type")=="telegram_delivery"):
        candidate=next((item for item in events if predicate(item) and item.get("event_id") not in selected_ids),None)
        if candidate is not None and selected:
            selected[replacement_index]=candidate
            selected_ids.add(candidate.get("event_id"))
            replacement_index-=1
    selected.sort(key=lambda item: (_iso_or_none(item.get("event_time")) or "",
                                   int(item.get("monotonic_sequence") or -1),
                                   str(item.get("event_id") or "")), reverse=True)
    return {"events": selected}


def _diagnostic_events(root):
    """Read the bounded, secret-free worker/collector diagnostic streams."""
    events=[]
    for name in ("reference_worker_diagnostics.jsonl", "reference_collector_diagnostics.jsonl"):
        path=Path(root)/name
        if not path.exists():
            continue
        try:
            lines=path.read_text(encoding="utf-8").splitlines()
        except (OSError,UnicodeError):
            continue
        for index,raw in enumerate(lines):
            try:
                record=json.loads(raw)
            except (TypeError,ValueError,json.JSONDecodeError):
                continue
            if not isinstance(record,dict):
                continue
            event_time=_iso_or_none(record.get("at"))
            if not event_time:
                continue
            payload={key:record.get(key) for key in (
                "status","reason","blockers","checkpoint","source_completion",
                "last_recovery","last_source_failure","error_type","source",
                "symbol","lane","boundary_present") if key in record}
            payload["diagnostic_source"]=name
            events.append({"event_id":f"diagnostic:{name}:{index}:{event_time}",
                           "event_type":str(record.get("event") or "DIAGNOSTIC"),
                           "event_time":event_time,"ingested_at":event_time,
                           "monotonic_sequence":-1,"lifecycle_key":None,
                           "candidate_version":None,"payload":payload})
    return events


def _notification_events(root):
    path=Path(root)/"notifications.sqlite3"
    if not path.exists():
        return []
    try:
        with read_connection(path) as db:
            rows=db.execute("SELECT id,category,status,created,updated,message_id,retry_at "
                            "FROM notification_outbox ORDER BY updated DESC,id DESC LIMIT 500").fetchall()
    except (sqlite3.Error,OSError):
        return []
    events=[]
    for ident,category,status,created,updated,message_id,retry_at in rows:
        try:
            event_time=datetime.fromtimestamp(float(updated or created),timezone.utc).isoformat()
        except (TypeError,ValueError,OSError,OverflowError):
            continue
        events.append({"event_id":f"telegram:{ident}","event_type":"telegram_delivery",
                       "event_time":event_time,"ingested_at":event_time,
                       "monotonic_sequence":-1,"lifecycle_key":None,
                       "candidate_version":None,
                       "payload":{"category":category,"status":status,
                                  "message_id":message_id,"retry_at":retry_at}})
    return events


def _decision_payload(root, limit=100):
    # The matrix is a latest-per-(candidate,symbol) view.  A fixed 100-row
    # window loses older cells after roughly eleven hours of normal 9-cell
    # evaluations, so scan newest-first until all nine identities are found
    # (or the durable table is exhausted).
    runtime = _runtime_path(root)
    rows = []
    if runtime.exists():
        with read_connection(runtime) as db:
            placeholders=",".join("?" for _ in DECISION_TYPES)
            cursor=db.execute(
                "SELECT event_id,event_type,event_time,ingested_at,monotonic_sequence,"
                "lifecycle_key,candidate_version,payload_json FROM runtime_events "
                f"WHERE event_type IN ({placeholders}) "
                "ORDER BY monotonic_sequence DESC,event_time DESC,event_id DESC",
                tuple(DECISION_TYPES))
            found=set()
            expected_keys={(candidate,symbol) for candidate in REFERENCE_CANDIDATES for symbol in REFERENCE_SYMBOLS}
            for row in cursor:
                item=_normalize_event(row)
                payload=item["payload"]
                key=(payload.get("candidate_id"),_symbol_key(payload.get("symbol")))
                if key in expected_keys:
                    if key not in found:
                        rows.append(row); found.add(key)
                    if len(found)==len(REFERENCE_CANDIDATES)*len(REFERENCE_SYMBOLS):
                        break
    decisions = [_normalize_event(row) for row in rows]
    latest = {}
    for item in decisions:
        payload = item["payload"]
        candidate, symbol = payload.get("candidate_id"), _symbol_key(payload.get("symbol"))
        if candidate in REFERENCE_CANDIDATES and symbol in REFERENCE_SYMBOLS:
            latest.setdefault((candidate, symbol), item)
    matrix = []
    for candidate in REFERENCE_CANDIDATES:
        for symbol in REFERENCE_SYMBOLS:
            item = latest.get((candidate, symbol))
            if item is None:
                matrix.append({"candidate_id": candidate, "symbol": symbol,
                               "status": "NO_EVIDENCE", "signal": None,
                               "reason": "NO_EVIDENCE"})
                continue
            payload = item["payload"]
            matrix.append({
                "candidate_id": candidate, "symbol": symbol,
                "status": "RECOVERED_ONLY" if payload.get("recovery_mode") else "OBSERVED",
                "signal": payload.get("signal"), "reason": payload.get("reason"),
                "signal_time": payload.get("signal_time"),
                "decision_available_at": payload.get("decision_available_at"),
                "recovery_mode": payload.get("recovery_mode"),
                "hypothetical_signal": payload.get("hypothetical_signal"),
                "event_time": item.get("event_time"), "age_seconds": _age_seconds(item.get("event_time")),
                "event_id": item.get("event_id"),
            })
    return {"decisions": decisions, "matrix": matrix,
            "candidates": list(REFERENCE_CANDIDATES), "symbols": list(REFERENCE_SYMBOLS)}


def _notification_payload(root, limit=50):
    path = Path(root) / "notifications.sqlite3"
    if not path.exists():
        return {"counts": {}, "items": [], "last_delivery": None, "last_failure": None}
    limit = max(1, min(200, int(limit)))
    try:
        with read_connection(path) as db:
            rows = db.execute(
                "SELECT id,category,status,created,updated,message_id,retry_at "
                "FROM notification_outbox ORDER BY updated DESC,id DESC LIMIT ?", (limit,)
            ).fetchall()
            counts = dict(db.execute("SELECT status,count(*) FROM notification_outbox GROUP BY status").fetchall())
    except (sqlite3.Error, OSError):
        return {"counts": {}, "items": [], "last_delivery": None,
                "last_failure": {"status": "UNAVAILABLE"}}
    def item(row):
        ident, category, status, created, updated, message_id, retry_at = row
        def safe_time(value):
            try:
                return datetime.fromtimestamp(float(value), timezone.utc).isoformat()
            except (TypeError, ValueError, OSError, OverflowError):
                return None
        return {"event_id": ident, "category": category, "status": status,
                "created": safe_time(created), "updated": safe_time(updated),
                "message_id": message_id, "retry_at": retry_at}
    items = [item(row) for row in rows]
    return {"counts": counts, "items": items,
            "last_delivery": next((x for x in items if x["status"] == "DELIVERED"), None),
            "last_failure": next((x for x in items if x["status"] in {"FAILED", "UNKNOWN"}), None)}


def _trade_payload(root):
    result = {"open": [], "pending": [], "closed": [], "entry_events": [],
              "exit_events": [], "notifications": {}}
    runtime = _runtime_path(root)
    if runtime.exists():
        with read_connection(runtime) as db:
            state_row = db.execute("SELECT value FROM runtime_meta WHERE key LIKE 'paper_state:%'").fetchall()
            if len(state_row) != 1:
                raise ValueError("LEDGER_UNAVAILABLE")
            state = _safe_json(state_row[0][0])
            if not isinstance(state.get("lifecycles"), dict) or not isinstance(state.get("trades"), list):
                raise ValueError("LEDGER_INVALID")
            for key, lifecycle in state["lifecycles"].items():
                if not isinstance(lifecycle, dict):
                    continue
                for status, subject in (("OPEN", lifecycle.get("open")), ("PENDING", lifecycle.get("pending"))):
                    if not isinstance(subject, dict):
                        continue
                    trade = _trade_view(subject, lifecycle_key=key, status=status)
                    (result["open"] if status == "OPEN" else result["pending"]).append(trade)
            result["closed"] = [
                _trade_view(trade, lifecycle_key=trade.get("lifecycle_key"), status="CLOSED")
                for trade in state["trades"][-100:] if isinstance(trade, dict)
            ]
        for row in _event_rows(root, 200, TRADE_TYPES):
            event = _normalize_event(row)
            (result["entry_events"] if row[1].endswith("entry") else result["exit_events"]).append(event)
    result["notifications"] = _notification_payload(root, 50)
    return result


def _source_health(root, collector):
    rows = []
    for name, value in sorted(collector.items()):
        value = value if isinstance(value, dict) else {}
        payload = value.get("payload", value) if isinstance(value.get("payload", value), dict) else {}
        source_name, symbol = name, None
        if ":" in name:
            prefix, suffix = name.rsplit(":", 1)
            if _symbol_key(suffix) in REFERENCE_SYMBOLS:
                source_name, symbol = prefix, _symbol_key(suffix)
        explicit_status = payload.get("status")
        # Sources without a generic status need source-specific evidence;
        # merely having a JSON payload is not proof that the semantic input is
        # usable (notably flow coverage and funding reconciliation).
        source_reason = payload.get("reason")
        if explicit_status:
            source_status = explicit_status
        elif source_name in {"quote", "mark", "depth"}:
            source_status = "OK" if payload.get("event_time") and payload.get("received_at") else "UNKNOWN"
            if source_status == "UNKNOWN": source_reason = "TIMESTAMP_EVIDENCE_MISSING"
        elif source_name == "clock":
            source_status = "OK" if payload.get("server_time") and payload.get("offset_ms") is not None else "UNKNOWN"
            if source_status == "UNKNOWN": source_reason = "CLOCK_EVIDENCE_MISSING"
        elif source_name == "flow_state":
            source_status = "OK" if payload.get("coverage_verified") is True else "UNKNOWN"
            if source_status == "UNKNOWN": source_reason = "FLOW_COVERAGE_UNVERIFIED"
        elif source_name == "funding_coverage":
            source_status = "OK" if payload.get("verified") is True else "UNKNOWN"
            if source_status == "UNKNOWN": source_reason = "FUNDING_COVERAGE_UNVERIFIED"
        else:
            source_status = "UNKNOWN"
        source_age = _age_seconds(value.get("updated_at"))
        if source_age is not None and source_age < 0:
            source_status = "INVALID"
            source_reason = "FUTURE_RECEIPT"
        if source_name in {"depth", "quote", "mark"} and source_age is not None and source_age > 5:
            source_status = "STALE"
        if source_name == "depth_request" and source_age is not None and source_age > 5 and source_status == "UNKNOWN":
            source_status = "STALE"
        rows.append({"source": source_name, "symbol": symbol, "status": source_status,
                     "event_time": payload.get("event_time") or value.get("updated_at"),
                     "receipt_time": value.get("updated_at"), "age_seconds": source_age,
                     "boundary_present": payload.get("boundary_present"), "reason": source_reason})
    market = Path(root) / "market.sqlite3"
    if market.exists():
        try:
            with read_connection(market) as db:
                for symbol in REFERENCE_SYMBOLS:
                    for kind in ("candle_1h", "candle_5m", "flow_1h", "oi", "funding"):
                        found = db.execute(
                            "SELECT event_time,first_received_at,payload FROM market_evidence WHERE kind=? AND symbol=? ORDER BY event_time DESC LIMIT 1",
                            (kind, symbol)).fetchone()
                        event_time, received, raw_payload = found if found else (None, None, None)
                        source_name="aggtrade_flow" if kind == "flow_1h" else kind
                        age=_age_seconds(received or event_time)
                        ttl={"candle_1h":7200,"candle_5m":900,"aggtrade_flow":7200,
                             "oi":900,"funding":36000}.get(source_name)
                        evidence_verified=(kind != "flow_1h" or
                                            _safe_json(raw_payload).get("coverage_verified") is True)
                        source_status="UNKNOWN" if not event_time or not received else "INVALID" if age is not None and age<0 else "STALE" if ttl is not None and age is not None and age>ttl else "OK"
                        if kind == "flow_1h" and not evidence_verified:
                            source_status="UNKNOWN"
                        source_reason=("NO_EVIDENCE" if not event_time else
                                       "NO_RECEIPT" if not received else
                                       "FUTURE_RECEIPT" if age is not None and age<0 else
                                       "FLOW_COVERAGE_UNVERIFIED" if kind == "flow_1h" and not evidence_verified else None)
                        rows.append({"source": source_name,
                                     "symbol": symbol, "status": source_status,
                                     "event_time": event_time, "receipt_time": received,
                                     "age_seconds": age, "boundary_present": None,
                                     "reason": source_reason})
        except (sqlite3.Error, OSError):
            rows.append({"source": "market_evidence", "symbol": None, "status": "UNAVAILABLE",
                         "event_time": None, "receipt_time": None, "age_seconds": None,
                         "boundary_present": None, "reason": "SQLITE_UNAVAILABLE"})
    return rows


def snapshot(directory):
    root = Path(directory)
    result = {"schema_version": "shadow-dashboard-v1", "mode": "RAW_FIXED_NOTIONAL",
              "reference_notional_usdt": 100, "live_execution_enabled": False,
              "live_execution_state": "UNKNOWN",
              "risk_sized_enabled": False, "scientific_status": "NOT_VALIDATED",
              "economic_status": "NOT_VALIDATED", "observation_status": "UNKNOWN",
              "collector": {}, "lifecycles": [], "trades": [], "open_lifecycle_count": 0,
              "pending_lifecycle_count": 0, "entry_gate": {"allow_new_entries": False,
              "blockers": ["WORKER_STATUS_MISSING"]}, "reconciliation": {"status": "UNKNOWN"}}
    try:
        with read_connection(root / "market.sqlite3") as db:
            rows = db.execute("SELECT name,updated_at,payload FROM collector_health").fetchall()
        result["collector"] = {name: {"updated_at": stamp, "payload": _safe_json(raw)} for name, stamp, raw in rows}
    except (sqlite3.Error, OSError, ValueError):
        result["collector"] = {"status": "UNAVAILABLE"}
    try:
        status = _safe_json((root / "reference_worker_status.json").read_text(encoding="utf-8"))
        allowed = ("observation_status", "updated_at", "checkpoint", "bootstrap_boundary", "ready_boundary",
                   "candidate_versions", "bundle_hashes", "source_health", "waiting_reason", "recovery_status",
                   "inference_p95_seconds", "peak_rss_mib", "available_memory_mib", "swap_used_mib", "disk_free_gib",
                   "source_completion", "last_evaluation", "last_source_failure", "last_resolved_failure", "last_recovery", "release_id",
                   "deployment_id", "manifest_sha256", "release_manifest_sha256", "last_restart_at", "live_execution_state", "wake_transport")
        result.update({key: status[key] for key in allowed if key in status})
        source = status.get("source_health") or {}
        result["entry_gate"] = {"allow_new_entries": bool(source.get("allow_new_entries")),
                                 "blockers": list(source.get("blockers") or [])}
        age = _age_seconds(status.get("updated_at"))
        if age is None:
            heartbeat_status = "MISSING"
        elif age < 0:
            heartbeat_status = "INVALID"
        else:
            heartbeat_status = "FRESH" if age <= 30 else "STALE"
        result["worker"] = {"updated_at": status.get("updated_at"), "age_seconds": age,
                             "heartbeat_status": heartbeat_status,
                             "last_restart_at": status.get("last_restart_at")}
        if result["worker"]["heartbeat_status"] in {"STALE", "INVALID", "MISSING"}:
            reason = {"STALE": "WORKER_HEARTBEAT_STALE",
                      "INVALID": "FUTURE_WORKER_HEARTBEAT",
                      "MISSING": "WORKER_HEARTBEAT_MISSING"}[result["worker"]["heartbeat_status"]]
            result["observation_status"], result["waiting_reason"] = "BLOCKED", [reason]
            result["entry_gate"]["allow_new_entries"] = False
            result["entry_gate"]["blockers"] = list(result["entry_gate"].get("blockers") or []) + [reason]
    except (OSError, ValueError, TypeError):
        result["observation_status"], result["waiting_reason"] = "BLOCKED", ["WORKER_STATUS_MISSING"]
        result["worker"] = {"heartbeat_status": "MISSING", "age_seconds": None}
    # The notifier has its own owner runtime.  Expose its heartbeat separately
    # so a dead sender cannot masquerade as a healthy dashboard/worker pair.
    notifier_path=root/"notification_owner"/"runtime.sqlite3"
    try:
        with read_connection(notifier_path) as db:
            row=db.execute("SELECT status,reason,heartbeat_at,payload_json FROM runtime_health "
                           "WHERE runtime_id=?",("notification_owner",)).fetchone()
        if row:
            stamp=_iso_or_none(row[2]); age=_age_seconds(stamp)
            result["notifier"]={"status":row[0],"reason":row[1],"heartbeat_at":stamp,
                                "age_seconds":age,
                                "heartbeat_status":"FRESH" if age is not None and 0<=age<=30 else "STALE"}
        else:
            result["notifier"]={"status":"MISSING","heartbeat_status":"MISSING","age_seconds":None}
    except (sqlite3.Error,OSError,ValueError,TypeError):
        result["notifier"]={"status":"UNAVAILABLE","heartbeat_status":"UNKNOWN","age_seconds":None}
    # When production environment paths are available, verify the read-only
    # activation identity rather than trusting a hard-coded live=false label.
    activation_path=os.environ.get("REFERENCE_ACTIVATION")
    manifest_path=os.environ.get("REFERENCE_MANIFEST")
    if activation_path and manifest_path and result.get("release_id"):
        try:
            activation=_safe_json(Path(activation_path).read_text(encoding="utf-8"))
            manifest=_safe_json(Path(manifest_path).read_text(encoding="utf-8"))
            manifest_id=manifest.get("deployment_id") or manifest.get("release_id")
            identity_ok=(activation.get("live_execution_enabled") is False and
                         manifest.get("live_execution_enabled") is False and
                         activation.get("deployment_id")==manifest_id==result.get("release_id"))
            result["live_execution_state"]="DISABLED" if identity_ok else "UNKNOWN"
            if not identity_ok:
                result["observation_status"]="BLOCKED"
                result["waiting_reason"]=list(result.get("waiting_reason") or [])+['ACTIVATION_IDENTITY_MISMATCH']
                result["entry_gate"]["allow_new_entries"]=False
                result["entry_gate"]["blockers"]=list(result["entry_gate"].get("blockers") or [])+['ACTIVATION_IDENTITY_MISMATCH']
        except (OSError,ValueError,TypeError):
            result["live_execution_state"]="UNKNOWN"
            result["observation_status"]="BLOCKED"
            result["waiting_reason"]=list(result.get("waiting_reason") or [])+['ACTIVATION_IDENTITY_UNAVAILABLE']
            result["entry_gate"]["allow_new_entries"]=False
            result["entry_gate"]["blockers"]=list(result["entry_gate"].get("blockers") or [])+['ACTIVATION_IDENTITY_UNAVAILABLE']
    try:
        with read_connection(_runtime_path(root)) as db:
            row = db.execute("SELECT value FROM runtime_meta WHERE key LIKE 'paper_state:%'").fetchall()
        if len(row) != 1:
            raise ValueError("ambiguous worker store")
        state = _safe_json(row[0][0])
        if not isinstance(state.get("lifecycles"), dict) or not isinstance(state.get("trades"), list):
            raise ValueError("invalid paper ledger shape")
        result["execution_mode"], result["portfolio"], result["pauses"] = state.get("execution_mode"), _portfolio_read_model(state), state.get("reference_pauses")
        for key, lifecycle in state["lifecycles"].items():
            if not isinstance(lifecycle, dict):
                continue
            subject = lifecycle.get("open") or lifecycle.get("pending")
            status = "OPEN" if lifecycle.get("open") else "PENDING" if lifecycle.get("pending") else "FLAT"
            if subject:
                result["lifecycles"].append({"key": key, **_trade_view(subject, lifecycle_key=key, status=status)})
                result["open_lifecycle_count"] += int(status == "OPEN")
                result["pending_lifecycle_count"] += int(status == "PENDING")
        result["trades"] = [{**{field: trade.get(field) for field in FIELDS if field in trade},
                             "native_url": native_binance_url(trade.get("symbol"))}
                            for trade in state["trades"][-100:] if isinstance(trade, dict)]
        result["ledger_status"] = "AVAILABLE"
        result["recent_decisions"] = []
        with read_connection(_runtime_path(root)) as db:
            decision_rows = db.execute(
                "SELECT payload_json FROM runtime_events WHERE event_type IN "
                "('reference_setup_decision','reference_recovered_decision') "
                "ORDER BY monotonic_sequence DESC LIMIT 27").fetchall()
        for raw, in decision_rows:
            payload = _event_payload(raw)
            result["recent_decisions"].append({key: payload.get(key) for key in (
                "candidate_id", "candidate_version", "component", "symbol", "signal", "reason",
                "signal_time", "decision_available_at", "recovery_mode", "hypothetical_signal")})
        persisted, open_status = state.get("reconciliation_status"), state.get("open_status")
        state_required = persisted == "RECONCILIATION_REQUIRED" or open_status in {"INVALID_STATE", "STATE_CONFLICT"}
        pause_required = open_status == "OPEN_AT_PAUSE"
        recovery_required = result.get("recovery_status") in {"RECOVERY_ACTIVE", "BLOCKED"}
        result["reconciliation"] = {"status": "RECONCILIATION_REQUIRED" if state_required or pause_required or recovery_required else "CLEAR",
            "open_lifecycle_count": result["open_lifecycle_count"], "pending_lifecycle_count": result["pending_lifecycle_count"],
            "recovery_reconciliation_required": recovery_required, "state_reconciliation_required": state_required,
            "pause_reconciliation_required": pause_required, "reason": persisted or open_status}
    except (sqlite3.Error, OSError, ValueError, TypeError):
        result["ledger_status"] = "UNAVAILABLE"
        result.update(lifecycles=None, trades=None, portfolio=None, pauses=None)
        result["reconciliation"] = {"status": "UNKNOWN", "reason": "LEDGER_UNAVAILABLE"}
    result["source_health_matrix"] = _source_health(root, result["collector"])
    result["decision_matrix"] = _decision_payload(root)["matrix"]
    result["telegram_delivery"] = _notification_payload(root, 50)
    result["runtime"] = {key: result.get(key) for key in ("release_id", "deployment_id", "manifest_sha256", "release_manifest_sha256", "live_execution_state",
        "candidate_versions", "bundle_hashes", "updated_at", "last_restart_at", "inference_p95_seconds",
        "peak_rss_mib", "available_memory_mib", "swap_used_mib", "disk_free_gib", "live_execution_enabled", "notifier",
        "wake_transport")}
    return result


PAGE = r'''<!doctype html><html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TradeBOTU · Shadow console</title><style>
:root{color-scheme:dark;--bg:#0a0f17;--panel:#111a27;--panel2:#172234;--line:#2a3950;--text:#eef4fb;--muted:#91a1b5;--good:#4de0a5;--warn:#f4c46b;--bad:#ff7885;--blue:#91adff}*{box-sizing:border-box}body{margin:0;background:radial-gradient(900px 420px at 80% -10%,#213653 0,transparent 68%),var(--bg);color:var(--text);font:14px/1.45 Inter,ui-sans-serif,system-ui,sans-serif}.shell{max-width:1500px;margin:auto;padding:24px 28px 48px}.top{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--line);padding-bottom:18px;margin-bottom:20px}.brand{display:flex;gap:11px;align-items:center}.logo{width:38px;height:38px;display:grid;place-items:center;border-radius:11px;background:linear-gradient(140deg,#7c86ff,#40dba4);color:#07101c;font-weight:900}.brand b{display:block;font-size:17px}.brand small{color:var(--muted)}.meta{display:flex;gap:10px;align-items:center;color:var(--muted);font-size:12px}.badge{border:1px solid var(--line);border-radius:999px;padding:5px 10px;font-size:11px;font-weight:800;letter-spacing:.06em}.good{color:var(--good);border-color:#21654e;background:#0e241d}.warn{color:var(--warn);border-color:#70582c;background:#291f11}.bad{color:var(--bad);border-color:#71343e;background:#2d171d}.hero{display:flex;justify-content:space-between;gap:20px;align-items:flex-end;border:1px solid var(--line);border-radius:17px;padding:24px;background:linear-gradient(120deg,#17263a,#111a27 70%);margin-bottom:16px}.eyebrow{font-size:11px;letter-spacing:.14em;color:var(--blue);font-weight:800}.hero h1{font-size:30px;letter-spacing:-.05em;margin:6px 0}.hero p{color:var(--muted);margin:0}.hero-side{text-align:right}.hero-side strong{display:block;font-size:23px}.hero-side small{color:var(--muted)}.grid{display:grid;gap:14px}.metrics{grid-template-columns:repeat(7,minmax(0,1fr));margin-bottom:16px}.metric,.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px}.metric{padding:14px 15px}.metric label{display:block;color:var(--muted);font-size:10px;text-transform:uppercase;letter-spacing:.1em}.metric strong{display:block;font-size:21px;margin-top:6px}.metric span{display:block;color:var(--muted);font-size:11px}.panel{padding:17px;margin-bottom:14px}.panel-head{display:flex;justify-content:space-between;gap:12px;align-items:flex-start;margin-bottom:13px}.panel h2{font-size:15px;margin:0}.sub{font-size:11px;color:var(--muted);margin-top:3px}.table-wrap{overflow:auto}.table{width:100%;border-collapse:collapse;font-size:12px}.table th,.table td{padding:9px 8px;text-align:left;border-bottom:1px solid #223047;vertical-align:top}.table th{color:var(--muted);font-weight:600;white-space:nowrap}.table a{color:var(--blue);text-decoration:none}.empty{border:1px dashed var(--line);border-radius:9px;padding:15px;color:var(--muted)}.two{grid-template-columns:1fr 1fr}.matrix td,.matrix th{text-align:center}.matrix th:first-child,.matrix td:first-child{text-align:left;white-space:nowrap}.cell{min-width:130px;text-align:left}.cell b{display:block}.cell small{display:block;color:var(--muted);margin-top:2px}.event{display:grid;grid-template-columns:150px 190px 1fr;gap:10px;padding:9px 0;border-bottom:1px solid #223047}.event small{color:var(--muted)}.timeline{max-height:360px;overflow:auto}.runtime-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}.runtime-item{background:var(--panel2);border:1px solid #26364b;border-radius:9px;padding:10px}.runtime-item label{display:block;color:var(--muted);font-size:10px}.runtime-item span{display:block;margin-top:3px;overflow:hidden;text-overflow:ellipsis}.mono{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:11px}.foot{color:var(--muted);font-size:11px;text-align:right}@media(max-width:1100px){.metrics{grid-template-columns:repeat(4,minmax(0,1fr))}.two{grid-template-columns:1fr}}@media(max-width:650px){.shell{padding:16px 12px 30px}.hero{display:block}.hero-side{text-align:left;margin-top:15px}.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.runtime-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.event{grid-template-columns:1fr;gap:2px}}
</style></head><body><main class="shell"><header class="top"><div class="brand"><div class="logo">TB</div><div><b>TradeBOTU</b><small>shadow operasyon konsolu · salt-okunur</small></div></div><div class="meta"><span id="updated">Updated —</span><span id="connection" class="badge">CONNECTING</span></div></header><section class="hero"><div><div class="eyebrow">03 FROZEN REFERENCES / PAPER OBSERVATION</div><h1>Shadow operasyon konsolu</h1><p>Gerçek emir yok · sabit 100 USDT referans · SQLite lifecycle ve event kayıtları tek kaynaktır.</p></div><div class="hero-side"><strong id="observation">UNKNOWN</strong><small id="entry">Entry gate —</small><br><small id="reconciliation">Reconciliation —</small></div></section><section class="grid metrics"><div class="metric"><label>Açık</label><strong id="open">—</strong><span>paper lifecycle</span></div><div class="metric"><label>Pending</label><strong id="pending">—</strong><span>planlanan giriş</span></div><div class="metric"><label>Kapalı</label><strong id="closed">—</strong><span>ledger</span></div><div class="metric"><label>Realized PnL</label><strong id="realized">—</strong><span>maliyet sonrası bilinen</span></div><div class="metric"><label>Unrealized PnL</label><strong id="unrealized">—</strong><span>mark belirsiz olabilir</span></div><div class="metric"><label>RAM</label><strong id="memory">—</strong><span>peak RSS</span></div><div class="metric"><label>Disk</label><strong id="disk">—</strong><span>boş alan</span></div></section><section class="panel"><div class="panel-head"><div><h2>Açık ve bekleyen işlemler</h2><div class="sub">Mark, PnL, MAE/MFE, horizon ve native Binance Futures bağlantısı</div></div><span id="costs" class="badge">COST —</span></div><div id="trades" class="table-wrap"><div class="empty">Yükleniyor…</div></div></section><section class="panel"><div class="panel-head"><div><h2>3 × 3 karar matrisi</h2><div class="sub">Eksik hücreler UNKNOWN/NO_EVIDENCE olarak kalır; sıfır sinyal varsayılmaz.</div></div></div><div id="decisions" class="table-wrap"><div class="empty">Yükleniyor…</div></div></section><section class="panel"><div class="panel-head"><div><h2>Kaynak sağlığı</h2><div class="sub">Coin, event zamanı, receipt zamanı, freshness ve boundary</div></div></div><div id="sources" class="table-wrap"><div class="empty">Yükleniyor…</div></div></section><section class="grid two"><section class="panel"><div class="panel-head"><div><h2>Event timeline</h2><div class="sub">Karar, entry/exit, recovery ve sağlık olayları</div></div></div><div id="events" class="timeline"><div class="empty">Yükleniyor…</div></div></section><section class="panel"><div class="panel-head"><div><h2>Telegram teslimi</h2><div class="sub">Token ve mesaj gövdesi gösterilmez</div></div></div><div id="notifications"><div class="empty">Yükleniyor…</div></div></section></section><section class="panel"><div class="panel-head"><div><h2>Release / runtime</h2><div class="sub">Bundle kimliği, heartbeat ve kaynak ölçümleri</div></div><span class="badge good">LIVE FALSE</span></div><div id="runtime" class="runtime-grid"></div></section><div class="foot" id="refresh">Auto-refresh 10s · read-only</div></main><script>
const $=id=>document.getElementById(id),esc=v=>String(v??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])),fmt=v=>v?new Date(v).toLocaleString():'—',pretty=v=>String(v??'—').replaceAll('_',' '),tone=v=>{const s=String(v||'').toUpperCase();return s.includes('BLOCK')||s.includes('STALE')||s.includes('ERROR')||s.includes('UNKNOWN')?'bad':s.includes('WAIT')||s.includes('PENDING')||s.includes('RECOVER')||s.includes('NO_EVIDENCE')?'warn':'good'};function badge(v){return '<span class="badge '+tone(v)+'">'+esc(pretty(v))+'</span>'}function val(v){return v===null||v===undefined?'—':esc(v)}
 function renderTrades(data){const all=[...(data.open||[]),...(data.pending||[])];$('open').textContent=(data.open||[]).length;$('pending').textContent=(data.pending||[]).length;$('closed').textContent=(data.closed||[]).length;const tracked=[...(data.open||[]),...(data.pending||[]),...(data.closed||[])];const incomplete=tracked.filter(x=>x.cost_status==='COST_INCOMPLETE'||String(x.valuation_status||'').includes('COSTS_NOT_RECONCILED')).length;const unknown=tracked.filter(x=>x.status!=='PENDING'&&!x.cost_status&&!(String(x.valuation_status||'').includes('COSTS_NOT_RECONCILED'))).length;$('costs').textContent=tracked.length?(incomplete?'COST INCOMPLETE '+incomplete:unknown?'COST UNKNOWN '+unknown:'COST COMPLETE'):'COST —';if(!all.length){$('trades').innerHTML='<div class="empty">Açık veya pending lifecycle yok.</div>';return}$('trades').innerHTML='<table class="table"><thead><tr><th>Durum</th><th>Strateji / coin</th><th>Signal → giriş</th><th>Entry</th><th>Mark / uPnL</th><th>MAE/MFE</th><th>Çıkış planı</th><th>Chart</th></tr></thead><tbody>'+all.map(t=>'<tr><td>'+badge(t.status)+'</td><td><b>'+esc(t.candidate_id)+'</b><br><small>'+esc(t.symbol)+' '+esc(t.side)+'</small></td><td>'+fmt(t.signal_time)+'<br>'+fmt(t.entry_time||t.planned_entry_time)+'</td><td>'+val(t.entry_price)+'<br><small>'+esc(t.fill_quality||'UNKNOWN')+'</small></td><td>'+val(t.mark_price)+' / '+val(t.unrealized_gross_pnl_usdt)+'<br><small>'+esc(t.valuation_status||'UNKNOWN')+'</small></td><td>'+val(t.mae_pct)+' / '+val(t.mfe_pct)+'</td><td>'+fmt(t.planned_exit_time)+'<br><small>'+esc(t.deferred_exit_reason||'—')+'</small></td><td>'+(t.native_url?'<a href="'+esc(t.native_url)+'" target="_blank" rel="noopener">Binance ↗</a>':'—')+'</td></tr>').join('')+'</tbody></table>'}
function renderMatrix(data){const map={};(data.matrix||[]).forEach(x=>map[x.candidate_id+'|'+x.symbol]=x);$('decisions').innerHTML='<table class="table matrix"><thead><tr><th>Strateji</th>'+data.symbols.map(s=>'<th>'+s+'</th>').join('')+'</tr></thead><tbody>'+data.candidates.map(c=>'<tr><th>'+esc(c)+'</th>'+data.symbols.map(s=>{const x=map[c+'|'+s]||{};return '<td><div class="cell">'+badge(x.status||'NO_EVIDENCE')+'<b>'+esc(x.signal==null?'—':x.signal?'SIGNAL':'NO SIGNAL')+'</b><small>'+esc(x.reason||'NO_EVIDENCE')+'</small><small>'+esc(fmt(x.decision_available_at))+'</small></div></td>'}).join('')+'</tr>').join('')+'</tbody></table>'}
function renderSources(rows){$('sources').innerHTML=rows.length?'<table class="table"><thead><tr><th>Kaynak</th><th>Coin</th><th>Status</th><th>Event</th><th>Receipt</th><th>Age</th><th>Boundary / neden</th></tr></thead><tbody>'+rows.map(x=>'<tr><td>'+esc(x.source)+'</td><td>'+esc(x.symbol||'GLOBAL')+'</td><td>'+badge(x.status)+'</td><td>'+fmt(x.event_time)+'</td><td>'+fmt(x.receipt_time)+'</td><td>'+val(x.age_seconds==null?null:Number(x.age_seconds).toFixed(1)+'s')+'</td><td>'+esc(x.boundary_present==null?(x.reason||'—'):x.boundary_present?'present':'missing')+'</td></tr>').join('')+'</tbody></table>':'<div class="empty">NO_EVIDENCE</div>'}
function renderEvents(data){const events=data.events||[];$('events').innerHTML=events.length?events.slice(0,100).map(e=>'<div class="event"><small>'+fmt(e.event_time)+'</small><b>'+esc(e.event_type)+'</b><span>'+esc((e.payload||{}).candidate_id||'')+' '+esc((e.payload||{}).symbol||'')+' · '+esc((e.payload||{}).reason||e.lifecycle_key||'')+'</span></div>').join(''):'<div class="empty">Event yok.</div>'}
function renderNotifications(data){const c=data.counts||{};$('notifications').innerHTML='<div class="runtime-grid"><div class="runtime-item"><label>Pending</label><span>'+val(c.PENDING||0)+'</span></div><div class="runtime-item"><label>Delivered</label><span>'+val(c.DELIVERED||0)+'</span></div><div class="runtime-item"><label>Failed/unknown</label><span>'+val((c.FAILED||0)+(c.UNKNOWN||0))+'</span></div><div class="runtime-item"><label>Last delivery</label><span>'+fmt(data.last_delivery&&data.last_delivery.updated)+'</span></div></div>'}
function renderRuntime(data){const r=data.runtime||{},w=r.wake_transport||{},t=w.telemetry||{};const items={release:r.release_id||'—',deployment:r.deployment_id||'—',manifest:r.manifest_sha256||'—',heartbeat:(data.worker||{}).heartbeat_status||'—',notifier:r.notifier&&r.notifier.heartbeat_status||'—',wake_status:w.status||'—',wake_error:w.error||'—',wake_sent:t.sent==null?'—':t.sent,wake_received:t.received==null?'—':t.received,wake_processed:t.processed==null?'—':t.processed,wake_dropped:t.dropped==null?'—':t.dropped,inference_p95:r.inference_p95_seconds==null?'—':r.inference_p95_seconds+'s',peak_rss:r.peak_rss_mib==null?'—':r.peak_rss_mib+' MiB',available_memory:r.available_memory_mib==null?'—':r.available_memory_mib+' MiB',swap:r.swap_used_mib==null?'—':r.swap_used_mib+' MiB'};$('runtime').innerHTML=Object.entries(items).map(([k,v])=>'<div class="runtime-item"><label>'+esc(k)+'</label><span class="mono">'+esc(v)+'</span></div>').join('')}
async function update(){try{const [s,t,d,e,n]=await Promise.all(['/api/status','/api/trades','/api/decisions','/api/events?limit=100','/api/notifications?limit=50'].map(u=>fetch(u,{cache:'no-store'}).then(r=>{if(!r.ok)throw Error(u);return r.json()})));$('connection').textContent='CONNECTED';$('connection').className='badge good';$('updated').textContent='Updated '+(s.updated_at?fmt(s.updated_at):'—');$('observation').textContent=pretty(s.observation_status);$('entry').innerHTML='Entry '+badge((s.entry_gate||{}).allow_new_entries?'READY':'BLOCKED');$('reconciliation').innerHTML='Reconciliation '+badge((s.reconciliation||{}).status);$('realized').textContent=s.portfolio&&s.portfolio.known_net_pnl_usdt!=null?s.portfolio.known_net_pnl_usdt:'—';$('unrealized').textContent=s.portfolio&&s.portfolio.unrealized_gross_pnl_usdt!=null?s.portfolio.unrealized_gross_pnl_usdt:'—';$('memory').textContent=s.peak_rss_mib==null?'—':Number(s.peak_rss_mib).toFixed(0)+' MiB';$('disk').textContent=s.disk_free_gib==null?'—':Number(s.disk_free_gib).toFixed(1)+' GiB';renderTrades(t);renderMatrix(d);renderSources(s.source_health_matrix||[]);renderEvents(e);renderNotifications(n);renderRuntime(s);$('refresh').textContent='Auto-refresh 10s · '+new Date().toLocaleTimeString()}catch(err){$('connection').textContent='UNAVAILABLE';$('connection').className='badge bad';$('observation').textContent='UNAVAILABLE';$('refresh').textContent='Retrying…'}}update();setInterval(update,10000);
</script></body></html>'''


# Keep the visible live-execution badge bound to the same read-only status
# endpoint as the API.  The policy default is disabled, but an identity
# mismatch must never be presented as a reassuring static "false" label.
PAGE = PAGE.replace('<span class="badge good">LIVE FALSE</span>',
                    '<span id="liveFlag" class="badge good">LIVE —</span>')
PAGE = PAGE.replace('</script></body></html>',
                    '''</script><script>
(async function(){
  async function syncLiveFlag(){
    const node=document.getElementById('liveFlag');
    if(!node)return;
    try{
      const status=await fetch('/api/status',{cache:'no-store'}).then(r=>{if(!r.ok)throw Error('status');return r.json()});
      const safe=status.live_execution_enabled===false && status.live_execution_state==='DISABLED';
      node.textContent=safe?'LIVE DISABLED':'LIVE UNKNOWN';
      node.className='badge '+(safe?'good':'bad');
    }catch(_){node.textContent='LIVE UNKNOWN';node.className='badge bad'}
  }
  syncLiveFlag();setInterval(syncLiveFlag,10000);
})();
</script></body></html>''')


def make_server(directory, port):
    directory = Path(directory)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlsplit(self.path)
            path = parsed.path
            routes = {"/", "/status", "/api/status", "/api/trades", "/api/decisions", "/api/events", "/api/notifications"}
            if path not in routes:
                self.send_error(404)
                return
            try:
                if path == "/":
                    content_type, data = "text/html; charset=utf-8", PAGE.encode()
                elif path in {"/status", "/api/status"}:
                    content_type, data = "application/json", json.dumps(snapshot(directory), allow_nan=False, default=str).encode()
                elif path == "/api/trades":
                    content_type, data = "application/json", json.dumps(_trade_payload(directory), allow_nan=False, default=str).encode()
                elif path == "/api/decisions":
                    content_type, data = "application/json", json.dumps(_decision_payload(directory), allow_nan=False, default=str).encode()
                elif path == "/api/events":
                    query = parse_qs(parsed.query)
                    limit = int((query.get("limit") or [100])[0])
                    content_type, data = "application/json", json.dumps(_events_payload(directory, limit), allow_nan=False, default=str).encode()
                else:
                    query = parse_qs(parsed.query)
                    limit = int((query.get("limit") or [50])[0])
                    content_type, data = "application/json", json.dumps(_notification_payload(directory, limit), allow_nan=False, default=str).encode()
            except (sqlite3.Error, OSError, TypeError, ValueError):
                self.send_error(503, "dashboard data unavailable")
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self';")
            self.end_headers()
            self.wfile.write(data)
        def log_message(self, *args):
            pass
    return ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-dir", required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    make_server(args.state_dir, args.port).serve_forever()
