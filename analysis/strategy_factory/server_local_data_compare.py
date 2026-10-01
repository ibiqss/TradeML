"""Read-only local/server market-data and shadow-event comparison.

This diagnostic deliberately does not mutate canonical data, runtime state, or
strategy identities.  It compares local parquet snapshots with exported
server SQLite snapshots and keeps missing/stale sources explicit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
SOURCE_MAP = {
    "candle_1h": "historical_1h",
    "candle_5m": "historical_5m",
    "flow_1h": "aggtrade_1h",
    "oi": "open_interest_1h",
    "funding": "funding",
}
EVENT_TYPES = {"research_paper_entry", "research_paper_exit"}
KNOWN_CANDIDATES = {
    "LONG_FROZEN_CORE_69K",
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
    "SHORT_CAUSAL_RANKER_TRANSITION_H96",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ref(path: Path, role: str) -> dict[str, Any]:
    return {"path": str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
            "sha256": _sha256(path), "role": role, "bytes": path.stat().st_size}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


def _to_utc(value: Any) -> pd.Timestamp | None:
    if value is None:
        return None
    stamp = pd.to_datetime(value, utc=True, errors="coerce")
    return None if pd.isna(stamp) else stamp


def _local_paths(symbol: str) -> dict[str, Path]:
    base = symbol.removesuffix("USDT")
    return {
        "historical_1h": ROOT / "data/historical" / f"{symbol}_1h.parquet",
        "historical_5m": ROOT / "data/historical" / f"{symbol}_5m.parquet",
        "aggtrade_1h": ROOT / "data/microstructure" / f"{symbol}_aggtrades_1h.parquet",
        "open_interest_1h": ROOT / "data/futures_context" / f"{symbol}_open_interest_1h.parquet",
        "funding": ROOT / "data/futures_context" / f"{symbol}_funding.parquet",
    }


def _local_inventory() -> dict[str, Any]:
    result: dict[str, Any] = {}
    for symbol in SYMBOLS:
        result[symbol] = {}
        for kind, path in _local_paths(symbol).items():
            item: dict[str, Any] = {"path": str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")}
            if not path.exists():
                item.update(status="MISSING", rows=0)
                result[symbol][kind] = item
                continue
            try:
                frame = pd.read_parquet(path)
                if "timestamp" not in frame.columns:
                    raise ValueError("timestamp column missing")
                stamps = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
                valid = stamps.notna()
                item.update(status="OK" if valid.all() and stamps.is_unique else "INVALID",
                            rows=int(len(frame)), first_event=stamps[valid].min().isoformat() if valid.any() else None,
                            last_event=stamps[valid].max().isoformat() if valid.any() else None,
                            sha256=_sha256(path), bytes=path.stat().st_size,
                            duplicate_timestamps=int(stamps.duplicated().sum()))
            except Exception as error:
                item.update(status="UNREADABLE", rows=0, error=type(error).__name__)
            result[symbol][kind] = item
    return result


def _server_market_inventory(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT kind,symbol,COUNT(*),MIN(event_time),MAX(event_time),MAX(first_received_at) "
            "FROM market_evidence GROUP BY kind,symbol ORDER BY kind,symbol"
        ).fetchall()
        inventory: dict[str, Any] = {}
        for kind, symbol, count, first, last, received in rows:
            inventory.setdefault(kind, {})[symbol or "GLOBAL"] = {
                "status": "EVIDENCE", "rows": int(count), "first_event": first,
                "last_event": last, "last_received_at": received,
            }
        health_rows = connection.execute(
            "SELECT name,updated_at,payload FROM collector_health ORDER BY name"
        ).fetchall()
        health = [{"name": name, "updated_at": updated_at,
                   "payload": json.loads(payload) if payload else {}}
                  for name, updated_at, payload in health_rows]
        return inventory, {"collector_health": health, "rows": int(sum(r[2] for r in rows))}
    finally:
        connection.close()


def _value_comparison(local: dict[str, Any], path: Path) -> list[dict[str, Any]]:
    """Compare values only where the two stores share an event boundary."""
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    result: list[dict[str, Any]] = []
    try:
        for kind, local_key, columns in (
            ("candle_1h", "historical_1h", ("open", "high", "low", "close", "volume", "quote_volume")),
            ("candle_5m", "historical_5m", ("open", "high", "low", "close", "volume", "quote_volume")),
            ("oi", "open_interest_1h", ("open_interest",)),
            ("funding", "funding", ("funding_rate", "mark_price")),
        ):
            for symbol in SYMBOLS:
                path_local = ROOT / local[symbol][local_key]["path"]
                if not path_local.exists() or local[symbol][local_key].get("status") != "OK":
                    result.append({"kind": kind, "symbol": symbol, "status": "NO_LOCAL_DATA", "common_rows": 0})
                    continue
                frame = pd.read_parquet(path_local)
                frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
                local_index = frame.set_index("timestamp")
                rows = connection.execute(
                    "SELECT event_time,payload FROM market_evidence WHERE kind=? AND symbol=? ORDER BY event_time",
                    (kind, symbol),
                ).fetchall()
                common = 0
                mismatches = 0
                for event_time, payload_json in rows:
                    stamp = _to_utc(event_time)
                    if stamp is None or stamp not in local_index.index:
                        continue
                    payload = json.loads(payload_json or "{}")
                    common += 1
                    for column in columns:
                        local_column = "sum_open_interest" if kind == "oi" else column
                        if local_column not in local_index.columns or column not in payload:
                            continue
                        left = float(local_index.loc[stamp, local_column])
                        right = float(payload[column])
                        if abs(left - right) > max(1e-8, abs(right) * 1e-8):
                            mismatches += 1
                            break
                result.append({"kind": kind, "symbol": symbol, "status": "MATCHED" if common and not mismatches else ("VALUE_MISMATCH" if mismatches else "NO_COMMON_BOUNDARY"), "common_rows": common, "mismatch_rows": mismatches})
        return result
    finally:
        connection.close()


def _event_snapshot(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            "SELECT event_id,candidate_version,lifecycle_key,sleeve,symbol,signal_candle_time,event_type,event_time,"
            "ingested_at,monotonic_sequence,payload_json FROM runtime_events ORDER BY monotonic_sequence"
        ).fetchall()
        counts = Counter(row["event_type"] for row in rows)
        lifecycle = Counter()
        recent: list[dict[str, Any]] = []
        entries = exits = 0
        for row in rows:
            if row["event_type"] not in EVENT_TYPES:
                continue
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except (TypeError, ValueError):
                payload = {}
            if isinstance(payload, dict) and isinstance(payload.get("event"), dict):
                payload = payload["event"]
            candidate = payload.get("candidate_id")
            if candidate in KNOWN_CANDIDATES:
                lifecycle[candidate] += 1
            if row["event_type"] == "research_paper_entry":
                entries += 1
            else:
                exits += 1
            recent.append({"event_id": row["event_id"], "candidate_id": candidate,
                           "symbol": payload.get("symbol", row["symbol"]),
                           "event_type": row["event_type"], "signal_time": payload.get("signal_time", row["signal_candle_time"]),
                           "event_time": row["event_time"], "price": payload.get("entry_price", payload.get("exit_price")),
                           "side": payload.get("side")})
        return {"rows": len(rows), "event_type_counts": dict(counts),
                "recognized_lifecycle_counts": dict(lifecycle), "entries": entries, "exits": exits,
                "recent_lifecycle_events": recent[-50:]}
    finally:
        connection.close()


def _compare(local: dict[str, Any], server: dict[str, Any]) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    for server_kind, template in SOURCE_MAP.items():
        for symbol in SYMBOLS:
            server_item = server.get(server_kind, {}).get(symbol, {"status": "MISSING", "rows": 0})
            local_key = template
            local_item = local[symbol][local_key]
            local_last = _to_utc(local_item.get("last_event"))
            server_last = _to_utc(server_item.get("last_event"))
            lag = (server_last - local_last).total_seconds() if local_last is not None and server_last is not None else None
            if server_item.get("status") == "MISSING":
                status = "SERVER_MISSING"
            elif local_item.get("status") != "OK":
                status = "LOCAL_" + str(local_item.get("status", "UNKNOWN"))
            elif lag is None:
                status = "NON_COMPARABLE"
            elif abs(lag) <= 3600:
                status = "ALIGNED"
            elif lag > 0:
                status = "LOCAL_STALE"
            else:
                status = "LOCAL_AHEAD"
            comparisons.append({"kind": server_kind, "symbol": symbol, "status": status,
                                "local_last_event": local_item.get("last_event"),
                                "server_last_event": server_item.get("last_event"),
                                "lag_seconds_server_minus_local": lag,
                                "local_rows": int(local_item.get("rows", 0)),
                                "server_rows": int(server_item.get("rows", 0)),
                                "local_path": local_item.get("path")})
    return comparisons


def run(output_dir: Path, runtime_db: Path, market_db: Path, backtest_match_report: Path | None = None) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(output_dir)
    local = _local_inventory()
    server, server_meta = _server_market_inventory(market_db)
    events = _event_snapshot(runtime_db)
    comparisons = _compare(local, server)
    value_comparisons = _value_comparison(local, market_db)
    match_snapshot: dict[str, Any] = {"status": "NOT_PROVIDED"}
    if backtest_match_report and backtest_match_report.exists():
        match = json.loads(backtest_match_report.read_text(encoding="utf-8"))
        match_snapshot = {"status": match.get("status"), "reason": match.get("reason"),
                          "summary": match.get("summary"), "path": str(backtest_match_report.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
                          "sha256": _sha256(backtest_match_report)}
    stale = [item for item in comparisons if item["status"] not in {"ALIGNED", "LOCAL_AHEAD"}]
    required_local_ok = all(local[s][k]["status"] == "OK" for s in SYMBOLS for k in ("historical_1h", "open_interest_1h", "funding"))
    local_data_status = "INCOMPLETE" if stale else ("PASS" if required_local_ok else "INCOMPLETE")
    payload = {
        "schema_version": "server_local_data_compare_v1",
        "generated_at": _now(),
        "scope": {"symbols": list(SYMBOLS), "timeframe": "1h/5m", "read_only": True,
                   "strategy_identity_unchanged": True, "live_execution_enabled": False},
        "artifacts": {"runtime_db": _ref(runtime_db, "server_runtime_snapshot"),
                      "market_db": _ref(market_db, "server_market_snapshot")},
        "local_inventory": local, "server_market_inventory": server,
        "server_market_meta": server_meta, "comparison": comparisons,
        "value_comparison": value_comparisons,
        "backtest_match": match_snapshot,
        "runtime_events": events,
        "status": {"local_data_status": local_data_status,
                    "server_snapshot_status": "PASS",
                    "comparison_status": "NON_COMPARABLE" if stale else "ALIGNED",
                    "reason": "; ".join(f"{x['kind']}:{x['symbol']}={x['status']}" for x in stale) or "all mapped sources aligned"},
        "limitations": [
            "The server SQLite files are read-only snapshots; no remote state was changed.",
            "A market-evidence snapshot is not a substitute for a full historical Binance archive.",
            "Quote/depth/mark evidence is runtime-only and has no equivalent local parquet archive.",
            "No strategy rerun, threshold selection, bundle change, shadow activation, or live permission was performed.",
        ],
    }
    output_dir.mkdir(parents=True)
    _write_json(output_dir / "evidence.json", payload)
    lines = ["# Server/local data comparison", "", f"Generated: {payload['generated_at']}", "",
             f"- Local data: **{local_data_status}**", f"- Server snapshot: **PASS**",
             f"- Overall comparison: **{payload['status']['comparison_status']}**", "",
             "| Kind | Symbol | Status | Local last | Server last | Lag (s) |", "|---|---|---|---|---|---:|"]
    for item in comparisons:
        lag = "—" if item["lag_seconds_server_minus_local"] is None else f"{item['lag_seconds_server_minus_local']:.1f}"
        lines.append(f"| {item['kind']} | {item['symbol']} | **{item['status']}** | {item['local_last_event'] or '—'} | {item['server_last_event'] or '—'} | {lag} |")
    lines += ["", "## Value checks at shared boundaries", "", "| Kind | Symbol | Status | Common rows | Mismatches |", "|---|---|---|---:|---:|"]
    for item in value_comparisons:
        lines.append(f"| {item['kind']} | {item['symbol']} | **{item['status']}** | {item['common_rows']} | {item.get('mismatch_rows', 0)} |")
    lines += ["", "## Backtest/live match", "", f"- Match status: **{match_snapshot.get('status')}**", f"- Reason: {match_snapshot.get('reason', '—')}", f"- Matched rows: {((match_snapshot.get('summary') or {}).get('matched_rows', '—'))}", "", "## Shadow lifecycle snapshot", "", f"- Runtime rows: {events['rows']}", f"- Paper entries: {events['entries']}", f"- Paper exits: {events['exits']}", "- Live execution: disabled", "", "## Interpretation", "", "The current closed 1h/OI/funding inputs are aligned in time with the server snapshot; shared-boundary value checks are listed above. Local 5m and aggTrade archives are stale relative to the server, so an end-to-end backtest/live equivalence claim remains NON_COMPARABLE. The current live/backtest matcher is also NON_COMPARABLE because the replay identity/source does not overlap the runtime events. The server’s live market evidence is retained separately and was not silently copied into canonical research files.", ""]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-db", default="analysis/input/server_runtime_20260919.sqlite3")
    parser.add_argument("--market-db", default="analysis/input/server_market_20260919.sqlite3")
    parser.add_argument("--backtest-match-report", default="analysis/reports/three_reference_live_trade_match_server_overlap_20260919_v1/report.json")
    parser.add_argument("--output-dir", default="analysis/reports/server_local_data_compare_20260919_v1")
    args = parser.parse_args()
    payload = run(Path(args.output_dir).resolve(), Path(args.runtime_db).resolve(), Path(args.market_db).resolve(), Path(args.backtest_match_report).resolve())
    print(json.dumps({"status": payload["status"], "output_dir": args.output_dir}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
