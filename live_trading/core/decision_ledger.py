# -*- coding: utf-8 -*-
"""Persistent runtime decision ledger for replay and graduation audits."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def _sanitize(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_sanitize(v) for v in value]
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    return str(value)


class DecisionLedger:
    """Append-only JSONL ledger of runtime decisions and outcomes."""

    def __init__(self, runtime_dir: Path):
        self.runtime_dir = Path(runtime_dir)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.runtime_dir / "decision_ledger.jsonl"

    def append(self, event_type: str, payload: dict[str, Any]) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            **_sanitize(payload),
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def load_recent(self, limit: int = 200) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with open(self.path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        rows = []
        for line in lines[-limit:]:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows

    def summarize(self, limit: int = 5000) -> dict[str, Any]:
        events = self.load_recent(limit=limit)
        summary: dict[str, Any] = {
            "events": len(events),
            "signals": 0,
            "entries": 0,
            "exits": 0,
            "blocks": 0,
            "shadow_divergences": 0,
            "decision_types": {},
        }
        for event in events:
            et = str(event.get("event_type", ""))
            summary["decision_types"][et] = (
                int(summary["decision_types"].get(et, 0)) + 1
            )
            if et == "signal_decision":
                summary["signals"] += 1
                shadow = event.get("shadow") or {}
                if isinstance(shadow, dict) and bool(shadow.get("diverged")):
                    summary["shadow_divergences"] += 1
                if str(event.get("decision_state", "")).startswith("block_"):
                    summary["blocks"] += 1
            elif et == "entry_blocked":
                summary["blocks"] += 1
            elif et.startswith("entry_"):
                summary["entries"] += 1
            elif et.startswith("exit_"):
                summary["exits"] += 1
        return summary


def load_trade_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f) or {}
        trades = payload.get("trades", [])
        return trades if isinstance(trades, list) else []
    except Exception:
        return []


def build_parity_summary(
    ledger_events: list[dict[str, Any]],
    trades: list[dict[str, Any]],
) -> dict[str, Any]:
    signal_events = [
        e for e in ledger_events if e.get("event_type") == "signal_decision"
    ]
    entry_events = [
        e for e in ledger_events if str(e.get("event_type", "")).startswith("entry_")
    ]
    exit_events = [
        e for e in ledger_events if str(e.get("event_type", "")).startswith("exit_")
    ]
    live_pnl = sum(float(t.get("pnl_pct", 0.0) or 0.0) for t in trades)
    entry_deltas = [
        float(e.get("entry_delta_bps", 0.0) or 0.0)
        for e in entry_events
        if e.get("event_type") == "entry_executed"
    ]
    exit_deltas = [
        float(e.get("exit_delta_bps", 0.0) or 0.0)
        for e in exit_events
        if e.get("event_type") == "exit_closed"
    ]
    return {
        "signal_events": len(signal_events),
        "entry_events": len(entry_events),
        "exit_events": len(exit_events),
        "live_trade_count": len(trades),
        "live_trade_pnl_pct": round(live_pnl, 2),
        "delta_samples": len(entry_deltas) + len(exit_deltas),
        "avg_entry_delta_bps": round(sum(entry_deltas) / len(entry_deltas), 4)
        if entry_deltas
        else 0.0,
        "avg_exit_delta_bps": round(sum(exit_deltas) / len(exit_deltas), 4)
        if exit_deltas
        else 0.0,
        "max_entry_delta_bps": round(max(entry_deltas, key=abs), 4)
        if entry_deltas
        else 0.0,
        "max_exit_delta_bps": round(max(exit_deltas, key=abs), 4)
        if exit_deltas
        else 0.0,
        "shadow_divergences": sum(
            1
            for e in signal_events
            if isinstance(e.get("shadow"), dict) and bool(e["shadow"].get("diverged"))
        ),
    }


def build_shadow_report(ledger_events: list[dict[str, Any]]) -> dict[str, Any]:
    signal_events = [
        e for e in ledger_events if e.get("event_type") == "signal_decision"
    ]
    with_shadow = [
        e
        for e in signal_events
        if isinstance(e.get("shadow"), dict) and e.get("shadow")
    ]
    divergences = [
        e for e in with_shadow if bool((e.get("shadow") or {}).get("diverged"))
    ]
    samples = len(with_shadow)
    divergence_rate = (len(divergences) / samples) if samples else 1.0
    avg_conf_gap = 0.0
    if samples:
        avg_conf_gap = (
            sum(
                float((e.get("shadow") or {}).get("confidence_gap", 0.0) or 0.0)
                for e in with_shadow
            )
            / samples
        )
    status = "PASS" if samples >= 30 and divergence_rate <= 0.35 else "WARN"
    return {
        "status": status,
        "samples": samples,
        "divergences": len(divergences),
        "divergence_rate": round(divergence_rate, 6),
        "avg_confidence_gap": round(avg_conf_gap, 6),
    }


def build_parity_report(
    ledger_events: list[dict[str, Any]], trades: list[dict[str, Any]]
) -> dict[str, Any]:
    parity = build_parity_summary(ledger_events, trades)
    signal_events = max(int(parity.get("signal_events", 0)), 1)
    block_rate = (
        sum(
            1
            for e in ledger_events
            if e.get("event_type") == "signal_decision"
            and str(e.get("decision_state", "")).startswith("block_")
        )
        / signal_events
    )
    status = (
        "PASS"
        if (
            (parity.get("entry_events", 0) >= 3 or parity.get("signal_events", 0) >= 40)
            and abs(float(parity.get("avg_entry_delta_bps", 0.0) or 0.0)) <= 25.0
            and abs(float(parity.get("avg_exit_delta_bps", 0.0) or 0.0)) <= 35.0
            and abs(float(parity.get("max_entry_delta_bps", 0.0) or 0.0)) <= 80.0
            and abs(float(parity.get("max_exit_delta_bps", 0.0) or 0.0)) <= 120.0
        )
        else "WARN"
    )
    return {
        **parity,
        "status": status,
        "block_rate": round(block_rate, 6),
    }


def summarize_runtime_artifacts(runtime_dir: Path, limit: int = 5000) -> dict[str, Any]:
    runtime = Path(runtime_dir)
    ledger = DecisionLedger(runtime)
    events = ledger.load_recent(limit=limit)
    trades = load_trade_history(runtime / "trade_history.json")
    return {
        "ledger": ledger.summarize(limit=limit),
        "parity": build_parity_report(events, trades),
        "shadow": build_shadow_report(events),
        "files": {
            "decision_ledger": str(ledger.path),
            "trade_history": str(runtime / "trade_history.json"),
        },
    }
