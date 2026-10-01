# -*- coding: utf-8 -*-
"""Produce a compact runtime/order reconciliation report without placing orders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_trading.core.decision_ledger import build_parity_summary, load_trade_history


def main() -> int:
    parser = argparse.ArgumentParser(description="Reconcile TradeBOTU runtime audit files")
    parser.add_argument("--runtime-dir", default="logs/runtime")
    parser.add_argument("--save", default=None)
    args = parser.parse_args()

    runtime = Path(args.runtime_dir)
    if not runtime.is_absolute():
        runtime = ROOT / runtime
    ledger_path = runtime / "decision_ledger.jsonl"
    events = []
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    trades = load_trade_history(runtime / "trade_history.json")
    report = {
        "runtime_dir": str(runtime),
        "heartbeat": json.loads((runtime / "heartbeat.json").read_text(encoding="utf-8"))
        if (runtime / "heartbeat.json").exists()
        else None,
        "parity": build_parity_summary(events, trades),
        "order_attempts": sum(1 for e in events if e.get("event_type") == "order_submit_attempt"),
        "order_results": sum(1 for e in events if e.get("event_type") == "order_result"),
        "ambiguous_orders": sum(1 for e in events if e.get("event_type") == "order_ambiguous"),
        "safety_halts": sum(1 for e in events if e.get("event_type") == "live_safety_halt"),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.save:
        target = Path(args.save)
        if not target.is_absolute():
            target = ROOT / target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
