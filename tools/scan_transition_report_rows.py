# -*- coding: utf-8 -*-
"""Research-only scanner for existing Transition report rows.

It does not run a backtest or combine mechanisms.  It only normalizes rows
already present in analysis/reports so promising standalone families can be
validated deliberately rather than selected from a single output file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator


def _walk(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk(item)


def _metric(value: Any, *keys: str) -> Any:
    if not isinstance(value, dict):
        return None
    for key in keys:
        if key in value:
            return value[key]
    return None


def _row_dict(row: dict[str, Any], source: str) -> dict[str, Any] | None:
    name = row.get("mechanism") or row.get("family") or row.get("candidate") or row.get("strategy")
    if not name:
        return None
    full = row.get("full") or row.get("pooled") or row.get("stats") or row.get("metrics")
    if not isinstance(full, dict):
        return None
    trades = _metric(full, "trades", "trade_count", "n")
    net = _metric(full, "net_bps", "net_return_bps", "net")
    if trades is None or net is None:
        return None
    hold = row.get("holdout") or row.get("oos") or row.get("validation") or {}
    recent = row.get("recent_120d") or row.get("recent") or {}
    stress = row.get("stress") or {}
    return {
        "source": source,
        "mechanism": str(name),
        "entry_window_bars": row.get("entry_window_bars") or row.get("window"),
        "horizon_bars": row.get("horizon_bars") or row.get("horizon"),
        "trades": int(trades),
        "net_bps": float(net),
        "pf": _metric(full, "pf", "profit_factor"),
        "max_dd_bps": _metric(full, "max_dd_bps", "max_drawdown_bps", "dd_bps"),
        "holdout_bps": _metric(hold, "net_bps", "net_return_bps", "net"),
        "recent_120d_bps": _metric(recent, "net_bps", "net_return_bps", "net"),
        "stress_bps": _metric(stress, "net_bps", "net_return_bps", "net"),
    }


def run(directory: str = "analysis/reports") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(directory).glob("transition*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for item in _walk(payload):
            row = _row_dict(item, path.name)
            if row is not None:
                rows.append(row)
    # Exact duplicate objects are common because reports expose top_* aliases.
    deduped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(row.get(field) for field in ("source", "mechanism", "entry_window_bars", "horizon_bars", "trades", "net_bps"))
        deduped[key] = row
    return sorted(deduped.values(), key=lambda item: float(item["net_bps"]), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", default="analysis/reports")
    parser.add_argument("--min-trades", type=int, default=80)
    parser.add_argument("--min-net", type=float, default=40000.0)
    parser.add_argument("--save", default="analysis/reports/transition_report_row_scan_20260902.json")
    args = parser.parse_args()
    rows = [row for row in run(args.directory) if row["trades"] >= args.min_trades and row["net_bps"] >= args.min_net]
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    Path(args.save).write_text(json.dumps({"research_only": True, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {args.save} rows={len(rows)}")
    for row in rows[:80]:
        print(row)


if __name__ == "__main__":
    main()
