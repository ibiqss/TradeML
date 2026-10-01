# -*- coding: utf-8 -*-
"""Read-only inventory of existing 730-day TRANSITION LONG reports.

This intentionally does not run a search or create candidates.  It walks the
research report JSONs and records the highest full-sample result plus the
strongest rows that have 80+ trades and positive holdout/recent/stress where
those fields are present.  It exists to prevent spending time on tiny,
non-comparable probes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parents[1]


def _metric(d: dict[str, Any], *names: str) -> float | None:
    for name in names:
        value = d.get(name)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def _trades(d: dict[str, Any]) -> int | None:
    value = _metric(d, "trades", "trade_count", "count", "n")
    return int(value) if value is not None else None


def _walk(obj: Any, path: str = "") -> Iterator[tuple[str, dict[str, Any]]]:
    if isinstance(obj, dict):
        full = obj.get("full")
        if isinstance(full, dict) and _metric(full, "net_bps", "net_return_bps", "gross_return_bps") is not None:
            yield path, obj
        for key, value in obj.items():
            yield from _walk(value, f"{path}.{key}" if path else str(key))
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            yield from _walk(value, f"{path}[{index}]")


def _row(report: str, path: str, item: dict[str, Any]) -> dict[str, Any]:
    full = item.get("full", {})
    hold = item.get("holdout", {})
    recent = item.get("recent_120d", {})
    stress = item.get("stress", {})
    return {
        "report": report,
        "path": path,
        "family": item.get("family") or item.get("mechanism") or item.get("mine"),
        "params": item.get("params"),
        "horizon_bars": item.get("horizon_bars"),
        "entry_window_bars": item.get("entry_window_bars"),
        "delay_bars": item.get("delay_bars"),
        "trades": _trades(full),
        "net_bps": _metric(full, "net_bps", "net_return_bps", "gross_return_bps"),
        "pf": _metric(full, "pf"),
        "max_dd_bps": _metric(full, "max_dd_bps", "max_dd"),
        "holdout_bps": _metric(hold, "net_bps", "net_return_bps", "gross_return_bps"),
        "recent_120d_bps": _metric(recent, "net_bps", "net_return_bps", "gross_return_bps"),
        "stress_bps": _metric(stress, "net_bps", "net_return_bps", "gross_return_bps"),
    }


def run() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    files = sorted((ROOT / "analysis" / "reports").glob("*transition*730d*.json"))
    for file in files:
        try:
            payload = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        # The directory also contains TRANSITION SHORT reports whose filenames
        # include the word ``transition``.  They are deliberately excluded;
        # this inventory is only for the missing LONG sleeve.
        if isinstance(payload, dict):
            side = str(payload.get("side") or payload.get("side_scope") or payload.get("side_scope_label") or "").upper()
            report_name = str(payload.get("report") or "").upper()
            if "SHORT" in side or "SHORT" in report_name:
                continue
        report = file.name
        for path, item in _walk(payload):
            row = _row(report, path, item)
            if row["trades"] is not None:
                rows.append(row)
    def key(row: dict[str, Any]) -> float:
        return float(row["net_bps"] or -1e18)
    eligible = [
        row for row in rows
        if (row["trades"] or 0) >= 80
        and (row["holdout_bps"] or 0.0) > 0.0
        and (row["recent_120d_bps"] or 0.0) > 0.0
        and (row["stress_bps"] or 0.0) > 0.0
    ]
    return {
        "schema_version": "transition_long_730d_inventory_v1",
        "research_only": True,
        "files_scanned": [file.name for file in files],
        "observations": len(rows),
        "highest_full": sorted(rows, key=key, reverse=True)[:50],
        "best_80_trade_positive_holdout_recent_stress": sorted(eligible, key=key, reverse=True)[:50],
        "eligible_count": len(eligible),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/transition_long_730d_inventory_20260902.json")
    args = parser.parse_args()
    report = run()
    target = ROOT / args.save
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {target} observations={report['observations']} eligible={report['eligible_count']}")
    print("TOP FULL")
    for row in report["highest_full"][:20]:
        print(row["report"], row["family"], "n", row["trades"], "net", round(row["net_bps"] or 0, 1), "hold", round(row["holdout_bps"] or 0, 1), "recent", round(row["recent_120d_bps"] or 0, 1))
    print("TOP 80+ WITH POSITIVE HOLDOUT/RECENT/STRESS")
    for row in report["best_80_trade_positive_holdout_recent_stress"][:20]:
        print(row["report"], row["family"], "n", row["trades"], "net", round(row["net_bps"] or 0, 1), "hold", round(row["holdout_bps"] or 0, 1), "recent", round(row["recent_120d_bps"] or 0, 1), "stress", round(row["stress_bps"] or 0, 1))


if __name__ == "__main__":
    main()
