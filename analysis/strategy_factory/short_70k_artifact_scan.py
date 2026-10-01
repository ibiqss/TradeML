"""Scan existing SHORT reports for high full-sample rows and gate status.

Read-only diagnostic; it does not treat a filename or metadata flag as a
quality decision.  The canonical target audit remains authoritative.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any


def _walk(value: Any, path: str = ""):
    if isinstance(value, dict):
        if isinstance(value.get("pooled"), dict) and isinstance(value["pooled"].get("full"), dict):
            full = value["pooled"]["full"]
            if isinstance(full.get("net_return_bps"), (int, float)):
                yield path, value
        for key, child in value.items():
            yield from _walk(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk(child, f"{path}[{index}]")


def main() -> None:
    rows = []
    for path in sorted(Path("analysis/reports").glob("short_70k*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for node_path, node in _walk(doc):
            full = node["pooled"]["full"]
            if float(full.get("net_return_bps") or 0.0) < 50000.0:
                continue
            gates = node.get("gates") if isinstance(node.get("gates"), dict) else {}
            failures = [str(k) for k, v in gates.items() if isinstance(v, dict) and v.get("status") == "FAIL"]
            rows.append({"artifact": path.name, "node": node_path, "status": node.get("status"), "regime": (node.get("mechanism_research") or {}).get("regime") or (node.get("spec") or {}).get("regime_id"), "family": (node.get("mechanism_research") or {}).get("family"), "trades": full.get("trade_count"), "full_net_bps": full.get("net_return_bps"), "recent_net_bps": (node["pooled"].get("recent_120d") or {}).get("net_return_bps"), "holdout_net_bps": (node["pooled"].get("holdout") or {}).get("net_return_bps"), "failures": failures})
    rows.sort(key=lambda row: float(row.get("full_net_bps") or -1e18), reverse=True)
    for row in rows[:50]:
        print(f"{row['artifact']} | {row['regime']} | {row['family']} | n={row['trades']} full={float(row['full_net_bps']):.1f} recent={row['recent_net_bps']} hold={row['holdout_net_bps']} status={row['status']} fail={','.join(row['failures'])}")


if __name__ == "__main__":
    main()
