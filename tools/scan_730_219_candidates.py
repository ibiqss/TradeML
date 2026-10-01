"""Diagnostic scan of existing research artifacts.

This script never promotes, mutates, or rewrites a candidate.  It is deliberately
read-only: it helps select which immutable legacy reports are worth re-running
under the registered research protocol.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


NET_KEYS = ("net_return_bps", "net_bps", "net")
COUNT_KEYS = ("trade_count", "trades", "accepted_trade_count", "n")


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def walk_metrics(node: Any, path: str = "") -> Iterable[tuple[str, dict[str, Any]]]:
    if isinstance(node, dict):
        if any(_num(node.get(k)) is not None for k in NET_KEYS):
            yield path or "$", node
        for key, value in node.items():
            yield from walk_metrics(value, f"{path}.{key}" if path else key)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from walk_metrics(value, f"{path}[{index}]")


def metric_value(record: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = _num(record.get(key))
        if value is not None:
            return value
    return None


def report_name(data: dict[str, Any], path: Path) -> str:
    for key in ("candidate_id", "strategy_id", "report", "name", "catalog_id"):
        value = data.get(key)
        if isinstance(value, str) and value:
            return value
    return path.stem


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", action="append", default=["analysis/reports"])
    parser.add_argument("--min-full", type=float, default=50_000.0)
    parser.add_argument("--min-eval", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()

    rows: list[tuple[float, float, str, str, float | None, float | None]] = []
    seen: set[Path] = set()
    for root_name in args.root:
        root = Path(root_name)
        if not root.exists():
            continue
        for path in root.rglob("*.json"):
            if path in seen or path.stat().st_size > 100_000_000:
                continue
            seen.add(path)
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            full: tuple[str, float, float | None] | None = None
            evaluation: tuple[str, float, float | None] | None = None
            for location, record in walk_metrics(data):
                value = metric_value(record, NET_KEYS)
                if value is None:
                    continue
                count = metric_value(record, COUNT_KEYS)
                lowered = location.lower()
                if any(token in lowered for token in ("full", "overall", "summary")):
                    if full is None or value > full[1]:
                        full = (location, value, count)
                if any(token in lowered for token in ("eval", "evaluation", "recent", "lockbox", "holdout")):
                    if evaluation is None or value > evaluation[1]:
                        evaluation = (location, value, count)
            if full is None or full[1] < args.min_full:
                continue
            eval_value = evaluation[1] if evaluation else float("nan")
            if evaluation and evaluation[1] < args.min_eval:
                continue
            rows.append(
                (
                    full[1],
                    eval_value,
                    report_name(data, path),
                    path.as_posix(),
                    full[2],
                    evaluation[2] if evaluation else None,
                )
            )

    rows.sort(key=lambda row: (row[1] if row[1] == row[1] else -float("inf"), row[0]), reverse=True)
    print("full_bps\teval_bps\tfull_n\teval_n\tname\tpath")
    for full, evaluation, name, path, full_n, eval_n in rows[: args.limit]:
        eval_text = "NA" if evaluation != evaluation else f"{evaluation:.2f}"
        print(f"{full:.2f}\t{eval_text}\t{full_n if full_n is not None else 'NA'}\t{eval_n if eval_n is not None else 'NA'}\t{name}\t{path}")
    print(f"scanned={len(seen)} qualifying={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
