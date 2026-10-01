#!/usr/bin/env python3
"""Prune legacy neutral-candle replay frames while retaining material evidence.

The runtime must be stopped.  By default this command only reports what would
be removed.  ``--apply`` writes an audit manifest first, then deletes only JSON
files below the selected runtime's ``replay_snapshots`` directory that are not
referenced by an actionable signal/divergence/recovery event.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from live_trading.core.runtime_store import RuntimeStore


def _has_signal(value: Any) -> bool:
    if isinstance(value, dict):
        if str(value.get("signal") or "").upper() in {"LONG", "SHORT"}:
            return True
        return any(_has_signal(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_signal(item) for item in value)
    return False


def _material_event(event: dict[str, Any]) -> bool:
    event_type = str(event.get("event_type") or "")
    if event_type != "signal_decision":
        return True
    return bool(
        event.get("setup")
        or _has_signal(event.get("shadow_decision"))
        or _has_signal(event.get("shadow_decisions"))
        or bool((event.get("shadow") or {}).get("diverged"))
    )


def _snapshot_refs(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "replay_snapshot" and isinstance(item, str) and item:
                yield item
            else:
                yield from _snapshot_refs(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _snapshot_refs(item)


def _iter_jsonl_events(runtime_dir: Path) -> Iterable[dict[str, Any]]:
    paths = [runtime_dir / "decision_ledger.jsonl"]
    paths.extend(sorted((runtime_dir / "decision_ledger_archive").glob("*.jsonl")))
    for path in paths:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    payload = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if isinstance(payload, dict):
                    yield payload


def _iter_sqlite_events(runtime_dir: Path) -> Iterable[dict[str, Any]]:
    database = runtime_dir / "runtime.sqlite3"
    connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    try:
        for event_type, payload_json in connection.execute(
            "SELECT event_type,payload_json FROM runtime_events"
        ):
            try:
                payload = json.loads(payload_json or "{}")
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                payload.setdefault("event_type", event_type)
                yield payload
    finally:
        connection.close()


def _atomic_report(path: Path, payload: dict[str, Any]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def prune(runtime_dir: Path, *, apply: bool, keep_newest: int) -> dict[str, Any]:
    runtime_dir = runtime_dir.resolve()
    snapshot_root = (runtime_dir / "replay_snapshots").resolve()
    if not snapshot_root.is_dir():
        raise FileNotFoundError(snapshot_root)

    store = RuntimeStore(runtime_dir, runtime_id=runtime_dir.name)
    store.acquire_owner()
    try:
        references: set[str] = set()
        reference_names: set[str] = set()
        material_events = 0
        seen_events: set[str] = set()
        for event in (*_iter_jsonl_events(runtime_dir), *_iter_sqlite_events(runtime_dir)):
            event_id = str(event.get("event_id") or "")
            if event_id and event_id in seen_events:
                continue
            if event_id:
                seen_events.add(event_id)
            if not _material_event(event):
                continue
            material_events += 1
            for ref in _snapshot_refs(event):
                normalized = ref.replace("\\", "/").lstrip("./")
                references.add(normalized)
                reference_names.add(Path(normalized).name)

        files = sorted(
            snapshot_root.rglob("*.json"),
            key=lambda item: item.stat().st_mtime_ns,
        )
        newest = {item.resolve() for item in files[-max(0, int(keep_newest)) :]}
        retained: list[Path] = []
        removable: list[Path] = []
        for path in files:
            resolved = path.resolve()
            if snapshot_root not in resolved.parents:
                raise RuntimeError(f"snapshot escaped runtime root: {resolved}")
            relative_runtime = resolved.relative_to(runtime_dir).as_posix()
            if (
                resolved in newest
                or relative_runtime in references
                or resolved.name in reference_names
            ):
                retained.append(resolved)
            else:
                removable.append(resolved)

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        report_path = runtime_dir / f"replay_prune_report_{stamp}.json"
        report = {
            "schema_version": "replay-prune-v1",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "runtime_dir": str(runtime_dir),
            "apply": bool(apply),
            "material_events": material_events,
            "referenced_paths": len(references),
            "keep_newest": int(keep_newest),
            "files_before": len(files),
            "bytes_before": sum(item.stat().st_size for item in files),
            "files_retained": len(retained),
            "bytes_retained": sum(item.stat().st_size for item in retained),
            "files_prunable": len(removable),
            "bytes_prunable": sum(item.stat().st_size for item in removable),
            "removed": [],
        }
        _atomic_report(report_path, report)

        if apply:
            removed: list[str] = []
            for path in removable:
                path.unlink()
                removed.append(path.relative_to(runtime_dir).as_posix())
            report["removed"] = removed
            report["files_after"] = len(retained)
            report["bytes_after"] = sum(
                item.stat().st_size for item in retained if item.exists()
            )
            _atomic_report(report_path, report)
        report["report_path"] = str(report_path)
        return report
    finally:
        store.release_owner()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime_dir", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--keep-newest", type=int, default=24)
    args = parser.parse_args()
    report = prune(
        args.runtime_dir,
        apply=bool(args.apply),
        keep_newest=max(0, int(args.keep_newest)),
    )
    print(
        "PRUNE_OK "
        f"apply={report['apply']} before={report['files_before']} "
        f"retained={report['files_retained']} prunable={report['files_prunable']} "
        f"bytes_prunable={report['bytes_prunable']} report={report['report_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
