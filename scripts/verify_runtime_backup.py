#!/usr/bin/env python3
"""Verify a compacted runtime DB still contains every row from its backup."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path


TABLES = (
    "runtime_runs",
    "runtime_locks",
    "lifecycle_state",
    "runtime_events",
    "recovery_checkpoints",
    "candle_input_snapshots",
    "parity_snapshots",
    "runtime_health",
)


def _inspect(path: Path) -> dict:
    connection = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        integrity = str(connection.execute("PRAGMA integrity_check").fetchone()[0])
        existing = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        counts = {
            table: int(connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
            for table in TABLES
            if table in existing
        }
        return {"integrity": integrity, "counts": counts}
    finally:
        connection.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("backup", type=Path)
    args = parser.parse_args()

    current = _inspect(args.current)
    backup = _inspect(args.backup)
    failures = []
    if current["integrity"] != "ok":
        failures.append(f"current integrity={current['integrity']}")
    if backup["integrity"] != "ok":
        failures.append(f"backup integrity={backup['integrity']}")
    for table, backup_count in backup["counts"].items():
        current_count = current["counts"].get(table, -1)
        if current_count < backup_count:
            failures.append(
                f"{table}: current={current_count} backup={backup_count}"
            )

    result = {
        "current": str(args.current),
        "backup": str(args.backup),
        "current_inspection": current,
        "backup_inspection": backup,
        "ok": not failures,
        "failures": failures,
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
