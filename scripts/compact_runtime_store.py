#!/usr/bin/env python3
"""Safely compact oversized shadow runtime SQLite input snapshots.

The command is maintenance-only: it makes a sibling backup before changing
the database, rewrites legacy full-frame candle payloads to metadata, then
reclaims SQLite pages. It never deletes JSON replay snapshots or lifecycle
events.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from live_trading.core.runtime_store import RuntimeStore


def compact(runtime_dir: Path, *, vacuum: bool = True) -> tuple[int, int, int]:
    runtime_dir = runtime_dir.resolve()
    database = runtime_dir / "runtime.sqlite3"
    if not database.is_file():
        raise FileNotFoundError(database)
    # Never rewrite a live runtime database.  The owner lease makes this
    # check race-safe with the shadow workers; the operator must stop both
    # timeframe services before running maintenance.
    probe = RuntimeStore(runtime_dir, runtime_id=runtime_dir.name)
    probe.acquire_owner()
    try:
        before = database.stat().st_size
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = database.with_name(f"{database.name}.backup-{stamp}")
        # A plain filesystem copy can omit committed pages that are still in
        # the WAL.  SQLite's online backup API produces a transactionally
        # consistent standalone database before any maintenance begins.
        source = sqlite3.connect(database, timeout=30.0)
        destination = sqlite3.connect(backup, timeout=30.0)
        try:
            source.backup(destination)
        finally:
            destination.close()
            source.close()
        changed = probe.compact_candle_input_snapshots()
        if vacuum:
            connection = sqlite3.connect(database, timeout=30.0)
            try:
                connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                connection.execute("VACUUM")
            finally:
                connection.close()
        after = database.stat().st_size
        return changed, before, after
    finally:
        probe.release_owner()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime_dir", type=Path)
    parser.add_argument("--no-vacuum", action="store_true")
    args = parser.parse_args()
    changed, before, after = compact(args.runtime_dir, vacuum=not args.no_vacuum)
    print(
        f"COMPACT_OK runtime={args.runtime_dir} snapshots={changed} "
        f"before={before} after={after}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
