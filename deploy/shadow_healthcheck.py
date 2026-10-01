"""Fail-closed health check for the two-process shadow runtime.

The bot's heartbeat files are the liveness source of truth.  This command is
safe to run from a systemd timer: it never starts, stops, or promotes a bot;
it only reports stale/missing runtime state to stdout/stderr so journald can
capture it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


def _parse_time(value: object) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _nonnegative_counter(value: object, label: str, errors: list[str]) -> int | None:
    """Read a persisted failure counter without coercing malformed values."""

    if type(value) is not int or value < 0:
        errors.append(f"{label}: failure counter malformed")
        return None
    return value


def _strict_bool(value: object, label: str, errors: list[str]) -> bool | None:
    """Read a persisted mode/health flag without truthiness coercion."""

    if type(value) is not bool:
        errors.append(f"{label}: boolean flag malformed")
        return None
    return value


def _stream_symbol(symbol: object) -> str:
    """Return the Binance stream symbol for a heartbeat symbol."""

    compact = re.sub(r"[^a-z0-9]", "", str(symbol).lower())
    return compact if compact.endswith("usdt") else f"{compact}usdt"


def _check_data_status(runtime_name: str, payload: dict) -> list[str]:
    errors: list[str] = []
    statuses = payload.get("data_status")
    if not isinstance(statuses, dict) or not statuses:
        return [f"{runtime_name}: data_status missing"]
    for symbol, status in statuses.items():
        prefix = f"{runtime_name}/{symbol}"
        if not isinstance(symbol, str) or not symbol.strip():
            errors.append(f"{runtime_name}: data status symbol key malformed")
            continue
        if not isinstance(status, dict):
            errors.append(f"{prefix}: data status malformed")
            continue
        use_websocket = _strict_bool(status.get("use_websocket"), f"{prefix}/use_websocket", errors)
        research_paper_enabled = _strict_bool(
            status.get("research_paper_enabled"), f"{prefix}/research_paper_enabled", errors
        )
        market_context_enabled = _strict_bool(
            status.get("market_context_enabled"), f"{prefix}/market_context_enabled", errors
        )
        if use_websocket:
            ws_running = _strict_bool(status.get("ws_running"), f"{prefix}/ws_running", errors)
            ws_recent = _strict_bool(status.get("ws_recent"), f"{prefix}/ws_recent", errors)
            if ws_running is not True:
                errors.append(f"{prefix}: futures websocket not running")
            elif ws_recent is not True:
                errors.append(f"{prefix}: futures websocket stale")
        if research_paper_enabled:
            spot_ws_running = _strict_bool(status.get("spot_ws_running"), f"{prefix}/spot_ws_running", errors)
            spot_ws_recent = _strict_bool(status.get("spot_ws_recent"), f"{prefix}/spot_ws_recent", errors)
            open_interest_ready = _strict_bool(
                status.get("open_interest_ready"), f"{prefix}/open_interest_ready", errors
            )
            if spot_ws_running is not True:
                errors.append(f"{prefix}: spot flow websocket not running")
            elif spot_ws_recent is not True:
                errors.append(f"{prefix}: spot flow websocket stale")
            if open_interest_ready is not True:
                errors.append(f"{prefix}: open interest stale/missing")
        if market_context_enabled:
            archive = status.get("stream_archive")
            if not isinstance(archive, dict):
                errors.append(f"{prefix}: stream archive health malformed")
                continue
            archive_enabled = _strict_bool(archive.get("enabled"), f"{prefix}/stream_archive/enabled", errors)
            if archive_enabled is not True:
                errors.append(f"{prefix}: stream archive disabled")
                continue
            expected_raw = archive.get("expected_streams")
            if not isinstance(expected_raw, list) or any(
                not isinstance(item, str) or not item.strip() for item in expected_raw
            ):
                errors.append(f"{prefix}: expected stream list malformed")
                expected: list[str] = []
            else:
                expected = expected_raw
            stream_symbol = _stream_symbol(symbol)
            unexpected = [
                item for item in expected
                if not item.lower().startswith(f"{stream_symbol}@")
            ]
            if unexpected:
                errors.append(f"{prefix}: stream subscription has unexpected symbols={unexpected!r}")
            if f"{stream_symbol}@forceOrder" not in expected:
                errors.append(f"{prefix}: forceOrder subscription missing")
            if not any(item.startswith(f"{stream_symbol}@depth") for item in expected):
                errors.append(f"{prefix}: depth subscription missing")
            failures = _nonnegative_counter(archive.get("failures"), f"{prefix}/stream_archive", errors)
            if failures is not None and failures > 0:
                errors.append(
                    f"{prefix}: stream archive failures={archive.get('failures')} "
                    f"detail={archive.get('last_error')!r}"
                )
    return errors


def check_liquidation_collector(
    root: Path, *, max_age_seconds: int, required_symbols: set[str] | None = None
) -> list[str]:
    """Validate the independent liquidation collector heartbeat."""

    candidates = (
        root / "current" / "data" / "stream_archive" / "liquidation_collector_heartbeat.json",
        root / "data" / "stream_archive" / "liquidation_collector_heartbeat.json",
    )
    heartbeat = next((path for path in candidates if path.exists()), None)
    if heartbeat is None:
        return ["liquidation_collector: heartbeat missing"]
    try:
        payload = json.loads(heartbeat.read_text(encoding="utf-8"))
        updated = _parse_time(payload.get("updated_at"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        return [f"liquidation_collector: heartbeat unreadable ({exc})"]

    errors: list[str] = []
    age = (datetime.now(timezone.utc) - updated).total_seconds()
    if age < -5:
        errors.append(f"liquidation_collector: heartbeat timestamp is in the future ({age:.0f}s)")
    elif age > max_age_seconds:
        errors.append(f"liquidation_collector: heartbeat stale ({age:.0f}s)")
    if str(payload.get("status", "")).lower() != "running":
        errors.append(f"liquidation_collector: status={payload.get('status')!r}")
    archive = payload.get("archive") or {}
    if not isinstance(archive, dict):
        errors.append("liquidation_collector: archive health malformed")
        archive = {}
    write_failures = _nonnegative_counter(archive.get("write_failures"), "liquidation_collector/archive", errors)
    if write_failures is not None and write_failures > 0:
        errors.append(
            f"liquidation_collector: archive write failures={archive.get('write_failures')} "
            f"detail={archive.get('last_error')!r}"
        )
    symbols = {str(value).upper() for value in (payload.get("symbols") or [])}
    for symbol in required_symbols or {"BTCUSDT", "ETHUSDT", "SOLUSDT"}:
        if symbol not in symbols:
            errors.append(f"liquidation_collector: symbol missing ({symbol})")
    return errors


def check_runtime(
    runtime: Path,
    *,
    max_age_seconds: int,
    max_runtime_db_bytes: int = 512 * 1024 * 1024,
    require_data_status: bool = False,
) -> list[str]:
    errors: list[str] = []
    heartbeat = runtime / "heartbeat.json"
    if not heartbeat.exists():
        return [f"{runtime.name}: heartbeat missing"]
    try:
        payload = json.loads(heartbeat.read_text(encoding="utf-8"))
        updated = _parse_time(payload.get("updated_at"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        return [f"{runtime.name}: heartbeat unreadable ({exc})"]

    age = (datetime.now(timezone.utc) - updated).total_seconds()
    if age < -5:
        errors.append(f"{runtime.name}: heartbeat timestamp is in the future ({age:.0f}s)")
    elif age > max_age_seconds:
        errors.append(f"{runtime.name}: heartbeat stale ({age:.0f}s)")
    status = str(payload.get("status", "")).lower()
    if status not in {"running", "starting"}:
        detail = payload.get("error") or payload.get("stop_reason") or payload.get("reason")
        suffix = f" detail={detail!r}" if detail else ""
        errors.append(f"{runtime.name}: status={payload.get('status')!r}{suffix}")
    if require_data_status:
        errors.extend(_check_data_status(runtime.name, payload))
    database = runtime / "runtime.sqlite3"
    if not database.exists():
        errors.append(f"{runtime.name}: runtime.sqlite3 missing")
    elif max_runtime_db_bytes > 0:
        try:
            size = database.stat().st_size
            if size > max_runtime_db_bytes:
                errors.append(
                    f"{runtime.name}: runtime.sqlite3 oversized "
                    f"({size / 1024 / 1024:.0f}MB > "
                    f"{max_runtime_db_bytes / 1024 / 1024:.0f}MB)"
                )
        except OSError as exc:
            errors.append(f"{runtime.name}: runtime.sqlite3 stat failed ({exc})")
    if not (runtime / "decision_ledger.jsonl").exists():
        errors.append(f"{runtime.name}: decision ledger missing")
    print(
        f"{runtime.name}: status={payload.get('status')} "
        f"pid={payload.get('pid')} age={age:.0f}s"
    )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--max-age-seconds", type=int, default=180)
    parser.add_argument(
        "--max-runtime-db-mb",
        type=int,
        default=512,
        help="fail when a runtime SQLite file exceeds this size (0 disables)",
    )
    parser.add_argument(
        "--runtime",
        action="append",
        dest="runtimes",
        default=None,
        help="Runtime directory name; repeat for multiple workers (default: shadow_paper_1h/5m)",
    )
    args = parser.parse_args(argv)
    if args.max_age_seconds < 30:
        parser.error("--max-age-seconds must be at least 30")
    if args.max_runtime_db_mb < 0:
        parser.error("--max-runtime-db-mb cannot be negative")

    runtime_names = args.runtimes or ["shadow_paper_1h", "shadow_paper_5m"]
    errors: list[str] = []
    for name in runtime_names:
        errors.extend(
            check_runtime(
                args.root / "logs" / "runtime" / name,
                max_age_seconds=args.max_age_seconds,
                max_runtime_db_bytes=args.max_runtime_db_mb * 1024 * 1024,
                require_data_status=True,
            )
        )

    errors.extend(check_liquidation_collector(args.root, max_age_seconds=args.max_age_seconds))

    if errors:
        print("SHADOW HEALTH: FAIL", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    print("SHADOW HEALTH: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
