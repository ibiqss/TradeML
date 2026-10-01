"""Probe the zero-cost Massive stock-data entitlement without bulk downloads."""

from __future__ import annotations

import argparse
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from analysis.equity_research.adapters.massive_client import (
    MassiveClient,
    MassiveRequestError,
)


SCHEMA_VERSION = "massive_free_capability_probe_v1"
DEFAULT_OUTPUT = Path("analysis/equity_research/reports/massive_free_capability_report.json")


def _default_market_date(today: date | None = None) -> date:
    candidate = (today or datetime.now(timezone.utc).date()) - timedelta(days=2)
    while candidate.weekday() >= 5:
        candidate -= timedelta(days=1)
    return candidate


def _rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    results = payload.get("results", [])
    return [row for row in results if isinstance(row, dict)] if isinstance(results, list) else []


def _result(
    *,
    path: str,
    payload: dict[str, Any] | None = None,
    error: str | None = None,
    require_rows: bool = False,
) -> dict[str, Any]:
    rows = _rows(payload or {})
    passed = error is None and (bool(rows) if require_rows else payload is not None)
    return {
        "status": "PASS" if passed else "FAIL",
        "path": path,
        "rows": len(rows),
        "sample_fields": sorted(rows[0]) if rows else [],
        "error": error,
    }


def _call(
    client: MassiveClient,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    require_rows: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        payload = client.get_json(path, params=params)
    except MassiveRequestError as exc:
        return _result(path=path, error=str(exc), require_rows=require_rows), []
    rows = _rows(payload)
    return _result(path=path, payload=payload, require_rows=require_rows), rows


def run_probe(client: MassiveClient, *, market_date: date) -> dict[str, Any]:
    """Run five low-cost capability calls and return a secret-free report."""

    checks: dict[str, dict[str, Any]] = {}

    checks["active_common_stocks"], active_rows = _call(
        client,
        "/v3/reference/tickers",
        params={
            "market": "stocks",
            "type": "CS",
            "active": "true",
            "limit": 10,
            "sort": "ticker",
            "order": "asc",
        },
        require_rows=True,
    )
    checks["active_common_stocks"]["sample_symbols"] = [str(row.get("ticker")) for row in active_rows]

    checks["delisted_common_stocks"], delisted_rows = _call(
        client,
        "/v3/reference/tickers",
        params={
            "market": "stocks",
            "type": "CS",
            "active": "false",
            "limit": 10,
            "sort": "ticker",
            "order": "asc",
        },
        require_rows=True,
    )
    checks["delisted_common_stocks"]["sample_symbols"] = [
        str(row.get("ticker")) for row in delisted_rows
    ]

    checks["splits_endpoint"], _ = _call(
        client,
        "/v3/reference/splits",
        params={"ticker": "AAPL", "limit": 10, "sort": "execution_date", "order": "desc"},
    )
    checks["dividends_endpoint"], _ = _call(
        client,
        "/v3/reference/dividends",
        params={"ticker": "AAPL", "limit": 10, "sort": "ex_dividend_date", "order": "desc"},
    )

    market_day = market_date.isoformat()
    aggregate_path = f"/v2/aggs/ticker/AAPL/range/1/minute/{market_day}/{market_day}"
    checks["minute_aggregates"], minute_rows = _call(
        client,
        aggregate_path,
        params={"adjusted": "false", "sort": "asc", "limit": 50000},
        require_rows=True,
    )
    timestamps = [int(row["t"]) for row in minute_rows if isinstance(row.get("t"), (int, float))]
    checks["minute_aggregates"].update(
        {
            "symbol": "AAPL",
            "market_date": market_day,
            "first_timestamp_utc": (
                datetime.fromtimestamp(min(timestamps) / 1000, tz=timezone.utc).isoformat()
                if timestamps
                else None
            ),
            "last_timestamp_utc": (
                datetime.fromtimestamp(max(timestamps) / 1000, tz=timezone.utc).isoformat()
                if timestamps
                else None
            ),
        }
    )

    overall = "PASS" if all(check["status"] == "PASS" for check in checks.values()) else "FAIL"
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provider": "Massive",
        "scope": "free_entitlement_capability_only",
        "overall_status": overall,
        "request_count": len(checks),
        "bulk_download_performed": False,
        "paid_feature_used": False,
        "api_key_in_report": False,
        "authentication_transport": "authorization_header",
        "checks": checks,
        "interpretation": (
            "FREE_FEASIBILITY_ACCESS_CONFIRMED"
            if overall == "PASS"
            else "FREE_FEASIBILITY_ACCESS_INCOMPLETE"
        ),
        "promotion_allowed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market-date", type=date.fromisoformat, default=_default_market_date())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-interval-seconds", type=float, default=12.1)
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("MASSIVE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("MASSIVE_API_KEY is missing from the environment or .env")

    client = MassiveClient(api_key, min_interval_seconds=args.min_interval_seconds)
    report = run_probe(client, market_date=args.market_date)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "overall_status": report["overall_status"],
                "request_count": report["request_count"],
                "output": str(args.output),
                "checks": {name: value["status"] for name, value in report["checks"].items()},
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
