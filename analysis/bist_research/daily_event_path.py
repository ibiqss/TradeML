"""Daily proxy path study linking canonical KAP events to BIST bars."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from analysis.bist_research.calendar.xist import calendar, session_label
from analysis.equity_research.evidence import artifact_metadata, sha256_file, write_json


V1_EVENT_TYPES = frozenset(
    {"financial_results", "contract_tender", "buyback", "capital_action"}
)
HORIZONS = (0, 1, 3, 5, 10, 15)
NEXT_SESSION_ENTRY_BUCKETS = frozenset({"continuous_session", "opening_auction"})


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _session_offset(value: str, offset: int) -> str:
    return calendar().session_offset(session_label(value), offset).date().isoformat()


def run_daily_path_study(
    *,
    events_path: Path,
    bars_path: Path,
    output_path: Path,
    benchmark_symbol: str = "XU100",
    round_trip_cost_bps: float = 41.5,
) -> dict[str, Any]:
    events = _read_jsonl(Path(events_path))
    bars = pd.read_parquet(bars_path).copy()
    bars["session_date"] = bars["session_date"].astype(str)
    lookup = {
        (str(row.symbol), str(row.session_date)): row
        for row in bars.itertuples(index=False)
    }
    paths: list[dict[str, Any]] = []
    exclusions: list[dict[str, str]] = []

    for event in events:
        if event["event_type"] not in V1_EVENT_TYPES:
            exclusions.append(
                {"event_id": event["event_id"], "reason": "EVENT_TYPE_OUTSIDE_V1_SCOPE"}
            )
            continue
        symbol = event["symbol_as_of_event"]
        effective = event["effective_session_date"]
        timing_bucket = event["payload"]["timing_bucket"]
        entry_session = (
            _session_offset(effective, 1)
            if timing_bucket in NEXT_SESSION_ENTRY_BUCKETS
            else effective
        )
        stock_entry = lookup.get((symbol, entry_session))
        benchmark_entry = lookup.get((benchmark_symbol, entry_session))
        if stock_entry is None or benchmark_entry is None:
            exclusions.append(
                {"event_id": event["event_id"], "reason": "MISSING_ENTRY_SESSION_BAR"}
            )
            continue

        horizon_metrics: dict[str, Any] = {}
        for horizon in HORIZONS:
            target_session = _session_offset(entry_session, horizon)
            stock_exit = lookup.get((symbol, target_session))
            benchmark_exit = lookup.get((benchmark_symbol, target_session))
            key = f"d{horizon}"
            if stock_exit is None or benchmark_exit is None:
                horizon_metrics[key] = {
                    "target_session": target_session,
                    "status": "MISSING_BAR",
                }
                continue
            gross_return = float(stock_exit.close / stock_entry.open - 1.0)
            benchmark_return = float(benchmark_exit.close / benchmark_entry.open - 1.0)
            horizon_metrics[key] = {
                "target_session": target_session,
                "status": "AVAILABLE",
                "gross_return": gross_return,
                "net_return": gross_return - round_trip_cost_bps / 10_000.0,
                "benchmark_return": benchmark_return,
                "gross_excess_return": gross_return - benchmark_return,
                "net_excess_return": gross_return
                - benchmark_return
                - round_trip_cost_bps / 10_000.0,
            }
        paths.append(
            {
                "event_id": event["event_id"],
                "event_type": event["event_type"],
                "symbol": symbol,
                "published_at_utc": event["published_at_utc"],
                "effective_session_date": effective,
                "entry_session": entry_session,
                "entry_price": float(stock_entry.open),
                "entry_model": "DAILY_PROXY_NEXT_SESSION_OPEN_FOR_INTRADAY_EVENTS",
                "horizons": horizon_metrics,
            }
        )

    summary: dict[str, Any] = {}
    for horizon in HORIZONS:
        key = f"d{horizon}"
        values = [
            path["horizons"][key]["net_excess_return"]
            for path in paths
            if path["horizons"][key]["status"] == "AVAILABLE"
        ]
        summary[key] = {
            "count": len(values),
            "mean_net_excess_return": sum(values) / len(values) if values else None,
        }

    report = artifact_metadata(
        schema_version="bist_daily_event_path_v1",
        parameters={
            "benchmark_symbol": benchmark_symbol,
            "horizons": list(HORIZONS),
            "round_trip_cost_bps": round_trip_cost_bps,
            "cost_components": {
                "ziraat_commission_plus_bsmv_estimate_bps": 31.5,
                "slippage_buffer_bps": 10.0,
            },
            "entry_model": "DAILY_PROXY_NEXT_SESSION_OPEN_FOR_INTRADAY_EVENTS",
            "provider_status": "FREE_UNOFFICIAL_PILOT_SOURCE",
        },
        source_paths=[Path(events_path), Path(bars_path)],
    )
    report.update(
        {
            "eligible_event_count": len(paths),
            "excluded_event_count": len(exclusions),
            "exclusions": exclusions,
            "paths": paths,
            "summary": summary,
            "decision": "INSUFFICIENT_SAMPLE_PIPELINE_ONLY",
            "promotion_allowed": False,
        }
    )
    write_json(Path(output_path), report)
    report["output_path"] = str(output_path)
    report["output_sha256"] = sha256_file(Path(output_path))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--events",
        type=Path,
        default=Path("data/bist_research/canonical/kap_events.jsonl"),
    )
    parser.add_argument(
        "--bars",
        type=Path,
        default=Path("data/bist_research/canonical/daily_bars.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/bist_research/reports/daily_event_path_report.json"),
    )
    args = parser.parse_args()
    report = run_daily_path_study(
        events_path=args.events,
        bars_path=args.bars,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "eligible_event_count": report["eligible_event_count"],
                "excluded_event_count": report["excluded_event_count"],
                "summary": report["summary"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

