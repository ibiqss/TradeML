"""Diagnose where post-event returns occur inside the regular session."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.equity_research.evidence import artifact_metadata, write_json


SCHEMA_VERSION = "equity_intraday_path_v1"


def _bar_map(bars: pd.DataFrame) -> dict[tuple[str, str, str], dict[str, Any]]:
    work = bars.copy()
    local = work["timestamp_utc"].dt.tz_convert("America/New_York")
    work["session_date"] = local.dt.date.astype(str)
    work["local_time"] = local.dt.strftime("%H:%M")
    return {
        (str(row["symbol_as_of_bar"]), str(row["session_date"]), str(row["local_time"])): row
        for row in work.to_dict("records")
    }


def _return(mapping: dict[tuple[str, str, str], dict[str, Any]], symbol: str, day: str,
            start_time: str, start_field: str, end_time: str, end_field: str) -> float | None:
    start = mapping.get((symbol, day, start_time))
    end = mapping.get((symbol, day, end_time))
    if start is None or end is None:
        return None
    start_price, end_price = float(start[start_field]), float(end[end_field])
    return end_price / start_price - 1.0 if start_price > 0 else None


def run_intraday_path(
    *, event_ledger_path: Path, bars_15m_path: Path, output_root: Path,
) -> dict[str, Any]:
    ledger = pd.read_parquet(event_ledger_path)
    events = ledger.loc[ledger["feature_status"] == "COMPLETE"].copy()
    events["bullish_body"] = events["first_15m_close"] > events["first_15m_open"]
    events["above_midpoint"] = events["first_15m_close"] > (
        events["first_15m_high"] + events["first_15m_low"]
    ) / 2.0
    mapping = _bar_map(pd.read_parquet(bars_15m_path))
    windows = {
        "open_to_0945": ("09:30", "open", "09:30", "close"),
        "post_decision_0945_to_1000": ("09:45", "open", "09:45", "close"),
        "entry_1000_to_1030": ("10:00", "open", "10:15", "close"),
        "entry_1000_to_1100": ("10:00", "open", "10:45", "close"),
        "entry_1000_to_1200": ("10:00", "open", "11:45", "close"),
        "entry_1000_to_close": ("10:00", "open", "15:45", "close"),
    }
    rows: list[dict[str, Any]] = []
    for event in events.to_dict("records"):
        symbol, day = str(event["symbol_as_of_event"]), str(event["decision_session"])
        row: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION, "event_id": event["event_id"],
            "security_id": event["security_id"], "symbol": symbol, "session_date": day,
            "gap_pct": event["gap_pct"], "rvol": event["first_15m_rvol"],
            "bullish_body": event["bullish_body"], "above_midpoint": event["above_midpoint"],
            "spy_open_up": event["spy_open_up"], "promotion_allowed": False,
        }
        for name, (start_time, start_field, end_time, end_field) in windows.items():
            asset_return = _return(mapping, symbol, day, start_time, start_field, end_time, end_field)
            spy_return = _return(mapping, "SPY", day, start_time, start_field, end_time, end_field)
            row[f"{name}_gross"] = asset_return
            row[f"{name}_spy"] = spy_return
            row[f"{name}_excess"] = (
                asset_return - spy_return if asset_return is not None and spy_return is not None else None
            )
            row[f"{name}_excess_net_10bps"] = (
                asset_return - spy_return - 0.001 if asset_return is not None and spy_return is not None else None
            )
        rows.append(row)
    paths = pd.DataFrame(rows)

    gap = paths["gap_pct"].between(2.0, 15.0)
    rvol = paths["rvol"] >= 2.0
    body, midpoint, spy = paths["bullish_body"], paths["above_midpoint"], paths["spy_open_up"]
    stages = [
        ("all_complete", pd.Series(True, index=paths.index)),
        ("gap_2_to_15", gap),
        ("gap_plus_rvol", gap & rvol),
        ("plus_bullish_body", gap & rvol & body),
        ("plus_midpoint", gap & rvol & body & midpoint),
        ("full_plus_spy", gap & rvol & body & midpoint & spy),
    ]
    summaries: list[dict[str, Any]] = []
    for stage_name, mask in stages:
        selected = paths.loc[mask]
        summary: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION, "stage": stage_name,
            "events": len(selected), "promotion_allowed": False,
        }
        for name in windows:
            for suffix in ("excess", "excess_net_10bps"):
                column = f"{name}_{suffix}"
                values = pd.to_numeric(selected[column], errors="coerce").dropna()
                summary[f"{column}_mean"] = float(values.mean()) if len(values) else None
                summary[f"{column}_median"] = float(values.median()) if len(values) else None
                summary[f"{column}_win_rate"] = float((values > 0).mean()) if len(values) else None
        summaries.append(summary)

    output_root.mkdir(parents=True, exist_ok=True)
    event_path = output_root / "intraday_event_paths.parquet"
    summary_path = output_root / "intraday_path_summary.parquet"
    paths.to_parquet(event_path, index=False)
    pd.DataFrame(summaries).to_parquet(summary_path, index=False)
    report = {
        **artifact_metadata(
            schema_version=SCHEMA_VERSION,
            parameters={"decision_time_et": "09:45", "locked_entry_et": "10:00",
                        "base_round_trip_cost_bps": 10, "exploratory_only": True},
            source_paths=[event_ledger_path, bars_15m_path],
        ),
        "events": len(paths), "summary": summaries,
        "interpretation_policy": "Path diagnosis only; no horizon may be selected as a strategy on this pilot.",
        "outputs": {"event_paths": str(event_path), "summary": str(summary_path)},
        "promotion_allowed": False,
    }
    report_path = output_root / "intraday_path_report.json"
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-ledger", type=Path, required=True)
    parser.add_argument("--bars-15m", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    report = run_intraday_path(
        event_ledger_path=args.event_ledger, bars_15m_path=args.bars_15m,
        output_root=args.output_root,
    )
    print(json.dumps({"events": report["events"], "report": report["report_path"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
