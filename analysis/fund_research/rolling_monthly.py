"""Run the point-in-time baseline on a fixed month-end schedule.

Monthly dates give the deep diagnostics materially more regime observations
than the three-date smoke schedule while retaining the same forward horizons,
missing-cell handling and no-look-ahead rule as ``rolling_baseline``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .rolling_baseline import compute_baseline


def monthly_as_of_dates(history_path: Path) -> list[str]:
    history = pd.read_parquet(history_path, columns=["date"])
    dates = pd.to_datetime(history["date"])
    start = dates.min().to_period("M").end_time.normalize()
    end = dates.max().normalize()
    return [item.date().isoformat() for item in pd.date_range(start, end, freq="ME")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=Path("data/fund_research/history_5y/tefas_nav_history_v1.parquet"))
    parser.add_argument("--panel", type=Path, default=Path("data/fund_research/master_panel_5y/fund_master_panel_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/rolling_monthly_5y"))
    args = parser.parse_args()
    dates = monthly_as_of_dates(args.history)
    report = compute_baseline(args.history, args.panel, args.output_dir, as_of_dates=dates)
    report["schedule"] = "CALENDAR_MONTH_END"
    report["requested_as_of_dates"] = dates
    report["decision"] = "RESEARCH_ONLY"
    report["promotion_allowed"] = False
    (args.output_dir / "fund_rolling_baseline_v1_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "decision": report["decision"],
                "as_of_dates": len(dates),
                "rows": report["rows"],
                "forward_available_cells": report["forward_available_cells"],
                "artifact": report["artifact"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
