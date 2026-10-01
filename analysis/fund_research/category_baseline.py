"""Aggregate the full retail rolling baseline by category and horizon."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def summarize(baseline_path: Path, output_dir: Path) -> dict:
    baseline = pd.read_parquet(baseline_path)
    available = baseline[baseline["cell_status"].eq("FORWARD_AVAILABLE")].copy()
    group_cols = ["category_heuristic", "horizon"]
    summary = (
        available.groupby(group_cols, dropna=False)
        .agg(
            cells=("fund_code", "size"),
            funds=("fund_code", "nunique"),
            asof_dates=("requested_as_of_date", "nunique"),
            mean_forward_gross=("forward_return_gross_nav", "mean"),
            median_forward_gross=("forward_return_gross_nav", "median"),
            p10_forward_gross=("forward_return_gross_nav", lambda s: s.quantile(0.10)),
            p90_forward_gross=("forward_return_gross_nav", lambda s: s.quantile(0.90)),
            positive_ratio=("forward_return_gross_nav", lambda s: float((s > 0).mean())),
            mean_after_default_tax=("forward_return_after_default_tax", "mean"),
            median_after_default_tax=("forward_return_after_default_tax", "median"),
            mean_after_equity_tax_scenario=("forward_return_after_equity_tax_scenario", "mean"),
        )
        .reset_index()
    )
    summary["category_status"] = "CURRENT_HEURISTIC_NOT_POINT_IN_TIME"
    summary["fees_status"] = "PENDING_FUND_SPECIFIC_KAP"
    summary["valour_status"] = "PENDING_CHANNEL_SPECIFIC_EXECUTION"
    summary["benchmark_status"] = "PENDING_CATEGORY_BENCHMARK"
    summary["promotion_allowed"] = False
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = output_dir / "fund_category_baseline_v1.parquet"
    summary.sort_values(group_cols).to_parquet(artifact, index=False)
    report = {
        "schema_version": "fund_category_baseline_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_input": str(baseline_path),
        "available_cells": int(len(available)),
        "summary_rows": int(len(summary)),
        "categories": sorted(str(x) for x in summary["category_heuristic"].dropna().unique()),
        "decision": "RESEARCH_ONLY",
        "promotion_allowed": False,
        "missing_data_reasons": [
            "categories are name heuristics and not historical official classifications",
            "gross NAV and tax scenarios exclude fund-specific fees, valör, benchmarks, FX and inflation",
            "category averages are descriptive and not a portfolio recommendation",
        ],
        "artifact": str(artifact),
    }
    (output_dir / "fund_category_baseline_v1_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("data/fund_research/rolling_baseline_5y/fund_rolling_baseline_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/category_baseline_5y"))
    args = parser.parse_args()
    report = summarize(args.baseline, args.output_dir)
    print(json.dumps({"decision": report["decision"], "available_cells": report["available_cells"], "summary_rows": report["summary_rows"], "artifact": report["artifact"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
