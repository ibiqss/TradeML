"""Compare candidate queues across horizons without selecting a winner."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


KEYS = ["fund_code", "category_heuristic", "fund_name"]


def build_stability(one_year_path: Path, five_year_path: Path, output_dir: Path) -> dict[str, Any]:
    one = pd.read_parquet(one_year_path)
    five = pd.read_parquet(five_year_path)
    left = one[KEYS + ["total_return_gross_nav", "annualized_return_gross_nav", "max_drawdown", "sortino_preliminary"]].rename(
        columns={c: f"one_year_{c}" for c in ["total_return_gross_nav", "annualized_return_gross_nav", "max_drawdown", "sortino_preliminary"]}
    )
    right = five[KEYS + ["total_return_gross_nav", "annualized_return_gross_nav", "max_drawdown", "sortino_preliminary"]].rename(
        columns={c: f"five_year_{c}" for c in ["total_return_gross_nav", "annualized_return_gross_nav", "max_drawdown", "sortino_preliminary"]}
    )
    merged = left.merge(right, on=KEYS, how="outer", indicator=True)
    merged["candidate_stability"] = merged["_merge"].map(
        {"both": "PRESENT_BOTH_HORIZONS", "left_only": "ONE_YEAR_ONLY", "right_only": "FIVE_YEAR_ONLY"}
    )
    merged["promotion_allowed"] = False
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = output_dir / "fund_horizon_stability_v1.parquet"
    merged.sort_values(["category_heuristic", "candidate_stability", "fund_code"]).to_parquet(artifact, index=False)
    overlap = int((merged["_merge"] == "both").sum())
    categories: dict[str, Any] = {}
    for category, group in merged.groupby("category_heuristic", dropna=False):
        categories[str(category)] = {
            "one_year_queue": int((group["_merge"] == "left_only").sum() + (group["_merge"] == "both").sum()),
            "five_year_queue": int((group["_merge"] == "right_only").sum() + (group["_merge"] == "both").sum()),
            "overlap": int((group["_merge"] == "both").sum()),
        }
    report = {
        "schema_version": "fund_horizon_stability_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "one_year_input": str(one_year_path),
        "five_year_input": str(five_year_path),
        "one_year_rows": int(len(one)),
        "five_year_rows": int(len(five)),
        "union_rows": int(len(merged)),
        "overlap_rows": overlap,
        "overlap_ratio_of_one_year": overlap / max(1, len(one)),
        "category_breakdown": categories,
        "interpretation": "Queue overlap is a stability diagnostic, not evidence of investable alpha; all values remain gross NAV and research-only.",
        "missing_data_reasons": [
            "fee/tax/valör and benchmark normalization are not in this comparison",
            "queue membership is top-five within a heuristic category, not a universal rank",
            "fund lifecycle and point-in-time channel eligibility remain separate gates",
        ],
        "promotion_allowed": False,
        "decision": "RESEARCH_ONLY",
        "artifact": str(artifact),
    }
    (output_dir / "fund_horizon_stability_v1_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one-year", type=Path, default=Path("data/fund_research/metrics_1y/fund_research_queue_v1.parquet"))
    parser.add_argument("--five-year", type=Path, default=Path("data/fund_research/metrics_5y/fund_research_queue_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/stability"))
    args = parser.parse_args()
    report = build_stability(args.one_year, args.five_year, args.output_dir)
    print(json.dumps({"decision": report["decision"], "overlap_rows": report["overlap_rows"], "artifact": report["artifact"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
