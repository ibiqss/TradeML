"""Compute a pre-registered rolling gross/after-tax baseline for all retail candidates.

This module measures forward outcomes from past as-of dates.  It does not rank
or promote funds, and it keeps cells with missing history/forward windows
explicitly in the output.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


HORIZONS = {"1y": 252, "3m": 63, "1m": 21}
DEFAULT_TAX = 0.175
EQUITY_SCENARIO_TAX = 0.0


def _net_return(gross: float | None, rate: float) -> float | None:
    if gross is None or not np.isfinite(gross):
        return None
    # Stopaj is modeled on positive gain only; no tax is credited for losses.
    return gross - max(0.0, gross) * rate


def _asof_dates(history: pd.DataFrame, requested: list[str] | None = None) -> list[pd.Timestamp]:
    if requested:
        return [pd.Timestamp(item) for item in requested]
    end = pd.Timestamp(history["date"].max())
    # Fixed dates are pre-registered so a rerun does not choose dates based on
    # observed performance.  The final date is included for monitoring, even
    # though long forward cells will be unavailable and remain explicit.
    return [pd.Timestamp("2023-08-07"), pd.Timestamp("2024-08-07"), pd.Timestamp("2025-08-07"), end]


def compute_baseline(
    history_path: Path,
    panel_path: Path,
    output_dir: Path,
    *,
    as_of_dates: list[str] | None = None,
) -> dict[str, Any]:
    history = pd.read_parquet(history_path)
    panel = pd.read_parquet(panel_path)
    retail = panel[panel["panel_scope"].eq("RETAIL_CANDIDATE_UNVERIFIED")][["kind", "fund_code", "fund_name", "category_heuristic"]].drop_duplicates(["kind", "fund_code"])
    history = history.merge(retail[["kind", "fund_code"]], on=["kind", "fund_code"], how="inner")
    history["date"] = pd.to_datetime(history["date"])
    history["price"] = pd.to_numeric(history["price"], errors="coerce")
    history = history[history["price"].gt(0)].sort_values(["kind", "fund_code", "date"])
    requested_dates = _asof_dates(history, as_of_dates)
    rows: list[dict[str, Any]] = []
    for (kind, fund_code), group in history.groupby(["kind", "fund_code"], sort=False):
        group = group.drop_duplicates("date").sort_values("date")
        dates = group["date"].to_numpy()
        prices = group["price"].to_numpy(dtype=float)
        meta = retail[(retail["kind"] == kind) & (retail["fund_code"] == fund_code)].iloc[0]
        for requested in requested_dates:
            # Point-in-time as-of: use the latest NAV not after requested date.
            asof_idx = int(np.searchsorted(dates, requested.to_datetime64(), side="right") - 1)
            for horizon_name, horizon_obs in HORIZONS.items():
                trailing_idx = asof_idx - horizon_obs
                forward_idx = asof_idx + horizon_obs
                trailing = None
                forward = None
                if trailing_idx >= 0 and prices[trailing_idx] > 0:
                    trailing = float(prices[asof_idx] / prices[trailing_idx] - 1.0)
                if asof_idx >= 0 and forward_idx < len(prices) and prices[asof_idx] > 0:
                    forward = float(prices[forward_idx] / prices[asof_idx] - 1.0)
                actual_asof = pd.Timestamp(dates[asof_idx]).date().isoformat() if asof_idx >= 0 else None
                rows.append(
                    {
                        "schema_version": "fund_rolling_baseline_v1",
                        "kind": kind,
                        "fund_code": fund_code,
                        "fund_name": meta["fund_name"],
                        "category_heuristic": meta["category_heuristic"],
                        "category_status": "CURRENT_HEURISTIC_NOT_POINT_IN_TIME",
                        "requested_as_of_date": requested.date().isoformat(),
                        "actual_as_of_date": actual_asof,
                        "horizon": horizon_name,
                        "horizon_observations": horizon_obs,
                        "forward_end_date": pd.Timestamp(dates[forward_idx]).date().isoformat() if 0 <= forward_idx < len(dates) else None,
                        "trailing_return_gross_nav": trailing,
                        "forward_return_gross_nav": forward,
                        "forward_return_after_default_tax": _net_return(forward, DEFAULT_TAX),
                        "forward_return_after_equity_tax_scenario": _net_return(forward, EQUITY_SCENARIO_TAX),
                        "tax_default_rate": DEFAULT_TAX,
                        "tax_equity_scenario_rate": EQUITY_SCENARIO_TAX,
                        "fee_status": "PENDING_FUND_SPECIFIC_KAP",
                        "valour_status": "PENDING_CHANNEL_SPECIFIC_EXECUTION",
                        "benchmark_status": "PENDING_CATEGORY_BENCHMARK",
                        "cell_status": "FORWARD_AVAILABLE" if forward is not None else "FORWARD_NOT_AVAILABLE",
                        "promotion_allowed": False,
                    }
                )
    result = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = output_dir / "fund_rolling_baseline_v1.parquet"
    result.sort_values(["fund_code", "requested_as_of_date", "horizon"]).to_parquet(artifact, index=False)
    report = {
        "schema_version": "fund_rolling_baseline_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "history_input": str(history_path),
        "panel_input": str(panel_path),
        "requested_as_of_dates": [item.date().isoformat() for item in requested_dates],
        "horizons": HORIZONS,
        "retail_funds": int(retail["fund_code"].nunique()),
        "rows": int(len(result)),
        "forward_available_cells": int(result["cell_status"].eq("FORWARD_AVAILABLE").sum()),
        "forward_unavailable_cells": int(result["cell_status"].eq("FORWARD_NOT_AVAILABLE").sum()),
        "tax_default_rate": DEFAULT_TAX,
        "tax_equity_scenario_rate": EQUITY_SCENARIO_TAX,
        "decision": "RESEARCH_ONLY",
        "promotion_allowed": False,
        "missing_data_reasons": [
            "fees, valör and category benchmarks are not deducted in this baseline",
            "tax rates are scenarios and do not establish a fund's legal class",
            "current heuristic category labels are not point-in-time history",
            "forward cells without enough future NAV are retained as unavailable",
        ],
        "artifact": str(artifact),
    }
    (output_dir / "fund_rolling_baseline_v1_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=Path("data/fund_research/history_5y/tefas_nav_history_v1.parquet"))
    parser.add_argument("--panel", type=Path, default=Path("data/fund_research/master_panel_5y/fund_master_panel_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/rolling_baseline_5y"))
    parser.add_argument("--as-of", nargs="*", default=None)
    args = parser.parse_args()
    report = compute_baseline(args.history, args.panel, args.output_dir, as_of_dates=args.as_of)
    print(json.dumps({"decision": report["decision"], "retail_funds": report["retail_funds"], "rows": report["rows"], "artifact": report["artifact"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
