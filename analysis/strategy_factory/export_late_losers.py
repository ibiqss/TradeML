# -*- coding: utf-8 -*-
"""Export the early-MFE/late-MAE loser tail for trade-by-trade review."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "analysis/reports/trade_exports/all_context_upside_slope05_lat2_fixed48__trade_context.csv"
PATH = ROOT / "analysis/reports/trade_exports/all_context_upside_slope05_lat2_fixed48__trade_context_path.csv"


def build(scope_days: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(SUMMARY)
    timestamp_source = "signal_timestamp_utc" if "signal_timestamp_utc" in summary.columns else "signal_time"
    summary["signal_timestamp"] = pd.to_datetime(
        summary[timestamp_source],
        dayfirst=timestamp_source == "signal_time",
        utc=True,
    )
    if scope_days is not None:
        end = summary["signal_timestamp"].max()
        summary = summary[summary["signal_timestamp"] >= end - pd.Timedelta(days=int(scope_days))].copy()
    # This label is ex-post diagnostic only.  It is not used by runtime.
    late = summary[
        (summary["time_to_mfe_bars"] <= 12)
        & (summary["time_to_mae_bars"] >= 24)
        & (summary["net_return_bps"] < 0)
    ].copy()
    late["late_loss_bucket"] = "early_mfe_le12_late_mae_ge24"
    late = late.sort_values(["net_return_bps", "symbol", "signal_timestamp"]).reset_index(drop=True)
    late.insert(0, "rank_worst_loss", range(1, len(late) + 1))

    path = pd.read_csv(PATH)
    detail = path.merge(
        late[["trade_id", "rank_worst_loss", "net_return_bps", "gross_return_bps", "late_loss_bucket"]],
        on="trade_id",
        how="inner",
    )
    detail = detail[detail["bar_offset_from_entry"] >= 0].sort_values(["rank_worst_loss", "bar_offset_from_entry"])
    if not detail.empty:
        detail["running_mfe_bps"] = detail.groupby("trade_id")["intrabar_mfe_bps_from_entry"].cummax()
        detail["running_mae_bps"] = detail.groupby("trade_id")["intrabar_mae_bps_from_entry"].cummin()
        detail["new_running_high"] = detail["intrabar_mfe_bps_from_entry"] >= detail["running_mfe_bps"]
    return late, detail


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=None)
    parser.add_argument("--output-dir", default="analysis/reports/trade_exports")
    args = parser.parse_args()
    summary, detail = build(args.scope_days)
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.scope_days}d" if args.scope_days else "_full"
    summary_path = output_dir / f"early_mfe_late_mae_losers{suffix}_20260828.csv"
    detail_path = output_dir / f"early_mfe_late_mae_losers{suffix}_20260828__path.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    detail.to_csv(detail_path, index=False, encoding="utf-8-sig")
    print({
        "trade_count": int(len(summary)),
        "net_return_bps": float(summary["net_return_bps"].sum()) if not summary.empty else 0.0,
        "summary": str(summary_path),
        "detail": str(detail_path),
    })


if __name__ == "__main__":
    main()
