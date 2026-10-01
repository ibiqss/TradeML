# -*- coding: utf-8 -*-
"""Export every winner harmed by the causal path-exit ablation.

The export is deliberately diagnostic.  It compares the direct path-exit
variant with the same 10x catastrophic-guard baseline and preserves the full
per-bar context for every sacrificed winner so the failure can be inspected
without aggregating it away.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.long_path_state_research import (  # noqa: E402
    _canonical_rows,
    _key,
    _policies,
    _prepare,
    _replay_path_state,
)


def _build(scope_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames, eligible, *_ = _prepare(side="LONG", scope_days=scope_days)
    baseline_guard: list[dict] = _canonical_rows(frames, eligible, guard_bps=730.0)
    policy = next(item for item in _policies() if item.name == "path12_age12_stale8_floor0_flow")
    candidate: list[dict] = []
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
        candidate.extend(_replay_path_state(frame, eligible[symbol], policy))
    base = {_key(row): row for row in baseline_guard}
    cand = {_key(row): row for row in candidate}
    records: list[dict] = []
    for key in sorted(set(base) & set(cand)):
        b = base[key]
        c = cand[key]
        # The requested bucket is exactly the positive baseline trade harmed
        # by a direct PATH_FAILED_CONTINUATION exit.
        if c.get("exit_reason") != "PATH_FAILED_CONTINUATION":
            continue
        if float(b.get("net_return_bps", 0.0)) <= 0.0:
            continue
        delta = float(c.get("net_return_bps", 0.0)) - float(b.get("net_return_bps", 0.0))
        if delta >= 0.0:
            continue
        row = dict(c)
        row.update(
            {
                "baseline_guard_net_return_bps": float(b.get("net_return_bps", 0.0)),
                "baseline_guard_gross_return_bps": float(b.get("gross_return_bps", 0.0)),
                "baseline_guard_exit_reason": b.get("exit_reason"),
                "baseline_guard_exit_time": b.get("exit_time"),
                "baseline_guard_bars_held": b.get("bars_held"),
                "baseline_guard_mfe_bps": b.get("mfe_bps"),
                "baseline_guard_mae_bps": b.get("mae_bps"),
                "baseline_guard_time_to_mfe_bars": b.get("time_to_mfe_bars"),
                "baseline_guard_time_to_mae_bars": b.get("time_to_mae_bars"),
                "sacrificed_winner_delta_bps": float(delta),
                "sacrificed_winner": True,
            }
        )
        records.append(row)
    compact = pd.DataFrame(records).sort_values("sacrificed_winner_delta_bps") if records else pd.DataFrame()

    # Attach the immutable canonical path rows to the selected trade keys.
    path_file = ROOT / "analysis/reports/trade_exports/all_context_upside_slope05_lat2_fixed48__trade_context_path.csv"
    path = pd.read_csv(path_file)
    path_meta = path[["trade_id", "symbol", "signal_index", "entry_index"]].drop_duplicates(
        ["symbol", "signal_index", "entry_index"]
    )
    if not compact.empty:
        compact = compact.merge(path_meta, on=["symbol", "signal_index", "entry_index"], how="left")
    selected = compact[["symbol", "signal_index", "entry_index", "sacrificed_winner_delta_bps", "baseline_guard_net_return_bps", "net_return_bps", "path_trigger_bars"]].copy()
    detail = path.merge(selected, on=["symbol", "signal_index", "entry_index"], how="inner")
    detail = detail[detail["bar_offset_from_entry"] >= 0].sort_values(["trade_id", "bar_offset_from_entry"])
    if not detail.empty:
        detail["running_mfe_bps"] = detail.groupby("trade_id")["intrabar_mfe_bps_from_entry"].cummax()
        detail["running_mae_bps"] = detail.groupby("trade_id")["intrabar_mae_bps_from_entry"].cummin()
        detail["is_new_running_high"] = detail["intrabar_mfe_bps_from_entry"] >= detail["running_mfe_bps"]
        detail["path_trigger_bar"] = detail["bar_offset_from_entry"] == (detail["path_trigger_bars"] - 1)
        detail["sacrificed_winner"] = True
    return compact, detail


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--output-dir", default="analysis/reports/trade_exports")
    args = parser.parse_args()
    compact, detail = _build(max(60, int(args.scope_days)))
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    compact_path = output_dir / f"long_path_exit_sacrificed_winners_{args.scope_days}d_20260828.csv"
    detail_path = output_dir / f"long_path_exit_sacrificed_winners_{args.scope_days}d_20260828__path.csv"
    compact.to_csv(compact_path, index=False, encoding="utf-8-sig")
    detail.to_csv(detail_path, index=False, encoding="utf-8-sig")
    print(
        {
            "scope_days": int(args.scope_days),
            "trade_count": int(len(compact)),
            "path_row_count": int(len(detail)),
            "delta_bps": float(compact["sacrificed_winner_delta_bps"].sum()) if not compact.empty else 0.0,
            "compact": str(compact_path),
            "detail": str(detail_path),
        }
    )


if __name__ == "__main__":
    main()
