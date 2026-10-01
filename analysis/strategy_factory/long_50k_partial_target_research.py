# -*- coding: utf-8 -*-
"""Research-only partial target / runner screen for the frozen LONG path.

The current 1h family has no declared target and exits almost entirely at its
time horizon.  This module tests a *pre-declared* target on only part of the
position while the remainder keeps the original stop/time path.  It uses the
same conservative rule as the canonical contract: a stop touched on a candle
wins over a target, target fills cannot happen on the entry candle, and all
close-based decisions are causal.  No candidate, shadow bundle, or live file
is created.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRADES = ROOT / "analysis/reports/long_50k_lifecycle_addon_trades_730d_20260829.csv"
PATHS = ROOT / "analysis/reports/long_50k_lifecycle_addon_paths_730d_20260829.csv"
SAVE = ROOT / "analysis/reports/long_50k_partial_target_research_730d_20260829.json"


def _ret(price: float, entry: float) -> float:
    return (float(price) / float(entry) - 1.0) * 10000.0


def _summary(values: list[float] | np.ndarray) -> dict[str, Any]:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    pos, neg = a[a > 0], a[a < 0]
    equity = np.cumsum(a)
    peak = np.maximum.accumulate(np.r_[0.0, equity])
    return {"trade_count": int(len(a)), "positive_trades": int(len(pos)), "negative_trades": int(len(neg)), "net_return_bps": float(a.sum()) if len(a) else 0.0, "winner_bps": float(pos.sum()) if len(pos) else 0.0, "loser_bps": float(neg.sum()) if len(neg) else 0.0, "loss_bps_abs": float(-neg.sum()) if len(neg) else 0.0, "profit_factor": float(pos.sum() / abs(neg.sum())) if len(neg) and neg.sum() else None, "max_drawdown_bps": float(np.max(peak[1:] - equity)) if len(a) else 0.0, "worst_loss_bps": float(a.min()) if len(a) else None, "median_bps": float(np.median(a)) if len(a) else None}


def _one(trade: dict[str, Any], path: pd.DataFrame, target_bps: float, fraction: float) -> dict[str, Any]:
    if fraction <= 0.0:
        return {"net_return_bps": float(trade["realised_net_bps"]), "gross_return_bps": float(trade["gross_return_bps"]), "target_hit": False, "target_bar": None, "exit_reason": str(trade["exit_reason"]), "remainder_gross_bps": float(trade["gross_return_bps"])}
    e = float(trade["entry_price"])
    stop = e * 0.90
    target = e * (1.0 + target_bps / 10000.0)
    fees = float(trade.get("fees_bps", 0.0))
    slip = float(trade.get("slippage_bps", 0.0))
    p = path.sort_values("bar_offset")
    target_hit = False
    target_bar = None
    remainder_gross = None
    exit_reason = str(trade["exit_reason"])
    for row in p.itertuples(index=False):
        low, high, op, close = float(row.low), float(row.high), float(row.open), float(row.close)
        offset = int(row.bar_offset)
        # Stop protection is active from entry and has same-bar priority.
        if np.isfinite(low) and low <= stop:
            remainder_gross = _ret(op if op <= stop else stop, e)
            exit_reason = "HARD_STOP"
            break
        # No normal target on the entry candle.
        if not target_hit and offset > 0 and np.isfinite(high) and high >= target:
            target_hit = True
            target_bar = offset
            continue
        if target_hit:
            # The remaining leg keeps the original path; a later stop exits it.
            if np.isfinite(low) and low <= stop:
                remainder_gross = _ret(op if op <= stop else stop, e)
                exit_reason = "PARTIAL_TARGET_THEN_STOP"
                break
    if remainder_gross is None:
        # The path ends at the frozen scheduled exit for non-stop trades.
        remainder_gross = float(trade["gross_return_bps"])
    target_gross = target_bps if target_hit else 0.0
    gross = (fraction * target_gross + (1.0 - fraction) * remainder_gross) if target_hit else remainder_gross
    net = gross - fees - slip
    return {"net_return_bps": float(net), "gross_return_bps": float(gross), "target_hit": bool(target_hit), "target_bar": target_bar, "exit_reason": exit_reason, "remainder_gross_bps": float(remainder_gross)}


def _result(name: str, target: float, fraction: float, trades: pd.DataFrame, paths: dict[str, pd.DataFrame], latest: pd.Timestamp, earliest: pd.Timestamp) -> dict[str, Any]:
    rows = []
    for record in trades.to_dict("records"):
        replay = _one(record, paths[str(record["trade_id"])], target, fraction)
        rows.append({"trade_id": record["trade_id"], "signal_time": record["signal_time"], "label": record["label"], "base_net_return_bps": float(record["realised_net_bps"]), **replay})
    frame = pd.DataFrame(rows).sort_values("signal_time")
    base = frame.base_net_return_bps.to_numpy(float)
    changed = frame.net_return_bps.to_numpy(float)
    ts = pd.to_datetime(frame.signal_time, utc=True)
    recent = frame[ts >= latest - pd.Timedelta(days=120)]
    holdout = frame[ts >= earliest + (latest - earliest) * 0.70]
    loser_saved = frame[(frame.base_net_return_bps < 0) & (frame.net_return_bps > frame.base_net_return_bps + 1e-9)]
    winner_sacrificed = frame[(frame.base_net_return_bps > 0) & (frame.net_return_bps < frame.base_net_return_bps - 1e-9)]
    return {"name": name, "target_bps": target, "partial_fraction": fraction, "full": _summary(changed), "recent_120d": _summary(recent.net_return_bps), "holdout_30pct": _summary(holdout.net_return_bps), "stress_30bps": _summary(changed - 30.0), "delta_vs_baseline_bps": float(changed.sum() - base.sum()), "loser_saved_count": int(len(loser_saved)), "loser_saved_bps": float((loser_saved.net_return_bps - loser_saved.base_net_return_bps).sum()), "winner_sacrificed_count": int(len(winner_sacrificed)), "winner_sacrificed_bps": float((winner_sacrificed.net_return_bps - winner_sacrificed.base_net_return_bps).sum()), "loss_save_to_winner_cost_ratio": float((loser_saved.net_return_bps - loser_saved.base_net_return_bps).sum() / abs((winner_sacrificed.net_return_bps - winner_sacrificed.base_net_return_bps).sum())) if len(winner_sacrificed) else None, "target_hit_count": int(frame.target_hit.sum()), "target_hit_winner_count": int(frame.loc[frame.target_hit, "base_net_return_bps"].gt(0).sum()), "target_hit_median_bar": float(frame.loc[frame.target_hit, "target_bar"].median()) if frame.target_hit.any() else None, "exit_reason_counts": frame.exit_reason.value_counts().to_dict(), "fixed_signal_set_warning": "partial exits do not reopen signals; canonical replay required"}


def run(*, save_path: Path = SAVE) -> dict[str, Any]:
    trades = pd.read_csv(TRADES)
    paths_frame = pd.read_csv(PATHS)
    paths = {str(tid): group for tid, group in paths_frame.groupby("trade_id", sort=False)}
    trades["signal_time"] = pd.to_datetime(trades["signal_time"], utc=True)
    latest, earliest = trades.signal_time.max(), trades.signal_time.min()
    results = []
    for target in (300.0, 500.0, 800.0, 1000.0, 1500.0):
        for fraction in (0.25, 0.50):
            results.append(_result(f"partial_target_{int(target)}bps_{int(fraction*100)}pct", target, fraction, trades, paths, latest, earliest))
    base = _result("baseline", 0.0, 0.0, trades, paths, latest, earliest)
    report = {"schema_version": "long_50k_partial_target_research_v1", "report": "LONG_50K_PARTIAL_TARGET_RESEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "source": {"trades_path": str(TRADES), "paths_path": str(PATHS), "trade_count": int(len(trades)), "timeframe": "1h", "hard_stop_bps": 1000, "entry_candle_target_disallowed": True}, "baseline": base, "results": results, "interpretation": "A partial target is only useful if it preserves late-strength winners while improving loss control. These are fixed-signal diagnostics; a promising result requires canonical replay and a mechanism-derived target, not a free bps threshold."}
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(SAVE))
    args = parser.parse_args()
    report = run(save_path=Path(args.save))
    print(json.dumps(sorted(report["results"], key=lambda r: r["delta_vs_baseline_bps"], reverse=True), ensure_ascii=False, indent=2))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
