# -*- coding: utf-8 -*-
"""Upper-range reversion lab for 1h SOL/BTC/ETH.

Research-only scan for the recent regime where assets pushed into the upper
part of their 20h range but failed to expand or close strongly. This is a
mechanism probe, not a live strategy or strategy candidate generator.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.accepted_forced_flow_lab import _json_safe, _motif_config, build_frames  # noqa: E402
from analysis.strategy_factory.motif_backtest import run_motif_backtest  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
RECENT_DAYS = 180
HOLDOUT_DAYS = 120


def build_upper_range_rules(frame: pd.DataFrame) -> dict[str, pd.Series]:
    range20 = (frame["high20_prev"] - frame["low20_prev"]).replace(0.0, np.nan)
    position20 = ((frame["close"] - frame["low20_prev"]) / range20).astype(float)
    mid20 = (frame["high20_prev"] + frame["low20_prev"]) / 2.0
    dist_mid_atr = (frame["close"] - mid20) / frame["atr14"].replace(0.0, np.nan)
    accepted_down = frame["accepted_down"].fillna(False).astype(bool)

    return {
        "upper_range_weak_close_short": (
            (~accepted_down)
            & (dist_mid_atr >= 1.0)
            & (frame["close_location"] <= 0.35)
        ),
        "upper_range_quiet_expansion_short": (
            (~accepted_down)
            & (dist_mid_atr >= 1.0)
            & (frame["range_expansion_ratio"] <= 0.60)
        ),
        "upper_range_quiet_weak_close_sniper": (
            (~accepted_down)
            & (position20 >= 0.65)
            & (frame["range_expansion_ratio"] <= 0.60)
            & (frame["close_location"] <= 0.35)
        ),
        "upper_range_weak_close_not_asia_short": (
            (~accepted_down)
            & (dist_mid_atr >= 1.0)
            & (frame["close_location"] <= 0.35)
            & (frame["session"] != "Asia")
        ),
    }


def _summarize(trades: pd.DataFrame, start: pd.Timestamp | None = None) -> dict[str, Any]:
    sub = trades.copy()
    if start is not None and not sub.empty:
        sub = sub[pd.to_datetime(sub["signal_time"]) >= start]
    if sub.empty:
        return {
            "trades": 0,
            "total_pnl_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "mfe_mae_ratio": None,
            "max_drawdown_pct": 0.0,
            "avg_net_bps": None,
        }
    pnl = sub["pnl"].astype(float)
    losses = abs(float(pnl[pnl < 0].sum()))
    equity = 10_000.0 + pnl.cumsum()
    drawdown = ((equity.cummax() - equity) / equity.cummax()).fillna(0.0)
    avg_mae = float(sub["mae_bps"].mean())
    return {
        "trades": int(len(sub)),
        "total_pnl_pct": float(pnl.sum() / 10_000.0 * 100.0),
        "profit_factor": float(pnl[pnl > 0].sum() / losses) if losses > 0 else None,
        "win_rate": float((pnl > 0).mean()),
        "mfe_mae_ratio": float(sub["mfe_bps"].mean() / avg_mae) if avg_mae > 0 else None,
        "max_drawdown_pct": float(drawdown.max() * 100.0),
        "avg_net_bps": float(sub["net_return_bps"].mean()),
    }


def _shift_controls(frame: pd.DataFrame, signal: pd.Series, real_pnl: float, recent_start: pd.Timestamp) -> dict[str, Any]:
    shifted: dict[str, Any] = {}
    better = []
    for shift in (-4, -2, -1, 1, 2, 4):
        _, trades = run_motif_backtest(
            frame,
            signal.shift(shift).fillna(False).astype(bool),
            default_side="SHORT",
            config=_motif_config(24),
        )
        summary = _summarize(trades, recent_start)
        shifted[str(shift)] = summary
        if summary["total_pnl_pct"] >= real_pnl:
            better.append(str(shift))
    return {"better_shifted": better, "shifted": shifted}


def evaluate_symbol(symbol: str, frame: pd.DataFrame) -> list[dict[str, Any]]:
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = frame.index.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    rows = []
    for name, signal in build_upper_range_rules(frame).items():
        signal = signal.fillna(False).astype(bool)
        _, trades = run_motif_backtest(frame, signal, default_side="SHORT", config=_motif_config(24))
        recent = _summarize(trades, recent_start)
        row = {
            "symbol": symbol,
            "rule": name,
            "signals_recent": int((signal & (frame.index >= recent_start)).sum()),
            "full": _summarize(trades),
            "recent_180d": recent,
            "recent_120d": _summarize(trades, holdout_start),
            "shift_controls_recent": _shift_controls(frame, signal, recent["total_pnl_pct"], recent_start),
        }
        row["decision"] = _decision(row)
        rows.append(row)
    return rows


def _decision(row: dict[str, Any]) -> str:
    recent = row["recent_180d"]
    if recent["trades"] < 50:
        return "SAMPLE_LOW_RESEARCH_MORE"
    if recent["total_pnl_pct"] <= 0 or recent["profit_factor"] is None or recent["profit_factor"] < 1.20:
        return "REJECT"
    if row["shift_controls_recent"]["better_shifted"]:
        return "TIMING_RESEARCH_MORE"
    return "UPPER_RANGE_EDGE_RESEARCH_ONLY"


def build_report() -> dict[str, Any]:
    frames = build_frames()
    rows = []
    for symbol in SYMBOLS:
        rows.extend(evaluate_symbol(symbol, frames[symbol]))

    same_rule_sums = {}
    for rule in sorted({row["rule"] for row in rows}):
        selected = [row for row in rows if row["rule"] == rule]
        same_rule_sums[rule] = {
            "sleeve_sum_180d_pnl_pct": float(sum(row["recent_180d"]["total_pnl_pct"] for row in selected)),
            "sleeve_sum_180d_trades": int(sum(row["recent_180d"]["trades"] for row in selected)),
            "sleeve_sum_120d_pnl_pct": float(sum(row["recent_120d"]["total_pnl_pct"] for row in selected)),
            "sleeve_sum_120d_trades": int(sum(row["recent_120d"]["trades"] for row in selected)),
            "note": "Sleeve sum assumes separate equal notional sleeves per symbol; it is not return on pooled capital.",
        }

    rows.sort(key=lambda row: row["recent_180d"]["total_pnl_pct"], reverse=True)
    return {
        "schema_version": "upper_range_reversion_lab_v1",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "contract": "motif-native: closed 1h signal N -> N+1 open, fixed 24h exit, no compounding",
        "results": rows,
        "same_rule_sleeve_sums": same_rule_sums,
        "summary": {
            "best_single": rows[0]["symbol"] + "::" + rows[0]["rule"] if rows else None,
            "best_single_180d_pnl_pct": rows[0]["recent_180d"]["total_pnl_pct"] if rows else None,
            "target_100_200_status": "NOT_YET_SINGLE_EDGE",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Upper-range reversion lab")
    parser.add_argument("--save", default="analysis/reports/upper_range_reversion_lab_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    print("UPPER_RANGE_REVERSION_LAB")
    for row in report["results"]:
        recent = row["recent_180d"]
        print(
            f"{row['symbol']} {row['rule']}: {row['decision']} "
            f"trades={recent['trades']} pnl={recent['total_pnl_pct']:.2f}% "
            f"pf={recent['profit_factor']}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
