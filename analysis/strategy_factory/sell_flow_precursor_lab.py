# -*- coding: utf-8 -*-
"""Pre-breakdown sell-flow precursor lab for SOL 1h.

This module investigates the causal state before the accepted sell-flow
breakdown motif. It is research-only and deliberately refuses to treat
lookahead shifts as executable signals.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.accepted_forced_flow_lab import (  # noqa: E402
    RECENT_DAYS,
    _json_safe,
    _motif_config,
    _recent_trades,
    build_frames,
    candidates,
)
from analysis.strategy_factory.motif_backtest import run_motif_backtest  # noqa: E402


SHIFT_BARS = (-6, -4, -2, 0, 1, 2, 4)


def _safe_pf(trades: pd.DataFrame) -> float | None:
    if trades.empty:
        return None
    losses = abs(float(trades.loc[trades["pnl"] < 0, "pnl"].sum()))
    if losses <= 0:
        return None
    return float(trades.loc[trades["pnl"] > 0, "pnl"].sum() / losses)


def _trade_summary(frame: pd.DataFrame, signal: pd.Series, *, recent_start: pd.Timestamp, exit_bars: int = 24) -> dict[str, Any]:
    _, trades = run_motif_backtest(frame, signal.fillna(False).astype(bool), default_side="SHORT", config=_motif_config(exit_bars))
    recent = _recent_trades(trades, recent_start)
    if recent.empty:
        return {
            "signals_recent": int((signal.fillna(False).astype(bool) & (frame.index >= recent_start)).sum()),
            "trades": 0,
            "total_pnl_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "mfe_mae_ratio": None,
            "avg_net_bps": None,
        }
    avg_mae = float(recent["mae_bps"].mean())
    return {
        "signals_recent": int((signal.fillna(False).astype(bool) & (frame.index >= recent_start)).sum()),
        "trades": int(len(recent)),
        "total_pnl_pct": float(recent["pnl"].sum() / 10_000.0 * 100.0),
        "profit_factor": _safe_pf(recent),
        "win_rate": float((recent["pnl"] > 0).mean()),
        "mfe_mae_ratio": float(recent["mfe_bps"].mean() / avg_mae) if avg_mae > 0 else None,
        "avg_net_bps": float(recent["net_return_bps"].mean()),
    }


def build_precursor_rules(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Return frozen causal precursor candidates.

    All levels use prior/shifted values and all conditions are known only after
    the signal candle closes. Entry is still N+1 open through motif_backtest.
    """

    prior6_low = frame["low"].rolling(6, min_periods=4).min().shift(1)
    mid20 = (frame["high20_prev"] + frame["low20_prev"]) / 2.0
    range20 = (frame["high20_prev"] - frame["low20_prev"]).replace(0.0, pd.NA)
    position20 = ((frame["close"] - frame["low20_prev"]) / range20).astype(float)
    close_location_2h = frame["close_location"].rolling(2, min_periods=2).mean()
    taker_buy_falling_3h = frame["taker_buy_ratio"].rolling(3, min_periods=3).apply(
        lambda values: 1.0 if values[-1] < values[0] else 0.0,
        raw=True,
    ).astype(bool)

    accepted_down = frame["accepted_down"].fillna(False).astype(bool)
    no_sell_spike = frame["agg_large_sell_quote_50k"] <= frame["large_sell_p90_240"]
    no_multi_bar_sell_pressure = ~frame["multi_bar_sell_pressure"].fillna(False).astype(bool)

    early6_pressure_no_accept = (
        (~accepted_down)
        & (frame["close"] <= prior6_low)
        & (frame["close_location"] <= 0.50)
        & (frame["large_delta_6"] <= -0.06)
    )
    quiet_midrange_arm = (
        (~accepted_down)
        & no_sell_spike
        & no_multi_bar_sell_pressure
        & (frame["range_expansion_ratio"] <= 1.20)
        & position20.between(0.25, 0.85)
        & frame["close_location"].between(0.35, 0.85)
    )
    armed_recently = pd.Series(False, index=frame.index)
    for lag in range(1, 7):
        armed_recently |= quiet_midrange_arm.shift(lag).fillna(False)

    return {
        "upper_range_weak_close_short": (
            (~accepted_down)
            & (((frame["close"] - mid20) / frame["atr14"].replace(0.0, pd.NA)) >= 1.0)
            & (frame["close_location"] <= 0.35)
        ),
        "upper_range_quiet_expansion_short": (
            (~accepted_down)
            & (((frame["close"] - mid20) / frame["atr14"].replace(0.0, pd.NA)) >= 1.0)
            & (frame["range_expansion_ratio"] <= 0.60)
        ),
        "upper_range_quiet_weak_close_sniper": (
            (~accepted_down)
            & (position20 >= 0.65)
            & (frame["range_expansion_ratio"] <= 0.60)
            & (frame["close_location"] <= 0.35)
        ),
        "hidden_distribution_rally_fade": (
            (~accepted_down)
            & (frame["close"] > frame["open"])
            & (frame["close_location"] >= 0.50)
            & (frame["large_delta_ratio_50k"] <= -0.10)
            & (frame["taker_buy_ratio"] <= 0.48)
        ),
        "hidden_distribution_rally_fade_mid": (
            (~accepted_down)
            & (frame["close"] > frame["open"])
            & (frame["close_location"] >= 0.50)
            & (frame["large_delta_ratio_50k"] <= -0.05)
            & (frame["taker_buy_ratio"] <= 0.49)
        ),
        "quiet_midrange_arm_then_early6_pressure": early6_pressure_no_accept & armed_recently,
        "early6_pressure_no_accept": early6_pressure_no_accept,
        "failed_mid20_reclaim": (
            (~accepted_down)
            & (frame["high"] >= mid20)
            & (frame["close"] < mid20)
            & (frame["taker_buy_ratio"] >= 0.50)
            & (frame["range_expansion_ratio"] <= 1.30)
        ),
        "pre_breakdown_deterioration": (
            (~accepted_down)
            & (frame["close_location"] <= 0.45)
            & (frame["taker_buy_ratio"] <= 0.49)
            & (frame["large_delta_6"] <= -0.05)
            & (frame["range_expansion_ratio"] <= 1.20)
        ),
        "buyer_exhaustion_before_accept": (
            (~accepted_down)
            & taker_buy_falling_3h
            & (frame["delta_ratio"].rolling(3, min_periods=3).sum() < 0)
            & (close_location_2h <= 0.50)
            & (frame["large_delta_ratio_50k"] < 0)
            & (frame["range_expansion_ratio"] <= 1.20)
        ),
    }


def _base_signal(frame: pd.DataFrame) -> pd.Series:
    spec = [
        item
        for item in candidates()
        if item.symbol == "SOL" and item.name == "multi_bar_sell_pressure_acceptance_short"
    ][0]
    return spec.fn(frame).fillna(False).astype(bool)


def _shift_curve(frame: pd.DataFrame, signal: pd.Series, *, recent_start: pd.Timestamp) -> list[dict[str, Any]]:
    rows = []
    for shift in SHIFT_BARS:
        shifted = signal.shift(shift).fillna(False).astype(bool)
        row = _trade_summary(frame, shifted, recent_start=recent_start)
        row["shift"] = shift
        rows.append(row)
    return rows


def _classify(summary: dict[str, Any], shift_curve: list[dict[str, Any]]) -> tuple[str, list[str]]:
    failed = []
    if summary["trades"] < 50:
        failed.append("sample")
    if summary["total_pnl_pct"] <= 0:
        failed.append("pnl")
    if summary["profit_factor"] is None or summary["profit_factor"] < 1.20:
        failed.append("profit_factor")
    if summary["mfe_mae_ratio"] is None or summary["mfe_mae_ratio"] < 1.20:
        failed.append("mfe_mae")

    base_pnl = summary["total_pnl_pct"]
    better = [
        row["shift"]
        for row in shift_curve
        if row["shift"] != 0 and row["total_pnl_pct"] >= base_pnl
    ]
    if better:
        failed.append("shifted_controls_competitive")

    if failed == ["shifted_controls_competitive"]:
        return "ENTRY_IDENTITY_RESEARCH_MORE", failed
    if failed:
        return "PRECURSOR_REJECT_OR_RESEARCH_MORE", failed
    return "PRECURSOR_PASS_RESEARCH_ONLY", []


def build_report() -> dict[str, Any]:
    frame = build_frames()["SOL"]
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    base = _base_signal(frame)
    rules = build_precursor_rules(frame)

    base_shift_curve = _shift_curve(frame, base, recent_start=recent_start)
    results = []
    for name, signal in rules.items():
        signal = signal.fillna(False).astype(bool)
        summary = _trade_summary(frame, signal, recent_start=recent_start)
        shift_curve = _shift_curve(frame, signal, recent_start=recent_start)
        decision, failed = _classify(summary, shift_curve)
        results.append(
            {
                "name": name,
                "definition": {
                    "side": "SHORT",
                    "entry_contract": "closed 1h signal candle N -> N+1 open",
                    "exit": "fixed 24h",
                    "research_note": "causal precursor candidate; not a live strategy",
                },
                "recent_180d": summary,
                "shift_curve": shift_curve,
                "decision": decision,
                "failed_checks": failed,
            }
        )

    results.sort(key=lambda row: row["recent_180d"]["total_pnl_pct"], reverse=True)
    return {
        "schema_version": "sell_flow_precursor_lab_v1",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "hypothesis": "accepted sell-flow breakdown base signal is late; search for causal pre-acceptance precursor",
        "base_signal_shift_curve": base_shift_curve,
        "results": results,
        "conclusion": {
            "best_current_formula": results[0]["name"] if results else None,
            "status": "FORMULATED_BUT_NOT_VALIDATED",
            "reason": "best causal precursor improves base timing but shifted controls remain competitive",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SOL sell-flow precursor lab")
    parser.add_argument("--save", default="analysis/reports/sell_flow_precursor_lab_report.json")
    args = parser.parse_args()

    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    print("SOL_SELL_FLOW_PRECURSOR_LAB")
    for row in report["results"]:
        recent = row["recent_180d"]
        print(
            f"{row['name']}: {row['decision']} trades={recent['trades']} "
            f"pnl={recent['total_pnl_pct']:.2f}% pf={recent['profit_factor']} "
            f"failed={','.join(row['failed_checks'])}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
