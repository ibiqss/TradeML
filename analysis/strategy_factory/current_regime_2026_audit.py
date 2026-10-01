# -*- coding: utf-8 -*-
"""Audit the frozen SHORT portfolio specifically inside the 2026 regime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.btc_funding_carry_strategy import _json_safe


TARGET_START = pd.Timestamp("2026-01-01")
BASE_SCENARIO = "equal_sleeve_no_compound"
STRESS_SCENARIO = "equal_sleeve_no_compound_extra_20bps"


def _summary(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {
            "trades": 0,
            "pnl_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
        }
    pnl = pd.to_numeric(frame["portfolio_pnl"], errors="coerce").fillna(0.0)
    wins = float(pnl[pnl > 0.0].sum())
    losses = abs(float(pnl[pnl < 0.0].sum()))
    return {
        "trades": int(len(frame)),
        "pnl_pct": float(pnl.sum() / 100.0),
        "profit_factor": float(wins / losses) if losses > 0.0 else None,
        "win_rate": float((pnl > 0.0).mean()),
    }


def _period_rows(frame: pd.DataFrame, frequency: str) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    periods = frame["entry_time"].dt.to_period(frequency)
    for period, group in frame.groupby(periods):
        rows[str(period)] = _summary(group)
    return rows


def build_report(
    trades_path: str | Path = "analysis/reports/regime_portfolio_execution_trades.parquet",
    inventory_path: str | Path = "analysis/reports/short_strategy_inventory_report.json",
) -> dict[str, Any]:
    trades = pd.read_parquet(trades_path)
    trades["entry_time"] = pd.to_datetime(trades["entry_time"])
    target = trades[
        trades["accepted"].fillna(False)
        & (trades["entry_time"] >= TARGET_START)
    ].copy()
    base = target[target["scenario"] == BASE_SCENARIO].copy()
    stress = target[target["scenario"] == STRESS_SCENARIO].copy()
    inventory = json.loads(Path(inventory_path).read_text(encoding="utf-8"))
    control_pass = int(inventory.get("counts", {}).get("core", 0))
    control_fail = sum(
        row.get("individual_shift_random_controls") == "FAIL"
        for row in inventory.get("inventory", [])
    )

    base_summary = _summary(base)
    stress_summary = _summary(stress)
    months = _period_rows(base, "M")
    quarters = _period_rows(base, "Q")
    by_symbol = {
        str(symbol): _summary(group)
        for symbol, group in base.groupby("symbol")
    }
    by_sleeve = {
        str(sleeve): _summary(group)
        for sleeve, group in base.groupby("sleeve")
    }
    positive_quarters = sum(row["pnl_pct"] > 0.0 for row in quarters.values())
    completed_quarters = [
        key for key in quarters if key in {"2026Q1", "2026Q2"}
    ]
    gates = {
        "2026_base_positive": base_summary["pnl_pct"] > 0.0,
        "2026_stress_positive": stress_summary["pnl_pct"] > 0.0,
        "q1_positive": quarters.get("2026Q1", {}).get("pnl_pct", 0.0) > 0.0,
        "q2_positive": quarters.get("2026Q2", {}).get("pnl_pct", 0.0) > 0.0,
        "minimum_300_trades": base_summary["trades"] >= 300,
        "at_least_one_exact_control_sleeve": control_pass >= 1,
    }
    execution_pass = all(
        gates[key]
        for key in (
            "2026_base_positive",
            "2026_stress_positive",
            "q1_positive",
            "q2_positive",
            "minimum_300_trades",
        )
    )
    decision = (
        "2026_REGIME_STRATEGY_VALIDATED"
        if execution_pass and gates["at_least_one_exact_control_sleeve"]
        else (
            "PROFITABLE_2026_REGIME_EXPOSURE_NOT_INDEPENDENT_TIMING_EDGE"
            if execution_pass
            else "2026_REGIME_STRATEGY_FAILED"
        )
    )
    return {
        "schema_version": "current_regime_2026_audit_v1",
        "report": "SOL_BTC_ETH_2026_SHORT_REGIME_AUDIT",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "target_start": TARGET_START.isoformat(),
        "target_end": base["entry_time"].max().isoformat() if not base.empty else None,
        "base": base_summary,
        "stress_extra_20bps": stress_summary,
        "months": months,
        "quarters": quarters,
        "completed_quarters": completed_quarters,
        "positive_quarters": int(positive_quarters),
        "by_symbol": by_symbol,
        "by_sleeve": by_sleeve,
        "control_evidence": {
            "exact_control_passing_sleeves": control_pass,
            "exact_control_failing_sleeves": int(control_fail),
            "interpretation": "The portfolio monetizes the 2026 bearish regime, but current entries do not prove timing-specific alpha over matched bars in that regime.",
        },
        "gates": gates,
        "failed_gates": [key for key, value in gates.items() if not value],
        "decision": decision,
        "next_action": (
            "DEFINE_CAUSAL_2026_REGIME_STATE_AND_VALIDATE_EXPOSURE_TRANSITIONS"
            if decision
            == "PROFITABLE_2026_REGIME_EXPOSURE_NOT_INDEPENDENT_TIMING_EDGE"
            else "NONE"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trades",
        default="analysis/reports/regime_portfolio_execution_trades.parquet",
    )
    parser.add_argument(
        "--inventory",
        default="analysis/reports/short_strategy_inventory_report.json",
    )
    parser.add_argument(
        "--save",
        default="analysis/reports/current_regime_2026_audit_report.json",
    )
    args = parser.parse_args()
    report = build_report(args.trades, args.inventory)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"{report['report']} decision={report['decision']} "
        f"base={report['base']['pnl_pct']:.2f}% "
        f"stress={report['stress_extra_20bps']['pnl_pct']:.2f}% "
        f"failed={','.join(report['failed_gates'])}"
    )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
