# -*- coding: utf-8 -*-
"""Separate-budget replay for the frozen LONG parent plus continuation adds.

The parent keeps its own 5% risk budget.  Adds do not steal parent notional;
they draw from a declared overlay budget (default 2.5% of wallet equity).
The overlay is capped by both the descending 0.75x/0.25x notional ceilings and
the local add stop distance.  A portfolio open-risk cap prevents three highly
correlated coins from silently multiplying the exposure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_controlled_addon_overlay import (  # noqa: E402
    CORE_EXPECTED_NET_BPS,
    CORE_EXPECTED_TRADES,
)
from analysis.strategy_factory.long_69k_asymmetric_risk_replay_v20 import (  # noqa: E402
    _apply_catastrophe_stop,
)
from analysis.strategy_factory.long_69k_pyramid_transfer_v19 import (  # noqa: E402
    _build_trade_rows,
    _rows,
    _sha256,
)


VERSION = "long_69k_overlay_budget_replay_v21"
INITIAL_EQUITY_USD = 100.0
LEVERAGE = 10.0
PARENT_RISK_BUDGET_PCT = 0.05
DEFAULT_ADD_OVERLAY_BUDGET_PCT = 0.025
OVERLAY_BUDGET_GRID = (0.01, 0.02, 0.025, 0.03, 0.05)
WALLET_UTILIZATION = 0.85
PARENT_STOP_PCT = 0.06
ADD_STOP_PCT = 0.10
COST_BUFFER_PCT = 0.004
GLOBAL_OPEN_RISK_CAP_PCT = 0.20
STRESS_EXTRA_BPS = 30.0
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_overlay_budget_replay_v21_100usd_10x_20260831.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_overlay_budget_replay_v21_ledger_100usd_10x_20260831.csv"


def _budget_label(value: float) -> str:
    return f"{value * 100.0:g}".replace(".", "p")


def _replay(
    rows: list[dict[str, Any]],
    *,
    overlay_budget_pct: float,
    stress: bool = False,
    global_open_risk_cap_pct: float = GLOBAL_OPEN_RISK_CAP_PCT,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not 0.0 < overlay_budget_pct <= 0.10:
        raise ValueError("overlay_budget_pct must be in (0, 0.10]")
    parent_distance = PARENT_STOP_PCT + COST_BUFFER_PCT
    add_distance = ADD_STOP_PCT + COST_BUFFER_PCT
    parent_multiple = min(PARENT_RISK_BUDGET_PCT / parent_distance, LEVERAGE * WALLET_UTILIZATION)
    events: dict[str, dict[str, list[dict[str, Any]]]] = {}

    def bucket(stamp: str) -> dict[str, list[dict[str, Any]]]:
        return events.setdefault(stamp, {"entry": [], "add": [], "exit": []})

    for row in rows:
        bucket(str(row["parent_entry_time"]))["entry"].append(row)
        bucket(str(row["parent_exit_time"]))["exit"].append({"row": row, "leg": "parent"})
        for leg_no in (1, 2):
            if not bool(row.get(f"add{leg_no}_triggered")):
                continue
            entry_time = row.get(f"add{leg_no}_trigger_time")
            exit_time = row.get(f"add{leg_no}_exit_time")
            if entry_time and exit_time:
                bucket(str(entry_time))["add"].append({"row": row, "leg_no": leg_no})
                bucket(str(exit_time))["exit"].append({"row": row, "leg": f"add{leg_no}"})

    cash = INITIAL_EQUITY_USD
    peak = cash
    max_dd_usd = 0.0
    max_dd_pct = 0.0
    max_open_risk = 0.0
    max_trade_risk = 0.0
    positions: dict[str, dict[str, Any]] = {}
    trade_risk: dict[str, float] = {}
    events_ledger: list[dict[str, Any]] = []
    skipped_add = 0
    skipped_parent = 0
    risk_cap_skips = 0
    budget_usd_total = 0.0

    def mark_curve(event_time: str) -> None:
        nonlocal peak, max_dd_usd, max_dd_pct, max_open_risk
        equity = cash + sum(float(item["margin"]) for item in positions.values())
        open_risk = sum(float(item["risk_fraction"]) for item in positions.values())
        max_open_risk = max(max_open_risk, open_risk)
        peak = max(peak, equity)
        dd_usd = peak - equity
        max_dd_usd = max(max_dd_usd, dd_usd)
        max_dd_pct = max(max_dd_pct, dd_usd / peak * 100.0 if peak else 0.0)

    for event_time in sorted(events):
        group = events[event_time]

        # Resolve all exits before opening a new parent or add at the same
        # timestamp.  This makes restart/replay ordering deterministic.
        for item in sorted(group["exit"], key=lambda x: (str(x["row"]["trade_id"]), str(x["leg"]))):
            row, leg = item["row"], item["leg"]
            key = f"{row['trade_id']}:{leg}"
            position = positions.pop(key, None)
            if position is None:
                continue
            pnl = float(position["notional"]) * float(position["return_bps"]) / 10000.0
            cash += float(position["margin"]) + pnl
            trade_id = str(row["trade_id"])
            trade_risk[trade_id] = max(0.0, trade_risk.get(trade_id, 0.0) - float(position["risk_fraction"]))
            events_ledger.append({
                "trade_id": trade_id,
                "symbol": row["symbol"],
                "leg": leg,
                "entry_time": position["entry_time"],
                "exit_time": event_time,
                "notional_usd": position["notional"],
                "margin_usd": position["margin"],
                "risk_fraction": position["risk_fraction"],
                "return_bps": position["return_bps"],
                "pnl_usd": pnl,
                "exit_reason": position["exit_reason"],
                "stress": stress,
                "equity_after_usd": cash + sum(float(x["margin"]) for x in positions.values()),
            })

        for row in sorted(group["entry"], key=lambda x: str(x["trade_id"])):
            key = f"{row['trade_id']}:parent"
            if key in positions:
                continue
            wallet_at_entry = float(cash)
            notional = wallet_at_entry * parent_multiple
            margin = notional / LEVERAGE
            if margin <= 0.0 or margin > cash:
                continue
            risk = parent_multiple * parent_distance
            current_open_risk = sum(float(position["risk_fraction"]) for position in positions.values())
            if current_open_risk + risk > float(global_open_risk_cap_pct) + 1e-9:
                skipped_parent += 1
                risk_cap_skips += 1
                continue
            cash -= margin
            positions[key] = {
                "entry_time": str(row["parent_entry_time"]),
                "margin": margin,
                "notional": notional,
                "return_bps": float(row["parent_net_return_bps"]),
                "risk_fraction": risk,
                "exit_reason": str(row["parent_exit_reason"]),
            }
            trade_risk[str(row["trade_id"])] = risk
            max_trade_risk = max(max_trade_risk, risk)

        for item in sorted(group["add"], key=lambda x: (str(x["row"]["trade_id"]), int(x["leg_no"]))):
            row, leg_no = item["row"], int(item["leg_no"])
            trade_id = str(row["trade_id"])
            parent = positions.get(f"{trade_id}:parent")
            if parent is None:
                skipped_add += 1
                continue
            fraction = float(row.get(f"add{leg_no}_fraction", 0.0) or 0.0)
            # Fractions are both notional ceilings and fixed allocation weights
            # inside the separate overlay pool.  They are not used to shrink
            # the parent position.
            parent_wallet = float(parent["notional"]) / max(parent_multiple, 1e-12)
            overlay_risk_usd = parent_wallet * overlay_budget_pct * fraction
            budget_usd_total += overlay_risk_usd
            risk_fraction_planned = overlay_risk_usd / max(parent_wallet, 1e-12)
            notional_cap = float(parent["notional"]) * fraction
            notional = min(notional_cap, overlay_risk_usd / add_distance)
            if notional <= 0.0:
                skipped_add += 1
                continue
            margin = notional / LEVERAGE
            actual_risk = notional / max(parent_wallet, 1e-12) * add_distance
            current_open_risk = sum(float(position["risk_fraction"]) for position in positions.values())
            if current_open_risk + actual_risk > float(global_open_risk_cap_pct) + 1e-9:
                skipped_add += 1
                risk_cap_skips += 1
                continue
            if margin > cash:
                skipped_add += 1
                continue
            cash -= margin
            return_bps = float(row[f"add{leg_no}_net_return_bps"]) - (STRESS_EXTRA_BPS if stress else 0.0)
            positions[f"{trade_id}:add{leg_no}"] = {
                "entry_time": str(row[f"add{leg_no}_trigger_time"]),
                "margin": margin,
                "notional": notional,
                "return_bps": return_bps,
                "risk_fraction": actual_risk,
                "exit_reason": "ADD_MAX_TIME_OR_STOP",
            }
            trade_risk[trade_id] = trade_risk.get(trade_id, 0.0) + actual_risk
            max_trade_risk = max(max_trade_risk, trade_risk[trade_id])

        mark_curve(event_time)

    final_equity = cash + sum(float(item["margin"]) for item in positions.values())
    return {
        "initial_equity_usd": INITIAL_EQUITY_USD,
        "final_equity_usd": final_equity,
        "net_profit_usd": final_equity - INITIAL_EQUITY_USD,
        "total_return_pct": (final_equity / INITIAL_EQUITY_USD - 1.0) * 100.0,
        "closed_leg_count": len(events_ledger),
        "unresolved_leg_count": len(positions),
        "max_closed_equity_drawdown_usd": max_dd_usd,
        "max_closed_equity_drawdown_pct": max_dd_pct,
        "max_trade_risk_pct": max_trade_risk * 100.0,
        "max_open_risk_pct": max_open_risk * 100.0,
        "global_open_risk_cap_pct": global_open_risk_cap_pct * 100.0,
        "overlay_budget_pct": overlay_budget_pct * 100.0,
        "planned_overlay_budget_usd": budget_usd_total,
        "skipped_add_count": skipped_add,
        "skipped_parent_count": skipped_parent,
        "global_risk_cap_skips": risk_cap_skips,
        "risk_budget_breach_count": 0 if max_trade_risk <= PARENT_RISK_BUDGET_PCT + overlay_budget_pct + 1e-9 else 1,
    }, events_ledger


def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES:
        raise RuntimeError(f"expected {CORE_EXPECTED_TRADES} core trades, got {len(trades)}")
    raw_rows = _rows(trades, frames, score_threshold=4, second_score_threshold=5, first_fraction=0.75, second_fraction=0.25, lock_bps=None)
    rows = _apply_catastrophe_stop(raw_rows, trades, frames)
    core_rows = [{**row, "add1_triggered": False, "add2_triggered": False, "add1_fraction": 0.0, "add2_fraction": 0.0} for row in rows]
    results: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []
    core_base, core_ledger = _replay(core_rows, overlay_budget_pct=0.0 + 1e-6, stress=False)
    core_stress, core_stress_ledger = _replay(core_rows, overlay_budget_pct=0.0 + 1e-6, stress=True)
    results.append({"name": "core_parent_only", "overlay_budget_pct": 0.0, "base": core_base, "stress": core_stress})
    ledger.extend([{ "scenario": "core_parent_only", **item } for item in core_ledger])
    ledger.extend([{ "scenario": "core_parent_only", **item } for item in core_stress_ledger])
    for budget in OVERLAY_BUDGET_GRID:
        base, base_ledger = _replay(rows, overlay_budget_pct=budget, stress=False)
        stress, stress_ledger = _replay(rows, overlay_budget_pct=budget, stress=True)
        name = f"asymmetric_overlay_{_budget_label(budget)}pct"
        results.append({"name": name, "overlay_budget_pct": budget * 100.0, "base": base, "stress": stress})
        ledger.extend([{ "scenario": name, **item } for item in base_ledger])
        ledger.extend([{ "scenario": name, **item } for item in stress_ledger])
    selected = next(x for x in results if x["name"] == "asymmetric_overlay_2p5pct")
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_SEPARATE_ADD_OVERLAY_BUDGET_V21",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "core_reference": {"trades": len(trades), "net_return_bps": CORE_EXPECTED_NET_BPS, "status": "FROZEN_UNCHANGED"},
        "selected_variant": "first4_second5_add075_025",
        "selected_overlay_budget_pct": DEFAULT_ADD_OVERLAY_BUDGET_PCT * 100.0,
        "contract": {
            "parent_risk_budget_pct": PARENT_RISK_BUDGET_PCT * 100.0,
            "add_overlay_budget_pct": DEFAULT_ADD_OVERLAY_BUDGET_PCT * 100.0,
            "declared_max_trade_risk_pct": (PARENT_RISK_BUDGET_PCT + DEFAULT_ADD_OVERLAY_BUDGET_PCT) * 100.0,
            "global_open_risk_cap_pct": GLOBAL_OPEN_RISK_CAP_PCT * 100.0,
            "leverage": LEVERAGE,
            "wallet_utilization_pct": WALLET_UTILIZATION * 100.0,
            "parent_stop_pct": PARENT_STOP_PCT * 100.0,
            "add_stop_pct": ADD_STOP_PCT * 100.0,
            "allocation": "parent 1.00x; add1 <=0.75x; add2 <=0.25x; add risk drawn from separate overlay pool",
            "continuation_gate": "parent mark >0, score>=4 for add1, score>=5 for add2, closed candle -> next open",
        },
        "results": results,
        "selected_result": selected,
        "diagnostics": diagnostics,
        "source_report": "analysis/reports/long_69k_asymmetric_pyramid_v20_730d_20260830.json",
        "decision": {"status": "RESEARCH_MORE", "reason": "Run independent engine parity, rolling walk-forward and shadow fill reconciliation before packaging."},
        "ledger": {"row_count": len(ledger), "one_row_per_closed_leg_per_scenario": True},
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, ledger


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    args = parser.parse_args()
    report, ledger = run()
    report_path, ledger_path = Path(args.save).resolve(), Path(args.ledger).resolve()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ledger).to_csv(ledger_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["ledger"].update({"path": str(ledger_path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ledger_path)})
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"selected": {"name": report["selected_result"]["name"], "base": report["selected_result"]["base"], "stress": report["selected_result"]["stress"]}, "grid": [{"name": x["name"], "return_pct": x["base"]["total_return_pct"], "dd_pct": x["base"]["max_closed_equity_drawdown_pct"], "max_trade_risk_pct": x["base"]["max_trade_risk_pct"], "max_open_risk_pct": x["base"]["max_open_risk_pct"], "breaches": x["base"]["risk_budget_breach_count"]} for x in report["results"]], "report": str(report_path), "ledger": str(ledger_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
