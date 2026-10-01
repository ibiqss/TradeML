# -*- coding: utf-8 -*-
"""Wallet replay for the selected asymmetric continuation pyramid.

This is deliberately separate from the bps research report.  It answers the
economic question with the declared 10x / 5% wallet-risk contract: does the
parent keep its base risk, and are the smaller adds included in the same
worst-case risk envelope?  No final MFE or exit outcome is used to admit an
add.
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
from analysis.strategy_factory.long_69k_pyramid_transfer_v19 import (  # noqa: E402
    _add_leg,
    _build_trade_rows,
    _rows,
    _sha256,
)
from analysis.strategy_factory.long_69k_risk_sized_compound_v18 import _net_at_parent_stop  # noqa: E402


VERSION = "long_69k_asymmetric_risk_replay_v20"
INITIAL_EQUITY_USD = 100.0
LEVERAGE = 10.0
RISK_BUDGET_PCT = 0.05
WALLET_UTILIZATION = 0.85
PARENT_STOP_PCT = 0.06
ADD_STOP_PCT = 0.10
COST_BUFFER_PCT = 0.004
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_asymmetric_risk_replay_v20_100usd_10x_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_asymmetric_risk_replay_v20_ledger_100usd_10x_20260830.csv"


def _iso(value: Any) -> str:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.isoformat()


def _replay(rows: list[dict[str, Any]], *, reserve_add_risk: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    parent_distance = PARENT_STOP_PCT + COST_BUFFER_PCT
    add_distance = ADD_STOP_PCT + COST_BUFFER_PCT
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
    positions: dict[str, dict[str, Any]] = {}
    events_ledger: list[dict[str, Any]] = []
    max_combined_risk = 0.0
    max_open_risk = 0.0
    risk_breaches = 0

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

        # Settle exits before entries at the same next-open timestamp.
        for item in sorted(group["exit"], key=lambda x: (str(x["row"]["trade_id"]), str(x["leg"]))):
            row, leg = item["row"], item["leg"]
            key = f"{row['trade_id']}:{leg}"
            position = positions.pop(key, None)
            if position is None:
                continue
            pnl = float(position["notional"]) * float(position["return_bps"]) / 10000.0
            cash += float(position["margin"]) + pnl
            events_ledger.append({
                "trade_id": row["trade_id"], "symbol": row["symbol"], "leg": leg,
                "entry_time": position["entry_time"], "exit_time": event_time,
                "notional_usd": position["notional"], "margin_usd": position["margin"],
                "risk_fraction": position["risk_fraction"], "return_bps": position["return_bps"],
                "pnl_usd": pnl, "exit_reason": position["exit_reason"],
                "reserve_add_risk": reserve_add_risk,
                "equity_after_usd": cash + sum(float(x["margin"]) for x in positions.values()),
            })

        for row in sorted(group["entry"], key=lambda x: str(x["trade_id"])):
            key = f"{row['trade_id']}:parent"
            if key in positions:
                continue
            f1 = float(row.get("add1_fraction", 0.0) or 0.0) if bool(row.get("add1_triggered")) else 0.0
            f2 = float(row.get("add2_fraction", 0.0) or 0.0) if bool(row.get("add2_triggered")) else 0.0
            denominator = parent_distance + (f1 + f2) * add_distance if reserve_add_risk else parent_distance
            notional_multiple = min(RISK_BUDGET_PCT / denominator, LEVERAGE * WALLET_UTILIZATION)
            wallet_at_entry = float(cash)
            notional = wallet_at_entry * notional_multiple
            margin = notional / LEVERAGE
            if margin <= 0.0 or margin > cash:
                continue
            cash -= margin
            parent_risk = notional_multiple * parent_distance
            planned_combined = parent_risk + notional_multiple * (f1 + f2) * add_distance
            max_combined_risk = max(max_combined_risk, planned_combined)
            if planned_combined > RISK_BUDGET_PCT + 1e-9:
                risk_breaches += 1
            positions[key] = {
                "entry_time": str(row["parent_entry_time"]), "margin": margin,
                "notional": notional, "return_bps": float(row["parent_net_return_bps"]),
                "risk_fraction": parent_risk, "exit_reason": str(row["parent_exit_reason"]),
            }

        for item in sorted(group["add"], key=lambda x: (str(x["row"]["trade_id"]), int(x["leg_no"]))):
            row, leg_no = item["row"], int(item["leg_no"])
            parent = positions.get(f"{row['trade_id']}:parent")
            if parent is None:
                continue
            fraction = float(row.get(f"add{leg_no}_fraction", 0.0) or 0.0)
            notional = float(parent["notional"]) * fraction
            margin = notional / LEVERAGE
            if margin <= 0.0 or margin > cash:
                continue
            cash -= margin
            risk = notional / max(float(row.get("parent_entry_price") or 1.0), 1e-12)  # replaced below
            # Risk is wallet-relative, not price-relative.  The parent stores
            # its notional; use its entry wallet implied by the parent risk.
            parent_wallet = float(parent["notional"]) / max(float(parent.get("risk_fraction", 0.0)) / parent_distance, 1e-12)
            risk = notional / max(parent_wallet, 1e-12) * add_distance
            combined = float(parent.get("risk_fraction", 0.0)) + risk
            max_combined_risk = max(max_combined_risk, combined)
            if combined > RISK_BUDGET_PCT + 1e-9:
                risk_breaches += 1
            positions[f"{row['trade_id']}:add{leg_no}"] = {
                "entry_time": str(row[f"add{leg_no}_trigger_time"]), "margin": margin,
                "notional": notional, "return_bps": float(row[f"add{leg_no}_net_return_bps"]),
                "risk_fraction": risk, "exit_reason": "ADD_MAX_TIME_OR_STOP",
            }
        mark_curve(event_time)

    return {
        "initial_equity_usd": INITIAL_EQUITY_USD,
        "final_equity_usd": cash + sum(float(item["margin"]) for item in positions.values()),
        "net_profit_usd": cash + sum(float(item["margin"]) for item in positions.values()) - INITIAL_EQUITY_USD,
        "total_return_pct": (cash + sum(float(item["margin"]) for item in positions.values())) / INITIAL_EQUITY_USD * 100.0 - 100.0,
        "closed_leg_count": len(events_ledger),
        "unresolved_leg_count": len(positions),
        "max_closed_equity_drawdown_usd": max_dd_usd,
        "max_closed_equity_drawdown_pct": max_dd_pct,
        "max_combined_trade_risk_pct": max_combined_risk * 100.0,
        "max_open_risk_pct": max_open_risk * 100.0,
        "risk_budget_breach_count": risk_breaches,
        "reserve_add_risk": reserve_add_risk,
    }, events_ledger


def _apply_catastrophe_stop(rows: list[dict[str, Any]], trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """Clip parent and add lifecycles at the declared parent safety stop."""

    by_id = {str(trade["trade_id"]): trade for trade in trades}
    output: list[dict[str, Any]] = []
    for source in rows:
        row = dict(source)
        trade = by_id[str(row["trade_id"])]
        frame = frames[str(row["symbol"])]
        parent = _net_at_parent_stop(frame, trade, PARENT_STOP_PCT)
        row["parent_exit_time"] = str(parent["exit_time"])
        row["parent_net_return_bps"] = float(parent["net_return_bps"])
        row["parent_exit_reason"] = str(parent["exit_reason"])
        stop_index = int(parent["exit_index"])
        for leg_no in (1, 2):
            prefix = f"add{leg_no}"
            entry_index = row.get(f"{prefix}_entry_index")
            if not bool(row.get(f"{prefix}_triggered")) or entry_index is None or int(entry_index) >= stop_index:
                row[f"{prefix}_triggered"] = False
                row[f"{prefix}_fraction"] = 0.0
                row[f"{prefix}_net_return_bps"] = 0.0
                row[f"{prefix}_trigger_time"] = None
                row[f"{prefix}_exit_time"] = None
                continue
            entry_price = float(row[f"{prefix}_entry_price"])
            leg = _add_leg(frame, int(entry_index), stop_index, entry_price, horizon=48, stale_mode="fixed", stale_bars=0, giveback_fraction=0.0)
            if not leg.get("valid"):
                row[f"{prefix}_triggered"] = False
                row[f"{prefix}_fraction"] = 0.0
                row[f"{prefix}_net_return_bps"] = 0.0
                row[f"{prefix}_trigger_time"] = None
                row[f"{prefix}_exit_time"] = None
                continue
            row[f"{prefix}_exit_index"] = int(leg["exit_index"])
            row[f"{prefix}_exit_time"] = _iso(leg["exit_time"])
            row[f"{prefix}_exit_price"] = float(leg["exit_price"])
            row[f"{prefix}_net_return_bps"] = float(leg["net_return_bps"])
        f1 = float(row.get("add1_fraction", 0.0) or 0.0) if bool(row.get("add1_triggered")) else 0.0
        f2 = float(row.get("add2_fraction", 0.0) or 0.0) if bool(row.get("add2_triggered")) else 0.0
        a1 = float(row.get("add1_net_return_bps", 0.0) or 0.0)
        a2 = float(row.get("add2_net_return_bps", 0.0) or 0.0)
        row["combined_net_bps"] = float(row["parent_net_return_bps"]) + f1 * a1 + f2 * a2
        row["stress_combined_net_bps"] = float(row["parent_net_return_bps"]) + f1 * (a1 - 30.0) + f2 * (a2 - 30.0)
        output.append(row)
    return output


def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES:
        raise RuntimeError(f"expected {CORE_EXPECTED_TRADES} core trades, got {len(trades)}")
    raw_rows = _rows(trades, frames, score_threshold=4, second_score_threshold=5, first_fraction=0.75, second_fraction=0.25, lock_bps=None)
    rows = _apply_catastrophe_stop(raw_rows, trades, frames)
    scenarios: list[tuple[str, bool]] = [("core_parent_only", True), ("asymmetric_add_combined_cap", True), ("asymmetric_add_parent_base_preserved", False)]
    # For the core scenario all add fractions are zero, so its result is an
    # exact wallet replay of the frozen parent schedule under the same stop
    # envelope.  The two add scenarios expose the risk-budget trade-off.
    sources = {
        "core_parent_only": [{**row, "add1_triggered": False, "add2_triggered": False, "add1_fraction": 0.0, "add2_fraction": 0.0} for row in rows],
        "asymmetric_add_combined_cap": rows,
        "asymmetric_add_parent_base_preserved": rows,
    }
    results: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []
    for name, reserve in scenarios:
        result, closed = _replay(sources[name], reserve_add_risk=reserve)
        result["name"] = name
        result["leverage"] = LEVERAGE
        result["risk_budget_pct"] = RISK_BUDGET_PCT
        result["wallet_utilization"] = WALLET_UTILIZATION
        results.append(result)
        ledger.extend([{ "scenario": name, **item } for item in closed])
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_ASYMMETRIC_RISK_REPLAY_V20",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "core_reference": {"trades": len(trades), "net_return_bps": CORE_EXPECTED_NET_BPS, "status": "FROZEN_UNCHANGED"},
        "selected_variant": "first4_second5_add075_025",
        "contract": {"initial_equity_usd": INITIAL_EQUITY_USD, "leverage": LEVERAGE, "wallet_risk_budget_pct": RISK_BUDGET_PCT * 100.0, "wallet_utilization_pct": WALLET_UTILIZATION * 100.0, "parent_stop_pct": PARENT_STOP_PCT * 100.0, "add_stop_pct": ADD_STOP_PCT * 100.0, "cost_buffer_pct": COST_BUFFER_PCT * 100.0, "parent_execution": "immutable frozen core", "add_execution": "first 0.75x; second 0.25x; second score>=5; parent mark>0"},
        "results": results,
        "diagnostics": diagnostics,
        "source_report": "analysis/reports/long_69k_asymmetric_pyramid_v20_730d_20260830.json",
        "decision": {"status": "RESEARCH_MORE", "reason": "Combined-cap replay is the safety reference; parent-base-preserved mode is descriptive only because it exceeds the 5% combined risk budget."},
        "ledger": {"row_count": len(ledger), "one_row_per_closed_leg": True},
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
    print(json.dumps({"results": [{"name": x["name"], "final": x["final_equity_usd"], "return_pct": x["total_return_pct"], "dd_pct": x["max_closed_equity_drawdown_pct"], "combined_risk_pct": x["max_combined_trade_risk_pct"], "breaches": x["risk_budget_breach_count"]} for x in report["results"]], "report": str(report_path), "ledger": str(ledger_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
