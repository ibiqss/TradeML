# -*- coding: utf-8 -*-
"""Wallet replay for the causal LONG parent + continuation add.

This is the execution/risk layer after the bps research: parent and add are
separate legs, the add is only admitted while the parent is marked positive,
and the combined stop-risk is capped from the wallet.  The replay is
closed-equity deterministic and keeps the source research ledger intact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_controlled_addon_overlay import (  # noqa: E402
    CORE_EXPECTED_NET_BPS,
    CORE_EXPECTED_TRADES,
)
from analysis.strategy_factory.long_69k_pyramiding_research import (  # noqa: E402
    _add_leg,
    _build_trade_rows,
    _context_arrays,
    _float,
)
from analysis.strategy_factory.long_69k_fractional_add_allocation_v17 import _find_trigger  # noqa: E402


VERSION = "long_69k_risk_sized_compound_v18"
INITIAL_EQUITY_USD = 100.0
DEFAULT_LEVERAGE = 10.0
DEFAULT_RISK_BUDGET_PCT = 0.05
DEFAULT_WALLET_UTILIZATION = 0.85
PARENT_STOP_PCT = 0.06
ADD_STOP_PCT = 0.10
COST_BUFFER_PCT = 0.004
BASE_COST_BPS = 20.0
ADD_HORIZON = 48
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_risk_sized_compound_v18_100usd_10x_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_risk_sized_compound_v18_ledger_100usd_10x_20260830.csv"


def _iso(value: Any) -> str:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.isoformat()


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _net_at_parent_stop(frame: pd.DataFrame, trade: dict[str, Any], stop_pct: float) -> dict[str, Any]:
    """Replay parent to the source exit, applying only the catastrophe stop."""

    x = _context_arrays(frame)
    entry = int(trade["entry_index"])
    deadline = int(trade["exit_index"])
    entry_price = float(trade["entry_price"])
    stop_price = entry_price * (1.0 - float(stop_pct))
    for index in range(entry, min(deadline, len(frame) - 1) + 1):
        low = _float(x["low"][index])
        if low is None or low > stop_price:
            continue
        open_price = _float(x["open"][index])
        fill = open_price if open_price is not None and open_price <= stop_price else stop_price
        return {
            "exit_index": index,
                        "exit_time": _iso(frame.index[index]),
            "exit_price": float(fill),
            "net_return_bps": float((fill / entry_price - 1.0) * 10000.0 - BASE_COST_BPS),
            "exit_reason": "PARENT_CATASTROPHE_STOP",
            "stopped": True,
        }
    return {
        "exit_index": deadline,
        "exit_time": _iso(trade["exit_time"]),
        "exit_price": float(trade["exit_price"]),
        "net_return_bps": float(trade["net_return_bps"]),
        "exit_reason": str(trade.get("exit_reason", "MAX_TIME")),
        "stopped": False,
    }


def _prepare_rows(*, parent_stop_pct: float) -> tuple[list[dict[str, Any]], dict[str, pd.DataFrame], dict[str, Any]]:
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES:
        raise RuntimeError(f"expected {CORE_EXPECTED_TRADES} core trades, got {len(trades)}")
    rows: list[dict[str, Any]] = []
    for trade in trades:
        frame = frames[str(trade["symbol"])]
        parent = _net_at_parent_stop(frame, trade, parent_stop_pct)
        trigger, context = _find_trigger(trade, frame)
        add = None
        if trigger is not None and int(trigger) < int(parent["exit_index"]):
            add_entry = int(trigger) + 1
            x = _context_arrays(frame)
            add_open = _float(x["open"][add_entry]) if add_entry < len(frame) else None
            if add_open is not None and add_open > 0:
                leg = _add_leg(
                    frame,
                    add_entry,
                    int(parent["exit_index"]),
                    add_open,
                    horizon=ADD_HORIZON,
                    stale_mode="fixed",
                    stale_bars=0,
                    giveback_fraction=0.0,
                )
                if leg.get("valid"):
                    add = {
                        "entry_index": add_entry,
                        "entry_time": _iso(frame.index[add_entry]),
                        "exit_index": int(leg["exit_index"]),
                        "exit_time": _iso(leg["exit_time"]),
                        "net_return_bps": float(leg["net_return_bps"]),
                        "exit_reason": str(leg["exit_reason"]),
                    }
        rows.append({
            "trade_id": str(trade["trade_id"]),
            "trade_number": int(trade["trade_number"]),
            "symbol": str(trade["symbol"]),
            "signal_time": str(trade["signal_time"]),
            "parent_entry_time": _iso(trade["entry_time"]),
            "parent_exit_time": _iso(parent["exit_time"]),
            "parent_net_return_bps": float(parent["net_return_bps"]),
            "parent_exit_reason": parent["exit_reason"],
            "parent_stopped": bool(parent["stopped"]),
            "trigger_index": trigger,
            "trigger_time": _iso(frame.index[trigger]) if trigger is not None else None,
            "trigger_age": int(trigger - int(trade["entry_index"])) if trigger is not None else None,
            "parent_mark_bps_at_trigger": float(context.get("close_return_bps")) if trigger is not None else None,
            "allocation_score": int(context.get("allocation_score", 0)) if trigger is not None else None,
            "allocation_fraction": float(context.get("allocation_fraction", 0.0)) if trigger is not None and add is not None else 0.0,
            "add": add,
            "future_mfe_used": False,
        })
    return rows, frames, diagnostics


def _replay(rows: list[dict[str, Any]], *, leverage: float, risk_budget_pct: float, wallet_utilization: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not 0.0 < risk_budget_pct <= 0.05:
        raise ValueError("risk_budget_pct must be in (0, 0.05]")
    events: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        events.setdefault(str(row["parent_entry_time"]), {"exit": [], "add": [], "entry": []})["entry"].append(row)
        events.setdefault(str(row["parent_exit_time"]), {"exit": [], "add": [], "entry": []})["exit"].append({"row": row, "leg": "parent"})
        if row.get("add") is not None:
            add = row["add"]
            events.setdefault(str(add["entry_time"]), {"exit": [], "add": [], "entry": []})["add"].append(row)
            events.setdefault(str(add["exit_time"]), {"exit": [], "add": [], "entry": []})["exit"].append({"row": row, "leg": "add"})

    cash = INITIAL_EQUITY_USD
    peak = cash
    max_dd_usd = 0.0
    max_dd_pct = 0.0
    positions: dict[str, dict[str, Any]] = {}
    parent_by_trade: dict[str, str] = {}
    events_ledger: list[dict[str, Any]] = []
    curve: list[dict[str, Any]] = [{"time": "initial", "equity": cash, "cash": cash, "open_margin": 0.0}]
    skipped_add = 0
    max_risk_seen = 0.0
    max_combined_risk_seen = 0.0
    max_open_risk_seen = 0.0
    risk_budget_breach_count = 0

    def mark_curve(event_time: str) -> None:
        nonlocal peak, max_dd_usd, max_dd_pct
        nonlocal max_open_risk_seen
        equity = cash + sum(float(item["margin"]) for item in positions.values())
        max_open_risk_seen = max(max_open_risk_seen, sum(float(item.get("risk_fraction", 0.0)) for item in positions.values()))
        peak = max(peak, equity)
        dd_usd = peak - equity
        max_dd_usd = max(max_dd_usd, dd_usd)
        max_dd_pct = max(max_dd_pct, dd_usd / peak * 100.0 if peak else 0.0)
        curve.append({"time": event_time, "equity": equity, "cash": cash, "open_margin": sum(float(item["margin"]) for item in positions.values())})

    for event_time in sorted(events):
        group = events[event_time]
        # All exits are settled before an add or a new parent at the same open.
        for item in sorted(group["exit"], key=lambda x: (str(x["row"]["trade_id"]), str(x["leg"]))):
            row, leg = item["row"], item["leg"]
            key = f"{row['trade_id']}:{leg}"
            position = positions.pop(key, None)
            if position is None:
                continue
            pnl = float(position["notional"]) * float(position["return_bps"]) / 10000.0
            cash += float(position["margin"]) + pnl
            events_ledger.append({"trade_id": row["trade_id"], "symbol": row["symbol"], "leg": leg, "entry_time": position["entry_time"], "exit_time": event_time, "notional_usd": position["notional"], "margin_usd": position["margin"], "risk_fraction": position["risk_fraction"], "return_bps": position["return_bps"], "pnl_usd": pnl, "exit_reason": position["exit_reason"], "equity_after_usd": cash + sum(float(x["margin"]) for x in positions.values())})

        for row in sorted(group["entry"], key=lambda x: str(x["trade_id"])):
            trade_id = str(row["trade_id"])
            if f"{trade_id}:parent" in positions:
                continue
            fraction = float(row.get("allocation_fraction", 0.0) or 0.0)
            parent_risk_distance = PARENT_STOP_PCT + COST_BUFFER_PCT
            add_risk_distance = ADD_STOP_PCT + COST_BUFFER_PCT
            unit_notional_multiple = float(risk_budget_pct) / (parent_risk_distance + fraction * add_risk_distance)
            unit_notional_multiple = min(unit_notional_multiple, float(leverage) * float(wallet_utilization))
            wallet_at_entry = float(cash)
            base_notional = wallet_at_entry * unit_notional_multiple
            margin = base_notional / float(leverage)
            if margin <= 0.0 or margin > cash:
                continue
            cash -= margin
            risk_fraction = unit_notional_multiple * parent_risk_distance
            add_risk_fraction_planned = unit_notional_multiple * fraction * add_risk_distance
            combined_risk_fraction = risk_fraction + add_risk_fraction_planned
            max_risk_seen = max(max_risk_seen, risk_fraction)
            max_combined_risk_seen = max(max_combined_risk_seen, combined_risk_fraction)
            if combined_risk_fraction > float(risk_budget_pct) + 1e-9:
                risk_budget_breach_count += 1
            positions[f"{trade_id}:parent"] = {"entry_time": str(row["parent_entry_time"]), "margin": margin, "notional": base_notional, "return_bps": float(row["parent_net_return_bps"]), "risk_fraction": risk_fraction, "wallet_at_entry": wallet_at_entry, "exit_reason": str(row["parent_exit_reason"])}
            parent_by_trade[trade_id] = f"{trade_id}:parent"

        for row in sorted(group["add"], key=lambda x: str(x["trade_id"])):
            trade_id = str(row["trade_id"])
            parent_position = positions.get(f"{trade_id}:parent")
            add = row.get("add")
            if parent_position is None or add is None:
                skipped_add += 1
                continue
            fraction = float(row.get("allocation_fraction", 0.0) or 0.0)
            notional = float(parent_position["notional"]) * fraction
            margin = notional / float(leverage)
            if margin <= 0.0 or margin > cash:
                skipped_add += 1
                continue
            cash -= margin
            entry_wallet = float(parent_position.get("wallet_at_entry", cash + margin))
            add_risk_fraction = float(notional / max(entry_wallet, 1e-12) * (ADD_STOP_PCT + COST_BUFFER_PCT))
            parent_risk_fraction = float(parent_position.get("risk_fraction", 0.0))
            max_risk_seen = max(max_risk_seen, add_risk_fraction)
            max_combined_risk_seen = max(max_combined_risk_seen, parent_risk_fraction + add_risk_fraction)
            if parent_risk_fraction + add_risk_fraction > float(risk_budget_pct) + 1e-9:
                risk_budget_breach_count += 1
            positions[f"{trade_id}:add"] = {"entry_time": str(add["entry_time"]), "margin": margin, "notional": notional, "return_bps": float(add["net_return_bps"]), "risk_fraction": add_risk_fraction, "wallet_at_entry": entry_wallet, "exit_reason": str(add["exit_reason"])}

        mark_curve(event_time)

    # Any malformed source lifecycle is visible rather than silently counted as closed.
    unresolved = len(positions)
    final_equity = cash + sum(float(item["margin"]) for item in positions.values())
    return {
        "initial_equity_usd": INITIAL_EQUITY_USD,
        "final_equity_usd": final_equity,
        "net_profit_usd": final_equity - INITIAL_EQUITY_USD,
        "total_return_pct": (final_equity / INITIAL_EQUITY_USD - 1.0) * 100.0,
        "closed_leg_count": len(events_ledger),
        "skipped_add_count": skipped_add,
        "unresolved_leg_count": unresolved,
        "max_closed_equity_drawdown_usd": max_dd_usd,
        "max_closed_equity_drawdown_pct": max_dd_pct,
        "max_leg_risk_pct": max_risk_seen * 100.0,
        "max_combined_trade_risk_pct": max_combined_risk_seen * 100.0,
        "max_open_risk_pct": max_open_risk_seen * 100.0,
        "risk_budget_breach_count": int(risk_budget_breach_count),
        "equity_curve": curve,
    }, events_ledger


def run(*, leverage: float = DEFAULT_LEVERAGE, risk_budget_pct: float = DEFAULT_RISK_BUDGET_PCT, wallet_utilization: float = DEFAULT_WALLET_UTILIZATION) -> tuple[dict[str, Any], pd.DataFrame]:
    rows, frames, diagnostics = _prepare_rows(parent_stop_pct=PARENT_STOP_PCT)
    source_core_net = sum(float(row["parent_net_return_bps"]) for row in rows)
    scenarios: list[tuple[str, list[dict[str, Any]]]] = []
    core_rows = [{**row, "allocation_fraction": 0.0, "add": None} for row in rows]
    scenarios.append(("core_parent_only", core_rows))
    scenarios.append(("conditional_fractional_add", rows))
    results: list[dict[str, Any]] = []
    ledger_rows: list[dict[str, Any]] = []
    for name, source in scenarios:
        result, closed = _replay(source, leverage=leverage, risk_budget_pct=risk_budget_pct, wallet_utilization=wallet_utilization)
        result["name"] = name
        result["leverage"] = float(leverage)
        result["risk_budget_pct"] = float(risk_budget_pct)
        result["wallet_utilization"] = float(wallet_utilization)
        results.append(result)
        for item in closed:
            ledger_rows.append({"scenario": name, **item})
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_RISK_SIZED_COMPOUND_V18",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "assumptions": {"initial_equity_usd": INITIAL_EQUITY_USD, "leverage": leverage, "risk_budget_pct": risk_budget_pct, "wallet_utilization": wallet_utilization, "parent_stop_pct": PARENT_STOP_PCT, "add_stop_pct": ADD_STOP_PCT, "cost_buffer_pct": COST_BUFFER_PCT, "combined_risk_sizing": "base_notional = wallet_risk / (parent_stop+cost + add_fraction*(add_stop+cost)); add notional = base*causal_fraction", "parent_gate": "catastrophe stop only; parent alpha unchanged except tail hits", "add_gate": "closed parent mark > 0 plus fresh high or positive momentum; no add while parent is losing", "compound": "margin and realised PnL settle on leg exit; cross-symbol margin is reserved", "liquidation": "exact exchange liquidation not simulated; stop and leverage ceiling are explicit"},
        "core_reference": {"trades": len(rows), "raw_parent_net_bps_after_catastrophe_stop": source_core_net, "raw_reference_net_bps": CORE_EXPECTED_NET_BPS, "raw_reference_status": "FROZEN_69K"},
        "continuation_policy": {"wait_bars": 12, "features": ["new_high", "bars_since_high", "momentum", "flow", "oi", "relative_strength_24", "price_path_efficiency6"], "allocation_mapping": {"0-2": 0.25, "3": 0.50, "4": 0.75, "5": 1.0, "6-7": 1.25}, "outcome_used": False},
        "results": results,
        "diagnostics": diagnostics,
        "risk_invariants": {"max_combined_stop_risk_fraction": float(risk_budget_pct), "add_fraction_only_if_parent_mark_positive": True, "parent_unchanged_signal": True, "future_mfe_used": False},
        "sources": {"trade_builder": "analysis/strategy_factory/long_69k_pyramiding_research.py", "allocation_policy": "analysis/strategy_factory/long_69k_fractional_add_allocation_v17.py"},
        "ledger": {"row_count": len(ledger_rows)},
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, pd.DataFrame(ledger_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leverage", type=float, default=DEFAULT_LEVERAGE)
    parser.add_argument("--risk-budget-pct", type=float, default=DEFAULT_RISK_BUDGET_PCT)
    parser.add_argument("--wallet-utilization", type=float, default=DEFAULT_WALLET_UTILIZATION)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    args = parser.parse_args()
    report, ledger = run(leverage=args.leverage, risk_budget_pct=args.risk_budget_pct, wallet_utilization=args.wallet_utilization)
    report_path, ledger_path = Path(args.save).resolve(), Path(args.ledger).resolve()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(ledger_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["ledger"].update({"path": str(ledger_path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ledger_path)})
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "ledger": str(ledger_path), "results": [{"name": x["name"], "final_equity_usd": x["final_equity_usd"], "return_pct": x["total_return_pct"], "max_dd_pct": x["max_closed_equity_drawdown_pct"], "closed_legs": x["closed_leg_count"]} for x in report["results"]]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
