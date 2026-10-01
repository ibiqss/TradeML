# -*- coding: utf-8 -*-
"""Parent-only wallet frontier for the frozen LONG 69k research core.

This module does not alter signals, entries, exits, or strategy selection.  It
replays the frozen parent lifecycle with explicit stop-risk sizing, leverage,
reserved margin, and a portfolio-wide open-risk cap.  Adds are deliberately
excluded.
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

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.long_69k_risk_sized_compound_v18 import (
    COST_BUFFER_PCT,
    _prepare_rows,
)


VERSION = "long_69k_parent_portfolio_frontier_v1"
INITIAL_EQUITY_USD = 100.0
WALLET_UTILIZATION = 0.85
RISK_GRID_PCT = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0)
LEVERAGE_GRID = tuple(range(1, 11))
STOP_GRID_PCT = (6.0, 8.0, 10.0)
GLOBAL_OPEN_RISK_GRID_PCT = (5.0, 10.0, 15.0, 20.0, 25.0)
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_parent_portfolio_frontier_v1_20260901.json"
DEFAULT_CSV = ROOT / "analysis/reports/long_69k_parent_portfolio_frontier_v1_20260901.csv"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parent_only(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "trade_id": str(row["trade_id"]),
            "symbol": str(row["symbol"]),
            "entry_time": str(row["parent_entry_time"]),
            "exit_time": str(row["parent_exit_time"]),
            "return_bps": float(row["parent_net_return_bps"]),
            "exit_reason": str(row["parent_exit_reason"]),
            "stopped": bool(row["parent_stopped"]),
        }
        for row in rows
    ]


def _replay(
    trades: list[dict[str, Any]],
    *,
    leverage: float,
    trade_risk_pct: float,
    stop_pct: float,
    global_open_risk_cap_pct: float,
    extra_cost_bps: float = 0.0,
) -> dict[str, Any]:
    events: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for trade in trades:
        events.setdefault(trade["entry_time"], {"exit": [], "entry": []})["entry"].append(trade)
        events.setdefault(trade["exit_time"], {"exit": [], "entry": []})["exit"].append(trade)

    cash = INITIAL_EQUITY_USD
    positions: dict[str, dict[str, Any]] = {}
    peak_equity = cash
    max_closed_dd_pct = 0.0
    max_open_risk_pct = 0.0
    max_margin_used_pct = 0.0
    scaled_entries = 0
    skipped_entries = 0
    closed = 0
    wins = 0
    losses = 0
    gross_profit = 0.0
    gross_loss = 0.0
    declared_distance = float(stop_pct) / 100.0 + COST_BUFFER_PCT
    target_risk = float(trade_risk_pct) / 100.0
    risk_cap = float(global_open_risk_cap_pct) / 100.0

    for event_time in sorted(events):
        group = events[event_time]
        for trade in sorted(group["exit"], key=lambda item: item["trade_id"]):
            position = positions.pop(trade["trade_id"], None)
            if position is None:
                continue
            pnl = position["notional"] * (trade["return_bps"] - float(extra_cost_bps)) / 10000.0
            cash += position["margin"] + pnl
            closed += 1
            if pnl >= 0.0:
                wins += 1
                gross_profit += pnl
            else:
                losses += 1
                gross_loss += pnl

        for trade in sorted(group["entry"], key=lambda item: item["trade_id"]):
            equity = cash + sum(position["margin"] for position in positions.values())
            open_risk_usd = sum(position["risk_usd"] for position in positions.values())
            risk_room_usd = max(0.0, equity * risk_cap - open_risk_usd)
            wanted_risk_usd = equity * target_risk
            admitted_risk_usd = min(wanted_risk_usd, risk_room_usd)
            if admitted_risk_usd <= 1e-12:
                skipped_entries += 1
                continue
            wanted_notional = admitted_risk_usd / declared_distance
            margin_room = max(0.0, cash * WALLET_UTILIZATION)
            admitted_notional = min(wanted_notional, margin_room * float(leverage))
            if admitted_notional <= 1e-12:
                skipped_entries += 1
                continue
            admitted_risk_usd = admitted_notional * declared_distance
            if admitted_risk_usd + 1e-9 < wanted_risk_usd:
                scaled_entries += 1
            margin = admitted_notional / float(leverage)
            cash -= margin
            positions[trade["trade_id"]] = {
                "notional": admitted_notional,
                "margin": margin,
                "risk_usd": admitted_risk_usd,
            }

        equity = cash + sum(position["margin"] for position in positions.values())
        open_risk = sum(position["risk_usd"] for position in positions.values())
        open_margin = sum(position["margin"] for position in positions.values())
        peak_equity = max(peak_equity, equity)
        dd_pct = (peak_equity - equity) / peak_equity * 100.0 if peak_equity else 0.0
        max_closed_dd_pct = max(max_closed_dd_pct, dd_pct)
        max_open_risk_pct = max(max_open_risk_pct, open_risk / equity * 100.0 if equity else 0.0)
        max_margin_used_pct = max(max_margin_used_pct, open_margin / equity * 100.0 if equity else 0.0)

    final_equity = cash + sum(position["margin"] for position in positions.values())
    return {
        "stop_pct": float(stop_pct),
        "trade_risk_pct": float(trade_risk_pct),
        "leverage": float(leverage),
        "global_open_risk_cap_pct": float(global_open_risk_cap_pct),
        "extra_cost_bps": float(extra_cost_bps),
        "final_equity_usd": float(final_equity),
        "net_profit_usd": float(final_equity - INITIAL_EQUITY_USD),
        "return_pct": float((final_equity / INITIAL_EQUITY_USD - 1.0) * 100.0),
        "max_closed_equity_dd_pct": float(max_closed_dd_pct),
        "max_open_declared_risk_pct": float(max_open_risk_pct),
        "max_margin_used_pct": float(max_margin_used_pct),
        "closed_trades": int(closed),
        "wins": int(wins),
        "losses": int(losses),
        "gross_profit_usd": float(gross_profit),
        "gross_loss_usd": float(gross_loss),
        "wallet_pf": float(gross_profit / abs(gross_loss)) if gross_loss < 0.0 else None,
        "scaled_entries": int(scaled_entries),
        "skipped_entries": int(skipped_entries),
        "unresolved_positions": int(len(positions)),
    }


def _efficient_frontier(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dd_limit in (10.0, 20.0, 30.0, 40.0, 50.0):
        eligible = frame[
            (frame["max_closed_equity_dd_pct"] <= dd_limit)
            & (frame["closed_trades"] == 250)
            & (frame["unresolved_positions"] == 0)
        ]
        if eligible.empty:
            rows.append({"dd_limit_pct": dd_limit, "status": "NO_ELIGIBLE_SCENARIO"})
            continue
        best = eligible.sort_values(["final_equity_usd", "max_closed_equity_dd_pct"], ascending=[False, True]).iloc[0]
        rows.append({"dd_limit_pct": dd_limit, "status": "FOUND", **best.to_dict()})
    return rows


def run() -> tuple[dict[str, Any], pd.DataFrame]:
    all_results: list[dict[str, Any]] = []
    stop_diagnostics: list[dict[str, Any]] = []
    for stop_pct in STOP_GRID_PCT:
        prepared, _, diagnostics = _prepare_rows(parent_stop_pct=stop_pct / 100.0)
        trades = _parent_only(prepared)
        stop_diagnostics.append(
            {
                "stop_pct": stop_pct,
                "input_trades": int(diagnostics["input_trades"]),
                "accepted_trades": len(trades),
                "stopped_trades": sum(int(trade["stopped"]) for trade in trades),
                "net_bps": sum(trade["return_bps"] for trade in trades),
            }
        )
        for leverage in LEVERAGE_GRID:
            for trade_risk_pct in RISK_GRID_PCT:
                for risk_cap_pct in GLOBAL_OPEN_RISK_GRID_PCT:
                    all_results.append(
                        _replay(
                            trades,
                            leverage=leverage,
                            trade_risk_pct=trade_risk_pct,
                            stop_pct=stop_pct,
                            global_open_risk_cap_pct=risk_cap_pct,
                        )
                    )
    frame = pd.DataFrame(all_results)
    complete = frame[(frame["closed_trades"] == 250) & (frame["unresolved_positions"] == 0)]
    absolute = complete.sort_values(["final_equity_usd", "max_closed_equity_dd_pct"], ascending=[False, True]).iloc[0].to_dict()
    selected_periods: list[dict[str, Any]] = []
    selected_prepared, _, _ = _prepare_rows(parent_stop_pct=0.06)
    selected_trades = _parent_only(selected_prepared)
    ordered = sorted(selected_trades, key=lambda item: (item["entry_time"], item["trade_id"]))
    split = int(len(ordered) * 0.70)
    period_sets: list[tuple[str, list[dict[str, Any]]]] = [
        ("full", ordered),
        ("first_70pct", ordered[:split]),
        ("last_30pct_lockbox", ordered[split:]),
    ]
    years = sorted({pd.Timestamp(item["entry_time"]).year for item in ordered})
    period_sets.extend(
        (str(year), [item for item in ordered if pd.Timestamp(item["entry_time"]).year == year])
        for year in years
    )
    for period_name, period_trades in period_sets:
        for extra_cost_bps in (0.0, 20.0, 40.0):
            result = _replay(
                period_trades,
                leverage=3.0,
                trade_risk_pct=5.0,
                stop_pct=6.0,
                global_open_risk_cap_pct=15.0,
                extra_cost_bps=extra_cost_bps,
            )
            selected_periods.append({"period": period_name, "input_trades": len(period_trades), **result})
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_PARENT_ONLY_PORTFOLIO_FRONTIER",
        "research_only": True,
        "parent_alpha_status": "FROZEN",
        "adds_included": False,
        "initial_equity_usd": INITIAL_EQUITY_USD,
        "wallet_utilization_pct": WALLET_UTILIZATION * 100.0,
        "sizing_contract": "notional = wallet_risk / (catastrophe_stop + cost_buffer), capped by leverage, available margin, and global open risk",
        "cost_buffer_pct": COST_BUFFER_PCT * 100.0,
        "closed_equity_warning": "DD excludes intratrade mark-to-market drawdown; open stop-risk is reported separately.",
        "grid": {
            "stops_pct": list(STOP_GRID_PCT),
            "trade_risk_pct": list(RISK_GRID_PCT),
            "leverage": list(LEVERAGE_GRID),
            "global_open_risk_cap_pct": list(GLOBAL_OPEN_RISK_GRID_PCT),
            "scenario_count": len(frame),
        },
        "stop_diagnostics": stop_diagnostics,
        "absolute_historical_maximum": absolute,
        "drawdown_frontier": _efficient_frontier(frame),
        "selected_efficient_configuration": {
            "stop_pct": 6.0,
            "trade_risk_pct": 5.0,
            "leverage": 3.0,
            "global_open_risk_cap_pct": 15.0,
            "reason": "Same full-sample terminal equity as 10x/20% cap within rounding, with less leverage and open-risk budget.",
            "period_and_cost_stress": selected_periods,
        },
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    args = parser.parse_args()
    report, frame = run()
    report_path = Path(args.save).resolve()
    csv_path = Path(args.csv).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["frontier_csv"] = {
        "path": str(csv_path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": _sha256(csv_path),
        "row_count": len(frame),
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(report_path),
        "csv": str(csv_path),
        "stop_diagnostics": report["stop_diagnostics"],
        "absolute_historical_maximum": report["absolute_historical_maximum"],
        "drawdown_frontier": report["drawdown_frontier"],
    }, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
