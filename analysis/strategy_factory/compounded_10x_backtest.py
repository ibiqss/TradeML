# -*- coding: utf-8 -*-
"""Compound the selected SHORT/LONG ledgers from a $100 starting wallet.

The research ledgers contain fixed-horizon, unlevered return bps.  This
research-only adapter compounds them with an explicit 5% wallet-margin
allocation and 10x notional.  A second conservative scenario treats any
trade whose observed MAE breaches the default liquidation guard as a complete
loss of its isolated margin.  It is an approximation, not an exchange fill or
liquidation simulator; exact Binance brackets and liquidation timestamps are
required before live use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SHORT_REPORT = ROOT / "analysis/reports/lowvol_downside_impulse_boundary_deep_v1.json"
LONG_REPORT = ROOT / "analysis/reports/all_context_upside_slope05_lat2_fixed48_730d_deep_v1.json"
DEFAULT_OUTPUT = ROOT / "analysis/reports/compounded_10x_backtest_100usd_20260827.json"

INITIAL_CASH = 100.0
LEVERAGE = 10.0
MARGIN_ALLOCATION_PCT = 5.0
MAINTENANCE_RATE = 0.025
FEE_BUFFER_RATE = 0.002


@dataclass
class Position:
    trade_id: int
    entry_time: str
    exit_time: str
    margin: float
    notional: float
    net_return_bps: float
    mae_bps: float
    liquidation_breach: bool


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_result(path: Path, family: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if family is None:
        result = payload["results"][0]
    else:
        result = next(item for item in payload["results"] if item.get("mechanism_research", {}).get("family") == family)
    return payload, result


def _guard_distance_bps() -> float:
    return max(0.0, (1.0 / LEVERAGE - MAINTENANCE_RATE - FEE_BUFFER_RATE) * 10000.0)


def _compound_rows(
    rows: list[dict[str, Any]],
    *,
    liquidation_guard: bool,
    margin_allocation_pct: float,
) -> dict[str, Any]:
    ordered = sorted(
        enumerate(rows),
        key=lambda item: (str(item[1].get("entry_time", "")), str(item[1].get("exit_time", "")), item[0]),
    )
    events: dict[str, dict[str, list[tuple[int, dict[str, Any]]]]] = {}
    for trade_id, row in ordered:
        entry_time = str(row["entry_time"])
        exit_time = str(row["exit_time"])
        events.setdefault(entry_time, {"exit": [], "entry": []})["entry"].append((trade_id, row))
        events.setdefault(exit_time, {"exit": [], "entry": []})["exit"].append((trade_id, row))

    guard_distance = _guard_distance_bps()
    cash = INITIAL_CASH
    open_positions: dict[int, Position] = {}
    equity_curve: list[dict[str, Any]] = [{"time": "initial", "equity": cash, "cash": cash, "open_margin": 0.0}]
    closed: list[dict[str, Any]] = []
    skipped = 0

    for event_time in sorted(events):
        group = events[event_time]
        # Release exits before sizing same-timestamp entries.  This avoids an
        # artificial capital shortage when a position rolls at the same bar.
        for trade_id, row in sorted(group["exit"], key=lambda item: item[0]):
            position = open_positions.pop(trade_id, None)
            if position is None:
                continue
            if position.liquidation_breach and liquidation_guard:
                pnl = -position.margin
                outcome = "LIQUIDATION_GUARD_BREACH"
            else:
                pnl = position.notional * position.net_return_bps / 10000.0
                outcome = "CLOSED_RETURN"
            cash += position.margin + pnl
            closed.append(
                {
                    "trade_id": position.trade_id,
                    "entry_time": position.entry_time,
                    "exit_time": position.exit_time,
                    "margin": position.margin,
                    "notional": position.notional,
                    "net_return_bps": position.net_return_bps,
                    "mae_bps": position.mae_bps,
                    "liquidation_breach": position.liquidation_breach,
                    "outcome": outcome,
                    "pnl_usd": pnl,
                    "equity_after": cash + sum(item.margin for item in open_positions.values()),
                }
            )

        for trade_id, row in sorted(group["entry"], key=lambda item: item[0]):
            if trade_id in open_positions:
                skipped += 1
                continue
            # Margin is a fraction of currently available cash, not an
            # undefined "5% risk": this strategy has no stop distance.
            margin = cash * (margin_allocation_pct / 100.0)
            if margin <= 0:
                skipped += 1
                continue
            cash -= margin
            mae_bps = float(row.get("mae_bps", 0.0))
            open_positions[trade_id] = Position(
                trade_id=trade_id,
                entry_time=str(row["entry_time"]),
                exit_time=str(row["exit_time"]),
                margin=margin,
                notional=margin * LEVERAGE,
                net_return_bps=float(row.get("net_return_bps", 0.0)),
                mae_bps=mae_bps,
                liquidation_breach=mae_bps <= -guard_distance,
            )

        equity_curve.append(
            {
                "time": event_time,
                "equity": cash + sum(item.margin for item in open_positions.values()),
                "cash": cash,
                "open_margin": sum(item.margin for item in open_positions.values()),
            }
        )

    # All source trades should have exited.  Keep a visible invariant if a
    # malformed ledger violates that assumption.
    if open_positions:
        skipped += len(open_positions)
        for position in open_positions.values():
            cash += position.margin

    equities = [float(item["equity"]) for item in equity_curve]
    peak = equities[0] if equities else INITIAL_CASH
    max_drawdown_pct = 0.0
    max_drawdown_usd = 0.0
    for value in equities:
        peak = max(peak, value)
        dd_usd = peak - value
        dd_pct = (dd_usd / peak * 100.0) if peak else 0.0
        max_drawdown_usd = max(max_drawdown_usd, dd_usd)
        max_drawdown_pct = max(max_drawdown_pct, dd_pct)
    liquidations = sum(1 for item in closed if item["outcome"] == "LIQUIDATION_GUARD_BREACH")
    final_equity = equities[-1] if equities else INITIAL_CASH
    return {
        "scenario": "compounded_10x_with_conservative_liquidation_guard" if liquidation_guard else "compounded_10x_theoretical_no_liquidation",
        "initial_cash_usd": INITIAL_CASH,
        "final_equity_usd": final_equity,
        "net_profit_usd": final_equity - INITIAL_CASH,
        "total_return_pct": (final_equity / INITIAL_CASH - 1.0) * 100.0,
        "closed_trade_count": len(closed),
        "skipped_trade_count": skipped,
        "liquidation_guard_breach_count": liquidations,
        "max_closed_equity_drawdown_usd": max_drawdown_usd,
        "max_closed_equity_drawdown_pct": max_drawdown_pct,
        "equity_curve": equity_curve,
        "trade_results": closed,
    }


def _strategy(
    name: str,
    side: str,
    path: Path,
    family: str | None,
    margin_allocation_pct: float,
) -> dict[str, Any]:
    payload, result = _load_result(path, family)
    rows = list(result.get("trades") or [])
    return {
        "name": name,
        "side": side,
        "source": str(path.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": _sha256(path),
        "source_report_hash": payload.get("report_hash"),
        "candidate_id": result.get("spec", {}).get("candidate_id"),
        "candidate_version": result.get("spec", {}).get("candidate_version"),
        "mechanism_family": result.get("mechanism_research", {}).get("family"),
        "source_unlevered_metrics": result.get("pooled", {}).get("full", {}),
        "theoretical": _compound_rows(rows, liquidation_guard=False, margin_allocation_pct=margin_allocation_pct),
        "guarded": _compound_rows(rows, liquidation_guard=True, margin_allocation_pct=margin_allocation_pct),
    }


def run(*, margin_allocation_pct: float = MARGIN_ALLOCATION_PCT) -> dict[str, Any]:
    if margin_allocation_pct <= 0 or margin_allocation_pct > 100:
        raise ValueError("margin_allocation_pct must be in (0, 100]")
    return {
        "schema_version": "compounded_10x_backtest_v1",
        "report": "COMPOUNDED_10X_BACKTEST_100_USD",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "assumptions": {
            "initial_cash_usd": INITIAL_CASH,
            "tested_leverage": LEVERAGE,
            "margin_allocation_pct_of_available_cash": margin_allocation_pct,
            "notional_multiple_per_entry": LEVERAGE * margin_allocation_pct / 100.0,
            "maintenance_rate_assumption": MAINTENANCE_RATE,
            "fee_buffer_rate_assumption": FEE_BUFFER_RATE,
            "conservative_guard_distance_bps": _guard_distance_bps(),
            "exact_exchange_brackets": False,
            "stop_defined": False,
            "compounding": "after each closed trade; simultaneous positions reserve margin",
            "trade_overlap": "source non-overlap per symbol; cross-symbol positions are reserved independently",
        },
        "strategies": [
            _strategy("lowvol_downside_impulse_boundary_e10_s100", "SHORT", SHORT_REPORT, "downside_impulse_boundary_e10_s100", margin_allocation_pct),
            _strategy("all_context_upside_slope05_lat2_fixed48", "LONG", LONG_REPORT, None, margin_allocation_pct),
        ],
        "interpretation": "Theoretical results assume every observed MAE can be held to exit; guarded results approximate 10x liquidation impact. Neither is a live approval or exact exchange liquidation replay.",
    }


def run_grid(margin_allocations: list[float]) -> dict[str, Any]:
    values = [float(item) for item in margin_allocations]
    if not values:
        raise ValueError("margin grid cannot be empty")
    return {
        "schema_version": "compounded_10x_backtest_grid_v1",
        "report": "COMPOUNDED_10X_BACKTEST_100_USD_MARGIN_GRID",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "grid_percentages": values,
        "scenarios": [run(margin_allocation_pct=value) for value in values],
        "interpretation": "Compare compounding sensitivity to margin allocation; each scenario is independent and no portfolio combination is implied.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--margin-allocation-pct", type=float, default=MARGIN_ALLOCATION_PCT)
    parser.add_argument("--grid", action="store_true", help="run the pre-specified margin allocation grid")
    parser.add_argument("--grid-values", nargs="+", type=float, default=[5.0, 10.0, 25.0, 50.0, 100.0])
    parser.add_argument("--save", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    report = run_grid(args.grid_values) if args.grid else run(margin_allocation_pct=float(args.margin_allocation_pct))
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"COMPOUNDED_10X_BACKTEST_100_USD | strategies=2")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
