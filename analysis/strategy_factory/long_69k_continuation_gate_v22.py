# -*- coding: utf-8 -*-
"""Causal continuation gate for the frozen LONG add overlay.

V21 allowed an add when the parent was merely positive and a coarse score
threshold was met.  This lab keeps the parent immutable and tests a stricter
entry state: fresh closed-bar high, fresh-high age, positive short momentum,
non-adverse flow/OI, and (optionally) path efficiency, relative strength and
minimum remaining horizon.  No final trade outcome is used by the gate.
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

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_controlled_addon_overlay import (  # noqa: E402
    CORE_EXPECTED_NET_BPS,
    CORE_EXPECTED_TRADES,
)
from analysis.strategy_factory.long_69k_asymmetric_risk_replay_v20 import (  # noqa: E402
    _apply_catastrophe_stop,
)
from analysis.strategy_factory.long_69k_fractional_add_allocation_v17 import (  # noqa: E402
    _score_context,
)
from analysis.strategy_factory.long_69k_pyramid_transfer_v19 import (  # noqa: E402
    _add_leg,
    _build_trade_rows,
    _context_arrays,
    _float,
    _iso,
)
from analysis.strategy_factory.long_69k_overlay_budget_replay_v21 import (  # noqa: E402
    _replay,
)


VERSION = "long_69k_continuation_gate_v22"
OVERLAY_BUDGET = 0.025
FIRST_FRACTION = 0.75
SECOND_FRACTION = 0.25
WAIT_BARS = 12
SECOND_MIN_BARS = 3
ADD_HORIZON = 48
STRESS_EXTRA_BPS = 30.0
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_continuation_gate_v22_100usd_10x_20260831.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_continuation_gate_v22_ledger_100usd_10x_20260831.csv"


GATES: dict[str, dict[str, Any]] = {
    "core": {
        "description": "fresh high + bars_since_high<=2 + momentum + flow + OI",
        "require_efficiency": False,
        "require_relative_strength": False,
        "min_remaining_bars": 0,
    },
    "core_time": {
        "description": "core plus at least 12 parent bars remaining",
        "require_efficiency": False,
        "require_relative_strength": False,
        "min_remaining_bars": 12,
    },
    "strict": {
        "description": "core plus path efficiency and non-negative relative strength",
        "require_efficiency": True,
        "require_relative_strength": True,
        "min_remaining_bars": 12,
    },
}


def _healthy(context: dict[str, Any], *, remaining_bars: int, spec: dict[str, Any]) -> bool:
    if not context.get("valid"):
        return False
    if float(context.get("close_return_bps", -np.inf)) <= 0.0:
        return False
    # A continuation add must print a fresh accepted high; positive momentum
    # alone is too permissive and was the source of late exhaustion adds.
    if not bool(context.get("new_high")):
        return False
    if int(context.get("bars_since_high", 99)) > 2:
        return False
    if not bool(context.get("momentum_ok")):
        return False
    if not bool(context.get("flow_ok")) or not bool(context.get("oi_ok")):
        return False
    if remaining_bars < int(spec["min_remaining_bars"]):
        return False
    if spec["require_efficiency"]:
        efficiency = context.get("efficiency6")
        if efficiency is None or float(efficiency) < 0.35:
            return False
    if spec["require_relative_strength"]:
        relative = context.get("relative_strength_24")
        if relative is None or float(relative) < 0.0:
            return False
    return True


def _find_trigger(
    trade: dict[str, Any], frame: pd.DataFrame, *, spec: dict[str, Any], after: int | None = None
) -> tuple[int | None, dict[str, Any]]:
    entry = int(trade["entry_index"])
    start = entry if after is None else int(after) + SECOND_MIN_BARS
    end = min(int(trade["exit_index"]) - 1, entry + WAIT_BARS, len(frame) - 2)
    price = float(trade["entry_price"])
    for index in range(start, end + 1):
        context = _score_context(frame, index, entry, price)
        if _healthy(context, remaining_bars=int(trade["exit_index"]) - index, spec=spec):
            return index, context
    return None, {"valid": False}


def _make_rows(
    trades: list[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    *,
    spec: dict[str, Any],
    include_second: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for trade in trades:
        frame = frames[str(trade["symbol"])]
        first, c1 = _find_trigger(trade, frame, spec=spec)
        second, c2 = (None, {"valid": False})
        x = _context_arrays(frame)
        add1: dict[str, Any] | None = None
        add2: dict[str, Any] | None = None
        if first is not None:
            idx = int(first) + 1
            op = _float(x["open"][idx]) if idx < len(frame) else None
            if op is not None and op > 0:
                leg = _add_leg(frame, idx, int(trade["exit_index"]), op, horizon=ADD_HORIZON, stale_mode="fixed", stale_bars=0, giveback_fraction=0.0)
                if leg.get("valid"):
                    add1 = {"entry_index": idx, "entry_time": _iso(frame.index[idx]), "entry_price": float(op), "exit_index": int(leg["exit_index"]), "exit_time": _iso(leg["exit_time"]), "exit_price": float(leg["exit_price"]), "net_return_bps": float(leg["net_return_bps"])}
        if include_second and add1 is not None:
            second, c2 = _find_trigger(trade, frame, spec=spec, after=first)
            if second is not None:
                idx = int(second) + 1
                op = _float(x["open"][idx]) if idx < len(frame) else None
                if op is not None and op > 0:
                    leg = _add_leg(frame, idx, int(trade["exit_index"]), op, horizon=ADD_HORIZON, stale_mode="fixed", stale_bars=0, giveback_fraction=0.0)
                    if leg.get("valid"):
                        add2 = {"entry_index": idx, "entry_time": _iso(frame.index[idx]), "entry_price": float(op), "exit_index": int(leg["exit_index"]), "exit_time": _iso(leg["exit_time"]), "exit_price": float(leg["exit_price"]), "net_return_bps": float(leg["net_return_bps"])}
        parent = float(trade["net_return_bps"])
        a1 = float(add1["net_return_bps"]) if add1 else 0.0
        a2 = float(add2["net_return_bps"]) if add2 else 0.0
        contribution = (FIRST_FRACTION if add1 else 0.0) * a1 + (SECOND_FRACTION if add2 else 0.0) * a2
        rows.append({
            "trade_id": str(trade["trade_id"]), "trade_number": int(trade["trade_number"]), "symbol": str(trade["symbol"]),
            "signal_time": str(trade["signal_time"]), "parent_entry_time": _iso(trade["entry_time"]), "parent_entry_price": float(trade["entry_price"]),
            "parent_net_return_bps": parent, "parent_exit_time": _iso(trade["exit_time"]), "parent_exit_reason": str(trade.get("exit_reason", "MAX_TIME")), "parent_protected": False,
            "add1_triggered": add1 is not None, "add1_trigger_time": add1["entry_time"] if add1 else None, "add1_exit_time": add1["exit_time"] if add1 else None, "add1_net_return_bps": a1, "add1_fraction": FIRST_FRACTION if add1 else 0.0, "add1_score": int(c1.get("allocation_score", 0)) if first is not None else None,
            "add2_triggered": add2 is not None, "add2_trigger_time": add2["entry_time"] if add2 else None, "add2_exit_time": add2["exit_time"] if add2 else None, "add2_net_return_bps": a2, "add2_fraction": SECOND_FRACTION if add2 else 0.0, "add2_score": int(c2.get("allocation_score", 0)) if second is not None else None,
            "add1_entry_index": int(add1["entry_index"]) if add1 else None, "add1_exit_index": int(add1["exit_index"]) if add1 else None, "add1_entry_price": float(add1["entry_price"]) if add1 else None, "add1_exit_price": float(add1["exit_price"]) if add1 else None,
            "add2_entry_index": int(add2["entry_index"]) if add2 else None, "add2_exit_index": int(add2["exit_index"]) if add2 else None, "add2_entry_price": float(add2["entry_price"]) if add2 else None, "add2_exit_price": float(add2["exit_price"]) if add2 else None,
            "combined_net_bps": parent + contribution, "stress_combined_net_bps": parent + (FIRST_FRACTION if add1 else 0.0) * (a1 - STRESS_EXTRA_BPS) + (SECOND_FRACTION if add2 else 0.0) * (a2 - STRESS_EXTRA_BPS),
            "first_trigger_age": int(first - int(trade["entry_index"])) if first is not None else None, "second_trigger_age": int(second - int(trade["entry_index"])) if second is not None else None,
            "future_mfe_used": False,
        })
    return rows


def _core_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**row, "add1_triggered": False, "add2_triggered": False, "add1_fraction": 0.0, "add2_fraction": 0.0, "add1_net_return_bps": 0.0, "add2_net_return_bps": 0.0} for row in rows]


def _counts(rows: list[dict[str, Any]], leg: str) -> dict[str, Any]:
    values = [float(row[f"{leg}_net_return_bps"]) for row in rows if bool(row.get(f"{leg}_triggered"))]
    positive = [v for v in values if v > 0]
    negative = [v for v in values if v < 0]
    return {"count": len(values), "positive": len(positive), "negative": len(negative), "net_bps": float(sum(values)), "loss_bps": float(sum(negative)), "win_bps": float(sum(positive))}


def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES or abs(sum(float(x["net_return_bps"]) for x in trades) - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError("frozen core mismatch")
    baseline = _apply_catastrophe_stop(_core_rows(_make_rows(trades, frames, spec=GATES["core"], include_second=False)), trades, frames)
    results: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []
    for gate_name, spec in GATES.items():
        for include_second in (False, True):
            rows = _apply_catastrophe_stop(_make_rows(trades, frames, spec=spec, include_second=include_second), trades, frames)
            base, base_ledger = _replay(rows, overlay_budget_pct=OVERLAY_BUDGET, stress=False)
            stress, stress_ledger = _replay(rows, overlay_budget_pct=OVERLAY_BUDGET, stress=True)
            name = f"{gate_name}_{'add1_add2' if include_second else 'add1_only'}"
            result = {"name": name, "gate": gate_name, "include_second": include_second, "base": base, "stress": stress, "add1": _counts(rows, "add1"), "add2": _counts(rows, "add2")}
            results.append(result)
            ledger.extend([{ "scenario": name, **item } for item in base_ledger])
            ledger.extend([{ "scenario": name, **item } for item in stress_ledger])
    report: dict[str, Any] = {
        "schema_version": VERSION, "report": "LONG_69K_CAUSAL_CONTINUATION_GATE_V22", "research_only": True,
        "core_reference": {"trades": len(trades), "net_return_bps": CORE_EXPECTED_NET_BPS, "status": "FROZEN_UNCHANGED"},
        "contract": {"parent_risk_pct": 5.0, "add_overlay_budget_pct": 2.5, "max_open_risk_pct": 20.0, "leverage": 10.0, "add1_fraction": FIRST_FRACTION, "add2_fraction": SECOND_FRACTION, "rule": "closed-bar fresh high + low bars_since_high + momentum + flow + OI; optional efficiency/relative strength/time"},
        "results": results, "diagnostics": diagnostics, "baseline_parent": _replay(baseline, overlay_budget_pct=1e-6, stress=False)[0],
        "decision": {"status": "RESEARCH_MORE", "reason": "Choose only after add-only loss reduction, lockbox, rolling WF and independent parity."},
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
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(ledger).to_csv(ledger_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    print(json.dumps({"results": report["results"], "report": str(report_path), "ledger": str(ledger_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
