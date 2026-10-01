# -*- coding: utf-8 -*-
"""Descending pyramids with parent risk transfer for the frozen LONG core.

This lab tests the concrete execution critique: only A+ continuation may add,
later adds are smaller, and an add can move the parent stop to a declared
profit-lock level.  Every decision is made on a closed candle and filled on
the following open; no final outcome is used by the trigger.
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
from analysis.strategy_factory.long_69k_fractional_add_allocation_v17 import _score_context  # noqa: E402
from analysis.strategy_factory.long_69k_pyramiding_research import (  # noqa: E402
    _add_leg,
    _build_trade_rows,
    _context_arrays,
    _float,
    _periods,
    _summary_field,
)


VERSION = "long_69k_pyramid_transfer_v19"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_pyramid_transfer_v19_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_pyramid_transfer_v19_ledger_730d_20260830.csv"
WAIT_BARS = 12
SECOND_MIN_BARS = 3
ADD_HORIZON = 48
ADD_STOP_BPS = 1000.0
BASE_COST_BPS = 20.0
STRESS_EXTRA_BPS = 30.0
SCORE_THRESHOLDS = (4, 5, 6)
FIRST_FRACTIONS = (0.50, 0.75, 1.00)
SECOND_FRACTIONS = (0.25, 0.50)
LOCK_LEVELS = (None, 0.0, 50.0)


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iso(value: Any) -> str:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.isoformat()


def _trigger(trade: dict[str, Any], frame: pd.DataFrame, *, minimum: int, score_threshold: int, after: int | None = None) -> tuple[int | None, dict[str, Any]]:
    entry = int(trade["entry_index"])
    start = entry + int(minimum) if after is None else int(after) + SECOND_MIN_BARS
    end = min(int(trade["exit_index"]) - 1, entry + WAIT_BARS, len(frame) - 2)
    price = float(trade["entry_price"])
    for index in range(start, end + 1):
        context = _score_context(frame, index, entry, price)
        if not context.get("valid") or float(context.get("close_return_bps", -np.inf)) <= 0.0:
            continue
        if not bool(context.get("new_high")) and not bool(context.get("momentum_ok")):
            continue
        if int(context.get("allocation_score", 0)) < int(score_threshold):
            continue
        return index, context
    return None, {"valid": False}


def _parent_with_transfer(trade: dict[str, Any], frame: pd.DataFrame, *, add_trigger: int | None, lock_bps: float | None) -> dict[str, Any]:
    if add_trigger is None or lock_bps is None:
        return {"exit_index": int(trade["exit_index"]), "exit_time": _iso(trade["exit_time"]), "net_return_bps": float(trade["net_return_bps"]), "reason": str(trade.get("exit_reason", "MAX_TIME")), "stopped": False}
    x = _context_arrays(frame)
    entry = int(trade["entry_index"])
    deadline = int(trade["exit_index"])
    entry_price = float(trade["entry_price"])
    stop = entry_price * (1.0 + float(lock_bps) / 10000.0)
    for index in range(int(add_trigger) + 1, min(deadline, len(frame) - 1) + 1):
        low = _float(x["low"][index])
        if low is None or low > stop:
            continue
        op = _float(x["open"][index])
        fill = op if op is not None and op >= stop else stop
        return {"exit_index": index, "exit_time": _iso(frame.index[index]), "net_return_bps": float((fill / entry_price - 1.0) * 10000.0 - BASE_COST_BPS), "reason": "PARENT_PROFIT_TRANSFER", "stopped": True}
    return {"exit_index": deadline, "exit_time": _iso(trade["exit_time"]), "net_return_bps": float(trade["net_return_bps"]), "reason": str(trade.get("exit_reason", "MAX_TIME")), "stopped": False}


def _rows(
    trades: list[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    *,
    score_threshold: int,
    first_fraction: float,
    second_fraction: float,
    lock_bps: float | None,
    second_score_threshold: int | None = None,
) -> list[dict[str, Any]]:
    """Build a parent/add ledger without using future outcomes.

    ``second_score_threshold`` is deliberately optional so the v19 report is
    byte-for-byte reproducible.  v20 uses it to make the second, smaller add
    stricter than the first add; this is the causal version of an A+ gate.
    """
    second_threshold = int(score_threshold if second_score_threshold is None else second_score_threshold)
    output: list[dict[str, Any]] = []
    for trade in trades:
        frame = frames[str(trade["symbol"])]
        first, c1 = _trigger(trade, frame, minimum=0, score_threshold=score_threshold)
        parent = _parent_with_transfer(trade, frame, add_trigger=first, lock_bps=lock_bps)
        add1 = None
        if first is not None and first < int(parent["exit_index"]):
            x = _context_arrays(frame)
            idx = int(first) + 1
            op = _float(x["open"][idx]) if idx < len(frame) else None
            if op is not None and op > 0:
                leg = _add_leg(frame, idx, int(parent["exit_index"]), op, horizon=ADD_HORIZON, stale_mode="fixed", stale_bars=0, giveback_fraction=0.0)
                if leg.get("valid"):
                    add1 = {"entry_index": idx, "entry_time": _iso(frame.index[idx]), "entry_price": float(op), "exit_index": int(leg["exit_index"]), "exit_time": _iso(leg["exit_time"]), "exit_price": float(leg["exit_price"]), "net_return_bps": float(leg["net_return_bps"]), "reason": str(leg["exit_reason"])}
        second = None
        c2: dict[str, Any] = {"valid": False}
        add2 = None
        if add1 is not None:
            second, c2 = _trigger(trade, frame, minimum=0, score_threshold=second_threshold, after=int(first))
            if second is not None and second < int(parent["exit_index"]):
                x = _context_arrays(frame)
                idx = int(second) + 1
                op = _float(x["open"][idx]) if idx < len(frame) else None
                if op is not None and op > 0:
                    leg = _add_leg(frame, idx, int(parent["exit_index"]), op, horizon=ADD_HORIZON, stale_mode="fixed", stale_bars=0, giveback_fraction=0.0)
                    if leg.get("valid"):
                        add2 = {"entry_index": idx, "entry_time": _iso(frame.index[idx]), "entry_price": float(op), "exit_index": int(leg["exit_index"]), "exit_time": _iso(leg["exit_time"]), "exit_price": float(leg["exit_price"]), "net_return_bps": float(leg["net_return_bps"]), "reason": str(leg["exit_reason"])}
        p = float(parent["net_return_bps"])
        a1 = float(add1["net_return_bps"]) if add1 else 0.0
        a2 = float(add2["net_return_bps"]) if add2 else 0.0
        contribution = float(first_fraction) * a1 + float(second_fraction) * a2
        output.append({
            "trade_id": str(trade["trade_id"]), "trade_number": int(trade["trade_number"]), "symbol": str(trade["symbol"]), "signal_time": str(trade["signal_time"]), "parent_entry_time": _iso(trade["entry_time"]), "parent_entry_price": float(trade["entry_price"]),
            "parent_net_return_bps": p, "parent_exit_time": parent["exit_time"], "parent_exit_reason": parent["reason"], "parent_protected": bool(parent["stopped"]),
            "add1_triggered": add1 is not None, "add1_trigger_time": add1["entry_time"] if add1 else None, "add1_exit_time": add1["exit_time"] if add1 else None, "add1_net_return_bps": a1, "add1_fraction": float(first_fraction) if add1 else 0.0, "add1_score": int(c1.get("allocation_score", 0)) if first is not None else None,
            "add2_triggered": add2 is not None, "add2_trigger_time": add2["entry_time"] if add2 else None, "add2_exit_time": add2["exit_time"] if add2 else None, "add2_net_return_bps": a2, "add2_fraction": float(second_fraction) if add2 else 0.0, "add2_score": int(c2.get("allocation_score", 0)) if second is not None else None,
            "add1_entry_index": int(add1["entry_index"]) if add1 else None, "add1_exit_index": int(add1["exit_index"]) if add1 else None, "add1_entry_price": float(add1["entry_price"]) if add1 else None, "add1_exit_price": float(add1["exit_price"]) if add1 else None,
            "add2_entry_index": int(add2["entry_index"]) if add2 else None, "add2_exit_index": int(add2["exit_index"]) if add2 else None, "add2_entry_price": float(add2["entry_price"]) if add2 else None, "add2_exit_price": float(add2["exit_price"]) if add2 else None,
            "combined_net_bps": p + contribution, "stress_combined_net_bps": p + float(first_fraction) * (a1 - STRESS_EXTRA_BPS) + float(second_fraction) * (a2 - STRESS_EXTRA_BPS),
            "first_trigger_age": int(first - int(trade["entry_index"])) if first is not None else None, "second_trigger_age": int(second - int(trade["entry_index"])) if second is not None else None,
            "future_mfe_used": False, "score_threshold": int(score_threshold), "second_score_threshold": int(second_threshold), "first_fraction": float(first_fraction), "second_fraction": float(second_fraction), "lock_bps": lock_bps,
        })
    return output


def _metric(rows: list[dict[str, Any]], core: list[dict[str, Any]]) -> dict[str, Any]:
    periods, core_periods = _periods(rows), _periods(core)
    full = _summary_field(rows, "combined_net_bps")
    lock = _summary_field(periods["lockbox"], "combined_net_bps")
    core_full = _summary_field(core, "net_return_bps")
    core_lock = _summary_field(core_periods["lockbox"], "net_return_bps")
    a1 = [x for x in rows if x["add1_triggered"]]
    a2 = [x for x in rows if x["add2_triggered"]]
    return {"variant": f"score{rows[0]['score_threshold']}_add{str(rows[0]['first_fraction']).replace('.', '')}_{str(rows[0]['second_fraction']).replace('.', '')}_lock{rows[0]['lock_bps']}", "score_threshold": rows[0]["score_threshold"], "first_fraction": rows[0]["first_fraction"], "second_fraction": rows[0]["second_fraction"], "lock_bps": rows[0]["lock_bps"], "full": full, "train": _summary_field(periods["train"], "combined_net_bps"), "tune": _summary_field(periods["tune"], "combined_net_bps"), "lockbox": lock, "recent_120d": _summary_field(periods["recent_120d"], "combined_net_bps"), "stress": _summary_field(rows, "stress_combined_net_bps"), "incremental_net_bps": float(full["net_return_bps"] - core_full["net_return_bps"]), "lockbox_incremental_net_bps": float(lock["net_return_bps"] - core_lock["net_return_bps"]), "add1_count": len(a1), "add2_count": len(a2), "add1_positive": int(sum(x["add1_net_return_bps"] > 0 for x in a1)), "add1_negative": int(sum(x["add1_net_return_bps"] < 0 for x in a1)), "add2_positive": int(sum(x["add2_net_return_bps"] > 0 for x in a2)), "add2_negative": int(sum(x["add2_net_return_bps"] < 0 for x in a2)), "parent_protected_count": int(sum(x["parent_protected"] for x in rows)), "exposure_peak": 1.0 + float(rows[0]["first_fraction"]) + float(rows[0]["second_fraction"]), "future_outcome_used_in_rule": False}


def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES or abs(sum(float(x["net_return_bps"]) for x in trades) - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError("frozen core mismatch")
    core = [{"signal_time": x["signal_time"], "net_return_bps": float(x["net_return_bps"])} for x in trades]
    metrics: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []
    for threshold in SCORE_THRESHOLDS:
        for first in FIRST_FRACTIONS:
            for second in SECOND_FRACTIONS:
                for lock in LOCK_LEVELS:
                    rows = _rows(trades, frames, score_threshold=threshold, first_fraction=first, second_fraction=second, lock_bps=lock)
                    metrics.append(_metric(rows, core))
                    ledger.extend(rows)
    eligible = sorted(metrics, key=lambda x: float(x["train"]["net_return_bps"] + x["tune"]["net_return_bps"]), reverse=True)
    selected = eligible[0] if eligible else None
    best_lock = max(metrics, key=lambda x: float(x["lockbox"]["net_return_bps"])) if metrics else None
    report: dict[str, Any] = {"schema_version": VERSION, "report": "LONG_69K_PYRAMID_TRANSFER_V19", "research_only": True, "strategy_candidate_generation": False, "shadow_bundle_generated": False, "live_promotion": False, "core_reference": {"trades": len(trades), "net_return_bps": CORE_EXPECTED_NET_BPS, "status": "FROZEN_UNCHANGED"}, "execution_contract": {"decision": "closed candle", "fill": "next open", "parent": "immutable signal; optional post-add profit transfer", "adds": "one or two descending legs; second is smaller", "add_gate": "parent mark > 0 and score threshold; no add while parent is losing", "add_horizon_bars": ADD_HORIZON, "add_stop_bps": ADD_STOP_BPS, "future_mfe_used": False}, "search": {"score_thresholds": list(SCORE_THRESHOLDS), "first_fractions": list(FIRST_FRACTIONS), "second_fractions": list(SECOND_FRACTIONS), "lock_levels_bps": list(LOCK_LEVELS), "wait_bars": WAIT_BARS, "second_min_bars": SECOND_MIN_BARS}, "summary": metrics, "selection": {"method": "train+tune only; lockbox descriptive", "selected_variant": selected["variant"] if selected else None, "best_lockbox_variant": best_lock["variant"] if best_lock else None}, "diagnostics": diagnostics, "ledger": {"one_row_per_trade_per_variant": True, "row_count": len(ledger)}, "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "Run wallet risk-sized replay and independent parity before packaging."}}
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
    top = sorted(report["summary"], key=lambda x: float(x["lockbox"]["net_return_bps"]), reverse=True)[:10]
    print(json.dumps({"selected": report["selection"], "top_lockbox": [{"variant": x["variant"], "full": x["full"]["net_return_bps"], "lockbox": x["lockbox"]["net_return_bps"], "add1": x["add1_count"], "add2": x["add2_count"], "protected": x["parent_protected_count"]} for x in top], "report": str(report_path), "ledger": str(ledger_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
