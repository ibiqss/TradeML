# -*- coding: utf-8 -*-
"""Causal continuation-only add research for the frozen LONG core.

The parent trade is immutable.  An add is allowed only after a closed candle
shows positive parent mark-to-market PnL and a continuation confirmation.  No
final parent outcome or future MFE is used by the trigger.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_controlled_addon_overlay import CORE_EXPECTED_NET_BPS, CORE_EXPECTED_TRADES  # noqa: E402
from analysis.strategy_factory.long_69k_pyramiding_research import (  # noqa: E402
    _add_leg,
    _build_trade_rows,
    _context_arrays,
    _float,
    _periods,
    _summary_field,
    _trigger_context,
    _ts,
)


VERSION = "long_69k_conditional_continuation_add_v16"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_conditional_continuation_add_v16_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_conditional_continuation_add_v16_ledger_730d_20260830.csv"
FAMILIES = ("structure_momentum", "structure_flow", "structure_oi", "all_context")
MIN_AGES = (3, 6)
THRESHOLDS_BPS = (100.0, 200.0, 300.0)
FRACTIONS = (0.25, 0.50, 0.75)
MAX_TRIGGER_AGE = 24
ADD_HORIZON = 48
ADD_STOP_BPS = 1000.0
ADD_COST_BPS = 10.0


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _summary(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    return _summary_field(rows, field)


def _find_trigger(
    trade: dict[str, Any],
    frame: Any,
    *,
    family: str,
    min_age: int,
    threshold_bps: float,
) -> tuple[int | None, dict[str, Any]]:
    entry = int(trade["entry_index"])
    deadline = min(int(trade["exit_index"]), len(frame) - 2)
    end = min(deadline - 1, entry + MAX_TRIGGER_AGE)
    entry_price = float(trade["entry_price"])
    for index in range(entry + int(min_age), end + 1):
        context = _trigger_context(frame, index, entry, entry_price=entry_price, threshold_bps=threshold_bps, atr_multiplier=None)
        if not context.get("valid"):
            continue
        # This is the explicit live rule: do not add while the parent is at
        # or below breakeven on the closed decision candle.
        if float(context.get("close_return_bps", -np.inf)) <= 0.0:
            continue
        structure = bool(context.get("structure_ok"))
        momentum = bool(context.get("momentum_ok"))
        flow = bool(context.get("flow_ok"))
        oi = bool(context.get("oi_ok"))
        ok = {
            "structure_momentum": structure and momentum,
            "structure_flow": structure and momentum and flow,
            "structure_oi": structure and momentum and oi,
            "all_context": structure and momentum and flow and oi,
        }.get(family, False)
        if bool(context.get("threshold_ok")) and ok:
            return index, context
    return None, {"valid": False}


def _rows_for_policy(trades: list[dict[str, Any]], frames: dict[str, Any], *, family: str, min_age: int, threshold_bps: float, fraction: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for trade in trades:
        frame = frames[str(trade["symbol"])]
        trigger, context = _find_trigger(trade, frame, family=family, min_age=min_age, threshold_bps=threshold_bps)
        parent = float(trade["net_return_bps"])
        row: dict[str, Any] = {
            "trade_id": str(trade["trade_id"]),
            "trade_number": int(trade["trade_number"]),
            "symbol": str(trade["symbol"]),
            "signal_time": str(trade["signal_time"]),
            "entry_time": str(trade["entry_time"]),
            "entry_index": int(trade["entry_index"]),
            "exit_index": int(trade["exit_index"]),
            "parent_net_return_bps": parent,
            "combined_net_bps": parent,
            "stress_combined_net_bps": parent,
            "addon_triggered": False,
            "addon_contribution_bps": 0.0,
            "addon_net_return_bps": 0.0,
            "addon_fraction": float(fraction),
            "trigger_index": trigger,
            "trigger_age": int(trigger - int(trade["entry_index"])) if trigger is not None else None,
            "parent_mark_bps_at_trigger": _num(context.get("close_return_bps")) if trigger is not None else None,
            "future_mfe_used": False,
            "family": family,
            "min_age": int(min_age),
            "threshold_bps": float(threshold_bps),
        }
        for key in ("new_high", "bars_since_high", "momentum3_bps", "momentum6_bps", "flow_delta", "flow_z48", "oi_pct_6", "flow_ok", "oi_ok", "structure_ok"):
            row[f"trigger_{key}"] = context.get(key) if trigger is not None else None
        if trigger is not None:
            add_entry = int(trigger) + 1
            parent_deadline = int(trade["exit_index"])
            leg = _add_leg(frame, add_entry, parent_deadline, float(_context_arrays(frame)["open"][add_entry]), horizon=ADD_HORIZON, stale_mode="none", stale_bars=0, giveback_fraction=0.0)
            if leg.get("valid"):
                addon_net = float(leg["net_return_bps"])
                contribution = float(fraction) * addon_net
                row.update({
                    "addon_triggered": True,
                    "addon_entry_index": add_entry,
                    "addon_exit_index": int(leg["exit_index"]),
                    "addon_exit_reason": str(leg["exit_reason"]),
                    "addon_net_return_bps": addon_net,
                    "addon_contribution_bps": contribution,
                    "combined_net_bps": parent + contribution,
                    "stress_combined_net_bps": parent + float(fraction) * (addon_net - 30.0),
                })
        rows.append(row)
    return rows


def _metric(rows: list[dict[str, Any]], *, family: str, min_age: int, threshold_bps: float, fraction: float, core: list[dict[str, Any]]) -> dict[str, Any]:
    periods = _periods(rows)
    core_periods = _periods(core)
    full = _summary(rows, "combined_net_bps")
    lock = _summary(periods["lockbox"], "combined_net_bps")
    core_full = _summary(core, "net_return_bps")
    core_lock = _summary(core_periods["lockbox"], "net_return_bps")
    adds = [row for row in rows if row.get("addon_triggered")]
    return {
        "variant": f"{family}_age{min_age}_threshold{int(threshold_bps)}_frac{str(fraction).replace('.', '')}",
        "family": family,
        "min_age": int(min_age),
        "threshold_bps": float(threshold_bps),
        "fraction": float(fraction),
        "full": full,
        "train": _summary(periods["train"], "combined_net_bps"),
        "tune": _summary(periods["tune"], "combined_net_bps"),
        "lockbox": lock,
        "stress": _summary(rows, "stress_combined_net_bps"),
        "incremental_net_bps": float(full["net_return_bps"] - core_full["net_return_bps"]),
        "lockbox_incremental_net_bps": float(lock["net_return_bps"] - core_lock["net_return_bps"]),
        "trigger_count": len(adds),
        "trigger_rate_pct": 100.0 * len(adds) / len(rows) if rows else 0.0,
        "positive_add_count": int(sum(float(row["addon_net_return_bps"]) > 0 for row in adds)),
        "negative_add_count": int(sum(float(row["addon_net_return_bps"]) < 0 for row in adds)),
        "add_positive_bps": float(sum(max(0.0, float(row["addon_contribution_bps"])) for row in adds)),
        "add_negative_bps": float(sum(min(0.0, float(row["addon_contribution_bps"])) for row in adds)),
        "future_outcome_used_in_rule": False,
    }


def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES or abs(sum(float(row["net_return_bps"]) for row in trades) - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError("frozen core mismatch")
    core = [{"signal_time": row["signal_time"], "net_return_bps": float(row["net_return_bps"])} for row in trades]
    metrics: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []
    for family in FAMILIES:
        for min_age in MIN_AGES:
            for threshold in THRESHOLDS_BPS:
                for fraction in FRACTIONS:
                    rows = _rows_for_policy(trades, frames, family=family, min_age=min_age, threshold_bps=threshold, fraction=fraction)
                    metrics.append(_metric(rows, family=family, min_age=min_age, threshold_bps=threshold, fraction=fraction, core=trades))
                    ledger.extend(rows)
    core_train_tune = sum(float(row["net_return_bps"]) for row in _periods(trades)["train"] + _periods(trades)["tune"])
    eligible = [item for item in metrics if float(item["train"]["net_return_bps"] + item["tune"]["net_return_bps"]) >= 0.95 * core_train_tune]
    selected = max(eligible, key=lambda item: float(item["train"]["net_return_bps"] + item["tune"]["net_return_bps"])) if eligible else None
    best_lockbox = max(metrics, key=lambda item: float(item["lockbox"]["net_return_bps"])) if metrics else None
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_CONDITIONAL_CONTINUATION_ADD_V16",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "core_reference": {"trades": len(trades), "net_return_bps": CORE_EXPECTED_NET_BPS, "status": "FROZEN_UNCHANGED"},
        "execution_contract": {"parent": "immutable frozen core", "decision": "closed candle", "add_entry": "next candle open", "add_gate": "parent mark > 0 plus continuation family", "add_horizon_bars": ADD_HORIZON, "add_stop_bps": ADD_STOP_BPS, "add_cost_bps": ADD_COST_BPS, "missing_context": "no add", "future_mfe_used": False, "side": "LONG"},
        "search": {"families": list(FAMILIES), "min_ages": list(MIN_AGES), "thresholds_bps": list(THRESHOLDS_BPS), "fractions": list(FRACTIONS), "max_trigger_age": MAX_TRIGGER_AGE},
        "summary": metrics,
        "selection": {"method": "train+tune baseline floor; lockbox not used", "selected_variant": selected["variant"] if selected else None, "best_lockbox_variant": best_lockbox["variant"] if best_lockbox else None, "best_lockbox_net_bps": best_lockbox["lockbox"]["net_return_bps"] if best_lockbox else None},
        "diagnostics": diagnostics,
        "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "Continuation add must pass wallet risk sizing, lockbox, stress and walk-forward before any observation."},
        "ledger": {"one_row_per_trade_per_variant": True, "row_count": len(ledger)},
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, ledger


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    args = parser.parse_args()
    report, ledger = run()
    report_path = Path(args.save).resolve()
    ledger_path = Path(args.ledger).resolve()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    pd.DataFrame(ledger).to_csv(ledger_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["ledger"].update({"path": str(ledger_path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ledger_path)})
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    top = sorted(report["summary"], key=lambda item: float(item["lockbox"]["net_return_bps"]), reverse=True)[:5]
    print(json.dumps({"selected": report["selection"], "top_lockbox": [{"variant": x["variant"], "full": x["full"]["net_return_bps"], "lockbox": x["lockbox"]["net_return_bps"], "trigger_count": x["trigger_count"]} for x in top], "report": str(report_path), "ledger": str(ledger_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
