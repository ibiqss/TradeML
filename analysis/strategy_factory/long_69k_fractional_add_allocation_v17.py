# -*- coding: utf-8 -*-
"""Causal fractional add allocation for the frozen 69k LONG core.

The parent is immutable.  A single add is considered only after a closed
candle shows positive parent mark-to-market and a minimum continuation fact.
The add size is selected from a predeclared causal score (price path,
momentum, flow and OI); no final trade outcome is used by the rule.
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
    _periods,
    _summary_field,
    _trigger_context,
)


VERSION = "long_69k_fractional_add_allocation_v17"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_fractional_add_allocation_v17_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_fractional_add_allocation_v17_ledger_730d_20260830.csv"
WAIT_BARS = 12
ADD_HORIZON = 48
ADD_STOP_BPS = 1000.0
EXTRA_STRESS_BPS = 30.0
MODES = ("fixed", "stale_derisk")
STALE_BARS = 6
GIVEBACK = 0.70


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


def _score_context(frame: pd.DataFrame, index: int, entry_index: int, entry_price: float) -> dict[str, Any]:
    """Return causal allocation facts through the closed candle ``index``."""

    context = _trigger_context(
        frame,
        index,
        entry_index,
        entry_price=entry_price,
        threshold_bps=0.0,
        atr_multiplier=None,
    )
    if not context.get("valid"):
        return {"valid": False}
    x = _context_arrays(frame)
    close, high, low = x["close"], x["high"], x["low"]
    current_close = _num(close[index])
    if current_close is None or entry_price <= 0:
        return {"valid": False}

    recent = close[max(entry_index, index - 5) : index + 1]
    diffs = np.diff(recent) if len(recent) > 1 else np.array([], dtype=float)
    efficiency6 = None
    if len(diffs) and np.isfinite(diffs).all() and np.sum(np.abs(diffs)) > 0:
        efficiency6 = abs(current_close - float(recent[0])) / float(np.sum(np.abs(diffs)))

    path_highs = high[entry_index : index + 1]
    path_lows = low[entry_index : index + 1]
    mfe = float((np.nanmax(path_highs) / entry_price - 1.0) * 10000.0) if len(path_highs) and np.isfinite(path_highs).any() else None
    mae = float((np.nanmin(path_lows) / entry_price - 1.0) * 10000.0) if len(path_lows) and np.isfinite(path_lows).any() else None
    new_highs = 0
    running = -np.inf
    for value in path_highs[-7:]:
        if np.isfinite(value) and value > running:
            new_highs += 1
            running = float(value)

    relative_strength = _num(frame["relative_strength_24"].iloc[index]) if "relative_strength_24" in frame.columns else None
    score = 0
    score += int(bool(context.get("new_high")))
    score += int(int(context.get("bars_since_high", 99)) <= 2)
    score += int(bool(context.get("momentum_ok")))
    score += int(bool(context.get("flow_ok")))
    score += int(bool(context.get("oi_ok")))
    score += int(relative_strength is not None and relative_strength >= 0.0)
    score += int(efficiency6 is not None and efficiency6 >= 0.35)
    # A positive mark is a hard gate; this score only controls add size.
    fraction = 0.25 if score <= 2 else 0.50 if score == 3 else 0.75 if score == 4 else 1.00 if score == 5 else 1.25
    return {
        **context,
        "allocation_score": score,
        "allocation_fraction": fraction,
        "efficiency6": efficiency6,
        "mfe_so_far_bps": mfe,
        "mae_so_far_bps": mae,
        "new_high_count_7": new_highs,
        "relative_strength_24": relative_strength,
    }


def _find_trigger(trade: dict[str, Any], frame: pd.DataFrame) -> tuple[int | None, dict[str, Any]]:
    entry = int(trade["entry_index"])
    end = min(int(trade["exit_index"]) - 1, entry + WAIT_BARS, len(frame) - 2)
    entry_price = float(trade["entry_price"])
    for index in range(entry, end + 1):
        context = _score_context(frame, index, entry, entry_price)
        if not context.get("valid"):
            continue
        # Never allocate into a parent that is flat or losing on the closed bar.
        if float(context.get("close_return_bps", -np.inf)) <= 0.0:
            continue
        # Minimum continuation: either a fresh high or positive short momentum.
        if not bool(context.get("new_high")) and not bool(context.get("momentum_ok")):
            continue
        return index, context
    return None, {"valid": False}


def _rows_for_mode(trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame], mode: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for trade in trades:
        frame = frames[str(trade["symbol"])]
        trigger, context = _find_trigger(trade, frame)
        parent = float(trade["net_return_bps"])
        row: dict[str, Any] = {
            "trade_id": str(trade["trade_id"]),
            "trade_number": int(trade["trade_number"]),
            "symbol": str(trade["symbol"]),
            "signal_time": str(trade["signal_time"]),
            "entry_time": str(trade["entry_time"]),
            "parent_net_return_bps": parent,
            "combined_net_bps": parent,
            "stress_combined_net_bps": parent,
            "addon_triggered": False,
            "addon_fraction": 0.0,
            "addon_net_return_bps": 0.0,
            "addon_contribution_bps": 0.0,
            "trigger_index": trigger,
            "trigger_age": int(trigger - int(trade["entry_index"])) if trigger is not None else None,
            "parent_mark_bps_at_trigger": _num(context.get("close_return_bps")) if trigger is not None else None,
            "allocation_score": int(context.get("allocation_score", 0)) if trigger is not None else None,
            "future_mfe_used": False,
            "mode": mode,
        }
        for key in ("new_high", "bars_since_high", "momentum3_bps", "momentum6_bps", "flow_delta", "flow_z48", "oi_pct_6", "relative_strength_24", "efficiency6", "mfe_so_far_bps", "mae_so_far_bps", "new_high_count_7"):
            row[f"trigger_{key}"] = context.get(key) if trigger is not None else None
        if trigger is not None:
            fraction = float(context["allocation_fraction"])
            add_entry = int(trigger) + 1
            add_open = _float(_context_arrays(frame)["open"][add_entry]) if add_entry < len(frame) else None
            if add_open is not None and add_open > 0:
                leg = _add_leg(
                    frame,
                    add_entry,
                    int(trade["exit_index"]),
                    add_open,
                    horizon=ADD_HORIZON,
                    stale_mode=mode,
                    stale_bars=STALE_BARS,
                    giveback_fraction=GIVEBACK,
                )
                if leg.get("valid"):
                    addon_net = float(leg["net_return_bps"])
                    contribution = fraction * addon_net
                    row.update({
                        "addon_triggered": True,
                        "addon_fraction": fraction,
                        "addon_entry_index": add_entry,
                        "addon_exit_index": int(leg["exit_index"]),
                        "addon_exit_reason": str(leg["exit_reason"]),
                        "addon_net_return_bps": addon_net,
                        "addon_contribution_bps": contribution,
                        "combined_net_bps": parent + contribution,
                        "stress_combined_net_bps": parent + fraction * (addon_net - EXTRA_STRESS_BPS),
                    })
        rows.append(row)
    return rows


def _metric(rows: list[dict[str, Any]], mode: str, core: list[dict[str, Any]]) -> dict[str, Any]:
    periods = _periods(rows)
    core_periods = _periods(core)
    full = _summary_field(rows, "combined_net_bps")
    lock = _summary_field(periods["lockbox"], "combined_net_bps")
    core_full = _summary_field(core, "net_return_bps")
    core_lock = _summary_field(core_periods["lockbox"], "net_return_bps")
    adds = [row for row in rows if row.get("addon_triggered")]
    return {
        "variant": f"fractional_score_{mode}",
        "mode": mode,
        "full": full,
        "train": _summary_field(periods["train"], "combined_net_bps"),
        "tune": _summary_field(periods["tune"], "combined_net_bps"),
        "lockbox": lock,
        "recent_120d": _summary_field(periods["recent_120d"], "combined_net_bps"),
        "stress": _summary_field(rows, "stress_combined_net_bps"),
        "incremental_net_bps": float(full["net_return_bps"] - core_full["net_return_bps"]),
        "lockbox_incremental_net_bps": float(lock["net_return_bps"] - core_lock["net_return_bps"]),
        "trigger_count": len(adds),
        "trigger_rate_pct": 100.0 * len(adds) / len(rows) if rows else 0.0,
        "positive_add_count": int(sum(float(row["addon_net_return_bps"]) > 0 for row in adds)),
        "negative_add_count": int(sum(float(row["addon_net_return_bps"]) < 0 for row in adds)),
        "add_positive_bps": float(sum(max(0.0, float(row["addon_contribution_bps"])) for row in adds)),
        "add_negative_bps": float(sum(min(0.0, float(row["addon_contribution_bps"])) for row in adds)),
        "avg_add_fraction": float(np.mean([float(row["addon_fraction"]) for row in adds])) if adds else 0.0,
        "future_outcome_used_in_rule": False,
    }


def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trades, frames, diagnostics = _build_trade_rows()
    core_net = sum(float(row["net_return_bps"]) for row in trades)
    if len(trades) != CORE_EXPECTED_TRADES or abs(core_net - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError("frozen core mismatch")
    core = [{"signal_time": row["signal_time"], "net_return_bps": float(row["net_return_bps"])} for row in trades]
    metrics: list[dict[str, Any]] = []
    ledger: list[dict[str, Any]] = []
    for mode in MODES:
        rows = _rows_for_mode(trades, frames, mode)
        metrics.append(_metric(rows, mode, core))
        ledger.extend(rows)
    selected = max(metrics, key=lambda item: float(item["train"]["net_return_bps"] + item["tune"]["net_return_bps"]))
    best_lock = max(metrics, key=lambda item: float(item["lockbox"]["net_return_bps"]))
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_FRACTIONAL_ADD_ALLOCATION_V17",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "core_reference": {"trades": len(trades), "net_return_bps": core_net, "status": "FROZEN_UNCHANGED"},
        "execution_contract": {"parent": "immutable frozen core", "decision": "closed candle", "add_entry": "next candle open", "add_gate": "parent mark > 0 plus fresh high or positive momentum", "fraction_source": "predeclared causal score", "add_horizon_bars": ADD_HORIZON, "add_stop_bps": ADD_STOP_BPS, "stale_derisk": {"bars": STALE_BARS, "giveback": GIVEBACK}, "side": "LONG"},
        "allocation_score": {"features": ["new_high", "bars_since_high", "momentum", "flow", "oi", "relative_strength_24", "price_path_efficiency6"], "mapping": {"0-2": 0.25, "3": 0.50, "4": 0.75, "5": 1.00, "6-7": 1.25}, "outcome_used": False},
        "search": {"wait_bars": WAIT_BARS, "modes": list(MODES)},
        "summary": metrics,
        "selection": {"method": "fixed causal allocation score; train+tune descriptive selection", "selected_variant": selected["variant"], "best_lockbox_variant": best_lock["variant"]},
        "diagnostics": diagnostics,
        "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "Run wallet risk-sizing, full stress, walk-forward and parity before packaging."},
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
    report_path, ledger_path = Path(args.save).resolve(), Path(args.ledger).resolve()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ledger).to_csv(ledger_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["ledger"].update({"path": str(ledger_path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ledger_path)})
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"summary": [{"variant": x["variant"], "full": x["full"]["net_return_bps"], "lockbox": x["lockbox"]["net_return_bps"], "trigger_count": x["trigger_count"], "incremental": x["incremental_net_bps"], "lockbox_incremental": x["lockbox_incremental_net_bps"], "positive_add": x["positive_add_count"], "negative_add": x["negative_add_count"]} for x in report["summary"]], "report": str(report_path), "ledger": str(ledger_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
