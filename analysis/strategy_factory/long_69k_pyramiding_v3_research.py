# -*- coding: utf-8 -*-
"""LONG pyramiding V3: early scale-in and risk-efficiency research.

The frozen 69k LONG parent is immutable.  This research-only lab intentionally
does not search for a sophisticated winner classifier.  It separates three
effects that were mixed in V1:

* early dynamic exposure (a fixed bar add, filled at next open),
* static leverage, and
* a deliberately small, price-only early-failure veto.

No candidate, shadow bundle, live configuration or order is produced.  Every
decision is made from a closed candle and every add is filled at the next
open.  Parent and add PnL are kept separate in both the JSON report and CSV
ledger.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
    ADDON_STOP_BPS,
    _build_trade_rows,
    _context_arrays,
    _float,
    _monte_carlo,
    _periods,
    _summary,
    _summary_field,
    _ts,
    _walk_forward,
)


VERSION = "long_69k_pyramiding_research_v3"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_pyramiding_v3_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_pyramiding_v3_ledger_730d_20260830.csv"

ADD_BARS = (2, 4, 6, 8, 10, 12)
ADD_FRACTIONS = (0.25, 0.50, 0.75)
STATIC_MULTIPLES = (1.00, 1.25, 1.50, 1.75)
VETO_RULES = (
    ("close_le_-100", "close_return_bps", -100.0),
    ("close_le_-200", "close_return_bps", -200.0),
    ("close_le_-300", "close_return_bps", -300.0),
    ("mae_le_-300", "mae_bps", -300.0),
    ("mae_le_-500", "mae_bps", -500.0),
    ("return3_le_-100", "return3_bps", -100.0),
    ("return3_le_-200", "return3_bps", -200.0),
)
TIMING_SHIFTS = (-2, -1, 1, 2)
EXTRA_STRESS_BPS = 30.0


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parent_cap(trade: dict[str, Any]) -> int | None:
    return None if str(trade.get("exit_reason")) == "MAX_TIME" else int(trade["exit_index"])


def _replay_add(
    frame: pd.DataFrame,
    trigger_index: int,
    parent_exit: int,
    *,
    fraction: float,
) -> dict[str, Any]:
    """Replay one add from a fixed closed bar until the parent exit."""

    arrays = _context_arrays(frame)
    opens, highs, lows, closes = arrays["open"], arrays["high"], arrays["low"], arrays["close"]
    entry_index = int(trigger_index) + 1
    if entry_index >= len(frame) or entry_index > int(parent_exit):
        return {"valid": False}
    entry_price = _float(opens[entry_index])
    if entry_price is None or entry_price <= 0:
        return {"valid": False}
    stop = float(entry_price) * (1.0 - ADDON_STOP_BPS / 10000.0)
    exit_index: int | None = None
    exit_price: float | None = None
    exit_reason = "PARENT_EXIT"
    highs_seen: list[float] = []
    for index in range(entry_index, min(int(parent_exit), len(frame) - 1) + 1):
        low = _float(lows[index])
        high = _float(highs[index])
        close = _float(closes[index])
        if low is None or high is None or close is None:
            continue
        if low <= stop:
            exit_index = index
            bar_open = _float(opens[index])
            exit_price = bar_open if bar_open is not None and bar_open <= stop else stop
            exit_reason = "ADD_HARD_STOP"
            break
        highs_seen.append((high / entry_price - 1.0) * 10000.0)
        if index >= int(parent_exit):
            exit_index = index
            exit_price = close
            exit_reason = "PARENT_EXIT"
            break
    if exit_index is None:
        exit_index = min(int(parent_exit), len(frame) - 1)
        exit_price = _float(closes[exit_index])
    if exit_price is None or not np.isfinite(exit_price):
        return {"valid": False}
    gross = (float(exit_price) / float(entry_price) - 1.0) * 10000.0
    net = gross - 10.0
    return {
        "valid": True,
        "entry_index": int(entry_index),
        "exit_index": int(exit_index),
        "entry_price": float(entry_price),
        "exit_price": float(exit_price),
        "exit_reason": exit_reason,
        "gross_return_bps": float(gross),
        "net_return_bps": float(net),
        "duration_bars": int(exit_index - entry_index + 1),
        "mfe_bps": float(max(highs_seen)) if highs_seen else 0.0,
        "fraction": float(fraction),
    }


def _trigger_state(frame: pd.DataFrame, trade: dict[str, Any], trigger_index: int) -> dict[str, Any]:
    arrays = _context_arrays(frame)
    entry = int(trade["entry_index"])
    price = float(trade["entry_price"])
    close = arrays["close"]
    low = arrays["low"]
    index = int(trigger_index)
    close_value = _float(close[index]) if 0 <= index < len(close) else None
    if close_value is None or price <= 0:
        return {"valid": False}
    lows = low[entry : index + 1]
    mae = float((np.nanmin(lows) / price - 1.0) * 10000.0) if len(lows) and np.isfinite(lows).any() else None
    close_ret = float((close_value / price - 1.0) * 10000.0)
    return3 = None
    if index >= 3 and np.isfinite(close[index - 3]):
        return3 = float((close_value / close[index - 3] - 1.0) * 10000.0)
    return {"valid": True, "close_return_bps": close_ret, "mae_bps": mae, "return3_bps": return3}


def _passes_veto(state: dict[str, Any], rule: tuple[str, str, float]) -> bool:
    _, field, threshold = rule
    value = state.get(field)
    return value is not None and float(value) <= float(threshold)


def _fixed_add_rows(
    trades: list[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    *,
    add_bar: int,
    fraction: float,
    veto: tuple[str, str, float] | None = None,
    timing_shift: int = 0,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for trade in trades:
        frame = frames[str(trade["symbol"])]
        parent_net = float(trade["net_return_bps"])
        parent_exit = int(trade["exit_index"])
        trigger = int(trade["entry_index"]) + int(add_bar) + int(timing_shift)
        state = _trigger_state(frame, trade, trigger) if trigger >= int(trade["entry_index"]) and trigger < len(frame) else {"valid": False}
        vetoed = bool(veto is not None and state.get("valid") and _passes_veto(state, veto))
        add = {"valid": False}
        if state.get("valid") and not vetoed:
            add = _replay_add(frame, trigger, parent_exit, fraction=fraction)
        contribution = float(fraction) * float(add.get("net_return_bps", 0.0)) if add.get("valid") else 0.0
        row: dict[str, Any] = {
            "trade_id": trade["trade_id"],
            "trade_number": int(trade["trade_number"]),
            "symbol": trade["symbol"],
            "signal_time": trade["signal_time"],
            "entry_time": trade["entry_time"],
            "entry_index": int(trade["entry_index"]),
            "exit_index": parent_exit,
            "parent_net_return_bps": parent_net,
            "parent_gross_return_bps": float(trade.get("gross_return_bps", parent_net)),
            "trigger_index": trigger,
            "trigger_age": int(trigger - int(trade["entry_index"])),
            "trigger_state_valid": bool(state.get("valid")),
            "veto_rule": veto[0] if veto else None,
            "vetoed": vetoed,
            "addon_triggered": bool(add.get("valid")),
            "addon_fraction": float(fraction),
            "addon_bar": int(add_bar),
            "timing_shift": int(timing_shift),
            "addon_mode": "early_scale_in_parent_exit",
            "addon_net_return_bps": float(add.get("net_return_bps", 0.0) or 0.0),
            "addon_contribution_bps": contribution,
            "combined_net_bps": parent_net + contribution,
            "stress_combined_net_bps": parent_net + (contribution - float(fraction) * EXTRA_STRESS_BPS if add.get("valid") else 0.0),
            "addon_duration_bars": int(add.get("duration_bars", 0) or 0),
            "future_mfe_used": False,
        }
        row.update({f"trigger_{key}": value for key, value in state.items()})
        if add.get("valid"):
            row.update(
                {
                    "addon_entry_index": int(add["entry_index"]),
                    "addon_exit_index": int(add["exit_index"]),
                    "addon_entry_price": float(add["entry_price"]),
                    "addon_exit_price": float(add["exit_price"]),
                    "addon_exit_reason": add["exit_reason"],
                    "addon_gross_return_bps": float(add["gross_return_bps"]),
                    "addon_mfe_bps": float(add["mfe_bps"]),
                }
            )
        rows.append(row)
    return rows


def _static_rows(trades: list[dict[str, Any]], multiple: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for trade in trades:
        parent = float(trade["net_return_bps"])
        rows.append(
            {
                "trade_id": trade["trade_id"],
                "trade_number": int(trade["trade_number"]),
                "symbol": trade["symbol"],
                "signal_time": trade["signal_time"],
                "entry_index": int(trade["entry_index"]),
                "exit_index": int(trade["exit_index"]),
                "parent_net_return_bps": parent,
                "parent_gross_return_bps": float(trade.get("gross_return_bps", parent)),
                "addon_triggered": False,
                "addon_fraction": float(multiple - 1.0),
                "addon_duration_bars": int(trade["exit_index"] - trade["entry_index"] + 1),
                "addon_mode": "static_leverage",
                "addon_net_return_bps": parent,
                "addon_contribution_bps": float(multiple - 1.0) * parent,
                "combined_net_bps": float(multiple) * parent,
                "stress_combined_net_bps": float(multiple) * (parent - EXTRA_STRESS_BPS),
                "future_mfe_used": False,
            }
        )
    return rows


def _risk_stats(rows: list[dict[str, Any]], values: list[float]) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: _ts(row["signal_time"]))
    array = np.asarray([float(value) for value in values if np.isfinite(value)], dtype=float)
    if not len(array):
        return {"cvar05_bps": None, "expected_shortfall_05_bps": None, "worst_trade_bps": None, "worst_5_trade_cluster_bps": None}
    tail_n = max(1, int(math.ceil(len(array) * 0.05)))
    cvar = float(np.sort(array)[:tail_n].mean())
    series = np.asarray([float(row.get("combined_net_bps", 0.0) or 0.0) for row in ordered], dtype=float)
    rolling = np.convolve(series, np.ones(5), mode="valid") if len(series) >= 5 else series
    return {
        "cvar05_bps": cvar,
        "expected_shortfall_05_bps": cvar,
        "worst_trade_bps": float(np.min(array)),
        "worst_5_trade_cluster_bps": float(np.min(rolling)) if len(rolling) else None,
    }


def _metrics(rows: list[dict[str, Any]], *, name: str, spec: dict[str, Any], core_dd: float) -> dict[str, Any]:
    periods = _periods(rows)
    full = periods["full"]
    combined = _summary_field(full, "combined_net_bps")
    core = _summary_field(full, "parent_net_return_bps")
    stress = _summary_field(full, "stress_combined_net_bps")
    addon_rows = [row for row in full if row.get("addon_triggered")]
    contribution = float(sum(float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in full))
    parent_duration = float(sum(max(1, int(row["exit_index"]) - int(row["entry_index"]) + 1) for row in full))
    add_duration = 0.0
    for row in full:
        if str(row.get("addon_mode")) == "static_leverage":
            add_duration += max(1, int(row["exit_index"]) - int(row["entry_index"]) + 1) * float(row.get("addon_fraction", 0.0) or 0.0)
        elif row.get("addon_triggered"):
            add_duration += float(row.get("addon_duration_bars", 0.0) or 0.0) * float(row.get("addon_fraction", 0.0) or 0.0)
    avg_exposure = float((parent_duration + add_duration) / parent_duration) if parent_duration else None
    risk = _risk_stats(full, [float(row.get("combined_net_bps", 0.0) or 0.0) for row in full])
    dd = float(combined["max_drawdown_bps"])
    norm_factor = float(core_dd / dd) if dd > 0 and core_dd > 0 else None
    return {
        "variant": name,
        **spec,
        "core": core,
        "combined": combined,
        "stress": stress,
        "addon_own": _summary_field(addon_rows, "addon_net_return_bps"),
        "train": _summary_field(periods["train"], "combined_net_bps"),
        "tune": _summary_field(periods["tune"], "combined_net_bps"),
        "lockbox": _summary_field(periods["lockbox"], "combined_net_bps"),
        "recent_120d": _summary_field(periods["recent_120d"], "combined_net_bps"),
        "incremental_net_bps": contribution,
        "holdout_incremental_net_bps": float(_summary_field(periods["lockbox"], "combined_net_bps")["net_return_bps"] - _summary_field(periods["lockbox"], "parent_net_return_bps")["net_return_bps"]),
        "trigger_count": int(len(addon_rows)),
        "trigger_rate_pct": float(100.0 * len(addon_rows) / len(full)) if full else 0.0,
        "avg_exposure_multiple": avg_exposure,
        "peak_exposure_multiple": float(1.0 + float(spec.get("fraction", 0.0) or 0.0)),
        "pnl_per_avg_exposure": float(combined["net_return_bps"] / avg_exposure) if avg_exposure else None,
        "return_to_drawdown": float(combined["net_return_bps"] / dd) if dd > 0 else None,
        "risk_normalized_to_core_dd": float(combined["net_return_bps"] * norm_factor) if norm_factor is not None else None,
        "risk_normalization_factor_to_core_dd": norm_factor,
        "risk": risk,
        "positive_add_count": int(sum(float(row.get("addon_net_return_bps", 0.0) or 0.0) > 0 for row in addon_rows)),
        "negative_add_count": int(sum(float(row.get("addon_net_return_bps", 0.0) or 0.0) < 0 for row in addon_rows)),
    }


def _table(metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "variant": item["variant"],
            "full_net_bps": item["combined"]["net_return_bps"],
            "lockbox_net_bps": item["lockbox"]["net_return_bps"],
            "incremental_net_bps": item["incremental_net_bps"],
            "holdout_incremental_net_bps": item["holdout_incremental_net_bps"],
            "trigger_count": item["trigger_count"],
            "profit_factor": item["combined"]["profit_factor"],
            "max_drawdown_bps": item["combined"]["max_drawdown_bps"],
            "cvar05_bps": item["risk"]["cvar05_bps"],
            "worst_trade_bps": item["risk"]["worst_trade_bps"],
            "worst_5_trade_cluster_bps": item["risk"]["worst_5_trade_cluster_bps"],
            "avg_exposure_multiple": item["avg_exposure_multiple"],
            "risk_normalized_to_core_dd": item["risk_normalized_to_core_dd"],
            "return_to_drawdown": item["return_to_drawdown"],
        }
        for item in metrics
    ]


def _coin_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for symbol in sorted({str(row["symbol"]) for row in rows}):
        subset = [row for row in rows if str(row["symbol"]) == symbol]
        result[symbol] = {
            "trade_count": len(subset),
            "parent": _summary_field(subset, "parent_net_return_bps"),
            "combined": _summary_field(subset, "combined_net_bps"),
            "incremental_net_bps": float(sum(float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in subset)),
            "trigger_count": int(sum(bool(row.get("addon_triggered")) for row in subset)),
        }
    return result


def _veto_effect(base_rows: list[dict[str, Any]], veto_rows: list[dict[str, Any]]) -> dict[str, Any]:
    base = {str(row["trade_id"]): row for row in base_rows}
    veto = {str(row["trade_id"]): row for row in veto_rows}
    saved_losses = 0.0
    missed_winners = 0.0
    changed = 0
    for trade_id, before in base.items():
        after = veto.get(trade_id)
        if after is None or bool(before.get("addon_triggered")) == bool(after.get("addon_triggered")):
            continue
        changed += 1
        contribution = float(before.get("addon_contribution_bps", 0.0) or 0.0)
        if contribution < 0:
            saved_losses += -contribution
        elif contribution > 0:
            missed_winners += contribution
    return {"vetoed_count": int(changed), "veto_coverage_pct": float(100.0 * changed / len(base)) if base else 0.0, "saved_add_losses_bps": saved_losses, "missed_add_winners_bps": missed_winners, "net_incremental_alpha_bps": float(sum(float(row.get("combined_net_bps", 0.0) or 0.0) for row in veto_rows) - sum(float(row.get("combined_net_bps", 0.0) or 0.0) for row in base_rows))}


def _timing_shift_table(trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame], *, add_bar: int, fraction: float, real_rows: list[dict[str, Any]]) -> dict[str, Any]:
    lock = _periods(real_rows)["lockbox"]
    real = float(sum(float(row.get("combined_net_bps", 0.0) or 0.0) for row in lock))
    result: dict[str, Any] = {"real_lockbox_net_bps": real, "shifts": {}}
    better: list[str] = []
    for shift in TIMING_SHIFTS:
        rows = _fixed_add_rows(trades, frames, add_bar=add_bar, fraction=fraction, timing_shift=shift)
        lock_values = [float(row.get("combined_net_bps", 0.0) or 0.0) for row in _periods(rows)["lockbox"]]
        value = float(sum(lock_values))
        result["shifts"][str(shift)] = {"lockbox_net_bps": value, "incremental_net_bps": float(sum(float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in _periods(rows)["lockbox"])), "trigger_count": int(sum(bool(row.get("addon_triggered")) for row in _periods(rows)["lockbox"]))}
        if value >= real:
            better.append(str(shift))
    result["better_or_equal_shifted"] = better
    result["pass"] = bool(not better)
    return result


def run() -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES:
        raise RuntimeError(f"expected {CORE_EXPECTED_TRADES} LONG core trades, got {len(trades)}")
    core_net = float(sum(float(row["net_return_bps"]) for row in trades))
    if abs(core_net - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError(f"frozen LONG core changed: expected {CORE_EXPECTED_NET_BPS}, got {core_net}")
    core_summary = _summary_field(trades, "net_return_bps")
    core_dd = float(core_summary["max_drawdown_bps"])
    ledger_groups: dict[str, list[dict[str, Any]]] = {}

    # Simple scale-in grid.  These rows are deliberately free of indicator or
    # state confirmation: the first few bars are only an insurance period.
    simple_metrics: list[dict[str, Any]] = []
    simple_rows_by_name: dict[str, list[dict[str, Any]]] = {}
    for bar in ADD_BARS:
        for fraction in ADD_FRACTIONS:
            name = f"bar{bar}_add{str(fraction).replace('.', '')}x"
            rows = _fixed_add_rows(trades, frames, add_bar=bar, fraction=fraction)
            metric = _metrics(rows, name=name, spec={"exposure_model": "early_scale_in", "add_bar": bar, "fraction": fraction, "mode": "parent_exit"}, core_dd=core_dd)
            metric["walk_forward"] = _walk_forward(rows)
            metric["monte_carlo"] = _monte_carlo([float(row["combined_net_bps"]) for row in rows])
            metric["coin_breakdown"] = _coin_breakdown(rows)
            simple_metrics.append(metric)
            simple_rows_by_name[name] = rows
            ledger_groups[f"simple_{name}"] = rows

    static_metrics: list[dict[str, Any]] = []
    for multiple in STATIC_MULTIPLES:
        name = f"static_{str(multiple).replace('.', '')}x"
        rows = _static_rows(trades, multiple)
        metric = _metrics(rows, name=name, spec={"exposure_model": "static_leverage", "multiple": multiple}, core_dd=core_dd)
        metric["walk_forward"] = _walk_forward(rows)
        metric["monte_carlo"] = _monte_carlo([float(row["combined_net_bps"]) for row in rows])
        metric["coin_breakdown"] = _coin_breakdown(rows)
        static_metrics.append(metric)
        ledger_groups[f"static_{multiple}"] = rows

    # Select timing/size only on train+tune.  The chronological lockbox is not
    # used to choose the veto or declare an alpha.
    selected_simple = max(simple_metrics, key=lambda item: (float(item["train"]["net_return_bps"] + item["tune"]["net_return_bps"]), float(item["lockbox"]["net_return_bps"])))
    selected_name = str(selected_simple["variant"])
    selected_rows = simple_rows_by_name[selected_name]
    selected_bar = int(selected_simple["add_bar"])
    selected_fraction = float(selected_simple["fraction"])

    veto_metrics: list[dict[str, Any]] = []
    veto_details: list[dict[str, Any]] = []
    for rule in VETO_RULES:
        name = f"{selected_name}_veto_{rule[0]}"
        rows = _fixed_add_rows(trades, frames, add_bar=selected_bar, fraction=selected_fraction, veto=rule)
        metric = _metrics(rows, name=name, spec={"exposure_model": "early_scale_in_veto", "add_bar": selected_bar, "fraction": selected_fraction, "veto_rule": rule[0], "mode": "parent_exit"}, core_dd=core_dd)
        metric["walk_forward"] = _walk_forward(rows)
        metric["monte_carlo"] = _monte_carlo([float(row["combined_net_bps"]) for row in rows])
        metric["coin_breakdown"] = _coin_breakdown(rows)
        metric["veto_effect"] = _veto_effect(selected_rows, rows)
        veto_metrics.append(metric)
        veto_details.append({"variant": name, "rule": rule[0], "metrics": metric})
        ledger_groups[f"veto_{rule[0]}"] = rows

    # Shifted timing is an explicit benchmark for the selected simple rule.
    timing = _timing_shift_table(trades, frames, add_bar=selected_bar, fraction=selected_fraction, real_rows=selected_rows)

    # Winner/loser contribution concentration for the selected dynamic rule.
    contributions = sorted((abs(float(row.get("addon_contribution_bps", 0.0) or 0.0)) for row in selected_rows), reverse=True)
    positive_contrib = sorted((float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in selected_rows if float(row.get("addon_contribution_bps", 0.0) or 0.0) > 0), reverse=True)
    contribution_total = float(sum(positive_contrib))
    concentration = {"top1_positive_add_pct": float(100.0 * positive_contrib[0] / contribution_total) if positive_contrib and contribution_total else None, "top3_positive_add_pct": float(100.0 * sum(positive_contrib[:3]) / contribution_total) if positive_contrib and contribution_total else None, "largest_abs_add_bps": float(contributions[0]) if contributions else None}

    ranked = sorted(simple_metrics + static_metrics + veto_metrics, key=lambda item: (float(item["lockbox"]["net_return_bps"]), float(item["risk_normalized_to_core_dd"] or -1e99)), reverse=True)
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_PYRAMIDING_V3_RESEARCH",
        "research_only": True,
        "side_scope": "LONG_ONLY",
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "core_reference": {"trades": len(trades), "net_return_bps": core_net, "status": "FROZEN_UNCHANGED", "summary": core_summary},
        "execution_contract": {"trigger": "closed candle only", "entry": "next candle open", "max_adds_per_parent": 1, "add_exit": "parent exit", "add_stop_bps": ADDON_STOP_BPS, "future_mfe_used": False, "side": "LONG"},
        "diagnostics": diagnostics,
        "hypothesis": "early scale-in may improve risk-adjusted capital efficiency without a winner classifier",
        "simple_scale_in": {"summary": _table(simple_metrics), "details": simple_metrics},
        "static_leverage": {"summary": _table(static_metrics), "details": static_metrics},
        "selection": {"source": "train_plus_tune_only", "selected_simple_variant": selected_name, "selected_add_bar": selected_bar, "selected_fraction": selected_fraction, "lockbox_untouched": True},
        "early_failure_veto": {"base_variant": selected_name, "summary": _table(veto_metrics), "details": veto_details},
        "timing_shift": timing,
        "concentration": concentration,
        "ranked_descriptive": _table(ranked[:20]),
        "full_sample_over_100k_count": int(sum(float(item["combined"]["net_return_bps"]) >= 100000.0 for item in ranked)),
        "risk_normalization": {"reference": "frozen core max drawdown", "core_max_drawdown_bps": core_dd, "formula": "variant_return_bps * core_dd / variant_max_drawdown_bps"},
        "ledger": {"one_row_per_trade_per_experiment": True, "parent_add_combined_separate": True},
        "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "Simple scale-in is a position-management hypothesis. It must beat static leverage on risk-normalized lockbox and pass all controls before observation; no promotion is performed here."},
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, ledger_groups


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    args = parser.parse_args()
    report, groups = run()
    save = Path(args.save).resolve()
    ledger = Path(args.ledger).resolve()
    row_count = 0
    flat: list[dict[str, Any]] = []
    for group, rows in groups.items():
        for row in rows:
            flat.append({"experiment": group, **row})
    pd.DataFrame(flat).to_csv(ledger, index=False, encoding="utf-8-sig", float_format="%.12g")
    row_count = len(flat)
    report["ledger"].update({"path": str(ledger.relative_to(ROOT)).replace("\\", "/"), "row_count": int(row_count), "sha256": _sha256(ledger)})
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    best = report["ranked_descriptive"][0] if report["ranked_descriptive"] else {}
    print(json.dumps({"side_scope": report["side_scope"], "core_net_bps": report["core_reference"]["net_return_bps"], "selected_simple": report["selection"], "best_descriptive": best, "timing_shift_pass": report["timing_shift"]["pass"], "full_sample_over_100k_count": report["full_sample_over_100k_count"], "report": str(save), "ledger": str(ledger)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
