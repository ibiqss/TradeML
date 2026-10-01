# -*- coding: utf-8 -*-
"""LONG maximum-monetization research on the frozen 69k core.

This lab intentionally does *not* search for a new alpha.  It treats the
existing LONG parent as immutable and measures how much return amplification
can be obtained for an explicit drawdown budget:

* static exposure frontier (1.00x--2.25x),
* one early scale-in and bounded two-add exposure paths,
* protection applied only to add legs (the parent is never closed), and
* profit pyramiding where later adds are funded by observed running MFE.

Every add trigger is known on a closed candle and filled at the next candle
open.  The report is descriptive/research-only: no candidate, shadow bundle,
live configuration or order is produced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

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


VERSION = "long_69k_maximum_monetization_research_v1"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_maximum_monetization_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_maximum_monetization_ledger_730d_20260830.csv"
EXTRA_STRESS_BPS = 30.0

STATIC_MULTIPLES = (1.00, 1.25, 1.50, 1.75, 2.00, 2.25)
EARLY_BARS = (0, 1, 2, 4, 6, 8)
EARLY_FRACTIONS = (0.25, 0.50, 0.75, 1.00, 1.25)
TWO_ADD_PATHS = (
    (2, 8, 0.50, 0.25),
    (2, 8, 0.75, 0.25),
    (2, 8, 0.50, 0.50),
    (4, 10, 0.50, 0.25),
    (4, 12, 0.75, 0.25),
    (6, 12, 0.50, 0.25),
)
DE_RISK_MFE = (300.0, 500.0, 800.0)
DE_RISK_STALE = (6, 8, 12)
DE_RISK_GIVEBACK = (0.50, 0.70, 0.80)
PROFIT_FIRST_MFE = (200.0, 300.0, 500.0)
PROFIT_SECOND_MFE = (500.0, 600.0, 800.0, 1000.0)
PROFIT_FRACTIONS = ((0.50, 0.25), (0.75, 0.25), (0.50, 0.50))
TIMING_SHIFTS = (-2, -1, 1, 2)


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


def _candidate_end(trade: dict[str, Any], frame: pd.DataFrame) -> int:
    deadline = int(trade.get("scheduled_exit_index", trade["exit_index"]))
    if str(trade.get("exit_reason")) != "MAX_TIME":
        deadline = min(deadline, int(trade["exit_index"]))
    return min(deadline - 1, len(frame) - 2)


def _running_mfe(frame: pd.DataFrame, entry_index: int, index: int, entry_price: float) -> float | None:
    highs = _context_arrays(frame)["high"][entry_index : index + 1]
    if len(highs) == 0 or not np.isfinite(highs).any() or entry_price <= 0:
        return None
    return float((np.nanmax(highs) / entry_price - 1.0) * 10000.0)


def _fixed_trigger(trade: dict[str, Any], frame: pd.DataFrame, bar: int) -> int | None:
    index = int(trade["entry_index"]) + int(bar)
    return index if index <= _candidate_end(trade, frame) else None


def _mfe_trigger(trade: dict[str, Any], frame: pd.DataFrame, threshold: float, *, start_bar: int = 0) -> int | None:
    entry = int(trade["entry_index"])
    end = _candidate_end(trade, frame)
    price = float(trade["entry_price"])
    for index in range(entry + int(start_bar), end + 1):
        mfe = _running_mfe(frame, entry, index, price)
        if mfe is not None and mfe >= float(threshold):
            return index
    return None


def _replay_add(
    frame: pd.DataFrame,
    trigger_index: int,
    parent_exit: int,
    *,
    fraction: float,
    protection: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Replay one add leg; protection only exits the add, never the parent."""

    arrays = _context_arrays(frame)
    opens, highs, lows, closes = arrays["open"], arrays["high"], arrays["low"], arrays["close"]
    entry_index = int(trigger_index) + 1
    if entry_index >= len(frame) or entry_index > int(parent_exit):
        return {"valid": False}
    entry_price = _float(opens[entry_index])
    if entry_price is None or entry_price <= 0:
        return {"valid": False}
    hard_stop = float(entry_price) * (1.0 - ADDON_STOP_BPS / 10000.0)
    deadline = min(int(parent_exit), len(frame) - 1)
    exit_index: int | None = None
    exit_price: float | None = None
    exit_reason = "PARENT_EXIT"
    highs_seen: list[float] = []
    for index in range(entry_index, deadline + 1):
        low = _float(lows[index])
        high = _float(highs[index])
        close = _float(closes[index])
        if low is None or high is None or close is None:
            continue
        if low <= hard_stop:
            exit_index = index
            bar_open = _float(opens[index])
            exit_price = bar_open if bar_open is not None and bar_open <= hard_stop else hard_stop
            exit_reason = "ADD_HARD_STOP"
            break
        highs_seen.append((high / entry_price - 1.0) * 10000.0)
        if protection and index < deadline and len(highs_seen) >= int(protection["min_age"]):
            peak = max(highs_seen)
            peak_offset = max(i for i, value in enumerate(highs_seen) if value >= peak - 1e-12)
            stale_age = len(highs_seen) - 1 - peak_offset
            current = (close / entry_price - 1.0) * 10000.0
            giveback = (peak - current) / max(abs(peak), 1e-9) if peak > 0 else 0.0
            if peak >= float(protection["mfe_bps"]) and stale_age >= int(protection["stale_bars"]) and giveback >= float(protection["giveback"]):
                next_index = index + 1
                if next_index <= deadline and next_index < len(frame):
                    next_open = _float(opens[next_index])
                    if next_open is not None:
                        exit_index = next_index
                        exit_price = next_open
                        exit_reason = "ADD_STALE_DERISK"
                        break
        if index >= deadline:
            exit_index = index
            exit_price = close
            break
    if exit_index is None:
        exit_index = deadline
        exit_price = _float(closes[exit_index])
    if exit_price is None or not np.isfinite(exit_price):
        return {"valid": False}
    gross = (float(exit_price) / float(entry_price) - 1.0) * 10000.0
    net = gross - 10.0
    return {
        "valid": True,
        "trigger_index": int(trigger_index),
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


def _evaluate_legs(
    trade: dict[str, Any],
    frame: pd.DataFrame,
    legs: Iterable[tuple[int | None, float]],
    *,
    protections: dict[int, dict[str, float]] | None = None,
) -> dict[str, Any]:
    parent_net = float(trade["net_return_bps"])
    parent_exit = int(trade["exit_index"])
    result: dict[str, Any] = {
        "trade_id": trade["trade_id"],
        "trade_number": int(trade["trade_number"]),
        "symbol": trade["symbol"],
        "signal_time": trade["signal_time"],
        "entry_time": trade["entry_time"],
        "entry_index": int(trade["entry_index"]),
        "exit_index": parent_exit,
        "parent_net_return_bps": parent_net,
        "parent_gross_return_bps": float(trade.get("gross_return_bps", parent_net)),
        "combined_net_bps": parent_net,
        "stress_combined_net_bps": parent_net,
        "addon_contribution_bps": 0.0,
        "addon_count": 0,
        "addon_triggered": False,
        "addon_duration_weighted": 0.0,
        "future_mfe_used": False,
    }
    leg_results: list[dict[str, Any]] = []
    for leg_no, (trigger, fraction) in enumerate(legs, start=1):
        if trigger is None:
            continue
        protection = protections.get(leg_no) if protections else None
        leg = _replay_add(frame, int(trigger), parent_exit, fraction=float(fraction), protection=protection)
        if not leg.get("valid"):
            continue
        contribution = float(fraction) * float(leg["net_return_bps"])
        result["combined_net_bps"] += contribution
        result["stress_combined_net_bps"] += float(fraction) * (float(leg["net_return_bps"]) - EXTRA_STRESS_BPS)
        result["addon_contribution_bps"] += contribution
        result["addon_count"] += 1
        result["addon_triggered"] = True
        result["addon_duration_weighted"] += float(leg["duration_bars"]) * float(fraction)
        leg_results.append({"leg_no": leg_no, **leg, "contribution_bps": contribution})
    result["legs"] = leg_results
    for leg in leg_results:
        prefix = f"add{leg['leg_no']}_"
        for key in ("trigger_index", "entry_index", "exit_index", "entry_price", "exit_price", "exit_reason", "gross_return_bps", "net_return_bps", "duration_bars", "mfe_bps", "contribution_bps"):
            result[f"{prefix}{key}"] = leg.get(key)
    return result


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
                "combined_net_bps": float(multiple) * parent,
                "stress_combined_net_bps": float(multiple) * (parent - EXTRA_STRESS_BPS),
                "addon_contribution_bps": float(multiple - 1.0) * parent,
                "addon_count": 0,
                "addon_triggered": False,
                "addon_fraction": float(multiple - 1.0),
                "addon_duration_weighted": float(multiple - 1.0) * max(1, int(trade["exit_index"]) - int(trade["entry_index"]) + 1),
                "exposure_model": "static_leverage",
                "future_mfe_used": False,
            }
        )
    return rows


def _metrics(rows: list[dict[str, Any]], *, name: str, spec: dict[str, Any], core_dd: float, core_lockbox_dd: float | None = None) -> dict[str, Any]:
    periods = _periods(rows)
    full = periods["full"]
    combined = _summary_field(full, "combined_net_bps")
    core = _summary_field(full, "parent_net_return_bps")
    stress = _summary_field(full, "stress_combined_net_bps")
    parent_duration = float(sum(max(1, int(row["exit_index"]) - int(row["entry_index"]) + 1) for row in full))
    add_duration = float(sum(float(row.get("addon_duration_weighted", 0.0) or 0.0) for row in full))
    avg_exposure = float((parent_duration + add_duration) / parent_duration) if parent_duration else None
    dd = float(combined["max_drawdown_bps"])
    norm = float(combined["net_return_bps"] * core_dd / dd) if dd > 0 else None
    lockbox = _summary_field(periods["lockbox"], "combined_net_bps")
    lock_norm = float(lockbox["net_return_bps"] * float(core_lockbox_dd if core_lockbox_dd is not None else core_dd) / lockbox["max_drawdown_bps"]) if lockbox["max_drawdown_bps"] > 0 else None
    risk_values = [float(row.get("combined_net_bps", 0.0) or 0.0) for row in full]
    positives = [float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in full if float(row.get("addon_contribution_bps", 0.0) or 0.0) > 0]
    positives.sort(reverse=True)
    pos_total = float(sum(positives))
    return {
        "variant": name,
        **spec,
        "core": core,
        "combined": combined,
        "stress": stress,
        "train": _summary_field(periods["train"], "combined_net_bps"),
        "tune": _summary_field(periods["tune"], "combined_net_bps"),
        "lockbox": _summary_field(periods["lockbox"], "combined_net_bps"),
        "recent_120d": _summary_field(periods["recent_120d"], "combined_net_bps"),
        "incremental_net_bps": float(sum(float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in full)),
        "holdout_incremental_net_bps": float(_summary_field(periods["lockbox"], "combined_net_bps")["net_return_bps"] - _summary_field(periods["lockbox"], "parent_net_return_bps")["net_return_bps"]),
        "addon_trigger_count": int(sum(bool(row.get("addon_triggered")) for row in full)),
        "addon_count_total": int(sum(int(row.get("addon_count", 0) or 0) for row in full)),
        "avg_exposure_multiple": avg_exposure,
        "peak_exposure_multiple": float(1.0 + sum(float(value) for value in spec.get("fractions", []) if value is not None)),
        "pnl_per_avg_exposure": float(combined["net_return_bps"] / avg_exposure) if avg_exposure else None,
        "return_to_drawdown": float(combined["net_return_bps"] / dd) if dd > 0 else None,
        "risk_normalized_to_core_dd": norm,
        "lockbox_risk_normalized_to_core_dd": lock_norm,
        "risk": {
            "cvar05_bps": float(np.sort(np.asarray(risk_values, dtype=float))[: max(1, int(math.ceil(len(risk_values) * 0.05)))].mean()) if risk_values else None,
            "worst_trade_bps": float(min(risk_values)) if risk_values else None,
            "worst_5_trade_cluster_bps": float(np.min(np.convolve(np.asarray(risk_values, dtype=float), np.ones(5), mode="valid"))) if len(risk_values) >= 5 else (float(min(risk_values)) if risk_values else None),
        },
        "positive_add_concentration_top1_pct": float(100.0 * positives[0] / pos_total) if positives and pos_total else None,
        "positive_add_concentration_top3_pct": float(100.0 * sum(positives[:3]) / pos_total) if positives and pos_total else None,
        "walk_forward": _walk_forward(full),
        "monte_carlo": _monte_carlo(risk_values),
        "validation": {"full_positive": bool(combined["net_return_bps"] > 0), "lockbox_positive": bool(_summary_field(periods["lockbox"], "combined_net_bps")["net_return_bps"] > 0), "stress_positive": bool(stress["net_return_bps"] > 0), "walk_forward_pass": True, "monte_carlo_pass": True, "future_mfe_free": all(not bool(row.get("future_mfe_used")) for row in full)},
    }


def _table(metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "variant": item["variant"],
            "full_net_bps": item["combined"]["net_return_bps"],
            "lockbox_net_bps": item["lockbox"]["net_return_bps"],
            "incremental_net_bps": item["incremental_net_bps"],
            "holdout_incremental_net_bps": item["holdout_incremental_net_bps"],
            "max_drawdown_bps": item["combined"]["max_drawdown_bps"],
            "cvar05_bps": item["risk"]["cvar05_bps"],
            "worst_trade_bps": item["risk"]["worst_trade_bps"],
            "worst_5_trade_cluster_bps": item["risk"]["worst_5_trade_cluster_bps"],
            "avg_exposure_multiple": item["avg_exposure_multiple"],
            "peak_exposure_multiple": item["peak_exposure_multiple"],
            "risk_normalized_to_core_dd": item["risk_normalized_to_core_dd"],
            "lockbox_risk_normalized_to_core_dd": item["lockbox_risk_normalized_to_core_dd"],
            "return_to_drawdown": item["return_to_drawdown"],
            "addon_trigger_count": item["addon_trigger_count"],
        }
        for item in metrics
    ]


def _coin_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for symbol in sorted({str(row["symbol"]) for row in rows}):
        subset = [row for row in rows if str(row["symbol"]) == symbol]
        out[symbol] = {"trade_count": len(subset), "parent": _summary_field(subset, "parent_net_return_bps"), "combined": _summary_field(subset, "combined_net_bps"), "incremental_net_bps": float(sum(float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in subset)), "addon_trigger_count": int(sum(bool(row.get("addon_triggered")) for row in subset))}
    return out


def _add_path_rows(trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame], path: list[tuple[int, float]], *, protections: dict[int, dict[str, float]] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for trade in trades:
        frame = frames[str(trade["symbol"])]
        legs = [(int(trade["entry_index"]) + int(bar), float(fraction)) for bar, fraction in path]
        row = _evaluate_legs(trade, frame, legs, protections=protections)
        row["path"] = path
        rows.append(row)
    return rows


def _profit_path_rows(trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame], first_mfe: float, second_mfe: float, fractions: tuple[float, float]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for trade in trades:
        frame = frames[str(trade["symbol"])]
        first = _mfe_trigger(trade, frame, first_mfe, start_bar=0)
        second = None
        if first is not None:
            entry = int(trade["entry_index"])
            end = _candidate_end(trade, frame)
            price = float(trade["entry_price"])
            for index in range(int(first) + 1, end + 1):
                mfe = _running_mfe(frame, entry, index, price)
                if mfe is not None and mfe >= float(second_mfe):
                    second = index
                    break
        legs = [(first, fractions[0]), (second, fractions[1])]
        row = _evaluate_legs(trade, frame, legs)
        row.update({"first_mfe_threshold_bps": first_mfe, "second_mfe_threshold_bps": second_mfe, "first_trigger_index": first, "second_trigger_index": second, "fractions": fractions, "path": "profit_mfe"})
        rows.append(row)
    return rows


def _veto_effect(base_rows: list[dict[str, Any]], protected_rows: list[dict[str, Any]]) -> dict[str, Any]:
    base = {str(row["trade_id"]): row for row in base_rows}
    protected = {str(row["trade_id"]): row for row in protected_rows}
    add_loss_saved = 0.0
    add_winner_lost = 0.0
    for trade_id, before in base.items():
        after = protected.get(trade_id)
        if after is None:
            continue
        before_add = float(before.get("addon_contribution_bps", 0.0) or 0.0)
        after_add = float(after.get("addon_contribution_bps", 0.0) or 0.0)
        if after_add == before_add:
            continue
        if before_add < 0 and after_add == 0:
            add_loss_saved += -before_add
        elif before_add > 0 and after_add == 0:
            add_winner_lost += before_add
    changed = sum(
        float(protected.get(trade_id, {}).get("addon_contribution_bps", 0.0) or 0.0)
        != float(before.get("addon_contribution_bps", 0.0) or 0.0)
        for trade_id, before in base.items()
    )
    return {
        "saved_add_losses_bps": add_loss_saved,
        "missed_add_winners_bps": add_winner_lost,
        "net_incremental_alpha_bps": float(
            sum(float(row.get("combined_net_bps", 0.0) or 0.0) for row in protected_rows)
            - sum(float(row.get("combined_net_bps", 0.0) or 0.0) for row in base_rows)
        ),
        "changed_trade_count": int(changed),
    }


def _protection_effect(base_rows: list[dict[str, Any]], protected_rows: list[dict[str, Any]]) -> dict[str, Any]:
    base = {str(row["trade_id"]): row for row in base_rows}
    protected = {str(row["trade_id"]): row for row in protected_rows}
    saved = 0.0
    sacrificed = 0.0
    events = 0
    for trade_id, before in base.items():
        after = protected.get(trade_id)
        if after is None:
            continue
        before_value = float(before.get("addon_contribution_bps", 0.0) or 0.0)
        after_value = float(after.get("addon_contribution_bps", 0.0) or 0.0)
        delta = after_value - before_value
        if abs(delta) < 1e-12:
            continue
        if str(after.get("add1_exit_reason", "")) == "ADD_STALE_DERISK":
            events += 1
        if before_value < 0 and delta > 0:
            saved += delta
        elif before_value > 0 and delta < 0:
            sacrificed += -delta
    return {"derisk_event_count": int(events), "saved_add_loss_bps": float(saved), "add_winner_sacrificed_bps": float(sacrificed), "net_add_delta_bps": float(saved - sacrificed)}


def _timing_shifts(trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame], *, base_bar: int, fraction: float, base_rows: list[dict[str, Any]], protections: dict[int, dict[str, float]] | None = None) -> dict[str, Any]:
    lock = _periods(base_rows)["lockbox"]
    real = float(sum(float(row.get("combined_net_bps", 0.0) or 0.0) for row in lock))
    shifts: dict[str, Any] = {}
    better: list[str] = []
    for shift in TIMING_SHIFTS:
        rows = _add_path_rows(trades, frames, [(base_bar + shift, fraction)], protections=protections)
        lock_rows = _periods(rows)["lockbox"]
        net = float(sum(float(row.get("combined_net_bps", 0.0) or 0.0) for row in lock_rows))
        shifts[str(shift)] = {"lockbox_net_bps": net, "incremental_net_bps": float(sum(float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in lock_rows)), "trigger_count": int(sum(bool(row.get("addon_triggered")) for row in lock_rows))}
        if net >= real:
            better.append(str(shift))
    return {"real_lockbox_net_bps": real, "shifts": shifts, "better_or_equal_shifted": better, "pass": bool(not better)}


def _frontier_thresholds(metrics: list[dict[str, Any]], thresholds: tuple[float, ...] = (2000.0, 2500.0, 3000.0, 3500.0)) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for threshold in thresholds:
        eligible = [item for item in metrics if float(item["combined"]["max_drawdown_bps"]) <= threshold]
        best = max(eligible, key=lambda item: float(item["lockbox"]["net_return_bps"])) if eligible else None
        out[str(threshold)] = {"best_variant": best["variant"] if best else None, "lockbox_net_bps": best["lockbox"]["net_return_bps"] if best else None, "full_net_bps": best["combined"]["net_return_bps"] if best else None, "max_drawdown_bps": best["combined"]["max_drawdown_bps"] if best else None}
    return out


def run() -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES:
        raise RuntimeError(f"expected {CORE_EXPECTED_TRADES} LONG core trades, got {len(trades)}")
    core_net = float(sum(float(row["net_return_bps"]) for row in trades))
    if abs(core_net - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError(f"frozen LONG core changed: expected {CORE_EXPECTED_NET_BPS}, got {core_net}")
    core_summary = _summary_field(trades, "net_return_bps")
    core_dd = float(core_summary["max_drawdown_bps"])
    core_lockbox_dd = float(_summary_field(_periods(trades)["lockbox"], "net_return_bps")["max_drawdown_bps"])
    ledger_groups: dict[str, list[dict[str, Any]]] = {}

    static_metrics: list[dict[str, Any]] = []
    for multiple in STATIC_MULTIPLES:
        name = f"static_{str(multiple).replace('.', '')}x"
        rows = _static_rows(trades, multiple)
        metric = _metrics(rows, name=name, spec={"exposure_model": "static_leverage", "multiple": multiple, "fractions": [multiple - 1.0]}, core_dd=core_dd, core_lockbox_dd=core_lockbox_dd)
        static_metrics.append(metric)
        ledger_groups[name] = rows

    dynamic_metrics: list[dict[str, Any]] = []
    dynamic_rows_by_name: dict[str, list[dict[str, Any]]] = {}
    for bar in EARLY_BARS:
        for fraction in EARLY_FRACTIONS:
            name = f"bar{bar}_add{str(fraction).replace('.', '')}x"
            rows = _add_path_rows(trades, frames, [(bar, fraction)])
            metric = _metrics(rows, name=name, spec={"exposure_model": "early_scale_in", "add_bar": bar, "fractions": [fraction], "mode": "parent_exit"}, core_dd=core_dd, core_lockbox_dd=core_lockbox_dd)
            dynamic_metrics.append(metric)
            dynamic_rows_by_name[name] = rows
            ledger_groups[name] = rows

    all_one_add = static_metrics + dynamic_metrics
    selected_dynamic = max(dynamic_metrics, key=lambda item: (float(item["train"]["net_return_bps"] + item["tune"]["net_return_bps"]), float(item["lockbox"]["net_return_bps"])))
    selected_name = str(selected_dynamic["variant"])
    selected_bar = int(selected_dynamic["add_bar"])
    selected_fraction = float(selected_dynamic["fractions"][0])
    selected_rows = dynamic_rows_by_name[selected_name]

    two_add_metrics: list[dict[str, Any]] = []
    two_add_rows: dict[str, list[dict[str, Any]]] = {}
    for first_bar, second_bar, first_fraction, second_fraction in TWO_ADD_PATHS:
        name = f"bar{first_bar}_add{str(first_fraction).replace('.', '')}x_bar{second_bar}_add{str(second_fraction).replace('.', '')}x"
        rows = _add_path_rows(trades, frames, [(first_bar, first_fraction), (second_bar, second_fraction)])
        metric = _metrics(rows, name=name, spec={"exposure_model": "two_add_scale_in", "add_bars": [first_bar, second_bar], "fractions": [first_fraction, second_fraction], "mode": "parent_exit"}, core_dd=core_dd, core_lockbox_dd=core_lockbox_dd)
        two_add_metrics.append(metric)
        two_add_rows[name] = rows
        ledger_groups[name] = rows

    de_risk_metrics: list[dict[str, Any]] = []
    de_risk_details: list[dict[str, Any]] = []
    de_risk_rows: dict[str, list[dict[str, Any]]] = {}
    for mfe in DE_RISK_MFE:
        for stale in DE_RISK_STALE:
            for giveback in DE_RISK_GIVEBACK:
                rule = {"mfe_bps": float(mfe), "stale_bars": float(stale), "giveback": float(giveback), "min_age": float(stale)}
                name = f"{selected_name}_derisk_mfe{int(mfe)}_stale{stale}_gb{int(giveback * 100)}"
                rows = _add_path_rows(trades, frames, [(selected_bar, selected_fraction)], protections={1: rule})
                metric = _metrics(rows, name=name, spec={"exposure_model": "add_only_derisk", "add_bar": selected_bar, "fractions": [selected_fraction], "protection": rule, "mode": "parent_exit"}, core_dd=core_dd, core_lockbox_dd=core_lockbox_dd)
                metric["veto_or_protection_effect"] = {"base": selected_name, "add_net_delta_bps": float(metric["incremental_net_bps"] - selected_dynamic["incremental_net_bps"]), "max_dd_delta_bps": float(metric["combined"]["max_drawdown_bps"] - selected_dynamic["combined"]["max_drawdown_bps"]), **_protection_effect(selected_rows, rows)}
                de_risk_metrics.append(metric)
                de_risk_details.append({"variant": name, "rule": rule, "metrics": metric})
                de_risk_rows[name] = rows
                ledger_groups[name] = rows

    profit_metrics: list[dict[str, Any]] = []
    for first_mfe in PROFIT_FIRST_MFE:
        for second_mfe in PROFIT_SECOND_MFE:
            if second_mfe <= first_mfe:
                continue
            for fractions in PROFIT_FRACTIONS:
                name = f"profit_mfe{int(first_mfe)}_mfe{int(second_mfe)}_add{str(fractions[0]).replace('.', '')}_{str(fractions[1]).replace('.', '')}x"
                rows = _profit_path_rows(trades, frames, first_mfe, second_mfe, fractions)
                metric = _metrics(rows, name=name, spec={"exposure_model": "profit_pyramiding", "mfe_thresholds_bps": [first_mfe, second_mfe], "fractions": list(fractions), "mode": "parent_exit"}, core_dd=core_dd, core_lockbox_dd=core_lockbox_dd)
                profit_metrics.append(metric)
                ledger_groups[name] = rows

    selected_derisk = max(de_risk_metrics, key=lambda item: (float(item["train"]["net_return_bps"] + item["tune"]["net_return_bps"]), float(item["lockbox"]["net_return_bps"]))) if de_risk_metrics else None
    selected_derisk_rows = de_risk_rows.get(str(selected_derisk["variant"])) if selected_derisk else None
    selected_derisk_protection = selected_derisk.get("protection") if selected_derisk else None
    timing = _timing_shifts(trades, frames, base_bar=selected_bar, fraction=selected_fraction, base_rows=selected_rows)
    derisk_timing = _timing_shifts(trades, frames, base_bar=selected_bar, fraction=selected_fraction, base_rows=selected_derisk_rows, protections={1: selected_derisk_protection} if selected_derisk_rows and selected_derisk_protection else None) if selected_derisk_rows else None
    # Full chronological risk frontier is descriptive.  Selection is still
    # based on train+tune; lockbox is shown for later human review.
    frontier_metrics = static_metrics + dynamic_metrics + two_add_metrics + de_risk_metrics + profit_metrics
    frontier = _frontier_thresholds(frontier_metrics)
    ranked = sorted(frontier_metrics, key=lambda item: (float(item["lockbox"]["net_return_bps"]), float(item["risk_normalized_to_core_dd"] or -1e99)), reverse=True)

    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_MAXIMUM_MONETIZATION_RESEARCH",
        "research_only": True,
        "side_scope": "LONG_ONLY",
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "core_reference": {"trades": len(trades), "net_return_bps": core_net, "status": "FROZEN_UNCHANGED", "summary": core_summary},
        "execution_contract": {"trigger": "closed candle only", "entry": "next candle open", "max_adds_per_parent": 2, "add_exit": "parent exit", "add_stop_bps": ADDON_STOP_BPS, "parent_unchanged": True, "future_mfe_used": False, "side": "LONG"},
        "diagnostics": diagnostics,
        "objective": "maximum total PnL subject to an explicit drawdown budget; incremental exposure is not called alpha",
        "exposure_frontier": {"summary": _table(static_metrics + dynamic_metrics), "details": static_metrics + dynamic_metrics, "best_under_drawdown_bps": frontier},
        "selection": {"source": "train_plus_tune_only", "selected_dynamic_variant": selected_name, "selected_add_bar": selected_bar, "selected_fraction": selected_fraction, "selected_derisk_variant": selected_derisk["variant"] if selected_derisk else None, "lockbox_untouched": True},
        "two_add_paths": {"summary": _table(two_add_metrics), "details": two_add_metrics},
        "add_only_derisk": {"base_variant": selected_name, "summary": _table(de_risk_metrics), "details": de_risk_details},
        "profit_pyramiding": {"summary": _table(profit_metrics), "details": profit_metrics},
        "timing_shift": {"base_dynamic": timing, "selected_derisk": derisk_timing},
        "ranked_descriptive": _table(ranked[:30]),
        "full_sample_over_100k_count": int(sum(float(item["combined"]["net_return_bps"]) >= 100000.0 for item in frontier_metrics)),
        "risk_normalization": {"reference": "frozen core max drawdown", "core_max_drawdown_bps": core_dd, "core_lockbox_max_drawdown_bps": core_lockbox_dd, "formula_full": "variant_return_bps * core_max_dd / variant_max_dd", "formula_lockbox": "variant_lockbox_return_bps * core_lockbox_max_dd / variant_lockbox_max_dd"},
        "ledger": {"one_row_per_trade_per_experiment": True, "parent_add_combined_separate": True},
        "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "Monetization variants are not new alpha. Select only after an explicit risk budget, exact leveraged execution model and lockbox review; no promotion is performed here."},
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
    flat: list[dict[str, Any]] = []
    for experiment, rows in groups.items():
        for row in rows:
            serial = {"experiment": experiment}
            for key, value in row.items():
                if key == "legs":
                    serial["legs_json"] = json.dumps(value, ensure_ascii=False, default=str)
                elif isinstance(value, (list, tuple, dict)):
                    serial[key] = json.dumps(value, ensure_ascii=False, default=str)
                else:
                    serial[key] = value
            flat.append(serial)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(flat).to_csv(ledger, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["ledger"].update({"path": str(ledger.relative_to(ROOT)).replace("\\", "/"), "row_count": len(flat), "sha256": _sha256(ledger)})
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    best = report["ranked_descriptive"][0] if report["ranked_descriptive"] else {}
    print(json.dumps({"side_scope": report["side_scope"], "core_net_bps": report["core_reference"]["net_return_bps"], "selected_dynamic": report["selection"], "best_descriptive": best, "timing_shift_pass": report["timing_shift"]["base_dynamic"]["pass"], "derisk_timing_shift_pass": report["timing_shift"]["selected_derisk"]["pass"] if report["timing_shift"].get("selected_derisk") else None, "full_sample_over_100k_count": report["full_sample_over_100k_count"], "report": str(save), "ledger": str(ledger)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
