# -*- coding: utf-8 -*-
"""V5 add-only de-risk research for the frozen LONG monetization core.

The parent 69k LONG and the ``bar0 + 1.25x`` monetization layer are fixed.
Only the add leg is managed.  The lab compares one-stage full/partial
de-risking with a two-stage state machine, then measures whether the de-risk
event itself has causal timing value.  It is research-only and never creates a
candidate, shadow bundle, live configuration or order.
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
from analysis.strategy_factory.long_69k_maximum_monetization_research import (  # noqa: E402
    ADDON_STOP_BPS,
    _build_trade_rows,
    _context_arrays,
    _float,
    _monte_carlo,
    _periods,
    _summary_field,
    _ts,
    _walk_forward,
)


VERSION = "long_69k_maximum_monetization_v5"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_ledger_730d_20260830.csv"

BASE_BAR = 0
BASE_ADD_FRACTION = 1.25
MIN_AGES = (8, 12, 18)
MFE_ACTIVATIONS = (200.0, 300.0, 400.0, 500.0)
STALE_BARS = (6, 9, 12, 18)
GIVEBACKS = (0.50, 0.60, 0.70, 0.80)
ACTION_FRACTIONS = (0.25, 0.50, 1.00)
STATE_CONFIRM_BARS = (3, 6)
TIMING_OFFSETS = (-6, -3, 0, 3, 6)
EXTRA_STRESS_BPS = 30.0


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate_end(trade: dict[str, Any], frame: pd.DataFrame) -> int:
    deadline = int(trade.get("scheduled_exit_index", trade["exit_index"]))
    if str(trade.get("exit_reason")) != "MAX_TIME":
        deadline = min(deadline, int(trade["exit_index"]))
    return min(deadline - 1, len(frame) - 2)


def _piece(entry_price: float, exit_price: float, size: float, entry_index: int, exit_index: int, reason: str) -> dict[str, Any]:
    gross = (float(exit_price) / float(entry_price) - 1.0) * 10000.0
    net = gross - 10.0
    return {"size": float(size), "gross_bps": float(gross), "net_bps": float(net), "contribution_bps": float(size) * float(net), "duration_bars": int(exit_index - entry_index + 1), "exit_index": int(exit_index), "exit_reason": reason}


def _replay_add(
    frame: pd.DataFrame,
    trigger_index: int,
    parent_exit: int,
    *,
    initial_fraction: float,
    protection: dict[str, Any] | None = None,
    forced_event_index: int | None = None,
    forced_close_fraction: float | None = None,
) -> dict[str, Any]:
    """Replay an add with optional partial/full causal de-risking."""

    arrays = _context_arrays(frame)
    opens, highs, lows, closes = arrays["open"], arrays["high"], arrays["low"], arrays["close"]
    entry_index = int(trigger_index) + 1
    if entry_index >= len(frame) or entry_index > int(parent_exit):
        return {"valid": False}
    entry_price = _float(opens[entry_index])
    if entry_price is None or entry_price <= 0:
        return {"valid": False}
    deadline = min(int(parent_exit), len(frame) - 1)
    hard_stop = float(entry_price) * (1.0 - ADDON_STOP_BPS / 10000.0)
    remaining = float(initial_fraction)
    pieces: list[dict[str, Any]] = []
    highs_seen: list[float] = []
    warning_index: int | None = None
    forced_done = False
    for index in range(entry_index, deadline + 1):
        low = _float(lows[index])
        high = _float(highs[index])
        close = _float(closes[index])
        if low is None or high is None or close is None:
            continue
        if low <= hard_stop and remaining > 0:
            stop_open = _float(opens[index])
            stop_price = stop_open if stop_open is not None and stop_open <= hard_stop else hard_stop
            pieces.append(_piece(entry_price, stop_price, remaining, entry_index, index, "ADD_HARD_STOP"))
            remaining = 0.0
            break
        highs_seen.append((high / entry_price - 1.0) * 10000.0)
        peak = max(highs_seen) if highs_seen else 0.0
        peak_offset = max(i for i, value in enumerate(highs_seen) if value >= peak - 1e-12) if highs_seen else 0
        stale_age = len(highs_seen) - 1 - peak_offset
        current = (close / entry_price - 1.0) * 10000.0
        giveback = (peak - current) / max(abs(peak), 1e-9) if peak > 0 else 0.0

        # Event-study mode: force one reduction at a shifted observed event.
        if forced_event_index is not None and not forced_done and index >= int(forced_event_index) and remaining > 0:
            next_index = index + 1
            if next_index <= deadline and next_index < len(frame):
                next_open = _float(opens[next_index])
                if next_open is not None:
                    close_fraction = float(forced_close_fraction if forced_close_fraction is not None else 1.0)
                    close_size = min(remaining, float(initial_fraction) * close_fraction)
                    pieces.append(_piece(entry_price, next_open, close_size, entry_index, next_index, "FORCED_DERISK"))
                    remaining -= close_size
                    forced_done = True
                    if remaining <= 1e-12:
                        remaining = 0.0
                        break
            continue

        if protection and remaining > 0:
            age_bars = len(highs_seen)
            min_age = int(protection.get("min_age", 0))
            activation = peak >= float(protection["mfe_bps"])
            stale_ok = stale_age >= int(protection["stale_bars"])
            giveback_ok = giveback >= float(protection["giveback"])
            warning_ok = age_bars >= min_age and activation and stale_ok and giveback_ok
            if warning_index is None and warning_ok and index < deadline:
                next_index = index + 1
                next_open = _float(opens[next_index]) if next_index < len(frame) else None
                if next_open is not None:
                    close_fraction = float(protection["close_fraction"])
                    close_size = min(remaining, float(initial_fraction) * close_fraction)
                    pieces.append(_piece(entry_price, next_open, close_size, entry_index, next_index, "ADD_STALE_DERISK"))
                    remaining -= close_size
                    warning_index = index
                    if remaining <= 1e-12:
                        remaining = 0.0
                        break
                    continue
            elif warning_index is not None and bool(protection.get("state_machine", False)) and remaining > 0 and index < deadline:
                # State-machine second stage: deterioration persists rather
                # than merely touching the first warning condition.
                confirm_stale = stale_age >= int(protection["stale_bars"]) + int(protection.get("confirm_bars", 0))
                confirm_giveback = giveback >= min(0.90, float(protection["giveback"]) + float(protection.get("extra_giveback", 0.0)))
                next_index = index + 1
                next_open = _float(opens[next_index]) if next_index < len(frame) else None
                if confirm_stale and confirm_giveback and next_open is not None:
                    pieces.append(_piece(entry_price, next_open, remaining, entry_index, next_index, "ADD_FULL_DERISK"))
                    remaining = 0.0
                    break
        if index >= deadline and remaining > 0:
            pieces.append(_piece(entry_price, close, remaining, entry_index, index, "PARENT_EXIT"))
            remaining = 0.0
    if remaining > 0:
        exit_index = min(deadline, len(frame) - 1)
        exit_price = _float(closes[exit_index])
        if exit_price is not None:
            pieces.append(_piece(entry_price, exit_price, remaining, entry_index, exit_index, "PARENT_EXIT"))
    if not pieces:
        return {"valid": False}
    contribution = float(sum(float(item["contribution_bps"]) for item in pieces))
    stress_contribution = float(sum(float(item["size"]) * (float(item["net_bps"]) - EXTRA_STRESS_BPS) for item in pieces))
    last = pieces[-1]
    return {
        "valid": True,
        "entry_index": int(entry_index),
        "entry_price": float(entry_price),
        "exit_index": int(last["exit_index"]),
        "exit_reason": str(last["exit_reason"]),
        "net_return_bps": float(contribution / initial_fraction),
        "gross_return_bps": float(sum(float(item["size"]) * (float(item["net_bps"]) + 10.0) for item in pieces) / initial_fraction),
        "contribution_bps": contribution,
        "stress_contribution_bps": stress_contribution,
        "duration_weighted": float(sum(float(item["size"]) * int(item["duration_bars"]) for item in pieces)),
        "mfe_bps": float(max(highs_seen)) if highs_seen else 0.0,
        "warning_index": warning_index,
        "pieces": pieces,
    }


def _evaluate_path(trade: dict[str, Any], frame: pd.DataFrame, *, add_bar: int, initial_fraction: float, protection: dict[str, Any] | None = None) -> dict[str, Any]:
    parent_net = float(trade["net_return_bps"])
    trigger = int(trade["entry_index"]) + int(add_bar)
    add = _replay_add(frame, trigger, int(trade["exit_index"]), initial_fraction=initial_fraction, protection=protection)
    contribution = float(add.get("contribution_bps", 0.0) or 0.0) if add.get("valid") else 0.0
    stress_contribution = float(add.get("stress_contribution_bps", 0.0) or 0.0) if add.get("valid") else 0.0
    row: dict[str, Any] = {
        "trade_id": trade["trade_id"],
        "trade_number": int(trade["trade_number"]),
        "symbol": trade["symbol"],
        "signal_time": trade["signal_time"],
        "entry_time": trade["entry_time"],
        "entry_index": int(trade["entry_index"]),
        "exit_index": int(trade["exit_index"]),
        "parent_net_return_bps": parent_net,
        "parent_gross_return_bps": float(trade.get("gross_return_bps", parent_net)),
        "combined_net_bps": parent_net + contribution,
        "stress_combined_net_bps": parent_net + stress_contribution,
        "addon_triggered": bool(add.get("valid")),
        "addon_count": 1 if add.get("valid") else 0,
        "addon_fraction": float(initial_fraction),
        "addon_contribution_bps": contribution,
        "addon_net_return_bps": float(add.get("net_return_bps", 0.0) or 0.0),
        "addon_duration_weighted": float(add.get("duration_weighted", 0.0) or 0.0),
        "addon_warning_index": add.get("warning_index"),
        "addon_exit_reason": add.get("exit_reason"),
        "addon_mfe_bps": add.get("mfe_bps"),
        "future_mfe_used": False,
        "protection_event_count": int(1 if add.get("warning_index") is not None else 0),
        "protection": protection or None,
    }
    for number, piece in enumerate(add.get("pieces", []), start=1):
        row[f"add_piece{number}_size"] = piece["size"]
        row[f"add_piece{number}_net_bps"] = piece["net_bps"]
        row[f"add_piece{number}_contribution_bps"] = piece["contribution_bps"]
        row[f"add_piece{number}_exit_index"] = piece["exit_index"]
        row[f"add_piece{number}_exit_reason"] = piece["exit_reason"]
    return row


def _static_rows(trades: list[dict[str, Any]], multiple: float) -> list[dict[str, Any]]:
    rows = []
    for trade in trades:
        parent = float(trade["net_return_bps"])
        duration = max(1, int(trade["exit_index"]) - int(trade["entry_index"]) + 1)
        rows.append({"trade_id": trade["trade_id"], "trade_number": int(trade["trade_number"]), "symbol": trade["symbol"], "signal_time": trade["signal_time"], "entry_index": int(trade["entry_index"]), "exit_index": int(trade["exit_index"]), "parent_net_return_bps": parent, "parent_gross_return_bps": float(trade.get("gross_return_bps", parent)), "combined_net_bps": float(multiple) * parent, "stress_combined_net_bps": float(multiple) * (parent - EXTRA_STRESS_BPS), "addon_triggered": False, "addon_count": 0, "addon_fraction": float(multiple - 1.0), "addon_contribution_bps": float(multiple - 1.0) * parent, "addon_net_return_bps": parent, "addon_duration_weighted": float(multiple - 1.0) * duration, "future_mfe_used": False})
    return rows


def _metrics(rows: list[dict[str, Any]], *, name: str, spec: dict[str, Any], core_dd: float, core_lock_dd: float) -> dict[str, Any]:
    periods = _periods(rows)
    full = periods["full"]
    combined = _summary_field(full, "combined_net_bps")
    core = _summary_field(full, "parent_net_return_bps")
    stress = _summary_field(full, "stress_combined_net_bps")
    lock = _summary_field(periods["lockbox"], "combined_net_bps")
    lock_parent = _summary_field(periods["lockbox"], "parent_net_return_bps")
    parent_duration = float(sum(max(1, int(row["exit_index"]) - int(row["entry_index"]) + 1) for row in full))
    add_duration = float(sum(float(row.get("addon_duration_weighted", 0.0) or 0.0) for row in full))
    avg_exposure = float((parent_duration + add_duration) / parent_duration) if parent_duration else None
    dd = float(combined["max_drawdown_bps"])
    lock_dd = float(lock["max_drawdown_bps"])
    full_norm = float(combined["net_return_bps"] * core_dd / dd) if dd > 0 else None
    lock_norm = float(lock["net_return_bps"] * core_lock_dd / lock_dd) if lock_dd > 0 else None
    values = np.asarray([float(row.get("combined_net_bps", 0.0) or 0.0) for row in full], dtype=float)
    tail_n = max(1, int(math.ceil(len(values) * 0.05))) if len(values) else 0
    cvar = float(np.sort(values)[:tail_n].mean()) if tail_n else None
    ordered = sorted(full, key=lambda row: _ts(row["signal_time"]))
    series = np.asarray([float(row.get("combined_net_bps", 0.0) or 0.0) for row in ordered], dtype=float)
    rolling5 = np.convolve(series, np.ones(5), mode="valid") if len(series) >= 5 else series
    positive = sorted((float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in full if float(row.get("addon_contribution_bps", 0.0) or 0.0) > 0), reverse=True)
    positive_total = float(sum(positive))
    return {
        "variant": name,
        **spec,
        "core": core,
        "combined": combined,
        "stress": stress,
        "train": _summary_field(periods["train"], "combined_net_bps"),
        "tune": _summary_field(periods["tune"], "combined_net_bps"),
        "lockbox": lock,
        "recent_120d": _summary_field(periods["recent_120d"], "combined_net_bps"),
        "incremental_net_bps": float(sum(float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in full)),
        "holdout_incremental_net_bps": float(lock["net_return_bps"] - lock_parent["net_return_bps"]),
        "addon_trigger_count": int(sum(bool(row.get("addon_triggered")) for row in full)),
        "protection_event_count": int(sum(int(row.get("protection_event_count", 0) or 0) for row in full)),
        "avg_exposure_multiple": avg_exposure,
        "peak_exposure_multiple": float(1.0 + sum(float(value) for value in spec.get("fractions", []) if value is not None)),
        "pnl_per_avg_exposure": float(combined["net_return_bps"] / avg_exposure) if avg_exposure else None,
        "return_to_drawdown": float(combined["net_return_bps"] / dd) if dd > 0 else None,
        "risk_normalized_to_core_dd": full_norm,
        "lockbox_risk_normalized_to_core_dd": lock_norm,
        "risk": {"cvar05_bps": cvar, "worst_trade_bps": float(values.min()) if len(values) else None, "worst_5_trade_cluster_bps": float(rolling5.min()) if len(rolling5) else None},
        "positive_add_concentration_top1_pct": float(100.0 * positive[0] / positive_total) if positive and positive_total else None,
        "positive_add_concentration_top3_pct": float(100.0 * sum(positive[:3]) / positive_total) if positive and positive_total else None,
        "walk_forward": _walk_forward(full),
        "monte_carlo": _monte_carlo(values.tolist()),
    }


def _table(metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"variant": item["variant"], "full_net_bps": item["combined"]["net_return_bps"], "lockbox_net_bps": item["lockbox"]["net_return_bps"], "incremental_net_bps": item["incremental_net_bps"], "holdout_incremental_net_bps": item["holdout_incremental_net_bps"], "max_drawdown_bps": item["combined"]["max_drawdown_bps"], "lockbox_max_drawdown_bps": item["lockbox"]["max_drawdown_bps"], "cvar05_bps": item["risk"]["cvar05_bps"], "worst_trade_bps": item["risk"]["worst_trade_bps"], "worst_5_trade_cluster_bps": item["risk"]["worst_5_trade_cluster_bps"], "avg_exposure_multiple": item["avg_exposure_multiple"], "peak_exposure_multiple": item["peak_exposure_multiple"], "risk_normalized_to_core_dd": item["risk_normalized_to_core_dd"], "lockbox_risk_normalized_to_core_dd": item["lockbox_risk_normalized_to_core_dd"], "return_to_drawdown": item["return_to_drawdown"], "addon_trigger_count": item["addon_trigger_count"], "protection_event_count": item["protection_event_count"]} for item in metrics]


def _variant_name(mfe: float, stale: int, giveback: float, close_fraction: float, *, state_machine: bool = False, confirm: int = 0, extra: float = 0.0) -> str:
    prefix = "sm" if state_machine else "one"
    suffix = f"_confirm{confirm}_extra{int(extra * 100)}" if state_machine else ""
    return f"bar0_add125x_{prefix}_mfe{int(mfe)}_stale{int(stale)}_gb{int(giveback * 100)}_close{int(close_fraction * 100)}{suffix}"


def _protection_rows(trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame], protection: dict[str, Any], *, name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for trade in trades:
        frame = frames[str(trade["symbol"])]
        row = _evaluate_path(trade, frame, add_bar=BASE_BAR, initial_fraction=BASE_ADD_FRACTION, protection=protection)
        row["variant"] = name
        row["side"] = "LONG"
        rows.append(row)
    return rows


def _protection_effect(base_rows: list[dict[str, Any]], protected_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Attribute add-leg changes without ever treating parent PnL as saved."""
    base = {str(row["trade_id"]): row for row in base_rows}
    protected = {str(row["trade_id"]): row for row in protected_rows}
    saved = 0.0
    sacrificed = 0.0
    changed = 0
    event_count = 0
    for trade_id, before in base.items():
        after = protected.get(trade_id)
        if after is None:
            continue
        before_value = float(before.get("addon_contribution_bps", 0.0) or 0.0)
        after_value = float(after.get("addon_contribution_bps", 0.0) or 0.0)
        delta = after_value - before_value
        if abs(delta) < 1e-12:
            continue
        changed += 1
        if before_value < 0.0 and delta > 0.0:
            saved += delta
        elif before_value > 0.0 and delta < 0.0:
            sacrificed += -delta
        if int(after.get("protection_event_count", 0) or 0) > 0:
            event_count += int(after.get("protection_event_count", 0) or 0)
    return {
        "derisk_event_count": int(event_count),
        "changed_trade_count": int(changed),
        "saved_add_loss_bps": float(saved),
        "add_winner_sacrificed_bps": float(sacrificed),
        "net_add_delta_bps": float(saved - sacrificed),
    }


def _metrics_with_effect(rows: list[dict[str, Any]], base_rows: list[dict[str, Any]], *, name: str, spec: dict[str, Any], core_dd: float, core_lock_dd: float) -> dict[str, Any]:
    metric = _metrics(rows, name=name, spec=spec, core_dd=core_dd, core_lock_dd=core_lock_dd)
    metric["protection_effect_vs_base"] = _protection_effect(base_rows, rows)
    metric["validation"] = {
        "full_positive": bool(metric["combined"]["net_return_bps"] > 0),
        "lockbox_positive": bool(metric["lockbox"]["net_return_bps"] > 0),
        "stress_positive": bool(metric["stress"]["net_return_bps"] > 0),
        "future_mfe_free": all(not bool(row.get("future_mfe_used")) for row in rows),
        "parent_unchanged": bool(all(abs(float(row.get("parent_net_return_bps", 0.0)) - float(base_rows[idx].get("parent_net_return_bps", 0.0))) < 1e-9 for idx, row in enumerate(rows))),
    }
    return metric


def _select_train_tune(metrics: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Select without using lockbox/full-sample performance for ranking."""
    if not metrics:
        return None
    return max(
        metrics,
        key=lambda item: (
            float(item["train"]["net_return_bps"]) + float(item["tune"]["net_return_bps"]),
            float(item["tune"]["net_return_bps"]),
            float(item["train"]["net_return_bps"]),
            -float(item["protection_effect_vs_base"].get("derisk_event_count", 0)),
        ),
    )


def _forced_event_row(trade: dict[str, Any], frame: pd.DataFrame, event_index: int, close_fraction: float, *, variant: str) -> dict[str, Any]:
    parent_net = float(trade["net_return_bps"])
    add = _replay_add(
        frame,
        int(trade["entry_index"]) + BASE_BAR,
        int(trade["exit_index"]),
        initial_fraction=BASE_ADD_FRACTION,
        forced_event_index=event_index,
        forced_close_fraction=close_fraction,
    )
    contribution = float(add.get("contribution_bps", 0.0) or 0.0) if add.get("valid") else 0.0
    row: dict[str, Any] = {
        "variant": variant,
        "side": "LONG",
        "trade_id": trade["trade_id"],
        "trade_number": int(trade["trade_number"]),
        "symbol": trade["symbol"],
        "signal_time": trade["signal_time"],
        "entry_time": trade["entry_time"],
        "entry_index": int(trade["entry_index"]),
        "exit_index": int(trade["exit_index"]),
        "parent_net_return_bps": parent_net,
        "parent_gross_return_bps": float(trade.get("gross_return_bps", parent_net)),
        "combined_net_bps": parent_net + contribution,
        "stress_combined_net_bps": parent_net + float(add.get("stress_contribution_bps", 0.0) or 0.0),
        "addon_triggered": bool(add.get("valid")),
        "addon_count": 1 if add.get("valid") else 0,
        "addon_fraction": BASE_ADD_FRACTION,
        "addon_contribution_bps": contribution,
        "addon_net_return_bps": float(add.get("net_return_bps", 0.0) or 0.0),
        "addon_duration_weighted": float(add.get("duration_weighted", 0.0) or 0.0),
        "addon_warning_index": event_index,
        "addon_exit_reason": add.get("exit_reason"),
        "addon_mfe_bps": add.get("mfe_bps"),
        "future_mfe_used": False,
        "protection_event_count": 1 if add.get("valid") else 0,
        "forced_event_index": event_index,
        "forced_close_fraction": float(close_fraction),
    }
    for number, piece in enumerate(add.get("pieces", []), start=1):
        row[f"add_piece{number}_size"] = piece["size"]
        row[f"add_piece{number}_net_bps"] = piece["net_bps"]
        row[f"add_piece{number}_contribution_bps"] = piece["contribution_bps"]
        row[f"add_piece{number}_exit_index"] = piece["exit_index"]
        row[f"add_piece{number}_exit_reason"] = piece["exit_reason"]
    return row


def _event_study(trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame], observed_rows: list[dict[str, Any]], close_fraction: float) -> dict[str, Any]:
    """Exploratory event study around an observed warning, not a live rule.

    The cohort is defined by a warning found in the selected replay.  The
    offsets are deliberately labelled controls: using an observed future
    warning to define the cohort is not an executable selection rule.
    """
    observed = {str(row["trade_id"]): row for row in observed_rows if row.get("addon_warning_index") is not None}
    trade_map = {str(trade["trade_id"]): trade for trade in trades}
    results: dict[str, Any] = {"cohort_count": len(observed), "offsets": {}}
    for offset in TIMING_OFFSETS:
        rows: list[dict[str, Any]] = []
        eligible = 0
        for trade_id, source in observed.items():
            trade = trade_map[trade_id]
            index = int(source["addon_warning_index"]) + int(offset)
            frame = frames[str(trade["symbol"])]
            entry = int(trade["entry_index"]) + BASE_BAR
            deadline = int(trade["exit_index"])
            if index < entry or index >= min(deadline, len(frame) - 1):
                continue
            eligible += 1
            rows.append(_forced_event_row(trade, frame, index, close_fraction, variant=f"event_offset_{offset}"))
        combined = _summary_field(rows, "combined_net_bps")
        parent = _summary_field(rows, "parent_net_return_bps")
        results["offsets"][str(offset)] = {
            "offset_bars": int(offset),
            "eligible_count": int(eligible),
            "summary": combined,
            "incremental_net_bps": float(combined["net_return_bps"] - parent["net_return_bps"]),
            "trigger_count": int(sum(bool(row.get("addon_triggered")) for row in rows)),
            "interpretation": "exploratory control; not a causal live trigger" if offset != 0 else "observed warning timing",
        }
    return results


def _risk_frontier_v5(metrics: list[dict[str, Any]], thresholds: tuple[float, ...] = (2000.0, 2500.0, 3000.0, 3500.0)) -> dict[str, Any]:
    frontier: dict[str, Any] = {}
    for threshold in thresholds:
        eligible = [item for item in metrics if float(item["combined"]["max_drawdown_bps"]) <= threshold]
        best = max(eligible, key=lambda item: float(item["lockbox_risk_normalized_to_core_dd"] or -1e99)) if eligible else None
        frontier[str(threshold)] = {
            "best_variant": best["variant"] if best else None,
            "lockbox_risk_normalized_to_core_dd": best["lockbox_risk_normalized_to_core_dd"] if best else None,
            "lockbox_net_bps": best["lockbox"]["net_return_bps"] if best else None,
            "full_net_bps": best["combined"]["net_return_bps"] if best else None,
            "max_drawdown_bps": best["combined"]["max_drawdown_bps"] if best else None,
        }
    return frontier


def run() -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES:
        raise RuntimeError(f"expected {CORE_EXPECTED_TRADES} LONG core trades, got {len(trades)}")
    core_net = float(sum(float(row["net_return_bps"]) for row in trades))
    if abs(core_net - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError(f"frozen LONG core changed: expected {CORE_EXPECTED_NET_BPS}, got {core_net}")

    core_summary = _summary_field(trades, "net_return_bps")
    core_dd = float(core_summary["max_drawdown_bps"])
    core_lock_dd = float(_summary_field(_periods(trades)["lockbox"], "net_return_bps")["max_drawdown_bps"])
    base_rows = [_evaluate_path(trade, frames[str(trade["symbol"])], add_bar=BASE_BAR, initial_fraction=BASE_ADD_FRACTION) for trade in trades]
    for row in base_rows:
        row["variant"] = "bar0_add125x_base"
        row["side"] = "LONG"
    base_metric = _metrics(base_rows, name="bar0_add125x_base", spec={"exposure_model": "fixed_base_add", "add_bar": BASE_BAR, "fractions": [BASE_ADD_FRACTION], "mode": "parent_exit"}, core_dd=core_dd, core_lock_dd=core_lock_dd)

    one_metrics: list[dict[str, Any]] = []
    one_rows: dict[str, list[dict[str, Any]]] = {}
    for mfe in MFE_ACTIVATIONS:
        for stale in STALE_BARS:
            for giveback in GIVEBACKS:
                for close_fraction in ACTION_FRACTIONS:
                    for min_age in MIN_AGES:
                        rule = {"mfe_bps": float(mfe), "stale_bars": int(stale), "giveback": float(giveback), "close_fraction": float(close_fraction), "min_age": int(min_age), "state_machine": False}
                        name = _variant_name(mfe, stale, giveback, close_fraction) + f"_age{int(min_age)}"
                        rows = _protection_rows(trades, frames, rule, name=name)
                        metric = _metrics_with_effect(rows, base_rows, name=name, spec={"exposure_model": "add_only_derisk", "add_bar": BASE_BAR, "fractions": [BASE_ADD_FRACTION], "protection": rule, "mode": "one_stage"}, core_dd=core_dd, core_lock_dd=core_lock_dd)
                        one_metrics.append(metric)
                        one_rows[name] = rows

    selected_one = _select_train_tune(one_metrics)
    if selected_one is None:
        raise RuntimeError("one-stage de-risk grid returned no variants")
    selected_one_name = str(selected_one["variant"])
    selected_one_rows = one_rows[selected_one_name]
    selected_rule = dict(selected_one["protection"])

    state_metrics: list[dict[str, Any]] = []
    state_rows: dict[str, list[dict[str, Any]]] = {}
    # The state machine is intentionally a small neighborhood around the
    # train+tune-selected one-stage rule; it is not a second unconstrained mine.
    state_close = tuple(sorted(set((0.25, 0.50, 0.75))))
    for close_fraction in state_close:
        for confirm in STATE_CONFIRM_BARS:
            for extra in (0.0, 0.10):
                rule = {**selected_rule, "close_fraction": float(close_fraction), "confirm_bars": int(confirm), "extra_giveback": float(extra), "state_machine": True}
                name = _variant_name(float(rule["mfe_bps"]), int(rule["stale_bars"]), float(rule["giveback"]), float(close_fraction), state_machine=True, confirm=int(confirm), extra=float(extra))
                rows = _protection_rows(trades, frames, rule, name=name)
                metric = _metrics_with_effect(rows, base_rows, name=name, spec={"exposure_model": "add_only_derisk_state_machine", "add_bar": BASE_BAR, "fractions": [BASE_ADD_FRACTION], "protection": rule, "mode": "warning_partial_then_full"}, core_dd=core_dd, core_lock_dd=core_lock_dd)
                state_metrics.append(metric)
                state_rows[name] = rows
    selected_state = _select_train_tune(state_metrics)
    selected_state_name = str(selected_state["variant"]) if selected_state else None
    selected_state_rows = state_rows.get(selected_state_name) if selected_state_name else None

    event_source_rows = selected_state_rows if selected_state_rows else selected_one_rows
    event_close = float((selected_state or selected_one)["protection"].get("close_fraction", 1.0))
    event_study = _event_study(trades, frames, event_source_rows, event_close)
    all_metrics = [base_metric] + one_metrics + state_metrics
    ranked = sorted(one_metrics + state_metrics, key=lambda item: (float(item["lockbox"]["net_return_bps"]), float(item["lockbox_risk_normalized_to_core_dd"] or -1e99)), reverse=True)

    ledger_groups: dict[str, list[dict[str, Any]]] = {"bar0_add125x_base": base_rows}
    ledger_groups.update(one_rows)
    ledger_groups.update(state_rows)
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_MAXIMUM_MONETIZATION_V5_ADD_ONLY_DERISK",
        "research_only": True,
        "side_scope": "LONG_ONLY",
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "core_reference": {"trades": len(trades), "net_return_bps": core_net, "status": "FROZEN_UNCHANGED", "summary": core_summary},
        "execution_contract": {"signal": "frozen parent signal", "add_trigger": "bar0 closed parent-entry candle", "add_entry": "next candle open", "parent_immutable": True, "max_adds_per_parent": 1, "add_exit": "add-only; parent remains on original exit", "add_stop_bps": ADDON_STOP_BPS, "fee_model_bps": 10.0, "stress_extra_bps": EXTRA_STRESS_BPS, "future_mfe_used": False, "side": "LONG"},
        "diagnostics": diagnostics,
        "objective": "monetize frozen bar0 +1.25x add while reducing add-leg tail risk; exposure amplification is not new alpha",
        "search_grid": {"minimum_trade_ages": list(MIN_AGES), "mfe_activations_bps": list(MFE_ACTIVATIONS), "stale_bars": list(STALE_BARS), "givebacks": list(GIVEBACKS), "action_close_fractions": list(ACTION_FRACTIONS), "state_confirm_bars": list(STATE_CONFIRM_BARS), "timing_offsets": list(TIMING_OFFSETS), "one_stage_variant_count": len(one_metrics), "state_machine_variant_count": len(state_metrics), "selection": "train_plus_tune_only", "lockbox_untouched": True},
        "base_monetization": {"variant": "bar0_add125x_base", "metrics": base_metric},
        "one_stage_derisk": {"summary": _table(one_metrics), "selected_train_tune": selected_one, "details": one_metrics},
        "state_machine": {"summary": _table(state_metrics), "selected_train_tune": selected_state, "details": state_metrics},
        "event_study": {"source_variant": selected_state_name or selected_one_name, "source_rule": (selected_state or selected_one)["protection"], "study": event_study},
        "risk_frontier": _risk_frontier_v5(all_metrics),
        "ranked_descriptive_lockbox": _table(ranked[:30]),
        "full_sample_over_100k_count": int(sum(float(item["combined"]["net_return_bps"]) >= 100000.0 for item in all_metrics)),
        "risk_normalization": {"reference": "frozen core max drawdown", "core_max_drawdown_bps": core_dd, "core_lockbox_max_drawdown_bps": core_lock_dd, "formula_full": "variant_return_bps * core_max_dd / variant_max_dd", "formula_lockbox": "variant_lockbox_return_bps * core_lockbox_max_dd / variant_lockbox_max_dd"},
        "ledger": {"one_row_per_trade_per_experiment": True, "parent_add_combined_separate": True},
        "selection": {"method": "train_plus_tune_only", "selected_one_stage": selected_one_name, "selected_state_machine": selected_state_name, "lockbox_used_for_selection": False, "parent_unchanged": True},
        "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "Add-only de-risk is a monetization overlay, not a new alpha. It remains research-only until chronological lockbox, stress, event timing and exact leveraged execution review pass without lockbox selection."},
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
                if isinstance(value, (list, tuple, dict)):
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
    print(json.dumps({"side_scope": report["side_scope"], "core_net_bps": report["core_reference"]["net_return_bps"], "selected_one_stage": report["selection"]["selected_one_stage"], "selected_state_machine": report["selection"]["selected_state_machine"], "base_full_net_bps": report["base_monetization"]["metrics"]["combined"]["net_return_bps"], "base_lockbox_net_bps": report["base_monetization"]["metrics"]["lockbox"]["net_return_bps"], "event_cohort": report["event_study"]["study"]["cohort_count"], "report": str(save), "ledger": str(ledger)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
