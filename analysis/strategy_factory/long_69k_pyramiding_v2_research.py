# -*- coding: utf-8 -*-
"""LONG pyramiding V2: isolate timing, horizon and exposure effects.

This is a research-only companion to ``long_69k_pyramiding_research.py``.  It
does not change the frozen 69k LONG parent, create a candidate/bundle, or touch
shadow/live configuration.  The purpose is to answer one question cleanly:

    Is the add-on profitable because of its causal trigger, or because a
    strong parent trade was given more size/longer exposure?

All trigger decisions use bars through a closed candle and fill the following
bar open.  Parent, add-leg and combined PnL are kept separate.  The report
contains simple benchmarks, MFE threshold curves, trigger event study,
horizon decomposition, exposure controls and a state-matched random null.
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
    _confirmation_ok,
    _context_arrays,
    _float,
    _monte_carlo,
    _periods,
    _summary,
    _summary_field,
    _timing_controls,
    _trigger_context,
    _ts,
    _walk_forward,
)


VERSION = "long_69k_pyramiding_research_v2"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_pyramiding_v2_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_pyramiding_v2_ledger_730d_20260830.csv"

BASELINE_SPEC = {
    "family": "structure_momentum",
    "min_age": 6,
    "threshold_bps": 200.0,
    "fraction": 0.50,
    "horizon": 72,
}
SIMPLE_BENCHMARKS = ("bar6", "bar8", "mfe50", "mfe100", "mfe150", "mfe200", "mfe300", "mfe500", "first_new_high", "structure_momentum")
MFE_THRESHOLDS = (50.0, 100.0, 150.0, 200.0, 300.0, 500.0)
EVENT_OFFSETS = (-6, -4, -2, 0, 2, 4, 6)
HORIZONS = (12, 24, 36, 48, 72, 96)
MATCHED_RANDOM_RUNS = 200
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
    """Only an actual parent stop may forcibly cap an independent add leg."""

    reason = str(trade.get("exit_reason", ""))
    if reason == "MAX_TIME":
        return None
    return int(trade.get("exit_index", trade.get("scheduled_exit_index")))


def _candidate_end(trade: dict[str, Any], frame: pd.DataFrame) -> int:
    """Last closed bar from which a next-open add can be filled."""

    deadline = int(trade.get("scheduled_exit_index", trade["exit_index"]))
    if str(trade.get("exit_reason")) != "MAX_TIME":
        deadline = min(deadline, int(trade["exit_index"]))
    return min(deadline - 1, len(frame) - 2)


def _replay_leg(
    frame: pd.DataFrame,
    entry_index: int,
    entry_price: float,
    *,
    horizon: int,
    cap_index: int | None = None,
    forced_exit_index: int | None = None,
) -> dict[str, Any]:
    """Replay one add leg with causal stop and optional parent-exit close."""

    x = _context_arrays(frame)
    opens, highs, lows, closes = x["open"], x["high"], x["low"], x["close"]
    if entry_index < 0 or entry_index >= len(frame) or not np.isfinite(entry_price) or entry_price <= 0:
        return {"valid": False}
    deadline = min(int(entry_index + horizon - 1), len(frame) - 1)
    if cap_index is not None:
        deadline = min(deadline, int(cap_index))
    if forced_exit_index is not None:
        deadline = min(deadline, int(forced_exit_index))
    if deadline < entry_index:
        return {"valid": False}

    stop = float(entry_price) * (1.0 - ADDON_STOP_BPS / 10000.0)
    high_returns: list[float] = []
    exit_index: int | None = None
    exit_price: float | None = None
    exit_reason = "ADD_MAX_TIME"
    for index in range(int(entry_index), int(deadline) + 1):
        bar_low = _float(lows[index])
        bar_high = _float(highs[index])
        bar_close = _float(closes[index])
        if bar_low is None or bar_high is None or bar_close is None:
            continue
        if bar_low <= stop:
            exit_index = index
            bar_open = _float(opens[index])
            exit_price = bar_open if bar_open is not None and bar_open <= stop else stop
            exit_reason = "ADD_HARD_STOP"
            break
        high_returns.append((bar_high / entry_price - 1.0) * 10000.0)
        if forced_exit_index is not None and index >= int(forced_exit_index):
            exit_index = index
            exit_price = bar_close
            exit_reason = "PARENT_EXIT"
            break

    if exit_index is None:
        exit_index = int(deadline)
        exit_price = _float(closes[exit_index])
    if exit_price is None or not np.isfinite(exit_price):
        return {"valid": False}
    gross = (float(exit_price) / float(entry_price) - 1.0) * 10000.0
    net = gross - 10.0
    return {
        "valid": True,
        "entry_index": int(entry_index),
        "exit_index": int(exit_index),
        "exit_time": str(frame.index[exit_index]),
        "exit_price": float(exit_price),
        "exit_reason": exit_reason,
        "gross_return_bps": float(gross),
        "net_return_bps": float(net),
        "max_mfe_bps": float(max(high_returns)) if high_returns else 0.0,
        "duration_bars": int(exit_index - entry_index + 1),
    }


def _trigger_by_structure(trade: dict[str, Any], frame: pd.DataFrame, *, min_age: int = 6, threshold_bps: float = 200.0) -> tuple[int | None, dict[str, Any] | None]:
    end = _candidate_end(trade, frame)
    entry_index = int(trade["entry_index"])
    entry_price = float(trade["entry_price"])
    for index in range(entry_index + int(min_age), end + 1):
        context = _trigger_context(frame, index, entry_index, entry_price=entry_price, threshold_bps=threshold_bps, atr_multiplier=None)
        if _confirmation_ok(context, "structure_momentum"):
            return index, context
    return None, None


def _running_mfe_bps(frame: pd.DataFrame, entry_index: int, index: int, entry_price: float) -> float | None:
    highs = _context_arrays(frame)["high"][entry_index : index + 1]
    if len(highs) == 0 or not np.isfinite(highs).any():
        return None
    return float((np.nanmax(highs) / entry_price - 1.0) * 10000.0)


def _trigger_by_mfe(trade: dict[str, Any], frame: pd.DataFrame, threshold_bps: float, *, min_age: int = 6) -> int | None:
    end = _candidate_end(trade, frame)
    entry_index = int(trade["entry_index"])
    entry_price = float(trade["entry_price"])
    for index in range(entry_index + int(min_age), end + 1):
        mfe = _running_mfe_bps(frame, entry_index, index, entry_price)
        if mfe is not None and mfe >= float(threshold_bps):
            return index
    return None


def _trigger_by_new_high(trade: dict[str, Any], frame: pd.DataFrame, *, min_age: int = 1) -> int | None:
    end = _candidate_end(trade, frame)
    entry_index = int(trade["entry_index"])
    highs = _context_arrays(frame)["high"]
    for index in range(entry_index + int(min_age), end + 1):
        prior = highs[entry_index:index]
        current = _float(highs[index])
        if current is not None and (len(prior) == 0 or (np.isfinite(prior).any() and current > float(np.nanmax(prior)))):
            return index
    return None


def _trigger_for_name(trade: dict[str, Any], frame: pd.DataFrame, name: str) -> int | None:
    if name == "bar6":
        index = int(trade["entry_index"]) + 6
        return index if index <= _candidate_end(trade, frame) else None
    if name == "bar8":
        index = int(trade["entry_index"]) + 8
        return index if index <= _candidate_end(trade, frame) else None
    if name.startswith("mfe"):
        return _trigger_by_mfe(trade, frame, float(name[3:]), min_age=6)
    if name == "first_new_high":
        return _trigger_by_new_high(trade, frame)
    if name == "structure_momentum":
        return _trigger_by_structure(trade, frame, min_age=6, threshold_bps=200.0)[0]
    raise ValueError(f"unknown benchmark {name}")


def _evaluate_trigger(
    trade: dict[str, Any],
    frame: pd.DataFrame,
    trigger_index: int | None,
    *,
    fraction: float = 0.50,
    horizon: int = 72,
    mode: str = "independent",
) -> dict[str, Any]:
    """Evaluate one trigger while keeping parent and add accounting distinct."""

    parent_net = float(trade["net_return_bps"])
    result: dict[str, Any] = {
        "trade_id": trade["trade_id"],
        "trade_number": int(trade["trade_number"]),
        "symbol": trade["symbol"],
        "signal_time": trade["signal_time"],
        "entry_time": trade["entry_time"],
        "entry_index": int(trade["entry_index"]),
        "exit_index": int(trade["exit_index"]),
        "parent_net_return_bps": parent_net,
        "parent_gross_return_bps": float(trade.get("gross_return_bps", parent_net)),
        "parent_exit_index": int(trade["exit_index"]),
        "parent_exit_reason": str(trade.get("exit_reason")),
        "trigger_index": int(trigger_index) if trigger_index is not None else None,
        "trigger_age": int(trigger_index - int(trade["entry_index"])) if trigger_index is not None else None,
        "addon_triggered": False,
        "addon_fraction": float(fraction),
        "addon_horizon": int(horizon),
        "addon_mode": mode,
        "addon_net_return_bps": 0.0,
        "addon_contribution_bps": 0.0,
        "combined_net_bps": parent_net,
        "stress_combined_net_bps": parent_net,
        "future_mfe_used": False,
        "addon_duration_bars": 0,
    }
    if trigger_index is None or trigger_index + 1 >= len(frame):
        return result
    trigger_index = int(trigger_index)
    addon_entry_index = trigger_index + 1
    addon_entry_price = _float(_context_arrays(frame)["open"][addon_entry_index])
    if addon_entry_price is None or addon_entry_price <= 0:
        return result

    hard_cap = _parent_cap(trade)
    forced_exit = int(trade["exit_index"]) if mode == "parent_exit" else None
    leg = _replay_leg(
        frame,
        addon_entry_index,
        addon_entry_price,
        horizon=horizon,
        cap_index=hard_cap,
        forced_exit_index=forced_exit,
    )
    if not leg.get("valid"):
        return result
    addon_net = float(leg["net_return_bps"])
    contribution = float(fraction) * addon_net
    result.update(
        {
            "addon_triggered": True,
            "addon_entry_index": addon_entry_index,
            "addon_entry_time": str(frame.index[addon_entry_index]),
            "addon_entry_price": float(addon_entry_price),
            "addon_exit_index": int(leg["exit_index"]),
            "addon_exit_time": leg["exit_time"],
            "addon_exit_price": float(leg["exit_price"]),
            "addon_exit_reason": leg["exit_reason"],
            "addon_gross_return_bps": float(leg["gross_return_bps"]),
            "addon_net_return_bps": addon_net,
            "addon_mfe_bps": float(leg["max_mfe_bps"]),
            "addon_duration_bars": int(leg["duration_bars"]),
            "addon_contribution_bps": contribution,
            "combined_net_bps": parent_net + contribution,
            "stress_combined_net_bps": parent_net + float(fraction) * (addon_net - EXTRA_STRESS_BPS),
        }
    )
    return result


def _static_rows(trades: list[dict[str, Any]], multiple: float) -> list[dict[str, Any]]:
    rows = []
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
                "addon_triggered": False,
                "addon_contribution_bps": (float(multiple) - 1.0) * parent,
                "addon_net_return_bps": parent,
                "addon_duration_bars": int(trade["exit_index"] - trade["entry_index"] + 1),
                "addon_fraction": float(multiple - 1.0),
                "addon_mode": "static",
            }
        )
    return rows


def _period_metric(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    return _summary_field(_periods(rows)["full"], field)


def _metrics(rows: list[dict[str, Any]], *, name: str, spec: dict[str, Any]) -> dict[str, Any]:
    periods = _periods(rows)
    full = periods["full"]
    core = _summary_field(full, "parent_net_return_bps")
    combined = _summary_field(full, "combined_net_bps")
    stress = _summary_field(full, "stress_combined_net_bps")
    addon_rows = [row for row in full if row.get("addon_triggered")]
    addon = _summary_field(addon_rows, "addon_net_return_bps")
    contribution = float(sum(float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in full))
    duration = float(sum(max(1, int(row.get("exit_index", 0) or 0) - int(row.get("entry_index", 0) or 0) + 1) for row in full))
    add_duration = 0.0
    for row in full:
        if str(row.get("addon_mode", "")) == "static":
            parent_duration = max(1, int(row.get("exit_index", 0) or 0) - int(row.get("entry_index", 0) or 0) + 1)
            add_duration += parent_duration * float(row.get("addon_fraction", 0.0) or 0.0)
        elif row.get("addon_triggered"):
            add_duration += float(row.get("addon_duration_bars", 0) or 0.0) * float(row.get("addon_fraction", 0.0) or 0.0)
    avg_exposure = float((duration + add_duration) / duration) if duration else None
    out = {
        "variant": name,
        **spec,
        "core": core,
        "combined": combined,
        "stress": stress,
        "addon_own": addon,
        "train": _summary_field(periods["train"], "combined_net_bps"),
        "tune": _summary_field(periods["tune"], "combined_net_bps"),
        "lockbox": _summary_field(periods["lockbox"], "combined_net_bps"),
        "recent_120d": _summary_field(periods["recent_120d"], "combined_net_bps"),
        "incremental_net_bps": contribution,
        "holdout_incremental_net_bps": float(
            _summary_field(periods["lockbox"], "combined_net_bps")["net_return_bps"]
            - _summary_field(periods["lockbox"], "parent_net_return_bps")["net_return_bps"]
        ),
        "trigger_count": int(len(addon_rows)),
        "trigger_rate_pct": float(100.0 * len(addon_rows) / len(full)) if full else 0.0,
        "avg_exposure_multiple": avg_exposure,
        "pnl_per_avg_exposure": float(combined["net_return_bps"] / avg_exposure) if avg_exposure else None,
        "return_to_drawdown": float(combined["net_return_bps"] / combined["max_drawdown_bps"]) if combined["max_drawdown_bps"] > 0 else None,
        "lockbox_return_to_drawdown": float(_summary_field(periods["lockbox"], "combined_net_bps")["net_return_bps"] / _summary_field(periods["lockbox"], "combined_net_bps")["max_drawdown_bps"]) if _summary_field(periods["lockbox"], "combined_net_bps")["max_drawdown_bps"] > 0 else None,
    }
    return out


def _variant_rows(trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame], trigger_map: dict[str, int | None], *, fraction: float = 0.50, horizon: int = 72, mode: str = "independent") -> list[dict[str, Any]]:
    rows = []
    for trade in trades:
        row = _evaluate_trigger(trade, frames[str(trade["symbol"])], trigger_map.get(str(trade["trade_id"])), fraction=fraction, horizon=horizon, mode=mode)
        rows.append(row)
    return rows


def _summary_table(metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
            "avg_exposure_multiple": item["avg_exposure_multiple"],
        }
        for item in metrics
    ]


def _event_study(trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame], baseline_triggers: dict[str, int | None]) -> dict[str, Any]:
    """Evaluate the same observed trigger event at nearby causal bars."""

    results: list[dict[str, Any]] = []
    for offset in EVENT_OFFSETS:
        rows = []
        for trade in trades:
            trigger = baseline_triggers.get(str(trade["trade_id"]))
            shifted = int(trigger) + int(offset) if trigger is not None else None
            # Event study deliberately permits earlier bars; no future data is
            # used.  It asks whether the labelled trigger was simply late.
            rows.append(_evaluate_trigger(trade, frames[str(trade["symbol"])], shifted, fraction=0.50, horizon=72, mode="independent"))
        metric = _metrics(rows, name=f"event_offset_{offset:+d}", spec={"offset_bars": int(offset), "horizon": 72, "fraction": 0.50})
        metric["valid_trigger_count"] = int(sum(bool(row.get("addon_triggered")) for row in rows))
        results.append(metric)
    real = next((item for item in results if item["offset_bars"] == 0), None)
    return {
        "offsets": [item["offset_bars"] for item in results],
        "results": _summary_table(results),
        "real_offset_net_bps": real["combined"]["net_return_bps"] if real else None,
        "best_offset": max(results, key=lambda item: float(item["combined"]["net_return_bps"]))["offset_bars"] if results else None,
        "best_is_not_zero": bool(results and max(results, key=lambda item: float(item["combined"]["net_return_bps"]))["offset_bars"] != 0),
    }


def _horizon_decomposition(trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame], baseline_triggers: dict[str, int | None]) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    parent_exit_rows = _variant_rows(trades, frames, baseline_triggers, fraction=0.50, horizon=10_000, mode="parent_exit")
    results.append(_metrics(parent_exit_rows, name="parent_exit", spec={"mode": "parent_exit", "fraction": 0.50}))
    for horizon in HORIZONS:
        rows = _variant_rows(trades, frames, baseline_triggers, fraction=0.50, horizon=horizon, mode="independent")
        results.append(_metrics(rows, name=f"independent_h{horizon}", spec={"mode": "independent", "horizon": horizon, "fraction": 0.50}))
    return {"results": _summary_table(results), "details": results}


def _continuation_after_parent_exit(trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Test C: no add at the original trigger; open after a max-time exit."""

    rows = []
    eligible = 0
    for trade in trades:
        if str(trade.get("exit_reason")) != "MAX_TIME":
            rows.append(_evaluate_trigger(trade, frames[str(trade["symbol"])], None, fraction=0.50, horizon=72, mode="independent"))
            continue
        trigger = int(trade["exit_index"])
        if trigger + 1 >= len(frames[str(trade["symbol"])]) - 1:
            rows.append(_evaluate_trigger(trade, frames[str(trade["symbol"])], None, fraction=0.50, horizon=72, mode="independent"))
            continue
        eligible += 1
        rows.append(_evaluate_trigger(trade, frames[str(trade["symbol"])], trigger, fraction=0.50, horizon=72, mode="independent"))
    metric = _metrics(rows, name="continuation_after_parent_exit_h72", spec={"mode": "after_parent_exit", "horizon": 72, "fraction": 0.50})
    metric["eligible_parent_max_time_count"] = int(eligible)
    return metric


def _matched_candidates(trade: dict[str, Any], frame: pd.DataFrame, trigger: int) -> tuple[list[int], bool, bool]:
    """Candidate bars matched on age and running-MFE buckets within one trade."""

    entry = int(trade["entry_index"])
    end = _candidate_end(trade, frame)
    if trigger is None or trigger < entry or end < entry:
        return [], False, False
    highs = _context_arrays(frame)["high"]
    entry_price = float(trade["entry_price"])
    target_age_bucket = (int(trigger - entry) // 4)
    target_mfe = _running_mfe_bps(frame, entry, trigger, entry_price)
    if target_mfe is None:
        return [], False, False
    target_mfe_bucket = int(math.floor(target_mfe / 100.0))
    candidates: list[int] = []
    for index in range(entry, end + 1):
        if index == int(trigger) or index + 1 >= len(frame):
            continue
        age_bucket = (int(index - entry) // 4)
        mfe = _running_mfe_bps(frame, entry, index, entry_price)
        if mfe is None:
            continue
        mfe_bucket = int(math.floor(mfe / 100.0))
        if age_bucket == target_age_bucket and mfe_bucket == target_mfe_bucket:
            candidates.append(index)
    if candidates:
        return candidates, False, False
    # If the exact 100-bps MFE bucket is sparse, retain the same age bucket
    # and choose the nearest available running-MFE state.  This is still a
    # state-matched null; the relaxation is surfaced in the report instead of
    # silently replacing the null with the observed trigger.
    relaxed: list[tuple[float, int]] = []
    for index in range(entry, end + 1):
        if index == int(trigger) or index + 1 >= len(frame):
            continue
        if (int(index - entry) // 4) != target_age_bucket:
            continue
        mfe = _running_mfe_bps(frame, entry, index, entry_price)
        if mfe is not None:
            relaxed.append((abs(float(mfe) - float(target_mfe)), index))
    if relaxed:
        nearest = min(distance for distance, _ in relaxed)
        return [index for distance, index in relaxed if distance <= nearest + 100.0], False, True
    # Keep the null count identical.  If no alternate state-matched bar
    # exists, the observed bar is the least biased fallback and is reported.
    return [int(trigger)], True, False


def _matched_random_null(trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame], baseline_triggers: dict[str, int | None], *, runs: int = MATCHED_RANDOM_RUNS) -> dict[str, Any]:
    rng = np.random.default_rng(20260830)
    candidates_by_trade: dict[str, list[int]] = {}
    fallback_count = 0
    relaxed_count = 0
    eligible = 0
    for trade in trades:
        trigger = baseline_triggers.get(str(trade["trade_id"]))
        if trigger is None:
            continue
        eligible += 1
        candidates, fallback, relaxed = _matched_candidates(trade, frames[str(trade["symbol"])], int(trigger))
        candidates_by_trade[str(trade["trade_id"])] = candidates
        fallback_count += int(fallback)
        relaxed_count += int(relaxed)

    # The real comparison uses the same independent horizon as V2 baseline.
    real_rows = _variant_rows(trades, frames, baseline_triggers, fraction=0.50, horizon=72, mode="independent")
    real_lock = _periods(real_rows)["lockbox"]
    real_increment = float(sum(float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in real_lock))
    real_combined = float(sum(float(row.get("combined_net_bps", 0.0) or 0.0) for row in real_lock))
    random_totals: list[float] = []
    random_increments: list[float] = []
    lock_by_id = {str(row["trade_id"]): row for row in real_lock}
    for _ in range(int(runs)):
        total_increment = 0.0
        for trade in trades:
            trade_id = str(trade["trade_id"])
            if trade_id not in candidates_by_trade or trade_id not in lock_by_id:
                continue
            candidates = candidates_by_trade[trade_id]
            trigger = int(candidates[int(rng.integers(0, len(candidates)))])
            row = _evaluate_trigger(trade, frames[str(trade["symbol"])], trigger, fraction=0.50, horizon=72, mode="independent")
            total_increment += float(row.get("addon_contribution_bps", 0.0) or 0.0)
        random_increments.append(total_increment)
        random_totals.append(float(sum(float(row["parent_net_return_bps"]) for row in real_lock) + total_increment))
    totals = np.asarray(random_totals, dtype=float)
    increments = np.asarray(random_increments, dtype=float)
    p90_total = float(np.percentile(totals, 90)) if len(totals) else None
    p90_increment = float(np.percentile(increments, 90)) if len(increments) else None
    return {
        "state_match": {"age_bucket_bars": 4, "mfe_bucket_bps": 100, "eligible_trigger_count": int(eligible), "relaxed_nearest_state_count": int(relaxed_count), "fallback_same_bar_count": int(fallback_count), "fallback_rate_pct": float(100.0 * fallback_count / eligible) if eligible else 0.0},
        "scope": "lockbox",
        "real_combined_net_bps": real_combined,
        "real_incremental_net_bps": real_increment,
        "runs": int(len(totals)),
        "combined_p50_net_bps": float(np.percentile(totals, 50)) if len(totals) else None,
        "combined_p90_net_bps": p90_total,
        "incremental_p50_net_bps": float(np.percentile(increments, 50)) if len(increments) else None,
        "incremental_p90_net_bps": p90_increment,
        "pass": bool(len(totals) and real_combined > float(p90_total) and real_increment > float(p90_increment)),
    }


def _write_ledger(rows_by_group: dict[str, list[dict[str, Any]]], path: Path) -> int:
    flat: list[dict[str, Any]] = []
    for group, rows in rows_by_group.items():
        for row in rows:
            flat.append({"experiment": group, **row})
    frame = pd.DataFrame(flat)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.12g")
    return int(len(frame))


def run() -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES:
        raise RuntimeError(f"expected {CORE_EXPECTED_TRADES} LONG core trades, got {len(trades)}")
    core_net = float(sum(float(row["net_return_bps"]) for row in trades))
    if abs(core_net - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError(f"frozen LONG core changed: expected {CORE_EXPECTED_NET_BPS}, got {core_net}")

    baseline_triggers = {
        str(trade["trade_id"]): _trigger_for_name(trade, frames[str(trade["symbol"])], "structure_momentum")
        for trade in trades
    }
    ledger_groups: dict[str, list[dict[str, Any]]] = {}

    # 1) Simple benchmark ladder and the existing structure trigger.
    benchmark_metrics: list[dict[str, Any]] = []
    for name in SIMPLE_BENCHMARKS:
        trigger_map = {str(trade["trade_id"]): _trigger_for_name(trade, frames[str(trade["symbol"])], name) for trade in trades}
        rows = _variant_rows(trades, frames, trigger_map, fraction=0.50, horizon=72, mode="independent")
        metric = _metrics(rows, name=name, spec={"trigger": name, "fraction": 0.50, "horizon": 72, "mode": "independent"})
        metric["walk_forward"] = _walk_forward(rows)
        metric["monte_carlo"] = _monte_carlo([float(row["combined_net_bps"]) for row in rows])
        benchmark_metrics.append(metric)
        ledger_groups[f"benchmark_{name}"] = rows

    # 2) Explicit MFE threshold curve (age >= 6, no other confirmation).
    mfe_metrics: list[dict[str, Any]] = []
    for threshold in MFE_THRESHOLDS:
        trigger_map = {str(trade["trade_id"]): _trigger_by_mfe(trade, frames[str(trade["symbol"])], threshold, min_age=6) for trade in trades}
        rows = _variant_rows(trades, frames, trigger_map, fraction=0.50, horizon=72, mode="independent")
        metric = _metrics(rows, name=f"mfe{int(threshold)}", spec={"trigger": "mfe_threshold", "threshold_bps": threshold, "min_age": 6, "fraction": 0.50, "horizon": 72, "mode": "independent"})
        mfe_metrics.append(metric)
        ledger_groups[f"mfe_{int(threshold)}"] = rows

    # 3) Event study around the observed sophisticated trigger.
    event = _event_study(trades, frames, baseline_triggers)

    # 4) Separate parent-exit versus independent add horizon.
    horizon = _horizon_decomposition(trades, frames, baseline_triggers)
    for detail in horizon["details"]:
        name = str(detail["variant"])
        mode = str(detail.get("mode", "independent"))
        h = int(detail.get("horizon", 72)) if detail.get("horizon") is not None else 10_000
        ledger_groups[f"horizon_{name}"] = _variant_rows(trades, frames, baseline_triggers, fraction=0.50, horizon=h, mode=mode)
    continuation_after_exit = _continuation_after_parent_exit(trades, frames)

    # 5) Static 1.25x/1.50x versus dynamic add exposure.
    exposure_metrics: list[dict[str, Any]] = []
    for multiple in (1.25, 1.50):
        rows = _static_rows(trades, multiple)
        metric = _metrics(rows, name=f"static_{str(multiple).replace('.', '')}x", spec={"exposure_model": "static", "multiple": multiple})
        exposure_metrics.append(metric)
        ledger_groups[f"exposure_static_{multiple}"] = rows
    for fraction in (0.25, 0.50):
        rows = _variant_rows(trades, frames, baseline_triggers, fraction=fraction, horizon=72, mode="independent")
        metric = _metrics(rows, name=f"dynamic_trigger_{str(1.0 + fraction).replace('.', '')}x_h72", spec={"exposure_model": "dynamic_trigger", "fraction": fraction, "horizon": 72, "mode": "independent"})
        exposure_metrics.append(metric)
        ledger_groups[f"exposure_dynamic_{fraction}"] = rows
    dynamic_parent_rows = _variant_rows(trades, frames, baseline_triggers, fraction=0.50, horizon=10_000, mode="parent_exit")
    dynamic_parent_metric = _metrics(dynamic_parent_rows, name="dynamic_trigger_150x_parent_exit", spec={"exposure_model": "dynamic_trigger", "fraction": 0.50, "mode": "parent_exit"})
    exposure_metrics.append(dynamic_parent_metric)
    ledger_groups["exposure_dynamic_parent_exit"] = dynamic_parent_rows

    # 6) Stronger state-matched null, not an unconstrained random bar.
    matched_random = _matched_random_null(trades, frames, baseline_triggers)

    baseline_rows = _variant_rows(trades, frames, baseline_triggers, fraction=0.50, horizon=72, mode="independent")
    baseline_metric = _metrics(baseline_rows, name="structure_momentum_baseline_independent_h72", spec={"trigger": "structure_momentum", "fraction": 0.50, "horizon": 72, "mode": "independent"})
    baseline_metric["walk_forward"] = _walk_forward(baseline_rows)
    baseline_metric["monte_carlo"] = _monte_carlo([float(row["combined_net_bps"]) for row in baseline_rows])
    ledger_groups["baseline"] = baseline_rows

    # A compact ranking is descriptive only; no candidate/bundle is produced.
    all_metrics = benchmark_metrics + mfe_metrics + horizon["details"] + exposure_metrics + [baseline_metric]
    ranked = sorted(all_metrics, key=lambda item: (float(item["lockbox"]["net_return_bps"]), float(item["incremental_net_bps"])), reverse=True)
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_PYRAMIDING_V2_RESEARCH",
        "research_only": True,
        "side_scope": "LONG_ONLY",
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "core_reference": {"trades": len(trades), "net_return_bps": core_net, "status": "FROZEN_UNCHANGED"},
        "execution_contract": {"trigger": "closed candle only", "entry": "next candle open", "max_adds_per_parent": 1, "parent_exit_unchanged": True, "add_has_own_horizon_and_stop": True, "future_mfe_used": False, "side": "LONG"},
        "diagnostics": diagnostics,
        "baseline": baseline_metric,
        "simple_benchmarks": _summary_table(benchmark_metrics),
        "simple_benchmark_details": benchmark_metrics,
        "mfe_threshold_curve": _summary_table(mfe_metrics),
        "mfe_threshold_details": mfe_metrics,
        "event_study": event,
        "horizon_decomposition": {"summary": horizon["results"], "details": horizon["details"], "continuation_after_parent_exit": continuation_after_exit},
        "exposure_control": _summary_table(exposure_metrics),
        "exposure_details": exposure_metrics,
        "matched_random_null": matched_random,
        "ranked_descriptive": _summary_table(ranked[:20]),
        "full_sample_over_100k_count": int(sum(float(item["combined"]["net_return_bps"]) >= 100000.0 for item in ranked)),
        "ledger": {"path": str(DEFAULT_LEDGER.relative_to(ROOT)).replace("\\", "/"), "one_row_per_trade_per_experiment": True, "parent_add_combined_separate": True},
        "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "V2 isolates timing/horizon/exposure effects; it never promotes an add-on. State-matched null and timing causality must pass before observation."},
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
    row_count = _write_ledger(groups, ledger)
    report["ledger"]["path"] = str(ledger.relative_to(ROOT)).replace("\\", "/")
    report["ledger"]["row_count"] = row_count
    report["ledger"]["sha256"] = _sha256(ledger)
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    best = report["ranked_descriptive"][0] if report["ranked_descriptive"] else {}
    print(json.dumps({"side_scope": report["side_scope"], "baseline": report["baseline"]["combined"], "best_descriptive": best, "matched_random_pass": report["matched_random_null"]["pass"], "full_sample_over_100k_count": report["full_sample_over_100k_count"], "report": str(save), "ledger": str(ledger)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
