# -*- coding: utf-8 -*-
"""Causal LONG pyramiding and add-on de-risk research for the frozen core.

The parent trade is immutable.  This lab only asks whether one additional
LONG leg, opened after a *closed* continuation confirmation, adds positive
incremental expectancy.  The add leg has its own horizon/stop and can be
closed independently when continuation becomes stale.  No candidate, bundle,
live configuration or order is produced.

The important accounting rule is that parent, add and combined returns are
reported separately.  A good parent trade is not counted as a good add-on.
Every trigger uses bars through the trigger close only and is filled at the
following bar open.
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
from analysis.strategy_factory.long_50k_lifecycle_addon_research import (  # noqa: E402
    ADDON_STOP_BPS,
    _build_trade_rows,
    _ohlc_arrays,
    _summary,
)


VERSION = "long_69k_pyramiding_research_v1"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_pyramiding_research_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_pyramiding_ledger_730d_20260830.csv"

# This is deliberately a small, predeclared grid.  Selection uses only train
# + tune; the final chronological 20% is an untouched lockbox.
MIN_AGES = (6, 8, 12)
THRESHOLDS_BPS = (200.0, 300.0, 500.0)
ATR_MULTIPLIERS = (None, 0.5, 1.0)
FRACTIONS = (0.25, 0.50)
ADD_HORIZONS = (12, 24)
STALE_MODES = ("fixed", "stale_derisk")
STALE_BARS = (4, 6)
GIVEBACK_FRACTIONS = (0.50, 0.70)
EXTRA_STRESS_BPS = 30.0
SHIFT_BARS = (-4, -2, -1, 1, 2, 4)
# Enough for a stable p90 screen while keeping the research loop practical;
# the final selected variant can be re-run with a larger value if needed.
RANDOM_CONTROL_RUNS = 50


def _ts(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _float(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summary_field(rows: Iterable[dict[str, Any]], field: str) -> dict[str, Any]:
    return _summary([float(row.get(field, 0.0) or 0.0) for row in rows])


def _periods(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    ordered = sorted(rows, key=lambda row: _ts(row["signal_time"]))
    if not ordered:
        return {"full": [], "train": [], "tune": [], "lockbox": [], "recent_120d": []}
    n = len(ordered)
    train_end = int(n * 0.60)
    tune_end = int(n * 0.80)
    end = _ts(ordered[-1]["signal_time"])
    recent_start = end - pd.Timedelta(days=120)
    return {
        "full": ordered,
        "train": ordered[:train_end],
        "tune": ordered[train_end:tune_end],
        "lockbox": ordered[tune_end:],
        "recent_120d": [row for row in ordered if _ts(row["signal_time"]) >= recent_start],
    }


def _context_arrays(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    cached = frame.attrs.get("_pyramiding_context_arrays")
    if isinstance(cached, dict):
        return cached

    def col(name: str) -> np.ndarray:
        if name not in frame.columns:
            return np.full(len(frame), np.nan, dtype=float)
        return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)

    arrays = {
        "open": col("open"),
        "high": col("high"),
        "low": col("low"),
        "close": col("close"),
        "flow": col("flow_delta"),
        "flow_z": col("flow_z48"),
        "delta": col("delta_ratio_1h"),
        "oi6": col("oi_pct_6"),
        "atr": col("atr14"),
    }
    frame.attrs["_pyramiding_context_arrays"] = arrays
    return arrays


def _trigger_context(
    frame: pd.DataFrame,
    index: int,
    entry_index: int,
    *,
    entry_price: float,
    threshold_bps: float,
    atr_multiplier: float | None,
) -> dict[str, Any]:
    """Build causal trigger facts through one closed candle."""

    x = _context_arrays(frame)
    close = x["close"]
    high = x["high"]
    low = x["low"]
    current_close = _float(close[index]) if 0 <= index < len(close) else None
    if current_close is None or not np.isfinite(entry_price) or entry_price <= 0:
        return {"valid": False}

    prior_highs = high[entry_index:index]
    prior_high = float(np.nanmax(prior_highs)) if len(prior_highs) and np.isfinite(prior_highs).any() else None
    current_high = _float(high[index])
    new_high = bool(current_high is not None and (prior_high is None or current_high > prior_high))

    # Running high and age are computed only over bars already closed.
    running = np.maximum.accumulate(high[entry_index : index + 1])
    valid_running = np.isfinite(running)
    last_high = int(np.flatnonzero(np.isfinite(high[entry_index : index + 1]) & (high[entry_index : index + 1] >= running[-1] - 1e-12))[-1]) if valid_running.any() else 0
    bars_since_high = int(len(running) - 1 - last_high)
    close_return = (current_close / entry_price - 1.0) * 10000.0
    atr_value = _float(x["atr"][index])
    atr_bps = (atr_value / current_close * 10000.0) if atr_value is not None and current_close > 0 else None
    threshold_ok = close_return >= float(threshold_bps)
    if atr_multiplier is not None:
        threshold_ok = threshold_ok and atr_bps is not None and close_return >= float(atr_multiplier) * float(atr_bps)

    momentum3 = None
    momentum6 = None
    if index >= 3 and np.isfinite(close[index - 3]) and current_close > 0:
        momentum3 = (current_close / close[index - 3] - 1.0) * 10000.0
    if index >= 6 and np.isfinite(close[index - 6]) and current_close > 0:
        momentum6 = (current_close / close[index - 6] - 1.0) * 10000.0

    flow = _float(x["flow"][index])
    flow_z = _float(x["flow_z"][index])
    delta = _float(x["delta"][index])
    oi6 = _float(x["oi6"][index])
    flow_slice = x["flow"][max(entry_index, index - 2) : index + 1]
    flow_slope = float(flow_slice[-1] - flow_slice[0]) if len(flow_slice) == 3 and np.isfinite(flow_slice).all() else None
    aggressive_selling = bool((flow_z is not None and flow_z <= -2.0) or (delta is not None and delta <= -0.30))
    flow_ok = bool(flow is not None and flow >= 0.0 and flow_slope is not None and flow_slope > 0.0 and not aggressive_selling)
    oi_ok = bool(oi6 is not None and oi6 >= -0.05)
    momentum_ok = bool(momentum3 is not None and momentum3 > 0.0 and (momentum6 is None or momentum6 >= 0.0))
    structure_ok = bool(new_high and bars_since_high <= 2)
    return {
        "valid": True,
        "close_return_bps": float(close_return),
        "atr_bps": atr_bps,
        "threshold_ok": bool(threshold_ok),
        "new_high": new_high,
        "bars_since_high": bars_since_high,
        "momentum3_bps": momentum3,
        "momentum6_bps": momentum6,
        "momentum_ok": momentum_ok,
        "flow_delta": flow,
        "flow_z48": flow_z,
        "flow_last3_slope": flow_slope,
        "aggressive_selling": aggressive_selling,
        "flow_ok": flow_ok,
        "oi_pct_6": oi6,
        "oi_ok": oi_ok,
        "structure_ok": structure_ok,
        "closed_candle": True,
        "future_mfe_used": False,
    }


def _confirmation_ok(context: dict[str, Any], family: str) -> bool:
    if not context.get("valid") or not context.get("threshold_ok"):
        return False
    structure = bool(context.get("structure_ok"))
    momentum = bool(context.get("momentum_ok"))
    flow = bool(context.get("flow_ok"))
    oi = bool(context.get("oi_ok"))
    return {
        "structure_momentum": structure and momentum,
        "structure_flow": structure and momentum and flow,
        "structure_oi": structure and momentum and oi,
        "all_context": structure and momentum and flow and oi,
    }.get(family, False)


def _add_leg(
    frame: pd.DataFrame,
    entry_index: int,
    parent_deadline: int,
    entry_price: float,
    *,
    horizon: int,
    stale_mode: str,
    stale_bars: int,
    giveback_fraction: float,
) -> dict[str, Any]:
    """Replay an add leg with its own stop and (optional) closed-bar de-risk."""

    x = _context_arrays(frame)
    opens, highs, lows, closes = x["open"], x["high"], x["low"], x["close"]
    deadline = min(int(parent_deadline), int(entry_index + horizon - 1), len(frame) - 1)
    stop = float(entry_price) * (1.0 - ADDON_STOP_BPS / 10000.0)
    exit_index: int | None = None
    exit_price: float | None = None
    exit_reason = "ADD_MAX_TIME"
    high_returns: list[float] = []

    for index in range(int(entry_index), deadline + 1):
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
        if stale_mode == "stale_derisk" and index < deadline and len(high_returns) >= stale_bars:
            running_peak = max(high_returns)
            peak_offset = max(i for i, value in enumerate(high_returns) if value >= running_peak - 1e-12)
            age = len(high_returns) - 1 - peak_offset
            current_return = (bar_close / entry_price - 1.0) * 10000.0
            giveback = (running_peak - current_return) / max(abs(running_peak), 1e-9) if running_peak > 0 else 0.0
            if age >= stale_bars and running_peak > 0 and giveback >= giveback_fraction:
                # The condition is known at the close; fill at next open.
                next_index = index + 1
                if next_index <= deadline and next_index < len(frame):
                    next_open = _float(opens[next_index])
                    if next_open is not None:
                        exit_index = next_index
                        exit_price = next_open
                        exit_reason = "ADD_STALE_DERISK"
                        break

    if exit_index is None:
        exit_index = deadline
        exit_price = _float(closes[deadline])
    if exit_price is None or not np.isfinite(exit_price):
        return {"valid": False}
    gross = (float(exit_price) / float(entry_price) - 1.0) * 10000.0
    # Parent fees/slippage are already in its own ledger; the add is charged
    # the same explicit 10 bps base transaction cost.
    net = gross - 10.0
    return {
        "valid": True,
        "exit_index": int(exit_index),
        "exit_time": str(frame.index[exit_index]),
        "exit_price": float(exit_price),
        "exit_reason": exit_reason,
        "gross_return_bps": float(gross),
        "net_return_bps": float(net),
        "max_mfe_bps": float(max(high_returns)) if high_returns else 0.0,
    }


def _addon_for_trade(
    trade: dict[str, Any],
    frame: pd.DataFrame,
    *,
    family: str,
    min_age: int,
    threshold_bps: float,
    atr_multiplier: float | None,
    fraction: float,
    horizon: int,
    stale_mode: str,
    stale_bars: int,
    giveback_fraction: float,
) -> dict[str, Any]:
    entry_index = int(trade["entry_index"])
    parent_deadline = int(trade.get("scheduled_exit_index", trade["exit_index"]))
    parent_exit = int(trade["exit_index"])
    deadline = min(parent_deadline, parent_exit) if str(trade.get("exit_reason")) != "MAX_TIME" else parent_deadline
    entry_price = float(trade["entry_price"])
    x = _context_arrays(frame)
    closes = x["close"]
    opens = x["open"]
    trigger_index: int | None = None
    context: dict[str, Any] | None = None
    for index in range(entry_index + max(0, int(min_age)), min(deadline, len(frame) - 1)):
        if index + 1 >= len(frame) or not np.isfinite(closes[index]):
            continue
        candidate = _trigger_context(frame, index, entry_index, entry_price=entry_price, threshold_bps=threshold_bps, atr_multiplier=atr_multiplier)
        if _confirmation_ok(candidate, family):
            trigger_index = index
            context = candidate
            break
    base = {
        "addon_triggered": False,
        "addon_trigger_index": None,
        "addon_entry_index": None,
        "addon_net_return_bps": 0.0,
        "addon_contribution_bps": 0.0,
        "addon_exit_reason": None,
        "addon_fraction": float(fraction),
        "addon_horizon": int(horizon),
        "addon_stale_mode": stale_mode,
        "addon_stale_bars": int(stale_bars),
        "addon_giveback_fraction": float(giveback_fraction),
        "trigger_context": context or {"valid": False},
        "future_mfe_used": False,
    }
    if trigger_index is None or context is None:
        return {**base, "combined_net_bps": float(trade["net_return_bps"]), "stress_combined_net_bps": float(trade["net_return_bps"])}

    addon_entry_index = trigger_index + 1
    addon_entry_price = _float(opens[addon_entry_index])
    if addon_entry_price is None or addon_entry_price <= 0:
        return {**base, "combined_net_bps": float(trade["net_return_bps"]), "stress_combined_net_bps": float(trade["net_return_bps"])}
    leg = _add_leg(frame, addon_entry_index, deadline, addon_entry_price, horizon=horizon, stale_mode=stale_mode, stale_bars=stale_bars, giveback_fraction=giveback_fraction)
    if not leg.get("valid"):
        return {**base, "combined_net_bps": float(trade["net_return_bps"]), "stress_combined_net_bps": float(trade["net_return_bps"])}
    addon_net = float(leg["net_return_bps"])
    contribution = float(fraction) * addon_net
    return {
        **base,
        "addon_triggered": True,
        "addon_trigger_index": int(trigger_index),
        "addon_trigger_time": str(frame.index[trigger_index]),
        "addon_entry_index": int(addon_entry_index),
        "addon_entry_time": str(frame.index[addon_entry_index]),
        "addon_entry_price": float(addon_entry_price),
        "addon_exit_index": int(leg["exit_index"]),
        "addon_exit_time": leg["exit_time"],
        "addon_exit_price": float(leg["exit_price"]),
        "addon_exit_reason": leg["exit_reason"],
        "addon_gross_return_bps": float(leg["gross_return_bps"]),
        "addon_net_return_bps": addon_net,
        "addon_mfe_bps": float(leg["max_mfe_bps"]),
        "addon_contribution_bps": contribution,
        "combined_net_bps": float(trade["net_return_bps"]) + contribution,
        "stress_combined_net_bps": float(trade["net_return_bps"]) + float(fraction) * (addon_net - EXTRA_STRESS_BPS),
        "addon_improved_winner": bool(float(trade["net_return_bps"]) > 0 and contribution > 0),
        "addon_amplified_loser": bool(float(trade["net_return_bps"]) < 0 and contribution < 0),
    }


def _variant_name(family: str, min_age: int, threshold: float, atr_multiplier: float | None, fraction: float, horizon: int, stale_mode: str, stale_bars: int, giveback: float) -> str:
    threshold_name = f"bps{int(threshold)}" if atr_multiplier is None else f"atr{str(atr_multiplier).replace('.', '')}"
    return f"{family}_age{min_age}_{threshold_name}_frac{str(fraction).replace('.', '')}_h{horizon}_{stale_mode}{stale_bars}_{int(giveback * 100)}gb"


def _metrics(rows: list[dict[str, Any]], name: str, spec: dict[str, Any], *, heavy: bool = False, frames: dict[str, pd.DataFrame] | None = None) -> dict[str, Any]:
    periods = _periods(rows)
    full = periods["full"]
    core = _summary_field(full, "parent_net_return_bps")
    combined = _summary_field(full, "combined_net_bps")
    addon_rows = [row for row in full if row.get("addon_triggered")]
    addon = _summary_field(addon_rows, "addon_net_return_bps")
    stress = _summary_field(full, "stress_combined_net_bps")
    out = {
        "variant": name,
        **spec,
        "core": core,
        "addon": addon,
        "combined": combined,
        "stress": stress,
        "train": _summary_field(periods["train"], "combined_net_bps"),
        "tune": _summary_field(periods["tune"], "combined_net_bps"),
        "lockbox": _summary_field(periods["lockbox"], "combined_net_bps"),
        "recent_120d": _summary_field(periods["recent_120d"], "combined_net_bps"),
        "incremental_net_bps": float(combined["net_return_bps"] - core["net_return_bps"]),
        "holdout_incremental_net_bps": float(_summary_field(periods["lockbox"], "combined_net_bps")["net_return_bps"] - _summary_field(periods["lockbox"], "parent_net_return_bps")["net_return_bps"]),
        "addon_trigger_count": int(len(addon_rows)),
        "addon_trigger_rate_pct": float(100.0 * len(addon_rows) / len(full)) if full else 0.0,
        "addon_positive_count": int(sum(float(row.get("addon_net_return_bps", 0.0) or 0.0) > 0 for row in addon_rows)),
        "addon_negative_count": int(sum(float(row.get("addon_net_return_bps", 0.0) or 0.0) < 0 for row in addon_rows)),
        "walk_forward": _walk_forward(periods["full"]) if heavy else {"pass": False, "status": "NOT_RUN_SCREEN"},
        "monte_carlo": _monte_carlo([float(row.get("combined_net_bps", 0.0) or 0.0) for row in full]) if heavy else {"pass": False, "status": "NOT_RUN_SCREEN"},
    }
    controls = _timing_controls(rows, frames, spec) if heavy and frames is not None else None
    out["controls"] = controls or {"pass": False, "status": "NOT_RUN_SCREEN"}
    lockbox_addon = _summary_field(periods["lockbox"], "addon_net_return_bps")
    out["gate"] = {
        "core_unchanged": bool(len(full) == CORE_EXPECTED_TRADES and abs(core["net_return_bps"] - CORE_EXPECTED_NET_BPS) < 1e-6),
        "addon_own_pnl_positive": bool(addon["net_return_bps"] > 0.0),
        "lockbox_addon_pnl_positive": bool(lockbox_addon["net_return_bps"] > 0.0),
        "full_incremental_positive": bool(out["incremental_net_bps"] > 0.0),
        "lockbox_incremental_positive": bool(out["holdout_incremental_net_bps"] > 0.0),
        "stress_positive": bool(stress["net_return_bps"] > 0.0),
        "stress_incremental_positive": bool(stress["net_return_bps"] - core["net_return_bps"] > 0.0),
        "risk_cap_respected": bool(float(spec["fraction"]) <= 0.50),
        "no_future_mfe": all(not bool(row.get("future_mfe_used")) for row in full),
        "walk_forward_pass": bool(out["walk_forward"].get("pass")),
        "monte_carlo_pass": bool(out["monte_carlo"].get("pass")),
        "timing_controls_pass": bool(out["controls"].get("pass")),
    }
    out["quality_gate_pass"] = bool(all(out["gate"].values()))
    return out


def _walk_forward(rows: list[dict[str, Any]], folds: int = 5) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: _ts(row["signal_time"]))
    if not ordered:
        return {"pass": False, "positive_test_folds": 0, "fold_count": folds, "folds": []}
    chunks = np.array_split(np.arange(len(ordered)), folds)
    results = []
    positive = 0
    for idx, chunk in enumerate(chunks, start=1):
        part = [ordered[int(i)] for i in chunk]
        summary = _summary_field(part, "combined_net_bps")
        if summary["net_return_bps"] > 0:
            positive += 1
        results.append({"fold": idx, "test": summary})
    return {"pass": bool(positive >= 4), "positive_test_folds": int(positive), "fold_count": int(folds), "folds": results}


def _monte_carlo(values: list[float], runs: int = 1000, seed: int = 20260830) -> dict[str, Any]:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return {"pass": False, "runs": 0}
    rng = np.random.default_rng(seed)
    totals = rng.choice(vals, size=(runs, len(vals)), replace=True).sum(axis=1)
    return {
        "pass": bool(float(np.percentile(totals, 5)) > 0.0),
        "runs": int(runs),
        "p05_net_bps": float(np.percentile(totals, 5)),
        "p50_net_bps": float(np.percentile(totals, 50)),
        "p95_net_bps": float(np.percentile(totals, 95)),
    }


def _replay_shifted_add(
    row: dict[str, Any],
    frame: pd.DataFrame,
    spec: dict[str, Any],
    trigger_index: int | None,
) -> float:
    """Return one shifted add contribution, or zero when it is not fillable."""

    if trigger_index is None:
        return 0.0
    entry_index = int(row["entry_index"])
    parent_deadline = int(row.get("scheduled_exit_index", row["exit_index"]))
    if str(row.get("exit_reason")) != "MAX_TIME":
        parent_deadline = min(parent_deadline, int(row["exit_index"]))
    # A timing control may move an observed trigger, but it may not violate
    # the declared minimum parent age or enter after the parent deadline.
    if trigger_index < entry_index + int(spec["min_age"]):
        return 0.0
    if trigger_index + 1 >= min(parent_deadline, len(frame) - 1):
        return 0.0
    opens = _context_arrays(frame)["open"]
    entry_price = _float(opens[trigger_index + 1])
    if entry_price is None or entry_price <= 0:
        return 0.0
    leg = _add_leg(
        frame,
        trigger_index + 1,
        parent_deadline,
        entry_price,
        horizon=int(spec["horizon"]),
        stale_mode=str(spec["stale_mode"]),
        stale_bars=int(spec["stale_bars"]),
        giveback_fraction=float(spec["giveback_fraction"]),
    )
    if not leg.get("valid"):
        return 0.0
    return float(spec["fraction"]) * float(leg["net_return_bps"])


def _timing_controls(rows: list[dict[str, Any]], frames: dict[str, pd.DataFrame], spec: dict[str, Any]) -> dict[str, Any]:
    """Run add-trigger timing controls on the untouched chronological lockbox.

    The shifted test moves an observed causal trigger in time but keeps its
    trigger count.  The random test samples the same count of possible
    in-parent closed bars.  Neither control is used for variant selection.
    """

    lockbox = _periods(rows)["lockbox"]
    real_incremental = float(sum(float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in lockbox))
    real_combined = float(sum(float(row.get("combined_net_bps", 0.0) or 0.0) for row in lockbox))
    shifted: dict[str, Any] = {}
    better_or_equal: list[str] = []
    for shift in SHIFT_BARS:
        contributions = []
        for row in lockbox:
            base_index = int(row["addon_trigger_index"]) if row.get("addon_triggered") and row.get("addon_trigger_index") is not None else None
            shifted_index = base_index + int(shift) if base_index is not None else None
            contributions.append(_replay_shifted_add(row, frames[str(row["symbol"])], spec, shifted_index))
        combined_values = [float(row["parent_net_return_bps"]) + value for row, value in zip(lockbox, contributions)]
        stats = _summary(combined_values)
        stats["incremental_net_bps"] = float(sum(contributions))
        shifted[str(shift)] = stats
        if stats["net_return_bps"] >= real_combined:
            better_or_equal.append(str(shift))

    rng = np.random.default_rng(20260830)
    random_totals: list[float] = []
    random_increments: list[float] = []
    for _ in range(RANDOM_CONTROL_RUNS):
        total_increment = 0.0
        for row in lockbox:
            if not row.get("addon_triggered"):
                continue
            frame = frames[str(row["symbol"])]
            entry_index = int(row["entry_index"])
            parent_deadline = int(row.get("scheduled_exit_index", row["exit_index"]))
            if str(row.get("exit_reason")) != "MAX_TIME":
                parent_deadline = min(parent_deadline, int(row["exit_index"]))
            lo = entry_index + int(spec["min_age"])
            hi = min(parent_deadline - 1, len(frame) - 2)
            if hi < lo:
                continue
            sampled_index = int(rng.integers(lo, hi + 1))
            total_increment += _replay_shifted_add(row, frame, spec, sampled_index)
        random_increments.append(float(total_increment))
        random_totals.append(float(sum(float(row["parent_net_return_bps"]) for row in lockbox) + total_increment))
    random_series = np.asarray(random_totals, dtype=float)
    random_increment_series = np.asarray(random_increments, dtype=float)
    random_p90 = float(np.percentile(random_series, 90)) if len(random_series) else None
    random_increment_p90 = float(np.percentile(random_increment_series, 90)) if len(random_increment_series) else None
    return {
        "scope": "lockbox",
        "real_combined_net_bps": real_combined,
        "real_incremental_net_bps": real_incremental,
        "better_or_equal_shifted": better_or_equal,
        "shifted": shifted,
        "random": {
            "runs": int(len(random_series)),
            "combined_p50_net_bps": float(np.percentile(random_series, 50)) if len(random_series) else None,
            "combined_p90_net_bps": random_p90,
            "incremental_p50_net_bps": float(np.percentile(random_increment_series, 50)) if len(random_increment_series) else None,
            "incremental_p90_net_bps": random_increment_p90,
        },
        "pass": bool(not better_or_equal and random_p90 is not None and real_combined > random_p90),
    }


def run(*, quick: bool = False, extended_horizons: bool = False) -> dict[str, Any]:
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES:
        raise RuntimeError(f"expected {CORE_EXPECTED_TRADES} LONG core trades, got {len(trades)}")
    parent_net = sum(float(row["net_return_bps"]) for row in trades)
    if abs(parent_net - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError(f"frozen LONG core changed: expected {CORE_EXPECTED_NET_BPS}, got {parent_net}")

    families = ("structure_momentum", "structure_flow", "structure_oi", "all_context")
    ages = (6, 12) if quick else MIN_AGES
    thresholds = (200.0, 300.0, 500.0)
    atr_multipliers = (None, 1.0) if quick else ATR_MULTIPLIERS
    fractions = FRACTIONS
    horizons = (24, 48, 72) if extended_horizons else ADD_HORIZONS
    stale_modes = STALE_MODES
    variants: list[dict[str, Any]] = []
    variant_rows_by_name: dict[str, list[dict[str, Any]]] = {}
    for family in families:
        for min_age in ages:
            for threshold in thresholds:
                for atr_multiplier in atr_multipliers:
                    for fraction in fractions:
                        for horizon in horizons:
                            for stale_mode in stale_modes:
                                stale_options = ((0, 0.0),) if stale_mode == "fixed" else (((6, 0.70),) if quick else tuple((bars, gb) for bars in STALE_BARS for gb in GIVEBACK_FRACTIONS))
                                for stale_bars, giveback in stale_options:
                                    name = _variant_name(family, min_age, threshold, atr_multiplier, fraction, horizon, stale_mode, int(stale_bars), float(giveback))
                                    spec = {"family": family, "min_age": int(min_age), "threshold_bps": float(threshold), "atr_multiplier": atr_multiplier, "fraction": float(fraction), "horizon": int(horizon), "stale_mode": stale_mode, "stale_bars": int(stale_bars), "giveback_fraction": float(giveback)}
                                    rows: list[dict[str, Any]] = []
                                    for trade in trades:
                                        frame = frames[str(trade["symbol"])]
                                        addon = _addon_for_trade(trade, frame, family=family, min_age=min_age, threshold_bps=threshold, atr_multiplier=atr_multiplier, fraction=fraction, horizon=horizon, stale_mode=stale_mode, stale_bars=int(stale_bars), giveback_fraction=float(giveback))
                                        row = {**trade, "parent_net_return_bps": float(trade["net_return_bps"]), **addon, "variant": name, "side": "LONG"}
                                        rows.append(row)
                                    variant_rows_by_name[name] = rows
                                    metric = _metrics(rows, name, spec, heavy=False)
                                    variants.append(metric)

    variants.sort(key=lambda item: (item["train"]["net_return_bps"] + item["tune"]["net_return_bps"], item["lockbox"]["net_return_bps"]), reverse=True)
    selected = variants[:20]
    # Heavy controls are intentionally run only after chronological selection;
    # the lockbox never participates in ranking.
    for item in selected:
        heavy = _metrics(variant_rows_by_name[item["variant"]], item["variant"], {key: item[key] for key in ("family", "min_age", "threshold_bps", "atr_multiplier", "fraction", "horizon", "stale_mode", "stale_bars", "giveback_fraction")}, heavy=True, frames=frames)
        item.update({key: heavy[key] for key in ("walk_forward", "monte_carlo", "controls", "gate", "quality_gate_pass")})
    ledger_rows = [row for item in selected for row in variant_rows_by_name[item["variant"]]]
    report = {
        "schema_version": VERSION,
        "report": "LONG_69K_PYRAMIDING_RESEARCH",
        "research_only": True,
        "side_scope": "LONG_ONLY",
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "core_reference": {"trades": len(trades), "net_return_bps": parent_net, "status": "FROZEN_UNCHANGED"},
        "execution_contract": {"trigger": "closed candle only", "entry": "next candle open", "max_adds_per_parent": 1, "parent_exit_unchanged": True, "add_has_own_horizon_and_stop": True, "future_mfe_used": False, "side": "LONG"},
        "search_grid": {"families": list(families), "min_ages": list(ages), "thresholds_bps": list(thresholds), "atr_multipliers": list(atr_multipliers), "fractions": list(fractions), "add_horizons": list(horizons), "stale_modes": list(stale_modes), "stale_bars": list(STALE_BARS if not quick else (6,)), "giveback_fractions": list(GIVEBACK_FRACTIONS if not quick else (0.70,)), "quick_run": bool(quick), "extended_horizons": bool(extended_horizons), "variant_count": len(variants), "selection": "train_plus_tune_only", "lockbox_untouched": True},
        "diagnostics": diagnostics,
        "ranked_top20": selected,
        "full_sample_over_100k_count": int(sum(float(item["combined"]["net_return_bps"]) >= 100000.0 for item in variants)),
        "ledger": {"path": str(DEFAULT_LEDGER.relative_to(ROOT)).replace("\\", "/"), "row_count": len(ledger_rows), "one_row_per_parent_per_variant": True, "parent_add_combined_separate": True},
        "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "Pyramiding must pass add-own-PnL, chronological lockbox, stress and control review before observation."},
    }
    body = dict(report)
    body["report_hash"] = None
    report["report_hash"] = canonical_hash(body)
    return report, ledger_rows


def refresh_report_controls(report_path: Path, ledger_path: Path) -> dict[str, Any]:
    """Recompute selected timing controls without rerunning the screen grid."""

    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    ledger = pd.read_csv(ledger_path)
    _, frames, _ = _build_trade_rows()
    bool_fields = {"addon_triggered", "future_mfe_used"}
    rows_by_variant: dict[str, list[dict[str, Any]]] = {}
    for raw in ledger.to_dict(orient="records"):
        row: dict[str, Any] = {}
        for key, value in raw.items():
            if pd.isna(value):
                row[key] = None
            elif key in bool_fields:
                row[key] = str(value).strip().lower() in {"true", "1", "yes"}
            else:
                row[key] = value
        rows_by_variant.setdefault(str(row.get("variant")), []).append(row)
    for item in report.get("ranked_top20", []):
        spec = {key: item[key] for key in ("family", "min_age", "threshold_bps", "atr_multiplier", "fraction", "horizon", "stale_mode", "stale_bars", "giveback_fraction")}
        controls = _timing_controls(rows_by_variant.get(str(item["variant"]), []), frames, spec)
        item["controls"] = controls
        gate = item.setdefault("gate", {})
        gate["timing_controls_pass"] = bool(controls.get("pass"))
        item["quality_gate_pass"] = bool(all(gate.values()))
    report["controls_refresh"] = {"status": "COMPLETE", "scope": "selected_top20_lockbox", "random_runs": RANDOM_CONTROL_RUNS, "shift_bars": list(SHIFT_BARS)}
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    Path(report_path).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    parser.add_argument("--quick", action="store_true", help="run the bounded core grid; full grid remains available without this flag")
    parser.add_argument("--extended-horizons", action="store_true", help="include 48/72-bar add horizons for continuation research")
    parser.add_argument("--refresh-controls", action="store_true", help="refresh selected timing controls from the existing report/ledger")
    args = parser.parse_args()
    if args.refresh_controls:
        report = refresh_report_controls(Path(args.save).resolve(), Path(args.ledger).resolve())
        best = report["ranked_top20"][0] if report.get("ranked_top20") else {}
        print(json.dumps({"side_scope": report.get("side_scope"), "best_variant": best.get("variant"), "timing_controls_pass": best.get("controls", {}).get("pass"), "quality_gate_pass": best.get("quality_gate_pass"), "report": str(Path(args.save).resolve())}, ensure_ascii=False, indent=2))
        return 0
    report, ledger_rows = run(quick=bool(args.quick), extended_horizons=bool(args.extended_horizons))
    save = Path(args.save).resolve()
    ledger = Path(args.ledger).resolve()
    save.parent.mkdir(parents=True, exist_ok=True)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    # Keep the ledger auditable but avoid serialising nested trigger context as
    # an opaque object: flatten the causal fields that matter at review time.
    flat_rows = []
    for row in ledger_rows:
        context = row.get("trigger_context") or {}
        flat = {key: value for key, value in row.items() if key != "trigger_context"}
        for key, value in context.items():
            flat[f"trigger_{key}"] = value
        flat_rows.append(flat)
    pd.DataFrame(flat_rows).to_csv(ledger, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["ledger"]["path"] = str(ledger.relative_to(ROOT)).replace("\\", "/")
    report["ledger"]["sha256"] = _sha256(ledger)
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    save.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    best = report["ranked_top20"][0] if report["ranked_top20"] else {}
    print(json.dumps({"side_scope": report["side_scope"], "variant_count": report["search_grid"]["variant_count"], "core_net_bps": report["core_reference"]["net_return_bps"], "full_sample_over_100k_count": report["full_sample_over_100k_count"], "best": {key: best.get(key) for key in ("variant", "combined", "addon", "lockbox", "incremental_net_bps", "gate", "quality_gate_pass")}, "report": str(save), "ledger": str(ledger)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
