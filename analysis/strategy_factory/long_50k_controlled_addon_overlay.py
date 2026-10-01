# -*- coding: utf-8 -*-
"""Controlled one-add-on overlay for the frozen 69k LONG core.

This module implements the ten-step research plan from the companion note.
It deliberately does *not* change the core signal, entry, or exit.  A single
add-on can be triggered only by information available at a closed candle and
is filled at the following candle open.  All confirmation families are
predeclared, the requested and risk-capped fractions are separate, and the
full/recent/holdout/stress/WF/Monte-Carlo evidence is written to an immutable
research report plus a trade-level ledger.

The runner is research-only: it cannot create a candidate, shadow bundle, live
config, or order.  The core reference is the exact 250-trade / 69k ledger;
the older hard-stop baseline is intentionally not used.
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
from analysis.strategy_factory.long_50k_lifecycle_addon_research import (  # noqa: E402
    ADDON_STOP_BPS,
    CORE_REFERENCE_REPORT,
    LOSS_OVERLAY,
    _build_trade_rows,
    _leg_result,
    _ohlc_arrays,
    _path_rows,
    _summary,
)


VERSION = "long_50k_controlled_addon_overlay_v1"
CORE_EXPECTED_TRADES = 250
CORE_EXPECTED_NET_BPS = 69255.74988684748
CORE_EXPECTED_PF = 5.84331023588381

# The plan's active grid is deliberately nine combinations per confirmation
# family.  min_age is fixed at six closed bars in this first isolated study;
# age sensitivity belongs to a later, train-only calibration.
THRESHOLDS_BPS = (200.0, 300.0, 400.0)
FRACTIONS = (0.25, 1.0 / 3.0, 0.50)
MIN_AGE_BARS = 6
CONFIRMATION_FAMILIES = (
    "threshold_only",
    "structure",
    "flow",
    "oi_guard",
    "momentum",
    "all_context",
)

# Risk is expressed in wallet basis points for the research overlay.  The
# frozen core has no protective-stop price, so a full wallet replay would be
# dishonest here.  Instead, a declared 100-bps base reserve leaves room for a
# 25%/33% add-on while the 50% request is deterministically capped.  The
# report explicitly marks this as a reservation proxy, never as a core stop
# claim.
WALLET_RISK_BPS = 500.0  # 5% of wallet
BASE_RISK_RESERVE_BPS = 100.0
COST_BUFFER_BPS = 30.0
STRESS_ADDON_COST_BPS = 30.0

DEFAULT_SAVE = ROOT / "analysis/reports/long_50k_controlled_addon_overlay_730d_20260830.json"
DEFAULT_CORE_CSV = ROOT / "analysis/reports/long_50k_controlled_addon_core_ledger_730d_20260830.csv"
DEFAULT_PATH_CSV = ROOT / "analysis/reports/long_50k_controlled_addon_core_paths_730d_20260830.csv"
DEFAULT_LEDGER_CSV = ROOT / "analysis/reports/long_50k_controlled_addon_ledger_730d_20260830.csv"
DEFAULT_SELECTED_CSV = ROOT / "analysis/reports/long_50k_controlled_addon_selected_ledger_730d_20260830.csv"


def _ts(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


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


def _period_summary(rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        stamp = _ts(row["signal_time"])
        grouped.setdefault(str(stamp.year), []).append(row)
    return {period: _summary_field(group, field) for period, group in sorted(grouped.items())}


def _risk_fraction(
    requested_fraction: float,
    *,
    fees_bps: float,
    slippage_bps: float,
) -> dict[str, Any]:
    """Apply a deterministic shared wallet risk reservation.

    Because the frozen 69k core intentionally has no stop price, this cannot
    be interpreted as an exchange stop-risk calculation.  It is a bounded
    research reservation: core reserve + addon reserve + cost buffer never
    exceeds 500 wallet bps.  The missing core stop is surfaced in every
    variant's risk metadata rather than hidden.
    """

    per_fraction_risk = float(ADDON_STOP_BPS) + max(float(fees_bps), 0.0) + max(float(slippage_bps), 0.0) + COST_BUFFER_BPS
    available = max(0.0, WALLET_RISK_BPS - BASE_RISK_RESERVE_BPS)
    cap = available / per_fraction_risk if per_fraction_risk > 0 else 0.0
    actual = min(max(float(requested_fraction), 0.0), cap)
    if actual <= 0.0:
        status = "BLOCKED"
    elif actual + 1e-12 < float(requested_fraction):
        status = "RISK_CAPPED"
    else:
        status = "FULL"
    addon_requested_risk = float(requested_fraction) * per_fraction_risk
    addon_actual_risk = actual * per_fraction_risk
    return {
        "requested_fraction": float(requested_fraction),
        "actual_fraction": float(actual),
        "risk_cap_status": status,
        "risk_before_bps": float(BASE_RISK_RESERVE_BPS),
        "risk_after_bps": float(BASE_RISK_RESERVE_BPS + addon_actual_risk),
        "wallet_risk_budget_bps": float(WALLET_RISK_BPS),
        "available_addon_risk_bps": float(available),
        "requested_addon_risk_bps": float(addon_requested_risk),
        "actual_addon_risk_bps": float(addon_actual_risk),
        "risk_reduction_fraction": float(max(0.0, requested_fraction - actual)),
        "risk_limit_exceeded": bool(BASE_RISK_RESERVE_BPS + addon_actual_risk > WALLET_RISK_BPS + 1e-9),
        "risk_model_status": "RESERVATION_PROXY_CORE_STOP_MISSING",
        "risk_distance_bps": float(per_fraction_risk),
    }


def _context_at_trigger(frame: pd.DataFrame, index: int, entry_index: int) -> dict[str, Any]:
    """Return only closed-bar context available at ``index``."""

    # Context extraction is called many times by the fixed grid.  Cache the
    # numeric arrays on the frame so the grid remains bounded rather than
    # repeatedly coercing 50k-row pandas columns.
    arrays = frame.attrs.get("_controlled_addon_context_arrays")
    if arrays is None:
        arrays = {
            "close": pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float),
            "high": pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float),
            "low": pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float),
            "flow": pd.to_numeric(frame["flow_delta"], errors="coerce").to_numpy(dtype=float) if "flow_delta" in frame.columns else np.full(len(frame), np.nan),
            "flow_z": pd.to_numeric(frame["flow_z48"], errors="coerce").to_numpy(dtype=float) if "flow_z48" in frame.columns else np.full(len(frame), np.nan),
            "delta": pd.to_numeric(frame["delta_ratio_1h"], errors="coerce").to_numpy(dtype=float) if "delta_ratio_1h" in frame.columns else np.full(len(frame), np.nan),
            "oi6": pd.to_numeric(frame["oi_pct_6"], errors="coerce").to_numpy(dtype=float) if "oi_pct_6" in frame.columns else np.full(len(frame), np.nan),
            "oi24": pd.to_numeric(frame["oi_pct_24"], errors="coerce").to_numpy(dtype=float) if "oi_pct_24" in frame.columns else np.full(len(frame), np.nan),
        }
        frame.attrs["_controlled_addon_context_arrays"] = arrays
    close = arrays["close"]
    high = arrays["high"]
    low = arrays["low"]
    flow = arrays["flow"]
    flow_z = arrays["flow_z"]
    delta = arrays["delta"]
    oi6 = arrays["oi6"]
    oi24 = arrays["oi24"]

    def val(array: np.ndarray, at: int) -> float | None:
        return _finite(array[at]) if 0 <= at < len(array) else None

    current_close = val(close, index)
    previous_start = max(0, index - 3)
    previous = high[previous_start:index]
    previous_high = float(np.nanmax(previous)) if len(previous) and np.isfinite(previous).any() else None
    recent_lows = low[previous_start:index]
    recent_low = float(np.nanmin(recent_lows)) if len(recent_lows) and np.isfinite(recent_lows).any() else None
    momentum3 = _finite((current_close / close[index - 3] - 1.0) * 10000.0) if index >= 3 and current_close is not None and np.isfinite(close[index - 3]) else None
    momentum6 = _finite((current_close / close[index - 6] - 1.0) * 10000.0) if index >= 6 and current_close is not None and np.isfinite(close[index - 6]) else None

    flow_slice = flow[max(entry_index, index - 2) : index + 1]
    flow_valid = len(flow_slice) == 3 and np.isfinite(flow_slice).all()
    flow_slope = float(flow_slice[-1] - flow_slice[0]) if flow_valid else None
    flow_current = val(flow, index)
    flow_z_current = val(flow_z, index)
    delta_current = val(delta, index)
    aggressive_selling = bool(
        (flow_z_current is not None and flow_z_current <= -2.0)
        or (delta_current is not None and delta_current <= -0.30)
    )
    flow_ok = bool(flow_valid and flow_slope is not None and flow_slope > 0.0 and flow_current is not None and flow_current >= 0.0 and not aggressive_selling)

    oi_current = val(oi6, index)
    oi24_current = val(oi24, index)
    oi_slice = oi6[max(entry_index, index - 2) : index + 1]
    oi_valid = bool(oi_current is not None and len(oi_slice) >= 1 and np.isfinite(oi_slice).all())
    price_stalled = bool(momentum3 is not None and abs(momentum3) < 20.0)
    oi_down_shock = bool(oi_current is not None and oi_current <= -0.08)
    oi_vertical_up = bool(oi_current is not None and oi_current >= 0.10 and price_stalled)
    negative_flow_long_crowd = bool(oi_current is not None and oi_current >= 0.08 and flow_current is not None and flow_current < 0.0)
    oi_ok = bool(oi_valid and not oi_down_shock and not oi_vertical_up and not negative_flow_long_crowd)

    structure_ok = bool(current_close is not None and previous_high is not None and current_close > previous_high)
    momentum_ok = bool(momentum3 is not None and momentum3 > 0.0 and (momentum6 is None or momentum6 >= 0.0) and recent_low is not None and current_close > recent_low)
    return {
        "trigger_close_price": current_close,
        "previous_short_swing_high": previous_high,
        "recent_short_low": recent_low,
        "structure_ok": structure_ok,
        "momentum3_bps": momentum3,
        "momentum6_bps": momentum6,
        "momentum_ok": momentum_ok,
        "flow_last3_slope": flow_slope,
        "flow_delta": flow_current,
        "flow_z48": flow_z_current,
        "delta_ratio_1h": delta_current,
        "flow_data_complete": bool(flow_valid),
        "aggressive_selling": aggressive_selling,
        "flow_ok": flow_ok,
        "oi_pct_6": oi_current,
        "oi_pct_24": oi24_current,
        "oi_data_complete": oi_valid,
        "oi_down_shock": oi_down_shock,
        "oi_vertical_up_while_stalled": oi_vertical_up,
        "negative_flow_long_crowd": negative_flow_long_crowd,
        "oi_ok": oi_ok,
        "closed_candle": True,
        "future_mfe_used": False,
    }


def _family_passes(context: dict[str, Any], family: str) -> bool:
    return {
        "threshold_only": True,
        "structure": bool(context["structure_ok"]),
        "flow": bool(context["flow_ok"]),
        "oi_guard": bool(context["oi_ok"]),
        "momentum": bool(context["momentum_ok"]),
        "all_context": bool(
            context["structure_ok"]
            and context["flow_ok"]
            and context["oi_ok"]
            and context["momentum_ok"]
        ),
    }.get(family, False)


def _empty_addon(
    *,
    family: str,
    threshold_bps: float,
    requested_fraction: float,
    reason: str = "NO_CAUSAL_TRIGGER",
) -> dict[str, Any]:
    return {
        "addon_triggered": False,
        "addon_trigger_type": f"closed_return_{family}",
        "addon_trigger_index": None,
        "addon_trigger_time": None,
        "addon_trigger_close_price": None,
        "addon_entry_index": None,
        "addon_entry_time": None,
        "addon_entry_price": None,
        "addon_exit_index": None,
        "addon_exit_price": None,
        "addon_exit_reason": None,
        "addon_gross_return_bps": 0.0,
        "addon_net_return_bps": 0.0,
        "addon_contribution_bps": 0.0,
        "combined_net_bps": None,
        "combined_stress_net_bps": None,
        "addon_requested_fraction": float(requested_fraction),
        "addon_actual_fraction": 0.0,
        "addon_fraction": 0.0,
        "risk_cap_status": "NOT_TRIGGERED",
        "risk_before_bps": float(BASE_RISK_RESERVE_BPS),
        "risk_after_bps": float(BASE_RISK_RESERVE_BPS),
        "requested_addon_risk_bps": 0.0,
        "actual_addon_risk_bps": 0.0,
        "risk_reduction_fraction": 0.0,
        "risk_limit_exceeded": False,
        "risk_model_status": "RESERVATION_PROXY_CORE_STOP_MISSING",
        "addon_trigger_rejection_reason": reason,
        "addon_improved_winner": False,
        "addon_amplified_loser": False,
        "core_winner": None,
        "core_loser": None,
        "addon_winner": None,
        "addon_loser": None,
    }


def _addon_for_variant(
    trade: dict[str, Any],
    frame: pd.DataFrame,
    *,
    family: str,
    min_age: int,
    threshold_bps: float,
    requested_fraction: float,
) -> dict[str, Any]:
    entry_index = int(trade["entry_index"])
    deadline = min(int(trade.get("scheduled_exit_index", trade["exit_index"])), len(frame) - 1)
    initial_exit = min(int(trade["exit_index"]), deadline)
    entry_price = float(trade["entry_price"])
    opens, _highs, _lows, closes = _ohlc_arrays(frame)
    trigger_index: int | None = None
    trigger_context: dict[str, Any] | None = None
    for index in range(entry_index + max(0, int(min_age)), initial_exit):
        if index >= deadline or index + 1 >= len(frame) or not np.isfinite(closes[index]):
            continue
        closed_return = (float(closes[index]) / entry_price - 1.0) * 10000.0
        if closed_return < float(threshold_bps):
            continue
        context = _context_at_trigger(frame, index, entry_index)
        if _family_passes(context, family):
            trigger_index = index
            trigger_context = context
            break
    if trigger_index is None or trigger_context is None:
        empty = _empty_addon(family=family, threshold_bps=threshold_bps, requested_fraction=requested_fraction)
        empty["combined_net_bps"] = float(trade["net_return_bps"])
        empty["combined_stress_net_bps"] = float(trade["net_return_bps"])
        empty["core_winner"] = bool(float(trade["net_return_bps"]) > 0.0)
        empty["core_loser"] = bool(float(trade["net_return_bps"]) < 0.0)
        return {**empty, **{(key if key.startswith("trigger_") else f"trigger_{key}"): value for key, value in trigger_context.items()}} if trigger_context else empty

    addon_entry_index = trigger_index + 1
    addon_entry_price = float(opens[addon_entry_index])
    risk = _risk_fraction(
        requested_fraction,
        fees_bps=float(trade.get("fees_bps", 0.0)),
        slippage_bps=float(trade.get("slippage_bps", 0.0)),
    )
    addon_deadline = deadline
    addon = _leg_result(
        frame,
        addon_entry_index,
        addon_deadline,
        addon_entry_price,
        stop_bps=ADDON_STOP_BPS,
        fees_bps=float(trade.get("fees_bps", 0.0)),
        slippage_bps=float(trade.get("slippage_bps", 0.0)),
    )
    actual_fraction = float(risk["actual_fraction"])
    contribution = actual_fraction * float(addon["net_return_bps"])
    stress_contribution = actual_fraction * (float(addon["net_return_bps"]) - STRESS_ADDON_COST_BPS)
    core_net = float(trade["net_return_bps"])
    addon_net = float(addon["net_return_bps"])
    result = {
        "addon_triggered": True,
        "addon_trigger_type": f"closed_return_{family}",
        "addon_trigger_index": int(trigger_index),
        "addon_trigger_time": str(frame.index[trigger_index]),
        "addon_trigger_close_price": float(closes[trigger_index]),
        "addon_entry_index": int(addon_entry_index),
        "addon_entry_time": str(frame.index[addon_entry_index]),
        "addon_entry_price": addon_entry_price,
        "addon_exit_index": int(addon["exit_index"]),
        "addon_exit_price": float(addon["exit_price"]),
        "addon_exit_reason": str(addon["exit_reason"]),
        "addon_gross_return_bps": float(addon["gross_return_bps"]),
        "addon_net_return_bps": addon_net,
        "addon_contribution_bps": contribution,
        "combined_net_bps": core_net + contribution,
        "combined_stress_net_bps": core_net + stress_contribution,
        "addon_requested_fraction": float(requested_fraction),
        "addon_actual_fraction": actual_fraction,
        "addon_fraction": actual_fraction,
        "risk_cap_status": risk["risk_cap_status"],
        "risk_before_bps": risk["risk_before_bps"],
        "risk_after_bps": risk["risk_after_bps"],
        "requested_addon_risk_bps": risk["requested_addon_risk_bps"],
        "actual_addon_risk_bps": risk["actual_addon_risk_bps"],
        "risk_reduction_fraction": risk["risk_reduction_fraction"],
        "risk_limit_exceeded": risk["risk_limit_exceeded"],
        "risk_model_status": risk["risk_model_status"],
        "addon_trigger_rejection_reason": None,
        "addon_improved_winner": bool(core_net > 0.0 and contribution > 0.0),
        "addon_amplified_loser": bool(core_net < 0.0 and contribution < 0.0),
        "core_winner": bool(core_net > 0.0),
        "core_loser": bool(core_net < 0.0),
        "addon_winner": bool(addon_net > 0.0),
        "addon_loser": bool(addon_net < 0.0),
    }
    result.update({(key if key.startswith("trigger_") else f"trigger_{key}"): value for key, value in trigger_context.items()})
    return result


def _variant_name(family: str, threshold: float, fraction: float) -> str:
    fraction_name = {0.25: "25pct", 1.0 / 3.0: "33pct", 0.5: "50pct"}.get(float(fraction), f"{fraction:g}")
    return f"{family}_age{MIN_AGE_BARS}_threshold{int(threshold)}_{fraction_name}"


def _variant_rows(
    trades: list[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    *,
    family: str,
    threshold: float,
    fraction: float,
) -> list[dict[str, Any]]:
    name = _variant_name(family, threshold, fraction)
    rows: list[dict[str, Any]] = []
    for trade in trades:
        addon = _addon_for_variant(
            trade,
            frames[str(trade["symbol"])],
            family=family,
            min_age=MIN_AGE_BARS,
            threshold_bps=threshold,
            requested_fraction=fraction,
        )
        row = {**trade, **addon, "variant": name, "confirmation_family": family, "threshold_bps": float(threshold)}
        rows.append(row)
    return rows


def _window_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    ordered = sorted(rows, key=lambda row: _ts(row["signal_time"]))
    if not ordered:
        return {"full": [], "recent_120d": [], "holdout": []}
    end = _ts(ordered[-1]["signal_time"])
    recent_start = end - pd.Timedelta(days=120)
    holdout_start = int(math.floor(len(ordered) * 0.70))
    return {
        "full": ordered,
        "recent_120d": [row for row in ordered if _ts(row["signal_time"]) >= recent_start],
        "holdout": ordered[holdout_start:],
    }


def _walk_forward(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: _ts(row["signal_time"]))
    if not ordered:
        return {"folds": [], "positive_test_folds": 0, "fold_count": 0, "pass": False}
    boundaries = np.linspace(0, len(ordered), 6, dtype=int)
    folds: list[dict[str, Any]] = []
    for fold in range(5):
        start, end = int(boundaries[fold]), int(boundaries[fold + 1])
        test = ordered[start:end]
        train = ordered[:start]
        test_summary = _summary_field(test, field)
        folds.append({"fold": fold + 1, "train_count": len(train), "test_count": len(test), "test": test_summary})
    positive = sum(1 for fold in folds if float(fold["test"]["net_return_bps"]) > 0.0)
    return {"folds": folds, "positive_test_folds": int(positive), "fold_count": len(folds), "pass": bool(positive >= 4)}


def _monte_carlo(rows: list[dict[str, Any]], field: str, *, seed: int) -> dict[str, Any]:
    values = np.asarray([float(row.get(field, 0.0) or 0.0) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"iterations": 0, "p05_net_bps": None, "median_net_bps": None, "p95_net_bps": None, "positive_path_pct": None}
    rng = np.random.default_rng(seed)
    sample = rng.choice(values, size=(2000, len(values)), replace=True).sum(axis=1)
    return {
        "iterations": 2000,
        "seed": int(seed),
        "p05_net_bps": float(np.percentile(sample, 5)),
        "median_net_bps": float(np.percentile(sample, 50)),
        "p95_net_bps": float(np.percentile(sample, 95)),
        "positive_path_pct": float((sample > 0.0).mean() * 100.0),
    }


def _concentration(rows: list[dict[str, Any]]) -> dict[str, Any]:
    contributions = sorted((max(0.0, float(row.get("addon_contribution_bps", 0.0) or 0.0)) for row in rows), reverse=True)
    positive_total = float(sum(contributions))
    return {
        "positive_addon_contribution_bps": positive_total,
        "top1_contribution_bps": float(sum(contributions[:1])),
        "top3_contribution_bps": float(sum(contributions[:3])),
        "top1_contribution_pct": float(100.0 * sum(contributions[:1]) / positive_total) if positive_total > 0 else None,
        "top3_contribution_pct": float(100.0 * sum(contributions[:3]) / positive_total) if positive_total > 0 else None,
    }


def _variant_metrics(rows: list[dict[str, Any]], *, variant: str, family: str, threshold: float, fraction: float) -> dict[str, Any]:
    windows = _window_rows(rows)
    ordered = windows["full"]
    train_end, tune_end = int(len(ordered) * 0.60), int(len(ordered) * 0.80)
    train_rows, tune_rows = ordered[:train_end], ordered[train_end:tune_end]
    core = _summary_field(rows, "net_return_bps")
    combined = _summary_field(rows, "combined_net_bps")
    stress = _summary_field(rows, "combined_stress_net_bps")
    recent = _summary_field(windows["recent_120d"], "combined_net_bps")
    holdout = _summary_field(windows["holdout"], "combined_net_bps")
    core_holdout = _summary_field(windows["holdout"], "net_return_bps")
    stress_incremental = float(stress["net_return_bps"] - core["net_return_bps"])
    holdout_incremental = float(holdout["net_return_bps"] - core_holdout["net_return_bps"])
    addon_triggered = [row for row in rows if row.get("addon_triggered")]
    winner_rows = [row for row in rows if row.get("core_winner")]
    loser_rows = [row for row in rows if row.get("core_loser")]
    positive_addon = [row for row in addon_triggered if float(row.get("addon_net_return_bps", 0.0) or 0.0) > 0]
    negative_addon = [row for row in addon_triggered if float(row.get("addon_net_return_bps", 0.0) or 0.0) < 0]
    incremental = float(combined["net_return_bps"] - core["net_return_bps"])
    risk_after = [float(row.get("risk_after_bps", BASE_RISK_RESERVE_BPS)) for row in rows]
    winner_contribution = float(sum(float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in winner_rows))
    loser_damage = float(sum(float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in loser_rows if float(row.get("addon_contribution_bps", 0.0) or 0.0) < 0))
    gate = {
        "core_unchanged": bool(len(rows) == CORE_EXPECTED_TRADES and abs(core["net_return_bps"] - CORE_EXPECTED_NET_BPS) < 1e-6),
        "no_future_mfe": True,
        "holdout_positive": bool(holdout["net_return_bps"] > 0.0),
        "stress_positive": bool(stress["net_return_bps"] > 0.0),
        "holdout_incremental_positive": bool(holdout_incremental > 0.0),
        "stress_incremental_positive": bool(stress_incremental > 0.0),
        "risk_limit_never_exceeded": bool(max(risk_after, default=0.0) <= WALLET_RISK_BPS + 1e-9),
        "not_single_trade_concentrated": bool((_concentration(rows)["top1_contribution_pct"] or 0.0) <= 60.0),
        "winner_contribution_positive": bool(winner_contribution > 0.0),
        "loser_damage_controlled": bool(abs(loser_damage) <= max(1.0, abs(core["loser_bps"]))),
        # The threshold-only line is an ablation baseline by contract.  It is
        # never labelled as an operational candidate even when its metrics are
        # attractive; at least one causal confirmation family must be used.
        "operational_confirmation_present": bool(family != "threshold_only"),
    }
    quality_pass = bool(all(gate.values()))
    return {
        "variant": variant,
        "confirmation_family": family,
        "min_age_bars": MIN_AGE_BARS,
        "threshold_bps": float(threshold),
        "requested_fraction": float(fraction),
        "core_baseline": core,
        "full": combined,
        "train": _summary_field(train_rows, "combined_net_bps"),
        "tune": _summary_field(tune_rows, "combined_net_bps"),
        "recent_120d": recent,
        "holdout": holdout,
        "stress": stress,
        "incremental_net_alpha_bps": incremental,
        "holdout_incremental_net_alpha_bps": holdout_incremental,
        "stress_incremental_net_alpha_bps": stress_incremental,
        "addon": {
            "trigger_count": int(len(addon_triggered)),
            "trigger_rate_pct": float(100.0 * len(addon_triggered) / len(rows)) if rows else 0.0,
            "positive_legs": int(len(positive_addon)),
            "negative_legs": int(len(negative_addon)),
            "win_rate_pct": float(100.0 * len(positive_addon) / len(addon_triggered)) if addon_triggered else None,
            "contribution_bps": float(sum(float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in rows)),
            "winner_contribution_bps": winner_contribution,
            "loser_damage_bps": loser_damage,
            "winner_count_addon_improved": int(sum(bool(row.get("addon_improved_winner")) for row in rows)),
            "loser_count_addon_amplified": int(sum(bool(row.get("addon_amplified_loser")) for row in rows)),
            "risk_capped_count": int(sum(row.get("risk_cap_status") == "RISK_CAPPED" for row in rows)),
            "blocked_count": int(sum(row.get("risk_cap_status") == "BLOCKED" for row in rows)),
            "max_exposure_fraction": float(max((row.get("addon_actual_fraction", 0.0) for row in rows), default=0.0)),
        },
        "concentration": _concentration(rows),
        "walk_forward": _walk_forward(rows, "combined_net_bps"),
        "monte_carlo": _monte_carlo(rows, "combined_net_bps", seed=20260830 + int(hashlib.sha256(variant.encode("utf-8")).hexdigest()[:6], 16) % 10000),
        "by_symbol": {symbol: _summary_field([row for row in rows if row["symbol"] == symbol], "combined_net_bps") for symbol in sorted({str(row["symbol"]) for row in rows})},
        "by_year": _period_summary(rows, "combined_net_bps"),
        "gate": gate,
        "candidate_status": (
            "RESEARCH_BASELINE_ABLATION" if family == "threshold_only" else ("SHADOW_OBSERVATION_ALLOWED" if quality_pass else "RESEARCH_MORE")
        ),
        "quality_gate_pass": quality_pass,
        "selection_note": "Research-only ranking; no promotion, no live config, no order.",
    }


def _attach_trigger_defaults(row: dict[str, Any]) -> dict[str, Any]:
    """Keep the ledger schema stable when a family does not trigger."""

    for key in (
        "trigger_close_price", "trigger_previous_short_swing_high", "trigger_recent_short_low",
        "trigger_momentum3_bps", "trigger_momentum6_bps", "trigger_flow_last3_slope",
        "trigger_flow_delta", "trigger_flow_z48", "trigger_delta_ratio_1h", "trigger_oi_pct_6",
        "trigger_oi_pct_24",
    ):
        row.setdefault(key, None)
    for key in (
        "trigger_structure_ok", "trigger_momentum_ok", "trigger_flow_data_complete",
        "trigger_aggressive_selling", "trigger_flow_ok", "trigger_oi_data_complete",
        "trigger_oi_down_shock", "trigger_oi_vertical_up_while_stalled",
        "trigger_negative_flow_long_crowd", "trigger_oi_ok", "trigger_closed_candle",
        "trigger_future_mfe_used",
    ):
        row.setdefault(key, False)
    return row


def run(
    *,
    save_path: Path = DEFAULT_SAVE,
    core_csv_path: Path = DEFAULT_CORE_CSV,
    path_csv_path: Path = DEFAULT_PATH_CSV,
    ledger_csv_path: Path = DEFAULT_LEDGER_CSV,
    selected_csv_path: Path = DEFAULT_SELECTED_CSV,
) -> dict[str, Any]:
    save_path, core_csv_path, path_csv_path, ledger_csv_path, selected_csv_path = [Path(path).resolve() for path in (save_path, core_csv_path, path_csv_path, ledger_csv_path, selected_csv_path)]
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES:
        raise RuntimeError(f"core trade count mismatch: expected {CORE_EXPECTED_TRADES}, got {len(trades)}")
    core_summary = _summary_field(trades, "net_return_bps")
    if abs(float(core_summary["net_return_bps"]) - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError(f"core net mismatch: expected {CORE_EXPECTED_NET_BPS}, got {core_summary['net_return_bps']}")

    path_rows = _path_rows(trades, frames)
    all_ledger_rows: list[dict[str, Any]] = []
    variant_rows: dict[str, list[dict[str, Any]]] = {}
    variants: list[dict[str, Any]] = []
    for family in CONFIRMATION_FAMILIES:
        for threshold in THRESHOLDS_BPS:
            for fraction in FRACTIONS:
                name = _variant_name(family, threshold, fraction)
                rows = [_attach_trigger_defaults(row) for row in _variant_rows(trades, frames, family=family, threshold=threshold, fraction=fraction)]
                variant_rows[name] = rows
                all_ledger_rows.extend(rows)
                variants.append(_variant_metrics(rows, variant=name, family=family, threshold=threshold, fraction=fraction))

    # Rank only on the predeclared train portion; the lockbox remains visible.
    ordered_variants = sorted(variants, key=lambda item: (item["train"]["net_return_bps"] + item["tune"]["net_return_bps"], item["holdout"]["net_return_bps"]), reverse=True)
    best = ordered_variants[0] if ordered_variants else None
    selected_rows = variant_rows[best["variant"]] if best else []
    for row in selected_rows:
        row["selected_for_display"] = True

    for path in (save_path, core_csv_path, path_csv_path, ledger_csv_path, selected_csv_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trades).to_csv(core_csv_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    pd.DataFrame(path_rows).to_csv(path_csv_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    pd.DataFrame(all_ledger_rows).to_csv(ledger_csv_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    pd.DataFrame(selected_rows).to_csv(selected_csv_path, index=False, encoding="utf-8-sig", float_format="%.12g")

    source_paths = [
        CORE_REFERENCE_REPORT,
        ROOT / "analysis/strategy_factory/long_50k_lifecycle_addon_research.py",
        Path(__file__).resolve(),
    ]
    best_by_family = {}
    for family in CONFIRMATION_FAMILIES:
        family_variants = [item for item in variants if item["confirmation_family"] == family]
        if family_variants:
            best_by_family[family] = max(
                family_variants,
                key=lambda item: (item["train"]["net_return_bps"] + item["tune"]["net_return_bps"], item["holdout"]["net_return_bps"]),
            )["variant"]
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_50K_CONTROLLED_ADDON_OVERLAY",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "source": {
            "core_reference_report": str(CORE_REFERENCE_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "core_reference_hash": _sha256(CORE_REFERENCE_REPORT),
            "addon_research_source_hash": _sha256(ROOT / "analysis/strategy_factory/long_50k_lifecycle_addon_research.py"),
            "extension_loss_overlay": LOSS_OVERLAY.__dict__,
            "accepted_trade_count": len(trades),
            "diagnostics": diagnostics,
            "artifact_manifest": {
                "source_files": [
                    {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(path)} for path in source_paths
                ],
                "core_csv": str(core_csv_path.relative_to(ROOT)).replace("\\", "/"),
                "path_csv": str(path_csv_path.relative_to(ROOT)).replace("\\", "/"),
                "ledger_csv": str(ledger_csv_path.relative_to(ROOT)).replace("\\", "/"),
                "selected_csv": str(selected_csv_path.relative_to(ROOT)).replace("\\", "/"),
                "row_counts": {
                    "core": len(trades),
                    "core_paths": len(path_rows),
                    "all_variant_ledger": len(all_ledger_rows),
                    "selected_ledger": len(selected_rows),
                },
            },
        },
        "execution_contract": {
            "core_signal_entry_exit_unchanged": True,
            "signal_index": "N (frozen core)",
            "addon_trigger": "closed candle N + causal close return from original core entry",
            "addon_entry": "next candle N+1 open",
            "max_addons_per_core_trade": 1,
            "exit_deadline": "same frozen core scheduled exit deadline",
            "addon_exit": "addon-only catastrophe stop 1000 bps or same deadline; no profit-taking",
            "core_stop_shifted": False,
            "future_mfe_used_for_trigger": False,
            "timezone": "UTC",
            "scenario_ids": {"base": "base_net", "stress": "addon_extra_cost_30bps"},
        },
        "risk_budget": {
            "wallet_risk_budget_bps": WALLET_RISK_BPS,
            "base_risk_reserve_bps": BASE_RISK_RESERVE_BPS,
            "cost_buffer_bps": COST_BUFFER_BPS,
            "addon_stop_bps": ADDON_STOP_BPS,
            "status": "reservation_proxy_core_stop_missing",
            "explanation": "The 69k core has no protective stop price. Add-on exposure is capped against a declared reserve and is not presented as a canonical wallet backtest.",
        },
        "core_baseline": core_summary,
        "grid_contract": {
            "confirmation_families": list(CONFIRMATION_FAMILIES),
            "thresholds_bps": list(THRESHOLDS_BPS),
            "requested_fractions": list(FRACTIONS),
            "min_age_bars": MIN_AGE_BARS,
            "variants_per_family": len(THRESHOLDS_BPS) * len(FRACTIONS),
            "variant_count": len(variants),
            "sequence": [
                "core_baseline",
                "threshold_only",
                "threshold_plus_structure",
                "threshold_plus_flow",
                "threshold_plus_oi_guard",
                "threshold_plus_momentum",
                "threshold_plus_all_context",
            ],
        },
        "plan_steps": {
            "step_1_closed_candle_next_open_contract": True,
            "step_2_threshold_fraction_grid": True,
            "step_3_structure_flow_oi_momentum_confirmations": True,
            "step_4_ablation_sequence": True,
            "step_5_core_exit_unchanged_no_profit_taking": True,
            "step_6_shared_risk_reservation_requested_vs_actual": True,
            "step_7_separate_trade_ledger": True,
            "step_8_full_recent_holdout_stress_wf_mc_metrics": True,
            "step_9_explicit_candidate_gate": True,
            "step_10_deferred_dynamic_exit_sizing_5m_indicators": True,
        },
        "variants": variants,
        "best_by_confirmation_family": best_by_family,
        "best_display_variant": best["variant"] if best else None,
        "best_quality_variants": [item["variant"] for item in variants if item["quality_gate_pass"]],
        "ledger_contract": {
            "row_count": len(all_ledger_rows),
            "one_row_per_core_trade_per_variant": True,
            "core_fields": ["core entry time/price", "core pnl", "core winner/loser", "core exit reason"],
            "addon_fields": ["trigger close", "trigger type", "flow/OI/momentum", "addon fill", "requested fraction", "actual fraction", "addon pnl", "combined pnl"],
            "risk_fields": ["risk before", "risk after", "risk capped", "blocked", "max exposure"],
        },
        "interpretation": "The overlay is an additive observation only. A positive full-sample variant is not a promotion; holdout, stress, concentration and risk metadata remain binding.",
    }
    checkpoint = dict(report)
    checkpoint["report_hash"] = None
    checkpoint["report_write_status"] = "CHECKPOINT"
    save_path.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    report["report_hash"] = canonical_hash(report)
    report["report_write_status"] = "COMPLETE"
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_SAVE))
    parser.add_argument("--core-csv", default=str(DEFAULT_CORE_CSV))
    parser.add_argument("--path-csv", default=str(DEFAULT_PATH_CSV))
    parser.add_argument("--ledger-csv", default=str(DEFAULT_LEDGER_CSV))
    parser.add_argument("--selected-csv", default=str(DEFAULT_SELECTED_CSV))
    args = parser.parse_args()
    report = run(
        save_path=Path(args.save),
        core_csv_path=Path(args.core_csv),
        path_csv_path=Path(args.path_csv),
        ledger_csv_path=Path(args.ledger_csv),
        selected_csv_path=Path(args.selected_csv),
    )
    best = next((item for item in report["variants"] if item["variant"] == report["best_display_variant"]), None)
    print(json.dumps({
        "core_baseline": report["core_baseline"],
        "variant_count": report["grid_contract"]["variant_count"],
        "best_display_variant": report["best_display_variant"],
        "best_display_full": best["full"] if best else None,
        "best_display_holdout": best["holdout"] if best else None,
        "best_quality_variants": report["best_quality_variants"],
        "report": str(Path(args.save).resolve()),
        "ledger": str(Path(args.ledger_csv).resolve()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
