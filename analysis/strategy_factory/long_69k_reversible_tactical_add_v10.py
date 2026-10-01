# -*- coding: utf-8 -*-
"""V10 reversible tactical add research for the frozen LONG core.

The 69k parent trade is immutable.  This lab tests the *management* question
that the earlier fractional screens could not answer: an add may be reduced
when the observed path deteriorates and re-added when the path improves.

All decisions use candles through a closed decision bar and are filled at the
next open.  The future add return is an audit label only; it is never used by
the policy.  The module is deliberately research-only and does not create a
candidate, bundle, live configuration or order.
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
from analysis.strategy_factory.long_69k_maximum_monetization_research import (  # noqa: E402
    _build_trade_rows,
    _context_arrays,
    _float,
    _monte_carlo,
    _periods,
    _summary_field,
    _walk_forward,
)
from analysis.strategy_factory.long_69k_maximum_monetization_v5 import (  # noqa: E402
    ADDON_STOP_BPS,
    _replay_add,
)


VERSION = "long_69k_reversible_tactical_add_v10"
V5_REPORT = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_730d_20260830.json"
V5_LEDGER = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_ledger_730d_20260830.csv"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_reversible_tactical_add_v10_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_reversible_tactical_add_v10_ledger_730d_20260830.csv"

INITIAL_ADD = 1.25
DECISION_BARS = (0, 1, 2, 3, 4, 6, 8, 12)
POLICY_BARS = ((3, 6), (3, 6, 8, 12))
OOF_FOLDS = 4
RIDGE_ALPHA = 20.0
EXTRA_STRESS_BPS = 30.0

# Features are path/context facts known at the decision close.  No MFE/MAE
# after the decision bar is present in this tuple.
FEATURES = (
    "current_return_bps",
    "running_mfe_bps",
    "running_mae_bps",
    "bars_since_high",
    "path_efficiency",
    "recovery_ratio",
    "new_high_rate",
    "adverse_persistence",
    "close_acceptance",
    "flow_delta",
    "flow_z48",
    "oi_pct_6",
    "oi_pct_24",
    "funding_z_48",
    "relative_strength_24",
    "volatility_bps",
)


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
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _ts(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _close_return(close: float | None, entry: float) -> float | None:
    if close is None or entry <= 0:
        return None
    return (float(close) / float(entry) - 1.0) * 10000.0


def _period_bucket(trades: list[dict[str, Any]]) -> dict[str, str]:
    ordered = sorted(trades, key=lambda row: _ts(row["signal_time"]))
    n = len(ordered)
    return {str(row["trade_id"]): ("train" if i < int(n * 0.60) else "tune" if i < int(n * 0.80) else "lockbox") for i, row in enumerate(ordered)}


def _relative_strength(frame: pd.DataFrame, btc: pd.DataFrame | None, index: int, lookback: int = 24) -> float | None:
    if btc is None or index < lookback or index >= len(frame) or index >= len(btc):
        return None
    close = _num(frame["close"].iloc[index]) if "close" in frame.columns else None
    prev = _num(frame["close"].iloc[index - lookback]) if "close" in frame.columns else None
    btc_close = _num(btc["close"].iloc[index]) if "close" in btc.columns else None
    btc_prev = _num(btc["close"].iloc[index - lookback]) if "close" in btc.columns else None
    if None in (close, prev, btc_close, btc_prev) or prev == 0 or btc_prev == 0:
        return None
    return float((close / prev - btc_close / btc_prev) * 10000.0)


def _path_features(trade: dict[str, Any], frame: pd.DataFrame, index: int, btc: pd.DataFrame | None) -> dict[str, float | None]:
    arrays = _context_arrays(frame)
    entry = int(trade["entry_index"])
    index = int(index)
    entry_price = float(trade["entry_price"])
    closes = arrays["close"][entry : index + 1]
    highs = arrays["high"][entry : index + 1]
    lows = arrays["low"][entry : index + 1]
    valid_close = closes[np.isfinite(closes)]
    valid_high = highs[np.isfinite(highs)]
    valid_low = lows[np.isfinite(lows)]
    current = _close_return(float(valid_close[-1]) if len(valid_close) else None, entry_price)
    mfe = _close_return(float(np.nanmax(valid_high)) if len(valid_high) else None, entry_price)
    mae = _close_return(float(np.nanmin(valid_low)) if len(valid_low) else None, entry_price)
    last_high_offset = 0
    if len(valid_high):
        # Work on the raw slice so the offset remains a bar offset.
        running = np.maximum.accumulate(np.where(np.isfinite(highs), highs, -np.inf))
        peak = float(np.nanmax(valid_high))
        candidates = np.flatnonzero(np.isfinite(highs) & (highs >= peak - 1e-12))
        if len(candidates):
            last_high_offset = int(candidates[-1])
    bars_since_high = int(len(closes) - 1 - last_high_offset) if len(closes) else None
    path_distance = float(np.nansum(np.abs(np.diff(valid_close)))) if len(valid_close) > 1 else 0.0
    path_efficiency = float((valid_close[-1] - entry_price) / path_distance) if len(valid_close) > 1 and path_distance > 1e-12 else None
    recovery_ratio = None
    if mae is not None and mae < 0 and current is not None:
        recovery_ratio = float((current - mae) / abs(mae))
    recent = valid_close[-min(3, len(valid_close)) :] if len(valid_close) else np.asarray([])
    recent_high = valid_high[-min(3, len(valid_high)) :] if len(valid_high) else np.asarray([])
    new_high_count = 0
    running_high = -np.inf
    for value in highs:
        if np.isfinite(value):
            if value > running_high:
                new_high_count += 1
                running_high = value
    out: dict[str, float | None] = {
        "current_return_bps": current,
        "running_mfe_bps": mfe,
        "running_mae_bps": mae,
        "bars_since_high": float(bars_since_high) if bars_since_high is not None else None,
        "path_efficiency": path_efficiency,
        "recovery_ratio": recovery_ratio,
        "new_high_rate": float(new_high_count / len(highs)) if len(highs) else None,
        "adverse_persistence": float(np.sum(valid_close < entry_price) / len(valid_close)) if len(valid_close) else None,
        "close_acceptance": float(np.sum(recent > entry_price) / len(recent)) if len(recent) else None,
        "flow_delta": _num(arrays["flow"][index]) if index < len(arrays["flow"]) else None,
        "flow_z48": _num(arrays["flow_z"][index]) if index < len(arrays["flow_z"]) else None,
        "oi_pct_6": _num(arrays["oi6"][index]) if index < len(arrays["oi6"]) else None,
        "oi_pct_24": _num(frame["oi_pct_24"].iloc[index]) if "oi_pct_24" in frame.columns else None,
        "funding_z_48": _num(frame["funding_z_48"].iloc[index]) if "funding_z_48" in frame.columns else None,
        "relative_strength_24": _relative_strength(frame, btc, index),
        "volatility_bps": None,
    }
    if len(recent_high) >= 2:
        out["volatility_bps"] = float(np.nanstd(recent_high))
    return out


def _future_label(trade: dict[str, Any], frame: pd.DataFrame, decision_bar: int) -> float | None:
    trigger = int(trade["entry_index"]) + int(decision_bar)
    deadline = int(trade["exit_index"])
    if trigger + 1 > deadline or trigger + 1 >= len(frame):
        return None
    replay = _replay_add(frame, trigger, deadline, initial_fraction=1.0)
    return float(replay["net_return_bps"]) if replay.get("valid") else None


def _feature_rows(trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> dict[int, list[dict[str, Any]]]:
    btc = frames.get("BTC")
    output: dict[int, list[dict[str, Any]]] = {bar: [] for bar in DECISION_BARS}
    for trade in trades:
        frame = frames[str(trade["symbol"])]
        end = int(trade["exit_index"])
        for bar in DECISION_BARS:
            index = int(trade["entry_index"]) + int(bar)
            if index > end or index >= len(frame):
                continue
            label = _future_label(trade, frame, bar)
            if label is None:
                continue
            output[bar].append({"trade_id": str(trade["trade_id"]), "signal_time": str(trade["signal_time"]), "symbol": str(trade["symbol"]), "decision_bar": int(bar), "features": _path_features(trade, frame, index, btc), "future_add_net_bps": float(label)})
    return output


def _matrix(rows: list[dict[str, Any]], features: Iterable[str] = FEATURES) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    features = tuple(features)
    x = np.asarray([[float(_num(row["features"].get(feature)) or np.nan) for feature in features] for row in rows], dtype=float)
    y = np.asarray([float(row["future_add_net_bps"]) for row in rows], dtype=float)
    if len(x):
        # ``np.nanmedian`` emits a noisy warning for a feature that is
        # entirely unavailable in a historical slice.  Treat that column as
        # an explicit zero-imputed context value and keep the audit clean.
        medians = np.asarray([float(np.nanmedian(x[:, col])) if np.isfinite(x[:, col]).any() else 0.0 for col in range(x.shape[1])], dtype=float)
    else:
        medians = np.zeros(len(features))
    missing = ~np.isfinite(x)
    if missing.any():
        x[missing] = np.take(medians, np.where(missing)[1])
    return x, y, medians, np.asarray(features, dtype=object)


def _fit_model(rows: list[dict[str, Any]]) -> dict[str, Any]:
    x, y, medians, features = _matrix(rows)
    if not len(rows):
        raise RuntimeError("cannot fit empty model")
    means = x.mean(axis=0)
    scales = np.where(x.std(axis=0) > 1e-12, x.std(axis=0), 1.0)
    z = (x - means) / scales
    design = np.column_stack([np.ones(len(z)), z])
    penalty = np.eye(design.shape[1]) * RIDGE_ALPHA
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return {"features": list(features), "medians": medians.tolist(), "means": means.tolist(), "scales": scales.tolist(), "beta": beta.tolist(), "ridge_alpha": RIDGE_ALPHA}


def _predict(model: dict[str, Any], rows: list[dict[str, Any]]) -> np.ndarray:
    features = tuple(model["features"])
    x = np.asarray([[float(_num(row["features"].get(feature)) or np.nan) for feature in features] for row in rows], dtype=float)
    medians = np.asarray(model["medians"], dtype=float)
    missing = ~np.isfinite(x)
    if missing.any():
        x[missing] = np.take(medians, np.where(missing)[1])
    z = (x - np.asarray(model["means"])) / np.asarray(model["scales"])
    return np.column_stack([np.ones(len(z)), z]) @ np.asarray(model["beta"])


def _oof(rows: list[dict[str, Any]]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    scores = np.full(len(rows), np.nan)
    chunks = [chunk.tolist() for chunk in np.array_split(np.arange(len(rows)), OOF_FOLDS)]
    meta: list[dict[str, Any]] = []
    for fold, validation in enumerate(chunks, start=1):
        prior = [i for chunk in chunks[: fold - 1] for i in chunk]
        if len(prior) < max(30, len(FEATURES) * 2) or not validation:
            meta.append({"fold": fold, "train_count": len(prior), "validation_count": len(validation), "scored": False})
            continue
        model = _fit_model([rows[i] for i in prior])
        scores[validation] = _predict(model, [rows[i] for i in validation])
        meta.append({"fold": fold, "train_count": len(prior), "validation_count": len(validation), "scored": True})
    return scores, meta


def _bins(scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    out = np.searchsorted(thresholds, scores, side="right")
    out[~np.isfinite(scores)] = 2
    return np.clip(out, 0, 4).astype(int)


def _rank_corr(left: np.ndarray, right: np.ndarray) -> float | None:
    mask = np.isfinite(left) & np.isfinite(right)
    if int(mask.sum()) < 4:
        return None
    a = pd.Series(left[mask]).rank(method="average").to_numpy()
    b = pd.Series(right[mask]).rank(method="average").to_numpy()
    if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _frontier_bins(rows: list[dict[str, Any]], scores: np.ndarray, thresholds: np.ndarray) -> list[dict[str, Any]]:
    buckets = _bins(scores, thresholds)
    output = []
    for bucket in range(5):
        values = np.asarray([row["future_add_net_bps"] for row, b in zip(rows, buckets) if int(b) == bucket], dtype=float)
        output.append({"quantile": bucket + 1, "count": int(len(values)), "coverage": float(len(values) / len(rows)) if len(rows) else 0.0, "avg_future_add_net_bps": float(values.mean()) if len(values) else None, "median_future_add_net_bps": float(np.median(values)) if len(values) else None, "loss_rate": float(np.mean(values < 0)) if len(values) else None, "sum_future_add_net_bps": float(values.sum()) if len(values) else 0.0})
    return output


def _piece(entry_price: float, exit_price: float, size: float, entry_index: int, exit_index: int, reason: str, label: str) -> dict[str, Any]:
    gross = (float(exit_price) / float(entry_price) - 1.0) * 10000.0
    net = gross - 10.0
    return {"size": float(size), "gross_bps": float(gross), "net_bps": float(net), "contribution_bps": float(size) * float(net), "entry_index": int(entry_index), "exit_index": int(exit_index), "exit_reason": str(reason), "label": str(label)}


def _simulate_policy(trade: dict[str, Any], frame: pd.DataFrame, score_by_bar: dict[int, int | None], policy: str, decision_bars: tuple[int, ...]) -> dict[str, Any]:
    """Replay parent-immutable add pieces with causal next-open adjustments."""
    arrays = _context_arrays(frame)
    opens, highs, lows, closes = arrays["open"], arrays["high"], arrays["low"], arrays["close"]
    start = int(trade["entry_index"]) + 1
    deadline = min(int(trade["exit_index"]), len(frame) - 1)
    if start > deadline or _float(opens[start]) is None:
        return {"valid": False}
    permanent = 0.50 if policy.startswith("reserve") else 0.0
    initial_tactical = 0.75 if policy.startswith("reserve") else 1.25
    pieces: list[dict[str, Any]] = []
    active: list[dict[str, Any]] = []
    events: dict[int, tuple[float, int, int | None]] = {}
    weak_streak = 0
    current_target = initial_tactical
    for bar in decision_bars:
        q = score_by_bar.get(int(bar))
        if q is None:
            continue
        if int(q) <= 2:
            weak_streak += 1
            if policy.startswith("reserve"):
                target = 0.25 if weak_streak == 1 else 0.0
            else:
                target = 0.50 if weak_streak == 1 else 0.25 if weak_streak == 2 else 0.0
            current_target = target
        elif int(q) >= 4:
            weak_streak = 0
            current_target = initial_tactical
        # Q3 deliberately holds the current allocation.
        execution = int(trade["entry_index"]) + int(bar) + 1
        if execution < deadline and execution > start:
            events[execution] = (float(current_target), int(bar), q)

    first_open = float(opens[start])
    stop_first = first_open * (1.0 - ADDON_STOP_BPS / 10000.0)
    # The initial tactical tranche is separate from the permanent reserve.
    # Keeping this label explicit is what makes a reserve policy unable to
    # trim its permanent 0.50x leg by accident.
    active.append({"size": initial_tactical, "entry_price": first_open, "entry_index": start, "label": "tactical", "stop": stop_first})
    if permanent:
        # Permanent exposure is represented separately and can never be
        # reduced by tactical events.
        active.insert(0, {"size": permanent, "entry_price": first_open, "entry_index": start, "label": "permanent", "stop": first_open * (1.0 - ADDON_STOP_BPS / 10000.0)})
    exposure_sum = 0.0
    peak_exposure = 0.0
    turnover = 0.0
    lifecycle: list[dict[str, Any]] = [{"type": "initial_add", "bar": 0, "size": INITIAL_ADD, "execution_index": start}]
    for index in range(start, deadline + 1):
        low = _float(lows[index])
        bar_open = _float(opens[index])
        close = _float(closes[index])
        if low is not None:
            for item in list(active):
                if item.get("stop") is not None and low <= float(item["stop"]):
                    stop_price = bar_open if bar_open is not None and bar_open <= float(item["stop"]) else float(item["stop"])
                    pieces.append(_piece(item["entry_price"], stop_price, item["size"], item["entry_index"], index, "TACTICAL_HARD_STOP", item["label"]))
                    active.remove(item)
                    lifecycle.append({"type": "hard_stop", "bar": int(index - int(trade["entry_index"])), "size": float(item["size"]), "execution_index": index})
        if index in events and bar_open is not None:
            target, trigger_bar, q = events[index]
            current_tactical = float(sum(item["size"] for item in active if item["label"] == "tactical"))
            delta = target - current_tactical
            if delta < -1e-9:
                remaining = -delta
                # Reduce newest tactical pieces first; permanent is inviolate.
                for item in sorted([x for x in active if x["label"] == "tactical"], key=lambda x: x["entry_index"], reverse=True):
                    amount = min(float(item["size"]), remaining)
                    if amount > 0:
                        pieces.append(_piece(item["entry_price"], bar_open, amount, item["entry_index"], index, "TACTICAL_TRIM", item["label"]))
                        item["size"] -= amount
                        remaining -= amount
                        turnover += amount
                        if item["size"] <= 1e-10:
                            active.remove(item)
                    if remaining <= 1e-10:
                        break
            elif delta > 1e-9:
                add_price = bar_open
                active.append({"size": float(delta), "entry_price": add_price, "entry_index": index, "label": "tactical", "stop": add_price * (1.0 - ADDON_STOP_BPS / 10000.0)})
                turnover += delta
            lifecycle.append({"type": "allocation", "trigger_bar": int(trigger_bar), "quantile": q, "target_tactical": float(target), "execution_index": int(index), "delta": float(delta)})
        exposure = float(sum(item["size"] for item in active))
        exposure_sum += exposure
        peak_exposure = max(peak_exposure, exposure)
        if index >= deadline and close is not None:
            for item in list(active):
                pieces.append(_piece(item["entry_price"], close, item["size"], item["entry_index"], index, "PARENT_EXIT", item["label"]))
                active.remove(item)
    if not pieces:
        return {"valid": False}
    contribution = float(sum(item["contribution_bps"] for item in pieces))
    stress = float(sum(item["size"] * (item["net_bps"] - EXTRA_STRESS_BPS) for item in pieces))
    return {"valid": True, "contribution_bps": contribution, "stress_contribution_bps": stress, "pieces": pieces, "lifecycle": lifecycle, "avg_exposure": exposure_sum / max(1, deadline - start + 1), "peak_exposure": peak_exposure, "turnover": turnover, "final_tactical": float(sum(item["size"] for item in active if item["label"] == "tactical"))}


def _policy_rows(trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame], score_maps: dict[int, dict[str, int | None]], policy: str, bars: tuple[int, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for trade in trades:
        score_by_bar = {bar: score_maps.get(bar, {}).get(str(trade["trade_id"])) for bar in bars}
        replay = _simulate_policy(trade, frames[str(trade["symbol"])], score_by_bar, policy, bars)
        contribution = float(replay.get("contribution_bps", 0.0) or 0.0)
        stress = float(replay.get("stress_contribution_bps", 0.0) or 0.0)
        rows.append({"experiment": f"{policy}_bars{'_'.join(map(str, bars))}", "trade_id": str(trade["trade_id"]), "trade_number": int(trade["trade_number"]), "symbol": str(trade["symbol"]), "signal_time": str(trade["signal_time"]), "entry_time": str(trade["entry_time"]), "parent_net_return_bps": float(trade["net_return_bps"]), "combined_net_bps": float(trade["net_return_bps"] + contribution), "stress_combined_net_bps": float(trade["net_return_bps"] + stress), "addon_contribution_bps": contribution, "addon_triggered": bool(replay.get("valid")), "avg_add_exposure": float(replay.get("avg_exposure", 0.0) or 0.0), "peak_add_exposure": float(replay.get("peak_exposure", 0.0) or 0.0), "add_turnover": float(replay.get("turnover", 0.0) or 0.0), "lifecycle_json": json.dumps(replay.get("lifecycle", []), ensure_ascii=False, default=str), "pieces_json": json.dumps(replay.get("pieces", []), ensure_ascii=False, default=str), "future_mfe_used": False})
    return rows


def _cvar(values: list[float], tail: float = 0.05) -> float | None:
    if not values:
        return None
    ordered = np.sort(np.asarray(values, dtype=float))
    count = max(1, int(math.ceil(len(ordered) * tail)))
    return float(ordered[:count].mean())


def _metrics(rows: list[dict[str, Any]], base_rows: list[dict[str, Any]], *, name: str, core_dd: float, core_lock_dd: float) -> dict[str, Any]:
    periods = _periods(rows)
    full = _summary_field(periods["full"], "combined_net_bps")
    train = _summary_field(periods["train"], "combined_net_bps")
    tune = _summary_field(periods["tune"], "combined_net_bps")
    tt = _summary_field(list(periods["train"]) + list(periods["tune"]), "combined_net_bps")
    lock = _summary_field(periods["lockbox"], "combined_net_bps")
    stress = _summary_field(periods["full"], "stress_combined_net_bps")
    add = [float(row["addon_contribution_bps"]) for row in periods["full"]]
    dd = float(full["max_drawdown_bps"])
    lock_dd = float(lock["max_drawdown_bps"])
    exposures = [float(row.get("avg_add_exposure", INITIAL_ADD)) for row in periods["full"]]
    peaks = [float(row.get("peak_add_exposure", INITIAL_ADD)) for row in periods["full"]]
    turnovers = [float(row.get("add_turnover", 0.0)) for row in periods["full"]]
    return {"variant": name, "full": full, "train": train, "tune": tune, "train_tune": tt, "lockbox": lock, "stress": stress, "max_drawdown_bps": dd, "lockbox_max_drawdown_bps": lock_dd, "cvar5_combined_bps": _cvar([float(row["combined_net_bps"]) for row in periods["full"]]), "worst_5_sum_bps": float(sum(sorted([float(row["combined_net_bps"]) for row in periods["full"]])[:5])), "risk_normalized_to_core_dd": float(full["net_return_bps"] * core_dd / dd) if dd > 0 else None, "lockbox_risk_normalized_to_core_dd": float(lock["net_return_bps"] * core_lock_dd / lock_dd) if lock_dd > 0 else None, "train_tune_risk_normalized_to_core_dd": float(tt["net_return_bps"] * core_dd / float(tt["max_drawdown_bps"])) if float(tt["max_drawdown_bps"]) > 0 else None, "incremental_vs_base_bps": float(full["net_return_bps"] - _summary_field(base_rows, "combined_net_bps")["net_return_bps"]), "lockbox_incremental_vs_base_bps": float(lock["net_return_bps"] - _summary_field(_periods(base_rows)["lockbox"], "combined_net_bps")["net_return_bps"]), "addon_contribution_bps": float(sum(add)), "addon_positive_trades": int(sum(value > 0 for value in add)), "addon_negative_trades": int(sum(value < 0 for value in add)), "avg_add_exposure": float(np.mean(exposures)) if exposures else None, "peak_add_exposure": float(max(peaks)) if peaks else None, "turnover": float(sum(turnovers)), "walk_forward": _walk_forward(periods["full"]), "monte_carlo": _monte_carlo([float(row["combined_net_bps"]) for row in periods["full"]]), "stress_positive": bool(stress["net_return_bps"] > 0), "future_outcome_used_in_rule": False}


def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not V5_REPORT.exists() or not V5_LEDGER.exists():
        raise FileNotFoundError("V5 artifacts are required before V10")
    v5_report = json.loads(V5_REPORT.read_text(encoding="utf-8"))
    if v5_report.get("side_scope") != "LONG_ONLY":
        raise RuntimeError("V5 source is not LONG_ONLY")
    ledger = pd.read_csv(V5_LEDGER)
    if _sha256(V5_LEDGER) != v5_report.get("ledger", {}).get("sha256"):
        raise RuntimeError("V5 ledger hash mismatch")
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES:
        raise RuntimeError(f"expected {CORE_EXPECTED_TRADES} trades, got {len(trades)}")
    parent_net = float(sum(float(t["net_return_bps"]) for t in trades))
    if abs(parent_net - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError("frozen parent changed")
    base_experiment = "bar0_add125x_base"
    base = ledger[ledger["experiment"].astype(str) == base_experiment].copy()
    if len(base) != len(trades):
        raise RuntimeError(f"expected {len(trades)} base rows, got {len(base)}")
    base_rows = base.to_dict(orient="records")
    base_rows.sort(key=lambda row: _ts(row["signal_time"]))
    for row in base_rows:
        for key in ("combined_net_bps", "stress_combined_net_bps", "parent_net_return_bps", "addon_contribution_bps"):
            row[key] = float(_num(row.get(key)) or 0.0)
    core_periods = _periods(trades)
    core_dd = float(_summary_field(trades, "net_return_bps")["max_drawdown_bps"])
    core_lock_dd = float(_summary_field(core_periods["lockbox"], "net_return_bps")["max_drawdown_bps"])
    frontier_rows = _feature_rows(trades, frames)
    buckets = _period_bucket(trades)
    frontier: dict[str, Any] = {}
    score_maps: dict[int, dict[str, int | None]] = {}
    models: dict[str, Any] = {}
    for bar in DECISION_BARS:
        rows = sorted(frontier_rows[bar], key=lambda row: _ts(row["signal_time"]))
        train_rows = [row for row in rows if buckets.get(str(row["trade_id"])) == "train"]
        tune_rows = [row for row in rows if buckets.get(str(row["trade_id"])) == "tune"]
        lock_rows = [row for row in rows if buckets.get(str(row["trade_id"])) == "lockbox"]
        if len(train_rows) < 30:
            frontier[str(bar)] = {"available": False, "reason": "insufficient causal rows", "row_count": len(rows)}
            score_maps[bar] = {}
            continue
        model = _fit_model(train_rows)
        oof_scores, oof_meta = _oof(train_rows)
        finite = oof_scores[np.isfinite(oof_scores)]
        if len(finite) < 20:
            finite = _predict(model, train_rows)
        thresholds = np.quantile(finite, [0.20, 0.40, 0.60, 0.80])
        train_pred = oof_scores if np.isfinite(oof_scores).sum() else _predict(model, train_rows)
        tune_pred = _predict(model, tune_rows) if tune_rows else np.asarray([])
        lock_pred = _predict(model, lock_rows) if lock_rows else np.asarray([])
        score_maps[bar] = {}
        for row, score in zip(train_rows, train_pred):
            score_maps[bar][str(row["trade_id"])] = int(_bins(np.asarray([score]), thresholds)[0]) + 1 if np.isfinite(score) else 3
        for row, score in zip(tune_rows, tune_pred):
            score_maps[bar][str(row["trade_id"])] = int(_bins(np.asarray([score]), thresholds)[0]) + 1 if np.isfinite(score) else 3
        for row, score in zip(lock_rows, lock_pred):
            score_maps[bar][str(row["trade_id"])] = int(_bins(np.asarray([score]), thresholds)[0]) + 1 if np.isfinite(score) else 3
        frontier[str(bar)] = {"available": True, "row_count": len(rows), "train_count": len(train_rows), "tune_count": len(tune_rows), "lockbox_count": len(lock_rows), "label": "future add net bps from next open after decision to parent exit", "features": list(FEATURES), "model": model, "thresholds": thresholds.tolist(), "oof": oof_meta, "train": {"rank_corr": _rank_corr(np.asarray(train_pred), np.asarray([r["future_add_net_bps"] for r in train_rows])), "bins": _frontier_bins(train_rows, np.asarray(train_pred), thresholds)}, "tune": {"rank_corr": _rank_corr(tune_pred, np.asarray([r["future_add_net_bps"] for r in tune_rows])) if tune_rows else None, "bins": _frontier_bins(tune_rows, tune_pred, thresholds) if tune_rows else []}, "lockbox": {"rank_corr": _rank_corr(lock_pred, np.asarray([r["future_add_net_bps"] for r in lock_rows])) if lock_rows else None, "bins": _frontier_bins(lock_rows, lock_pred, thresholds) if lock_rows else []}}
        models[str(bar)] = {"model": model, "thresholds": thresholds.tolist()}
    policy_metrics: list[dict[str, Any]] = []
    policy_rows_map: dict[str, list[dict[str, Any]]] = {}
    for family in ("reserve_topup", "full_trim_readd"):
        for bars in POLICY_BARS:
            rows = _policy_rows(trades, frames, score_maps, family, bars)
            name = f"{family}_bars{'_'.join(map(str, bars))}"
            policy_rows_map[name] = rows
            policy_metrics.append(_metrics(rows, base_rows, name=name, core_dd=core_dd, core_lock_dd=core_lock_dd))
    base_metric = _metrics(base_rows, base_rows, name=base_experiment, core_dd=core_dd, core_lock_dd=core_lock_dd)
    eligible = [item for item in policy_metrics if float(item["train_tune"]["net_return_bps"]) >= 0.95 * float(base_metric["train_tune"]["net_return_bps"])]
    selected = max(eligible, key=lambda item: float(item["train_tune_risk_normalized_to_core_dd"] or -1e99)) if eligible else None
    report: dict[str, Any] = {"schema_version": VERSION, "report": "LONG_69K_REVERSIBLE_TACTICAL_ADD_V10", "research_only": True, "side_scope": "LONG_ONLY", "strategy_candidate_generation": False, "shadow_bundle_generated": False, "live_promotion": False, "source": {"v5_report": str(V5_REPORT.relative_to(ROOT)).replace("\\", "/"), "v5_ledger_sha256": _sha256(V5_LEDGER), "v5_report_hash": v5_report.get("report_hash")}, "core_reference": {"trades": len(trades), "net_return_bps": parent_net, "status": "FROZEN_UNCHANGED", "max_drawdown_bps": core_dd}, "causal_contract": {"decision": "closed candle through entry+bar", "fill": "next candle open", "parent_immutable": True, "hard_stop_bps": ADDON_STOP_BPS, "future_outcome_used_in_rule": False, "label": "add unit net return from next open after decision through parent exit", "decision_bars": list(DECISION_BARS)}, "information_frontier": frontier, "base_uniform": base_metric, "policies": {"summary": [{key: item[key] for key in ("variant", "full", "train_tune", "lockbox", "stress", "max_drawdown_bps", "lockbox_max_drawdown_bps", "risk_normalized_to_core_dd", "lockbox_risk_normalized_to_core_dd", "train_tune_risk_normalized_to_core_dd", "incremental_vs_base_bps", "lockbox_incremental_vs_base_bps", "cvar5_combined_bps", "worst_5_sum_bps", "avg_add_exposure", "peak_add_exposure", "turnover")} for item in policy_metrics], "details": policy_metrics}, "selection": {"method": "train_plus_tune risk-normalized with 95pct baseline net floor", "selected_variant": selected["variant"] if selected else base_experiment, "lockbox_used_for_selection": False, "lockbox_untouched": True}, "objective": {"risk_budget_reference_dd_bps": 3508.7, "compare": ["total PnL", "Max DD", "CVaR5", "worst cluster", "average/peak exposure", "turnover/fees", "lockbox", "walk_forward", "Monte Carlo"], "releveraging": "not applied in V10; a later replay must model wallet/margin nonlinearity"}, "diagnostics": diagnostics, "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "Reversible allocation is an exploratory overlay. It must survive independent wallet/margin replay, lockbox and operational parity before any observation bundle."}, "ledger": {"one_row_per_trade_per_policy": True}}
    ledger_rows = []
    for name, rows in policy_rows_map.items():
        ledger_rows.extend(rows)
    report["ledger"]["row_count"] = len(ledger_rows)
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, ledger_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    args = parser.parse_args()
    report, rows = run()
    save = Path(args.save).resolve()
    ledger = Path(args.ledger).resolve()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ledger, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["ledger"].update({"path": str(ledger.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ledger)})
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    selected = report["selection"]["selected_variant"]
    selected_detail = next((x for x in report["policies"]["details"] if x["variant"] == selected), report["base_uniform"])
    print(json.dumps({"side_scope": report["side_scope"], "selected_variant": selected, "selected_full_net_bps": selected_detail["full"]["net_return_bps"], "selected_lockbox_net_bps": selected_detail["lockbox"]["net_return_bps"], "selected_max_dd_bps": selected_detail["max_drawdown_bps"], "frontier_bars": list(report["information_frontier"]), "policy_count": len(report["policies"]["details"]), "report": str(save), "ledger": str(ledger)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
