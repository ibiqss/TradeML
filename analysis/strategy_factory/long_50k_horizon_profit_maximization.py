# -*- coding: utf-8 -*-
"""Causal holding-horizon research for the frozen 50k LONG family.

The report deliberately separates two questions that are easy to conflate:

* paired path diagnostics: what the already accepted frozen trades would
  have returned at neighbouring fixed horizons; and
* canonical scheduling: what a horizon/checkpoint policy returns after
  actual hard-stop exits, per-symbol overlap and the global rolling-loss
  pause are replayed chronologically.

This module is research-only.  It does not create a candidate, shadow bundle,
strategy registry entry or live configuration.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import COMBO_DEFAULT  # noqa: E402
from analysis.strategy_factory.long_50k_continuation_grid import _arrays  # noqa: E402
from analysis.strategy_factory.long_50k_lifecycle_addon_research import (  # noqa: E402
    LOSS_OVERLAY,
    STOP_BPS,
    _build_trade_rows,
)
from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import (  # noqa: E402
    SOURCE_REPORT,
    _choice_masks,
    _load_frames,
)
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS, _feature_arrays  # noqa: E402


VERSION = "long_50k_horizon_profit_maximization_v1"
DEFAULT_SAVE = ROOT / "analysis/reports/long_50k_horizon_profit_maximization_730d_20260829.json"
DEFAULT_CSV = ROOT / "analysis/reports/long_50k_horizon_profit_maximization_grid_730d_20260829.csv"
HORIZONS = (48, 60, 72, 84, 96, 120, 144)
ROUND_TRIP_COST_BPS = 20.0
STRESS_BPS = 30.0
LATENCY_BARS = 4


@dataclass(frozen=True)
class Policy:
    name: str
    kind: str
    horizon: int = 48
    checkpoint: int | None = None
    close_floor_bps: float | None = None
    max_bars_since_high: int | None = None
    momentum6_floor_bps: float | None = None
    second_checkpoint: int | None = None
    second_horizon: int | None = None


def _utc(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _summary(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    items = list(rows)
    values = np.asarray([float(row.get("net_return_bps", 0.0)) for row in items], dtype=float)
    values = values[np.isfinite(values)]
    winners = values[values > 0.0]
    losers = values[values < 0.0]
    equity = np.cumsum(values)
    running_peak = np.maximum.accumulate(np.r_[0.0, equity])
    drawdown = float(np.max(running_peak[1:] - equity)) if len(values) else 0.0
    return {
        "trade_count": int(len(values)),
        "positive_trades": int(len(winners)),
        "negative_trades": int(len(losers)),
        "win_rate_pct": float(100.0 * len(winners) / len(values)) if len(values) else None,
        "net_return_bps": float(values.sum()) if len(values) else 0.0,
        "winner_bps": float(winners.sum()) if len(winners) else 0.0,
        "loser_bps": float(losers.sum()) if len(losers) else 0.0,
        "loss_bps_abs": float(-losers.sum()) if len(losers) else 0.0,
        "profit_factor": float(winners.sum() / abs(losers.sum())) if len(losers) and losers.sum() else None,
        "max_drawdown_bps": drawdown,
        "average_trade_bps": float(values.mean()) if len(values) else None,
        "median_trade_bps": float(np.median(values)) if len(values) else None,
        "worst_trade_bps": float(values.min()) if len(values) else None,
        "hard_stop_count": int(sum(str(row.get("exit_reason")) == "HARD_STOP" for row in items)),
        "holding_bars_sum": int(sum(int(row.get("bars_held", 0)) for row in items)),
        "scheduled_horizon_counts": {
            str(horizon): int(sum(int(row.get("scheduled_horizon_bars", 0)) == horizon for row in items))
            for horizon in HORIZONS
            if any(int(row.get("scheduled_horizon_bars", 0)) == horizon for row in items)
        },
    }


def _slice(
    rows: Iterable[dict[str, Any]],
    start: pd.Timestamp | None,
    end: pd.Timestamp | None,
) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if (start is None or _utc(row["signal_time"]) >= start)
        and (end is None or _utc(row["signal_time"]) < end)
    ]


def _split_bounds(reference: list[dict[str, Any]]) -> dict[str, tuple[pd.Timestamp | None, pd.Timestamp | None]]:
    ordered = sorted(reference, key=lambda row: (_utc(row["signal_time"]), str(row["symbol"])))
    first = int(len(ordered) * 0.60)
    second = int(len(ordered) * 0.80)
    tune_start = _utc(ordered[first]["signal_time"])
    lockbox_start = _utc(ordered[second]["signal_time"])
    return {
        "train": (None, tune_start),
        "tune": (tune_start, lockbox_start),
        "lockbox": (lockbox_start, None),
    }


def _is_contiguous(index: pd.DatetimeIndex, start: int, end: int) -> bool:
    if start < 0 or end >= len(index) or end < start:
        return False
    if end == start:
        return True
    values = index[start : end + 1]
    return bool((values[1:] - values[:-1] == pd.Timedelta(hours=1)).all())


def _market_arrays(frame: pd.DataFrame) -> dict[str, Any]:
    cached = frame.attrs.get("_horizon_profit_market_arrays")
    if isinstance(cached, dict) and "open" in cached:
        return cached
    cached = {
        "index": frame.index,
        "open": pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float),
        "high": pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float),
        "low": pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float),
        "close": pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float),
    }
    frame.attrs["_horizon_profit_market_arrays"] = cached
    return cached


def _fixed_trade(
    frame: pd.DataFrame,
    signal_index: int,
    horizon: int,
    *,
    symbol: str,
    stress_bps: float,
) -> dict[str, Any] | None:
    entry_index = int(signal_index) + 1 + LATENCY_BARS
    deadline = entry_index + int(horizon) - 1
    if entry_index >= len(frame) or deadline >= len(frame):
        return None
    if not _is_contiguous(frame.index, entry_index, deadline):
        return None
    market = _market_arrays(frame)
    opens = market["open"]
    lows = market["low"]
    closes = market["close"]
    entry = float(opens[entry_index])
    if not math.isfinite(entry) or entry <= 0.0:
        return None
    stop_price = entry * (1.0 - STOP_BPS / 10000.0)
    exit_index = deadline
    exit_price = float(closes[deadline])
    exit_reason = "MAX_TIME"
    for current in range(entry_index, deadline + 1):
        if math.isfinite(float(lows[current])) and float(lows[current]) <= stop_price:
            bar_open = float(opens[current])
            exit_index = current
            exit_price = bar_open if bar_open <= stop_price else stop_price
            exit_reason = "HARD_STOP"
            break
    if not math.isfinite(exit_price):
        return None
    gross = (exit_price / entry - 1.0) * 10000.0
    net = gross - ROUND_TRIP_COST_BPS - float(stress_bps)
    return {
        "symbol": symbol,
        "signal_index": int(signal_index),
        "signal_time": pd.Timestamp(frame.index[int(signal_index)]).isoformat(),
        "entry_index": int(entry_index),
        "entry_time": pd.Timestamp(frame.index[entry_index]).isoformat(),
        "exit_index": int(exit_index),
        "exit_time": pd.Timestamp(frame.index[exit_index]).isoformat(),
        "scheduled_horizon_bars": int(horizon),
        "bars_held": int(exit_index - entry_index + 1),
        "entry_price": float(entry),
        "exit_price": float(exit_price),
        "gross_return_bps": float(gross),
        "net_return_bps": float(net),
        "fees_slippage_bps": ROUND_TRIP_COST_BPS,
        "stress_bps": float(stress_bps),
        "hard_stop_bps": STOP_BPS,
        "exit_reason": exit_reason,
    }


def _checkpoint_context(
    frame: pd.DataFrame,
    feature_arrays: dict[str, np.ndarray],
    signal_index: int,
    checkpoint: int,
) -> dict[str, float] | None:
    entry_index = int(signal_index) + 1 + LATENCY_BARS
    current = entry_index + int(checkpoint) - 1
    if entry_index >= len(frame) or current >= len(frame):
        return None
    if not _is_contiguous(frame.index, entry_index, current):
        return None
    market = _market_arrays(frame)
    opens = market["open"]
    highs = market["high"]
    lows = market["low"]
    closes = market["close"]
    entry = float(opens[entry_index])
    close = float(closes[current])
    if not math.isfinite(entry) or entry <= 0.0 or not math.isfinite(close):
        return None
    favorable = (highs[entry_index : current + 1] / entry - 1.0) * 10000.0
    adverse = (lows[entry_index : current + 1] / entry - 1.0) * 10000.0
    if not np.isfinite(favorable).any() or not np.isfinite(adverse).any():
        return None
    running = np.maximum.accumulate(np.where(np.isfinite(favorable), favorable, -np.inf))
    new_high = np.r_[True, np.diff(running) > 1e-12]
    latest = int(np.flatnonzero(new_high)[-1]) if np.any(new_high) else 0

    def at(key: str) -> float:
        values = feature_arrays.get(key)
        if values is None or current >= len(values):
            return math.nan
        value = float(values[current])
        return value if math.isfinite(value) else math.nan

    return {
        "close_ret_bps": float((close / entry - 1.0) * 10000.0),
        "mfe_bps": float(np.nanmax(favorable)),
        "mae_bps": float(np.nanmin(adverse)),
        "bars_since_high": float(len(favorable) - 1 - latest),
        "new_high_count": float(np.count_nonzero(new_high)),
        "momentum6_bps": float((close / closes[current - 6] - 1.0) * 10000.0) if current - 6 >= entry_index and closes[current - 6] > 0 else math.nan,
        "oi6": at("oi6"),
        "oi24": at("oi24"),
        "flow": at("flow"),
        "flow_z": at("flow_z"),
        "funding_z": at("funding_z"),
        "shock": at("shock"),
        "slope": at("slope"),
    }


def _passes(context: dict[str, float] | None, policy: Policy) -> bool:
    if context is None:
        return False
    checks: list[bool] = []
    if policy.close_floor_bps is not None:
        checks.append(math.isfinite(context["close_ret_bps"]) and context["close_ret_bps"] >= policy.close_floor_bps)
    if policy.max_bars_since_high is not None:
        checks.append(math.isfinite(context["bars_since_high"]) and context["bars_since_high"] <= policy.max_bars_since_high)
    if policy.momentum6_floor_bps is not None:
        checks.append(math.isfinite(context["momentum6_bps"]) and context["momentum6_bps"] >= policy.momentum6_floor_bps)
    return bool(checks and all(checks))


def _current_guarded_horizon(symbol: str, context: dict[str, float] | None) -> int:
    if context is None:
        return 48
    if symbol == "SOL":
        if (
            math.isfinite(context["oi6"])
            and context["oi6"] >= 0.0010801461861917883
            and math.isfinite(context["shock"])
            and context["shock"] >= 0.7290683712425301
            and context["close_ret_bps"] >= -100.0
        ):
            return 96
    elif symbol == "BTC":
        if math.isfinite(context["shock"]) and context["shock"] >= 0.912894314738893:
            return 96
    return 48


def _policy_horizon(
    policy: Policy,
    symbol: str,
    frame: pd.DataFrame,
    feature_arrays: dict[str, np.ndarray],
    signal_index: int,
) -> int:
    if policy.kind == "fixed":
        return int(policy.horizon)
    context48 = _checkpoint_context(frame, feature_arrays, signal_index, 48)
    if policy.kind == "current_guarded":
        return _current_guarded_horizon(symbol, context48)
    if policy.kind == "current_guarded_target":
        return int(policy.horizon) if _current_guarded_horizon(symbol, context48) > 48 else 48
    if policy.kind == "current_runner":
        if _current_guarded_horizon(symbol, context48) <= 48:
            return 48
        context96 = _checkpoint_context(frame, feature_arrays, signal_index, int(policy.checkpoint or 96))
        return int(policy.horizon) if _passes(context96, policy) else 96
    if policy.kind == "checkpoint":
        return int(policy.horizon) if _passes(context48, policy) else 48
    if policy.kind == "two_stage":
        if not _passes(context48, policy):
            return 48
        context72 = _checkpoint_context(frame, feature_arrays, signal_index, int(policy.second_checkpoint or 72))
        if _passes(context72, policy):
            return int(policy.second_horizon or policy.horizon)
        return int(policy.second_checkpoint or 72)
    raise ValueError(f"unknown policy kind: {policy.kind}")


def _build_replay_cache(
    frames: dict[str, pd.DataFrame],
    masks: dict[str, np.ndarray],
    features: dict[str, dict[str, np.ndarray]],
) -> tuple[
    list[tuple[pd.Timestamp, str, int]],
    dict[tuple[str, int, int], dict[str, Any]],
    dict[tuple[str, int, int], dict[str, float] | None],
]:
    events: list[tuple[pd.Timestamp, str, int]] = []
    trades: dict[tuple[str, int, int], dict[str, Any]] = {}
    contexts: dict[tuple[str, int, int], dict[str, float] | None] = {}
    for symbol in SYMBOLS:
        frame = frames[symbol]
        for raw in np.flatnonzero(masks[symbol]):
            signal_index = int(raw)
            events.append((_utc(frame.index[signal_index]), symbol, signal_index))
            contexts[(symbol, signal_index, 48)] = _checkpoint_context(frame, features[symbol], signal_index, 48)
            contexts[(symbol, signal_index, 72)] = _checkpoint_context(frame, features[symbol], signal_index, 72)
            contexts[(symbol, signal_index, 96)] = _checkpoint_context(frame, features[symbol], signal_index, 96)
            for horizon in HORIZONS:
                row = _fixed_trade(frame, signal_index, horizon, symbol=symbol, stress_bps=0.0)
                if row is not None:
                    trades[(symbol, signal_index, horizon)] = row
    events.sort(key=lambda item: (item[0], item[1], item[2]))
    return events, trades, contexts


def _cached_policy_horizon(
    policy: Policy,
    symbol: str,
    signal_index: int,
    contexts: dict[tuple[str, int, int], dict[str, float] | None],
) -> int:
    if policy.kind == "fixed":
        return int(policy.horizon)
    context48 = contexts.get((symbol, signal_index, 48))
    if policy.kind == "current_guarded":
        return _current_guarded_horizon(symbol, context48)
    if policy.kind == "current_guarded_target":
        return int(policy.horizon) if _current_guarded_horizon(symbol, context48) > 48 else 48
    if policy.kind == "current_runner":
        if _current_guarded_horizon(symbol, context48) <= 48:
            return 48
        context96 = contexts.get((symbol, signal_index, int(policy.checkpoint or 96)))
        return int(policy.horizon) if _passes(context96, policy) else 96
    if policy.kind == "checkpoint":
        return int(policy.horizon) if _passes(context48, policy) else 48
    if policy.kind == "two_stage":
        if not _passes(context48, policy):
            return 48
        context72 = contexts.get((symbol, signal_index, int(policy.second_checkpoint or 72)))
        if _passes(context72, policy):
            return int(policy.second_horizon or policy.horizon)
        return int(policy.second_checkpoint or 72)
    raise ValueError(f"unknown policy kind: {policy.kind}")


def _simulate(
    events: list[tuple[pd.Timestamp, str, int]],
    trade_cache: dict[tuple[str, int, int], dict[str, Any]],
    context_cache: dict[tuple[str, int, int], dict[str, float] | None],
    policy: Policy,
    *,
    stress_bps: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    open_outcomes: list[tuple[pd.Timestamp, int, float]] = []
    rolling_losses: list[tuple[pd.Timestamp, float]] = []
    pause_until = pd.Timestamp.min.tz_localize("UTC")
    busy_until: dict[str, int] = {symbol: -1 for symbol in SYMBOLS}
    accepted: list[dict[str, Any]] = []
    skipped_overlap = skipped_pause = skipped_data = 0
    pause_triggers = 0
    serial = 0

    def release(until: pd.Timestamp) -> None:
        nonlocal rolling_losses, pause_until, pause_triggers
        while open_outcomes and open_outcomes[0][0] <= until:
            exit_time, _, value = heapq.heappop(open_outcomes)
            if value >= 0.0:
                continue
            cutoff = exit_time - pd.Timedelta(hours=int(LOSS_OVERLAY.window_hours))
            rolling_losses = [(stamp, ret) for stamp, ret in rolling_losses if stamp >= cutoff]
            rolling_losses.append((exit_time, float(value)))
            if len(rolling_losses) >= int(LOSS_OVERLAY.loss_count):
                candidate = exit_time + pd.Timedelta(hours=int(LOSS_OVERLAY.cooldown_hours))
                if candidate > pause_until:
                    pause_until = candidate
                    pause_triggers += 1

    for signal_time, symbol, signal_index in events:
        release(signal_time)
        if signal_time < pause_until:
            skipped_pause += 1
            continue
        if signal_index <= busy_until[symbol]:
            skipped_overlap += 1
            continue
        horizon = _cached_policy_horizon(policy, symbol, signal_index, context_cache)
        cached = trade_cache.get((symbol, signal_index, horizon))
        row = dict(cached) if cached is not None else None
        if row is None:
            skipped_data += 1
            continue
        if stress_bps:
            row["stress_bps"] = float(stress_bps)
            row["net_return_bps"] = float(row["net_return_bps"] - float(stress_bps))
        accepted.append(row)
        busy_until[symbol] = int(row["exit_index"])
        heapq.heappush(open_outcomes, (_utc(row["exit_time"]), serial, float(row["net_return_bps"])))
        serial += 1
    accepted.sort(key=lambda row: (_utc(row["signal_time"]), str(row["symbol"])))
    diagnostics = {
        "raw_signal_count": int(len(events)),
        "accepted_trade_count": int(len(accepted)),
        "skipped_overlap": int(skipped_overlap),
        "skipped_global_pause": int(skipped_pause),
        "skipped_data_end_or_gap": int(skipped_data),
        "global_pause_trigger_count": int(pause_triggers),
        "scheduler": "exit-time-released outcomes; hard-stop can free a later symbol signal",
    }
    return accepted, diagnostics


def _bootstrap_delta(deltas: np.ndarray, *, runs: int = 2000) -> dict[str, Any]:
    values = np.asarray(deltas, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return {"count": int(len(values)), "mean_bps": None, "ci95_low_bps": None, "ci95_high_bps": None}
    rng = np.random.default_rng(20260829)
    sampled = rng.choice(values, size=(int(runs), len(values)), replace=True).mean(axis=1)
    return {
        "count": int(len(values)),
        "mean_bps": float(values.mean()),
        "median_bps": float(np.median(values)),
        "positive_count": int(np.sum(values > 0.0)),
        "positive_pct": float(100.0 * np.mean(values > 0.0)),
        "ci95_low_bps": float(np.percentile(sampled, 2.5)),
        "ci95_high_bps": float(np.percentile(sampled, 97.5)),
        "bootstrap_runs": int(runs),
    }


def _paired_paths(
    frozen_trades: list[dict[str, Any]],
    trade_cache: dict[tuple[str, int, int], dict[str, Any]],
) -> dict[str, Any]:
    by_horizon: dict[int, list[dict[str, Any]]] = {horizon: [] for horizon in HORIZONS}
    by_key: dict[int, dict[tuple[str, int], dict[str, Any]]] = {horizon: {} for horizon in HORIZONS}
    for trade in frozen_trades:
        symbol = str(trade["symbol"])
        signal_index = int(trade["signal_index"])
        for horizon in HORIZONS:
            cached = trade_cache.get((symbol, signal_index, horizon))
            row = dict(cached) if cached is not None else None
            if row is None:
                continue
            by_horizon[horizon].append(row)
            by_key[horizon][(symbol, signal_index)] = row
    baseline = by_key[48]
    result: list[dict[str, Any]] = []
    for horizon in HORIZONS:
        common = sorted(set(baseline).intersection(by_key[horizon]))
        deltas = np.asarray(
            [by_key[horizon][key]["net_return_bps"] - baseline[key]["net_return_bps"] for key in common],
            dtype=float,
        )
        result.append(
            {
                "horizon_bars": int(horizon),
                "paired_count": int(len(common)),
                "summary": _summary([by_key[horizon][key] for key in common]),
                "delta_vs_h48": _bootstrap_delta(deltas),
                "by_symbol": {
                    symbol: {
                        "count": int(sum(key[0] == symbol for key in common)),
                        "delta": _bootstrap_delta(
                            np.asarray(
                                [by_key[horizon][key]["net_return_bps"] - baseline[key]["net_return_bps"] for key in common if key[0] == symbol],
                                dtype=float,
                            )
                        ),
                    }
                    for symbol in SYMBOLS
                },
            }
        )
    return {
        "warning": "paired diagnostic on the frozen accepted set; it does not reopen signals or recompute the rolling-loss pause",
        "frozen_trade_count": int(len(frozen_trades)),
        "horizons": result,
    }


def _current_extension_attribution(
    current_rows: list[dict[str, Any]],
    trade_cache: dict[tuple[str, int, int], dict[str, Any]],
) -> dict[str, Any]:
    extended = [row for row in current_rows if int(row.get("scheduled_horizon_bars", 0)) == 96]
    deltas: list[float] = []
    records: list[dict[str, Any]] = []
    for row in extended:
        key = (str(row["symbol"]), int(row["signal_index"]))
        h48 = trade_cache.get((*key, 48))
        h96 = trade_cache.get((*key, 96))
        if h48 is None or h96 is None:
            continue
        delta = float(h96["net_return_bps"] - h48["net_return_bps"])
        deltas.append(delta)
        records.append({"symbol": key[0], "h48": h48, "h96": h96, "delta_bps": delta})
    return {
        "extended_trade_count": int(len(extended)),
        "paired_trade_count": int(len(records)),
        "h48_summary": _summary([item["h48"] for item in records]),
        "h96_summary": _summary([item["h96"] for item in records]),
        "delta": _bootstrap_delta(np.asarray(deltas, dtype=float)),
        "by_symbol": {
            symbol: {
                "count": int(sum(item["symbol"] == symbol for item in records)),
                "delta": _bootstrap_delta(np.asarray([item["delta_bps"] for item in records if item["symbol"] == symbol], dtype=float)),
            }
            for symbol in SYMBOLS
        },
    }


def _policies() -> list[Policy]:
    output = [Policy(f"fixed_h{horizon}", "fixed", horizon=horizon) for horizon in HORIZONS]
    output.append(Policy("current_guarded_h48_h96", "current_guarded"))
    for horizon in (72, 84, 120, 144):
        output.append(Policy(f"current_guarded_target_h{horizon}", "current_guarded_target", horizon=horizon, checkpoint=48))
    for horizon in (120, 144):
        output.append(Policy(f"current_runner_h96_to_h{horizon}_all", "current_runner", horizon=horizon, checkpoint=96, close_floor_bps=-100000.0))
        for close_floor in (-100.0, 0.0, 100.0, 200.0, 300.0):
            for stale in (6, 12, 18, 24, 36):
                output.append(
                    Policy(
                        f"current_runner_h96_to_h{horizon}_close{int(close_floor)}_stale{stale}",
                        "current_runner",
                        horizon=horizon,
                        checkpoint=96,
                        close_floor_bps=close_floor,
                        max_bars_since_high=stale,
                    )
                )
            for momentum in (-100.0, -50.0, 0.0, 50.0):
                output.append(
                    Policy(
                        f"current_runner_h96_to_h{horizon}_close{int(close_floor)}_mom6_{int(momentum)}",
                        "current_runner",
                        horizon=horizon,
                        checkpoint=96,
                        close_floor_bps=close_floor,
                        momentum6_floor_bps=momentum,
                    )
                )
    for horizon in (72, 84, 96, 120, 144):
        output.append(Policy(f"all_h48_to_h{horizon}", "checkpoint", horizon=horizon, checkpoint=48, close_floor_bps=-100000.0))
        for close_floor in (-100.0, 0.0, 100.0, 200.0):
            for stale in (6, 12, 18, 24):
                output.append(
                    Policy(
                        f"h48_to_h{horizon}_close{int(close_floor)}_stale{stale}",
                        "checkpoint",
                        horizon=horizon,
                        checkpoint=48,
                        close_floor_bps=close_floor,
                        max_bars_since_high=stale,
                    )
                )
            for momentum in (-100.0, -50.0, 0.0, 50.0):
                output.append(
                    Policy(
                        f"h48_to_h{horizon}_close{int(close_floor)}_mom6_{int(momentum)}",
                        "checkpoint",
                        horizon=horizon,
                        checkpoint=48,
                        close_floor_bps=close_floor,
                        momentum6_floor_bps=momentum,
                    )
                )
    # One small, predeclared two-checkpoint family.  The same health rule is
    # evaluated independently at H48 and H72; H72 data can never affect the
    # H48 decision.
    for close_floor in (-100.0, 0.0, 100.0):
        for stale in (12, 18, 24):
            output.append(
                Policy(
                    f"two_stage_h48_h72_h144_close{int(close_floor)}_stale{stale}",
                    "two_stage",
                    horizon=96,
                    checkpoint=48,
                    close_floor_bps=close_floor,
                    max_bars_since_high=stale,
                    second_checkpoint=72,
                    second_horizon=144,
                )
            )
    return output


def run(*, save_path: Path = DEFAULT_SAVE, csv_path: Path = DEFAULT_CSV) -> dict[str, Any]:
    frozen_trades, frames, frozen_diagnostics = _build_trade_rows()
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    combo = json.loads(COMBO_DEFAULT.read_text(encoding="utf-8"))
    masks = _choice_masks(frames, source)
    gate_arrays = _arrays(frames)
    for gate in combo["results"][0].get("gates", []):
        _apply(masks, gate_arrays, gate)
    features = {symbol: dict(_feature_arrays(frames[symbol])) for symbol in SYMBOLS}
    events, trade_cache, context_cache = _build_replay_cache(frames, masks, features)
    paired = _paired_paths(frozen_trades, trade_cache)

    policies = _policies()
    base_rows, base_diagnostics = _simulate(events, trade_cache, context_cache, Policy("fixed_h48", "fixed", horizon=48), stress_bps=0.0)
    current_policy = Policy("current_guarded_h48_h96", "current_guarded")
    current_rows, current_diagnostics = _simulate(events, trade_cache, context_cache, current_policy, stress_bps=0.0)
    current_stress_rows, current_stress_diagnostics = _simulate(events, trade_cache, context_cache, current_policy, stress_bps=STRESS_BPS)
    bounds = _split_bounds(base_rows)
    scope_end = min(_utc(frame.index.max()) for frame in frames.values())
    results: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for policy in policies:
        rows, diagnostics = _simulate(events, trade_cache, context_cache, policy, stress_bps=0.0)
        stress_rows, stress_diagnostics = _simulate(events, trade_cache, context_cache, policy, stress_bps=STRESS_BPS)
        splits = {name: _summary(_slice(rows, start, end)) for name, (start, end) in bounds.items()}
        base_splits = {name: _summary(_slice(base_rows, start, end)) for name, (start, end) in bounds.items()}
        current_splits = {name: _summary(_slice(current_rows, start, end)) for name, (start, end) in bounds.items()}
        result = {
            "policy": policy.__dict__,
            "full": _summary(rows),
            "recent_120d": _summary(_slice(rows, scope_end - pd.Timedelta(days=120), None)),
            "stress": _summary(stress_rows),
            "splits": {
                name: {
                    "summary": splits[name],
                    "delta_net_bps_vs_fixed_h48": float(splits[name]["net_return_bps"] - base_splits[name]["net_return_bps"]),
                    "delta_loss_bps_vs_fixed_h48": float(splits[name]["loss_bps_abs"] - base_splits[name]["loss_bps_abs"]),
                    "delta_net_bps_vs_current_guarded": float(splits[name]["net_return_bps"] - current_splits[name]["net_return_bps"]),
                    "delta_loss_bps_vs_current_guarded": float(splits[name]["loss_bps_abs"] - current_splits[name]["loss_bps_abs"]),
                }
                for name in bounds
            },
            "diagnostics": diagnostics,
            "stress_diagnostics": stress_diagnostics,
        }
        result["delta_full_net_bps_vs_fixed_h48"] = float(result["full"]["net_return_bps"] - _summary(base_rows)["net_return_bps"])
        result["delta_full_net_bps_vs_current_guarded"] = float(result["full"]["net_return_bps"] - _summary(current_rows)["net_return_bps"])
        result["delta_stress_net_bps_vs_current_guarded"] = float(result["stress"]["net_return_bps"] - _summary(current_stress_rows)["net_return_bps"])
        results.append(result)
        csv_rows.append(
            {
                "policy": policy.name,
                "kind": policy.kind,
                "horizon": policy.horizon,
                "full_trades": result["full"]["trade_count"],
                "full_net_bps": result["full"]["net_return_bps"],
                "full_pf": result["full"]["profit_factor"],
                "full_max_dd_bps": result["full"]["max_drawdown_bps"],
                "stress_net_bps": result["stress"]["net_return_bps"],
                "recent_120d_net_bps": result["recent_120d"]["net_return_bps"],
                "train_delta_bps": result["splits"]["train"]["delta_net_bps_vs_fixed_h48"],
                "tune_delta_bps": result["splits"]["tune"]["delta_net_bps_vs_fixed_h48"],
                "lockbox_delta_bps": result["splits"]["lockbox"]["delta_net_bps_vs_fixed_h48"],
                "full_delta_bps": result["delta_full_net_bps_vs_fixed_h48"],
                "train_delta_vs_current_bps": result["splits"]["train"]["delta_net_bps_vs_current_guarded"],
                "tune_delta_vs_current_bps": result["splits"]["tune"]["delta_net_bps_vs_current_guarded"],
                "lockbox_delta_vs_current_bps": result["splits"]["lockbox"]["delta_net_bps_vs_current_guarded"],
                "full_delta_vs_current_bps": result["delta_full_net_bps_vs_current_guarded"],
                "stress_delta_vs_current_bps": result["delta_stress_net_bps_vs_current_guarded"],
            }
        )

    # Selection never reads lockbox.  The actual reference is the current
    # guarded H48/H96 policy, not the deliberately weak fixed-H48 neighbour.
    # A maximization candidate must improve current on train, tune and stress.
    eligible = [
        item
        for item in results
        if item["policy"]["name"] not in {"fixed_h48", "current_guarded_h48_h96"}
        and item["splits"]["train"]["delta_net_bps_vs_current_guarded"] > 0.0
        and item["splits"]["tune"]["delta_net_bps_vs_current_guarded"] > 0.0
        and item["delta_stress_net_bps_vs_current_guarded"] > 0.0
    ]
    eligible.sort(
        key=lambda item: (
            item["splits"]["tune"]["delta_net_bps_vs_current_guarded"],
            item["splits"]["train"]["delta_net_bps_vs_current_guarded"],
            item["delta_stress_net_bps_vs_current_guarded"],
            item["full"]["profit_factor"] or 0.0,
        ),
        reverse=True,
    )
    selected = eligible[0] if eligible else None
    selected_lockbox_pass = bool(selected and selected["splits"]["lockbox"]["delta_net_bps_vs_current_guarded"] > 0.0)
    status = "LOCKBOX_PASS_RESEARCH_ONLY" if selected_lockbox_pass else "RESEARCH_MORE"
    report = {
        "schema_version": VERSION,
        "report": "LONG_50K_HORIZON_PROFIT_MAXIMIZATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "source": {
            "signal_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"),
            "combo_report": str(COMBO_DEFAULT.relative_to(ROOT)).replace("\\", "/"),
            "frozen_lifecycle_report": "analysis/reports/long_50k_lifecycle_addon_research_730d_20260829.json",
        },
        "contract": {
            "timeframe": "1h",
            "signal_candle": "closed",
            "entry": "signal N, four full bars pass, N+5 open",
            "hard_stop_bps": STOP_BPS,
            "hard_stop_gap_fill": "adverse open when open gaps through stop, otherwise stop price",
            "cost_bps": ROUND_TRIP_COST_BPS,
            "stress_extra_bps": STRESS_BPS,
            "per_symbol_overlap": "actual exit releases the next signal",
            "global_loss_overlay": LOSS_OVERLAY.__dict__,
            "checkpoint_features": "closed checkpoint candle only; extension affects subsequent bars",
        },
        "frozen_reference": {
            "summary": _summary(frozen_trades),
            "diagnostics": frozen_diagnostics,
        },
        "canonical_fixed_h48": {
            "summary": _summary(base_rows),
            "diagnostics": base_diagnostics,
            "split_bounds": {name: [str(start) if start is not None else None, str(end) if end is not None else None] for name, (start, end) in bounds.items()},
        },
        "canonical_current_guarded": {
            "summary": _summary(current_rows),
            "stress": _summary(current_stress_rows),
            "diagnostics": current_diagnostics,
            "stress_diagnostics": current_stress_diagnostics,
            "extension_attribution": _current_extension_attribution(current_rows, trade_cache),
        },
        "paired_frozen_path_diagnostic": paired,
        "policy_count": int(len(results)),
        "selection_contract": "must beat current guarded H48/H96 on train, tune and stress; rank without lockbox; then report untouched lockbox",
        "pre_lockbox_selected": selected,
        "pre_lockbox_selected_lockbox_pass": selected_lockbox_pass,
        "status": status,
        "top_pre_lockbox_ranked": eligible[:20],
        "fixed_horizon_results": [item for item in results if item["policy"]["kind"] == "fixed"],
        "current_guarded_result": next(item for item in results if item["policy"]["kind"] == "current_guarded"),
        "interpretation": "A higher full-sample net is not accepted unless the pre-lockbox selected policy also improves the untouched lockbox. Paired-path MFE/horizon observations are descriptive and never used as live exit labels.",
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(csv_rows).sort_values(["tune_delta_vs_current_bps", "train_delta_vs_current_bps"], ascending=False).to_csv(csv_path, index=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_SAVE))
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    args = parser.parse_args()
    report = run(save_path=Path(args.save), csv_path=Path(args.csv))
    print("FROZEN", report["frozen_reference"]["summary"])
    print("CANONICAL_H48", report["canonical_fixed_h48"]["summary"])
    print("STATUS", report["status"])
    selected = report.get("pre_lockbox_selected")
    if selected:
        print("SELECTED", selected["policy"]["name"], selected["full"], selected["splits"])
    print(f"Saved: {args.save}")
    print(f"Grid: {args.csv}")


if __name__ == "__main__":
    main()
