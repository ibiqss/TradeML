# -*- coding: utf-8 -*-
"""Event-driven 1h liquidity-sweep continuation with Triple Barriers.

First economic hypothesis of the rebuilt alpha search:

    liquidity is swept -> displacement is accepted with flow -> the pullback
    is shallow/quiet -> the original side remains in control.

The lab does not score a fixed 4/8/12 hour close as the primary outcome.  It
replays each causal event through an upper profit barrier, a lower invalidation
barrier, or a maximum time barrier, and separately emits an edge-life curve
for every bar after entry.  It is research-only and cannot create a strategy
candidate, shadow pointer, approved file, or live order.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.alpha_features import build_cross_asset_frames
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window


SYMBOLS = ("BTC", "ETH", "SOL")
MAX_TIME_BARS = 48
PULLBACK_WINDOW_BARS = 6
BASE_COST_BPS = 20.0
STRESS_COST_BPS = 30.0
ATR_BUFFER_MULT = 0.10
TARGET_RR = 1.50
DISPLACEMENT_BODY_ATR = 1.00
DISPLACEMENT_RANGE_ATR = 1.00
DISPLACEMENT_CLOSE_LOCATION = 0.60


@dataclass(frozen=True)
class EventSpec:
    name: str
    side: str
    # Cross-asset context is evidence/ranking in V1, not a hard veto at the
    # event gate.  Requiring BTC/ETH/SOL alignment at the sweep made the
    # mechanism unobservable before its own price/flow anatomy was tested.
    require_relative_alignment: bool = False
    pullback_volume_fraction: float = 0.30


EVENT_SPECS = (
    EventSpec("sweep_displacement_quiet_pullback", "LONG"),
    EventSpec("sweep_displacement_quiet_pullback", "SHORT"),
)


def _num(frame: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(default, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def _prior_levels(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    high = _num(frame, "high")
    low = _num(frame, "low")
    return low.shift(1).rolling(24, min_periods=24).min(), high.shift(1).rolling(24, min_periods=24).max()


def _flow_ready(frame: pd.DataFrame) -> pd.Series:
    # The 1h common window has complete bar-flow and rebuilt futures agg-flow
    # context.  The source is stated explicitly; this is not mislabeled as
    # spot CVD, which is not merged into the common alpha frame yet.
    required = ["delta_ratio", "agg_delta_ratio"]
    return frame[required].notna().all(axis=1) if all(column in frame for column in required) else pd.Series(False, index=frame.index)


def _event_candidates(frame: pd.DataFrame, spec: EventSpec, *, funnel: dict[str, int] | None = None) -> list[dict[str, Any]]:
    """Emit one causal event after the sweep, displacement, and pullback."""

    index = frame.index
    open_price = _num(frame, "open").to_numpy(dtype=float)
    high = _num(frame, "high").to_numpy(dtype=float)
    low = _num(frame, "low").to_numpy(dtype=float)
    close = _num(frame, "close").to_numpy(dtype=float)
    volume = _num(frame, "volume").to_numpy(dtype=float)
    atr = _num(frame, "atr_14").to_numpy(dtype=float)
    delta = _num(frame, "delta_ratio").to_numpy(dtype=float)
    agg_delta = _num(frame, "agg_delta_ratio").to_numpy(dtype=float)
    rel = _num(frame, "relative_strength_24").to_numpy(dtype=float)
    basket = _num(frame, "peer_basket_return_24").to_numpy(dtype=float)
    prior_low, prior_high = _prior_levels(frame)
    prior_low_values = prior_low.to_numpy(dtype=float)
    prior_high_values = prior_high.to_numpy(dtype=float)
    close_location = ((close - low) / np.where(high > low, high - low, np.nan))
    body = np.abs(close - open_price)
    candle_range = high - low
    body_atr = body / np.where(atr > 0.0, atr, np.nan)
    ready = _flow_ready(frame).to_numpy(dtype=bool)
    events: list[dict[str, Any]] = []
    for sweep_position in range(24, len(frame) - MAX_TIME_BARS - PULLBACK_WINDOW_BARS - 2):
        if not ready[sweep_position] or not np.isfinite(atr[sweep_position]) or atr[sweep_position] <= 0:
            continue
        if spec.side == "LONG":
            swept = low[sweep_position] < prior_low_values[sweep_position] and close[sweep_position] > prior_low_values[sweep_position]
            flow_sweep = delta[sweep_position] >= 0.0 and agg_delta[sweep_position] >= 0.0
            relative_aligned = rel[sweep_position] >= 0.0 and basket[sweep_position] >= 0.0
        else:
            swept = high[sweep_position] > prior_high_values[sweep_position] and close[sweep_position] < prior_high_values[sweep_position]
            flow_sweep = delta[sweep_position] <= 0.0 and agg_delta[sweep_position] <= 0.0
            relative_aligned = rel[sweep_position] <= 0.0 and basket[sweep_position] <= 0.0
        if not swept:
            continue
        if funnel is not None:
            funnel["structural_sweep"] += 1
        if not (ready[sweep_position] and flow_sweep):
            continue
        if funnel is not None:
            funnel["sweep_flow"] += 1
            if relative_aligned:
                funnel["sweep_relative_aligned"] += 1
        if spec.require_relative_alignment and not relative_aligned:
            continue
        sweep_extreme = low[sweep_position] if spec.side == "LONG" else high[sweep_position]
        sweep_level = prior_low_values[sweep_position] if spec.side == "LONG" else prior_high_values[sweep_position]
        displacement_position: int | None = None
        for position in range(sweep_position + 1, min(sweep_position + 4, len(frame))):
            direction_body = close[position] - open_price[position]
            directional = direction_body > 0.0 if spec.side == "LONG" else direction_body < 0.0
            location_ok = close_location[position] >= DISPLACEMENT_CLOSE_LOCATION if spec.side == "LONG" else close_location[position] <= (1.0 - DISPLACEMENT_CLOSE_LOCATION)
            flow_ok = ready[position] and (delta[position] > 0.0 and agg_delta[position] > 0.0 if spec.side == "LONG" else delta[position] < 0.0 and agg_delta[position] < 0.0)
            range_atr = candle_range[position] / atr[position] if np.isfinite(atr[position]) and atr[position] > 0.0 else np.nan
            if directional and location_ok and body_atr[position] >= DISPLACEMENT_BODY_ATR and range_atr >= DISPLACEMENT_RANGE_ATR and flow_ok:
                displacement_position = position
                break
        if displacement_position is None:
            continue
        if funnel is not None:
            funnel["displacement"] += 1
        d = displacement_position
        displacement_open = open_price[d]
        displacement_close = close[d]
        displacement_body = abs(displacement_close - displacement_open)
        if not np.isfinite(displacement_body) or displacement_body <= 0.0 or not np.isfinite(volume[d]) or volume[d] <= 0.0:
            continue
        trigger_position: int | None = None
        retrace_fraction: float | None = None
        for position in range(d + 1, min(d + 1 + PULLBACK_WINDOW_BARS, len(frame))):
            if not ready[position]:
                continue
            if spec.side == "LONG":
                retrace_38 = displacement_close - displacement_body * 0.38
                retrace_50 = displacement_close - displacement_body * 0.50
                entered_retrace = low[position] <= retrace_38 and low[position] >= retrace_50
                accepted = close[position] > retrace_38 and close[position] > open_price[position]
                quiet = volume[position] <= volume[d] * spec.pullback_volume_fraction
                invalid = low[position] <= sweep_extreme - ATR_BUFFER_MULT * atr[d]
                retrace_fraction = (displacement_close - low[position]) / displacement_body if displacement_body else None
            else:
                retrace_38 = displacement_close + displacement_body * 0.38
                retrace_50 = displacement_close + displacement_body * 0.50
                entered_retrace = high[position] >= retrace_38 and high[position] <= retrace_50
                accepted = close[position] < retrace_38 and close[position] < open_price[position]
                quiet = volume[position] <= volume[d] * spec.pullback_volume_fraction
                invalid = high[position] >= sweep_extreme + ATR_BUFFER_MULT * atr[d]
                retrace_fraction = (high[position] - displacement_close) / displacement_body if displacement_body else None
            if invalid:
                break
            if entered_retrace and accepted and quiet:
                trigger_position = position
                break
        if trigger_position is None:
            continue
        if funnel is not None:
            funnel["pullback_acceptance"] += 1
        t = trigger_position
        if t + 1 >= len(frame):
            continue
        trigger_atr = atr[t]
        if not np.isfinite(trigger_atr) or trigger_atr <= 0.0:
            continue
        events.append({
            "event_id": f"{index[sweep_position].isoformat()}_{spec.side}",
            "side": spec.side,
            "sweep_position": sweep_position,
            "displacement_position": d,
            "trigger_position": t,
            "sweep_time": index[sweep_position].isoformat(),
            "displacement_time": index[d].isoformat(),
            "trigger_time": index[t].isoformat(),
            "sweep_level": float(sweep_level),
            "sweep_extreme": float(sweep_extreme),
            "displacement_body_atr": float(body_atr[d]),
            "displacement_volume": float(volume[d]),
            "pullback_volume_ratio": float(volume[t] / volume[d]),
            "pullback_retrace_fraction": float(retrace_fraction) if retrace_fraction is not None else None,
            "trigger_high": float(high[t]),
            "trigger_low": float(low[t]),
            "trigger_atr": float(trigger_atr),
            "relative_strength": float(rel[t]) if np.isfinite(rel[t]) else None,
            "peer_basket_return": float(basket[t]) if np.isfinite(basket[t]) else None,
        })
        if funnel is not None:
            funnel["event"] += 1
    return events


def _triple_barrier(frame: pd.DataFrame, event: dict[str, Any], *, target_rr: float = TARGET_RR, max_time_bars: int = MAX_TIME_BARS, cost_bps: float = BASE_COST_BPS) -> dict[str, Any] | None:
    side = str(event["side"])
    trigger = int(event["trigger_position"])
    entry_position = trigger + 1
    deadline = min(entry_position + max_time_bars - 1, len(frame) - 1)
    if entry_position >= len(frame) or deadline <= entry_position:
        return None
    entry = float(frame["open"].iloc[entry_position])
    atr = float(event["trigger_atr"])
    extreme = float(event["sweep_extreme"])
    buffer = max(atr * ATR_BUFFER_MULT, entry * 0.0001)
    if side == "LONG":
        stop = extreme - buffer
        risk = entry - stop
        target = entry + risk * target_rr
    else:
        stop = extreme + buffer
        risk = stop - entry
        target = entry - risk * target_rr
    if not np.isfinite(entry) or entry <= 0.0 or not np.isfinite(risk) or risk <= 0.0:
        return None
    exit_position = deadline
    exit_reason = "TIME"
    exit_price = float(frame["close"].iloc[deadline])
    mfe_values: list[float] = []
    mae_values: list[float] = []
    for position in range(entry_position, deadline + 1):
        high = float(frame["high"].iloc[position])
        low = float(frame["low"].iloc[position])
        if side == "LONG":
            mfe_values.append((high - entry) / entry * 10000.0)
            mae_values.append((low - entry) / entry * 10000.0)
            stop_hit = low <= stop
            target_hit = high >= target
        else:
            mfe_values.append((entry - low) / entry * 10000.0)
            mae_values.append((entry - high) / entry * 10000.0)
            stop_hit = high >= stop
            target_hit = low <= target
        # Conservative same-candle convention: invalidation wins.
        if stop_hit:
            exit_position, exit_reason = position, "STOP"
            bar_open = float(frame["open"].iloc[position])
            exit_price = bar_open if (side == "LONG" and bar_open <= stop) or (side == "SHORT" and bar_open >= stop) else stop
            break
        if target_hit:
            exit_position, exit_reason = position, "TARGET"
            exit_price = target
            break
    direction = 1.0 if side == "LONG" else -1.0
    gross = direction * (exit_price - entry) / entry * 10000.0
    return {**event, "entry_position": entry_position, "exit_position": exit_position, "entry_time": frame.index[entry_position].isoformat(), "exit_time": frame.index[exit_position].isoformat(), "entry_price": entry, "exit_price": float(exit_price), "stop_price": float(stop), "target_price": float(target), "risk_bps": float(risk / entry * 10000.0), "gross_bps": float(gross), "net_bps": float(gross - cost_bps), "exit_reason": exit_reason, "bars_held": int(exit_position - entry_position + 1), "mfe_bps": float(max(mfe_values)) if mfe_values else 0.0, "mae_bps": float(min(mae_values)) if mae_values else 0.0}


def _edge_life_for_triggers(frame: pd.DataFrame, triggers: list[tuple[int, str]], *, max_bars: int = MAX_TIME_BARS, cost_bps: float = BASE_COST_BPS) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for horizon in range(1, max_bars + 1):
        gross_values: list[float] = []
        for trigger_position, side in triggers:
            entry_position = int(trigger_position) + 1
            exit_position = entry_position + horizon - 1
            if exit_position >= len(frame):
                continue
            entry = float(frame["open"].iloc[entry_position])
            close = float(frame["close"].iloc[exit_position])
            direction = 1.0 if side == "LONG" else -1.0
            if np.isfinite(entry) and entry > 0.0 and np.isfinite(close):
                gross_values.append(direction * (close - entry) / entry * 10000.0)
        values = np.asarray(gross_values, dtype=float)
        net = values - cost_bps if len(values) else values
        output.append({"bars": horizon, "hours": horizon, "events": int(len(values)), "gross_mean_bps": float(values.mean()) if len(values) else None, "net_mean_bps": float(net.mean()) if len(net) else None, "gross_median_bps": float(np.median(values)) if len(values) else None, "positive_rate": float((net > 0.0).mean()) if len(net) else None})
    return output


def _edge_life(frame: pd.DataFrame, events: list[dict[str, Any]], *, max_bars: int = MAX_TIME_BARS, cost_bps: float = BASE_COST_BPS) -> list[dict[str, Any]]:
    triggers = [(int(event["trigger_position"]), str(event["side"])) for event in events]
    return _edge_life_for_triggers(frame, triggers, max_bars=max_bars, cost_bps=cost_bps)


def _edge_life_controls(frame: pd.DataFrame, events: list[dict[str, Any]], *, max_bars: int = MAX_TIME_BARS, cost_bps: float = BASE_COST_BPS, random_runs: int = 200) -> dict[str, Any]:
    """Compare event edge-life with shifted and same-count random timestamps.

    This is deliberately an anatomy/control report, not a promotion gate by
    itself.  The random sample uses the same side and event count, while the
    shifted sample preserves the original event chronology and moves the
    timestamp around it.  All entry prices remain the next closed-candle open.
    """

    real_triggers = [(int(event["trigger_position"]), str(event["side"])) for event in events]
    real_curve = _edge_life_for_triggers(frame, real_triggers, max_bars=max_bars, cost_bps=cost_bps)
    shifts = (-8, -4, -2, -1, 1, 2, 4, 8)
    shifted_curves: dict[str, list[dict[str, Any]]] = {}
    for shift in shifts:
        shifted = []
        for trigger, side in real_triggers:
            candidate = trigger + shift
            if candidate >= 0 and candidate + max_bars < len(frame):
                shifted.append((candidate, side))
        shifted_curves[str(shift)] = _edge_life_for_triggers(frame, shifted, max_bars=max_bars, cost_bps=cost_bps)

    eligible_start = 24
    eligible_end = len(frame) - max_bars - 2
    eligible = np.arange(eligible_start, max(eligible_start, eligible_end), dtype=int)
    random_curves: list[list[float | None]] = []
    if real_triggers and len(eligible) >= len(real_triggers):
        rng = np.random.default_rng(20260823)
        for _ in range(random_runs):
            positions = rng.choice(eligible, size=len(real_triggers), replace=False)
            sides = [side for _, side in real_triggers]
            curve = _edge_life_for_triggers(frame, [(int(position), sides[i % len(sides)]) for i, position in enumerate(positions)], max_bars=max_bars, cost_bps=cost_bps)
            random_curves.append([row["net_mean_bps"] for row in curve])

    comparison: list[dict[str, Any]] = []
    for position, real_row in enumerate(real_curve):
        random_values = np.asarray([curve[position] for curve in random_curves if curve[position] is not None], dtype=float)
        shifted_values = {shift: shifted_curves[shift][position]["net_mean_bps"] for shift in shifted_curves}
        real_value = real_row["net_mean_bps"]
        comparison.append({
            "bars": real_row["bars"],
            "real_net_mean_bps": real_value,
            "shifted_net_mean_bps": shifted_values,
            "random_net_mean_bps": {"p10": float(np.quantile(random_values, 0.10)) if len(random_values) else None, "p50": float(np.quantile(random_values, 0.50)) if len(random_values) else None, "p90": float(np.quantile(random_values, 0.90)) if len(random_values) else None},
            "real_above_random_rate": float((random_values < real_value).mean()) if len(random_values) and real_value is not None else None,
        })
    return {"shift_bars": list(shifts), "random_runs": len(random_curves), "real_event_count": len(real_triggers), "comparison": comparison}


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = np.asarray([float(row["net_bps"]) for row in rows], dtype=float)
    if not len(values):
        return {"trades": 0, "net_bps": None, "profit_factor": None, "win_rate": None, "max_drawdown_bps": None}
    wins = values[values > 0.0]
    losses = values[values < 0.0]
    equity = np.cumsum(values)
    dd = np.maximum.accumulate(equity) - equity
    return {"trades": int(len(values)), "net_bps": float(values.sum()), "profit_factor": float(wins.sum() / abs(losses.sum())) if len(losses) else None, "win_rate": float((values > 0.0).mean()), "max_drawdown_bps": float(dd.max()) if len(dd) else 0.0}


def _non_overlapping_replay(frame: pd.DataFrame, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    accepted: list[dict[str, Any]] = []
    last_exit = -1
    for event in sorted(events, key=lambda item: int(item["trigger_position"])):
        trigger = int(event["trigger_position"])
        if trigger <= last_exit:
            continue
        trade = _triple_barrier(frame, event)
        if trade is None:
            continue
        accepted.append(trade)
        last_exit = int(trade["exit_position"])
    return accepted


def run_lab(*, symbols: tuple[str, ...] = SYMBOLS, data_dir: str | Path = "data/historical", micro_dir: str | Path = "data/microstructure", futures_dir: str | Path = "data/futures_context", start: str | None = None, end: str | None = None, lookback_days: int | None = PRIMARY_LOOKBACK_DAYS) -> dict[str, Any]:
    raw = build_cross_asset_frames(symbols, timeframe="1h", data_dir=data_dir, micro_dir=micro_dir, futures_dir=futures_dir)
    frames, window = resolve_research_window(raw, start=start, end=end, lookback_days=lookback_days)
    reports: list[dict[str, Any]] = []
    context_quality: dict[str, Any] = {}
    for symbol, frame in frames.items():
        context_quality[symbol] = {"rows": int(len(frame)), "bar_flow_ready_ratio": float(frame[["delta_ratio"]].notna().all(axis=1).mean()), "futures_agg_flow_ready_ratio": float(frame[["agg_delta_ratio"]].notna().all(axis=1).mean()), "relative_context_ready_ratio": float(frame[["relative_strength_24", "peer_basket_return_24"]].notna().all(axis=1).mean())}
        for spec in EVENT_SPECS:
            funnel = {"structural_sweep": 0, "sweep_flow": 0, "sweep_relative_aligned": 0, "displacement": 0, "pullback_acceptance": 0, "event": 0}
            candidates = _event_candidates(frame, spec, funnel=funnel)
            trades = _non_overlapping_replay(frame, candidates)
            stress_trades = []
            for event in trades:
                stress = dict(event)
                stress["net_bps"] = float(event["gross_bps"] - STRESS_COST_BPS)
                stress_trades.append(stress)
            split_1 = frame.index[int(len(frame) * 0.60)]
            split_2 = frame.index[int(len(frame) * 0.80)]
            train = [row for row in trades if pd.Timestamp(row["trigger_time"]) < split_1]
            validation = [row for row in trades if split_1 <= pd.Timestamp(row["trigger_time"]) < split_2]
            holdout = [row for row in trades if pd.Timestamp(row["trigger_time"]) >= split_2]
            recent_start = frame.index.max() - pd.Timedelta(days=120)
            recent = [row for row in trades if pd.Timestamp(row["trigger_time"]) >= recent_start]
            edge_life = _edge_life(frame, candidates)
            edge_peak = max((row for row in edge_life if row["net_mean_bps"] is not None), key=lambda row: row["net_mean_bps"], default=None)
            metrics = _summary(trades)
            stress_metrics = _summary(stress_trades)
            reports.append({"symbol": symbol, "side": spec.side, "event_spec": spec.name, "candidate_events": len(candidates), "trades": trades, "metrics": metrics, "stress_metrics": stress_metrics, "train": _summary(train), "validation": _summary(validation), "holdout": _summary(holdout), "recent_120d": _summary(recent), "edge_life": edge_life, "edge_life_controls": _edge_life_controls(frame, candidates), "barrier_hit_rates": {reason: float(sum(row["exit_reason"] == reason for row in trades) / len(trades)) if trades else None for reason in ("TARGET", "STOP", "TIME")}, "event_funnel": funnel, "event_quality": {"median_displacement_body_atr": float(np.median([row["displacement_body_atr"] for row in candidates])) if candidates else None, "median_pullback_volume_ratio": float(np.median([row["pullback_volume_ratio"] for row in candidates])) if candidates else None, "median_bars_sweep_to_trigger": float(np.median([int(row["trigger_position"]) - int(row["sweep_position"]) for row in candidates])) if candidates else None, "edge_life_peak": edge_peak}, "validation_gates": {"min_closed_trades_pass": bool(metrics["trades"] >= 80), "profit_factor_pass": bool(metrics["profit_factor"] is not None and metrics["profit_factor"] >= 1.20), "holdout_positive": bool((holdout_summary := _summary(holdout))["net_bps"] is not None and holdout_summary["net_bps"] > 0.0), "recent_120d_positive": bool((recent_summary := _summary(recent))["net_bps"] is not None and recent_summary["net_bps"] > 0.0), "stress_positive": bool(stress_metrics["net_bps"] is not None and stress_metrics["net_bps"] > 0.0), "status": "RESEARCH_MORE"}})
    rankings = []
    for side in ("LONG", "SHORT"):
        rows = [row for row in reports if row["side"] == side]
        rankings.append({"event_spec": "sweep_displacement_quiet_pullback", "side": side, "symbol_count": len(rows), "candidate_events": sum(row["candidate_events"] for row in rows), "trades": sum(row["metrics"]["trades"] for row in rows), "full_net_bps": sum(float(row["metrics"]["net_bps"] or 0.0) for row in rows), "stress_positive_symbols": sum(float(row["stress_metrics"]["net_bps"] or 0.0) > 0.0 for row in rows), "holdout_positive_symbols": sum(float(row["holdout"]["net_bps"] or 0.0) > 0.0 for row in rows), "recent_positive_symbols": sum(float(row["recent_120d"]["net_bps"] or 0.0) > 0.0 for row in rows), "research_lead": False})
    return {"schema_version": "event_driven_sweep_pullback_lab_1h_v1", "report": "economic_mechanism_liquidity_sweep_displacement_quiet_pullback", "research_only": True, "live_promotion": False, "strategy_candidate_generation": False, "symbols": list(symbols), "timeframe": "1h", "date_window": window, "primary_window_policy": "latest_common_1h_window_default_730_days", "economic_hypothesis": "liquidity_sweep_then_directional_displacement_with_bar_and_futures_agg_flow_then_low_volume_retrace_acceptance", "causal_policy": "sweep_and_displacement_are_closed_1h_events; trigger_is_closed_pullback_candle; entry_is_next_1h_open", "triple_barrier": {"target_rr": TARGET_RR, "stop": "sweep_extreme_minus_or_plus_0.10_ATR_buffer", "max_time_bars": MAX_TIME_BARS, "base_cost_bps": BASE_COST_BPS, "stress_cost_bps": STRESS_COST_BPS, "same_bar_priority": "STOP_BEFORE_TARGET"}, "event_gate_parameters": {"prior_liquidity_bars": 24, "displacement_window_bars": 3, "displacement_body_atr": DISPLACEMENT_BODY_ATR, "displacement_range_atr": DISPLACEMENT_RANGE_ATR, "displacement_close_location": DISPLACEMENT_CLOSE_LOCATION, "pullback_window_bars": PULLBACK_WINDOW_BARS, "pullback_zone": "38_to_50_percent_of_displacement_body", "pullback_volume_fraction": EVENT_SPECS[0].pullback_volume_fraction, "relative_strength_role": "context_and_ranking_by_default; optional_veto"}, "flow_sources": ["ohlcv_taker_delta_ratio", "futures_aggtrades_delta_ratio"], "context_quality": context_quality, "event_specs": [{"name": spec.name, "side": spec.side, "require_relative_alignment": spec.require_relative_alignment, "pullback_volume_fraction": spec.pullback_volume_fraction} for spec in EVENT_SPECS], "reports": reports, "rankings": rankings, "promotion_status": "NO_PROMOTION_RESEARCH_ONLY"}


def _safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/event_driven_sweep_pullback_lab_1h_730d_v1.json")
    parser.add_argument("--lookback-days", type=int, default=PRIMARY_LOOKBACK_DAYS)
    parser.add_argument("--start")
    parser.add_argument("--end")
    args = parser.parse_args()
    report = run_lab(start=args.start, end=args.end, lookback_days=args.lookback_days)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path} | reports={len(report['reports'])}")
    for row in report["rankings"]:
        print(f"{row['side']} | events={row['candidate_events']} trades={row['trades']} full={row['full_net_bps']:.1f} holdout={row['holdout_positive_symbols']}/{row['symbol_count']} recent={row['recent_positive_symbols']}/{row['symbol_count']} stress={row['stress_positive_symbols']}/{row['symbol_count']}")


if __name__ == "__main__":
    main()
