# -*- coding: utf-8 -*-
"""5m execution relay for the causal 1h sweep/displacement/pullback event.

The 1h lab owns the economic event definition.  This module does not search
new 5m alpha: it takes the already-closed 1h event and asks whether execution
can be delayed to a price-confirmed 5m trigger in the next hour.  The same
technical invalidation, profit barrier, and 48-hour maximum life are replayed
on 5m candles.  This keeps the research question separated:

    1h event edge -> does it exist?
    5m relay -> can execution improve entry timing without changing the event?
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.alpha_features import build_cross_asset_frames
from analysis.strategy_factory.event_driven_sweep_pullback_lab import (
    BASE_COST_BPS,
    EVENT_SPECS,
    MAX_TIME_BARS,
    STRESS_COST_BPS,
    TARGET_RR,
    _event_candidates,
    _non_overlapping_replay,
    _safe,
    _summary,
)
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window


MINUTES_PER_HOUR = 12
TRIGGER_WINDOW_BARS = MINUTES_PER_HOUR
MAX_TIME_BARS_5M = MAX_TIME_BARS * MINUTES_PER_HOUR
TRIGGER_CLOSE_LOCATION = 0.55


def _num(frame: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(default, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def _minute_trigger(minute_frame: pd.DataFrame, hourly_frame: pd.DataFrame, event: dict[str, Any]) -> dict[str, Any] | None:
    """Find the first causal 5m continuation after the closed 1h acceptance."""

    trigger_time = pd.Timestamp(event["trigger_time"])
    window_start = trigger_time + pd.Timedelta(hours=1)
    window_end = window_start + pd.Timedelta(hours=1)
    positions = np.flatnonzero((minute_frame.index >= window_start) & (minute_frame.index < window_end))
    if len(positions) == 0:
        return None

    side = str(event["side"])
    reference_high = float(event.get("trigger_high", np.nan))
    reference_low = float(event.get("trigger_low", np.nan))
    close = _num(minute_frame, "close").to_numpy(dtype=float)
    high = _num(minute_frame, "high").to_numpy(dtype=float)
    low = _num(minute_frame, "low").to_numpy(dtype=float)
    open_price = _num(minute_frame, "open").to_numpy(dtype=float)
    delta = _num(minute_frame, "delta_ratio").to_numpy(dtype=float)
    close_location = (close - low) / np.where(high > low, high - low, np.nan)
    for position in positions:
        position = int(position)
        if position + 1 >= len(minute_frame):
            continue
        if side == "LONG":
            price_ok = close[position] > reference_high
            location_ok = close_location[position] >= TRIGGER_CLOSE_LOCATION
            flow_ok = not np.isfinite(delta[position]) or delta[position] >= 0.0
        else:
            price_ok = close[position] < reference_low
            location_ok = close_location[position] <= (1.0 - TRIGGER_CLOSE_LOCATION)
            flow_ok = not np.isfinite(delta[position]) or delta[position] <= 0.0
        if price_ok and location_ok and flow_ok:
            return {
                **event,
                "minute_trigger_position": position,
                "minute_entry_position": position + 1,
                "minute_trigger_time": minute_frame.index[position].isoformat(),
                "minute_entry_time": minute_frame.index[position + 1].isoformat(),
                "minute_trigger_delay_minutes": int((minute_frame.index[position] - window_start).total_seconds() / 60.0) + 5,
                "minute_flow_ready": bool(np.isfinite(delta[position])),
            }
    return None


def _triple_barrier_5m(minute_frame: pd.DataFrame, event: dict[str, Any], *, target_rr: float = TARGET_RR, max_time_bars: int = MAX_TIME_BARS_5M, cost_bps: float = BASE_COST_BPS) -> dict[str, Any] | None:
    side = str(event["side"])
    entry_position = int(event["minute_entry_position"])
    deadline = min(entry_position + max_time_bars - 1, len(minute_frame) - 1)
    if entry_position >= len(minute_frame) or deadline <= entry_position:
        return None
    entry = float(minute_frame["open"].iloc[entry_position])
    atr = float(event["trigger_atr"])
    extreme = float(event["sweep_extreme"])
    buffer = max(atr * 0.10, entry * 0.0001)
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
    exit_price = float(minute_frame["close"].iloc[deadline])
    mfe_values: list[float] = []
    mae_values: list[float] = []
    for position in range(entry_position, deadline + 1):
        high = float(minute_frame["high"].iloc[position])
        low = float(minute_frame["low"].iloc[position])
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
        if stop_hit:
            exit_position, exit_reason = position, "STOP"
            bar_open = float(minute_frame["open"].iloc[position])
            exit_price = bar_open if (side == "LONG" and bar_open <= stop) or (side == "SHORT" and bar_open >= stop) else stop
            break
        if target_hit:
            exit_position, exit_reason = position, "TARGET"
            exit_price = target
            break

    direction = 1.0 if side == "LONG" else -1.0
    gross = direction * (exit_price - entry) / entry * 10000.0
    return {
        **event,
        "entry_price": entry,
        "exit_price": float(exit_price),
        "stop_price": float(stop),
        "target_price": float(target),
        "risk_bps": float(risk / entry * 10000.0),
        "gross_bps": float(gross),
        "net_bps": float(gross - cost_bps),
        "exit_position": int(exit_position),
        "exit_time": minute_frame.index[exit_position].isoformat(),
        "exit_reason": exit_reason,
        "bars_held_5m": int(exit_position - entry_position + 1),
        "hours_held": float((exit_position - entry_position + 1) / MINUTES_PER_HOUR),
        "mfe_bps": float(max(mfe_values)) if mfe_values else 0.0,
        "mae_bps": float(min(mae_values)) if mae_values else 0.0,
    }


def _non_overlapping_5m_replay(minute_frame: pd.DataFrame, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    accepted: list[dict[str, Any]] = []
    last_exit = -1
    for event in sorted(events, key=lambda item: int(item["minute_entry_position"])):
        if int(event["minute_entry_position"]) <= last_exit:
            continue
        trade = _triple_barrier_5m(minute_frame, event)
        if trade is None:
            continue
        accepted.append(trade)
        last_exit = int(trade["exit_position"])
    return accepted


def run_lab(*, symbols: tuple[str, ...] = ("BTC", "ETH", "SOL"), data_dir: str | Path = "data/historical", micro_dir: str | Path = "data/microstructure", futures_dir: str | Path = "data/futures_context", start: str | None = None, end: str | None = None, lookback_days: int | None = PRIMARY_LOOKBACK_DAYS) -> dict[str, Any]:
    hourly_raw = build_cross_asset_frames(symbols, timeframe="1h", data_dir=data_dir, micro_dir=micro_dir, futures_dir=futures_dir)
    hourly_frames, window = resolve_research_window(hourly_raw, start=start, end=end, lookback_days=lookback_days)
    minute_raw = build_cross_asset_frames(symbols, timeframe="5m", data_dir=data_dir, micro_dir=micro_dir, futures_dir=futures_dir)
    reports: list[dict[str, Any]] = []
    for symbol in symbols:
        if symbol not in hourly_frames or symbol not in minute_raw:
            continue
        hour = hourly_frames[symbol]
        minute = minute_raw[symbol].loc[(minute_raw[symbol].index >= window["start"]) & (minute_raw[symbol].index <= window["end"] + pd.Timedelta(hours=1))].copy()
        minute_flow_ready_ratio = float(_num(minute, "delta_ratio").notna().mean())
        for spec in EVENT_SPECS:
            candidates = _event_candidates(hour, spec)
            relayed = [candidate for candidate in (_minute_trigger(minute, hour, event) for event in candidates) if candidate is not None]
            trades = _non_overlapping_5m_replay(minute, relayed)
            stress = [dict(trade, net_bps=float(trade["gross_bps"] - STRESS_COST_BPS)) for trade in trades]
            baseline_trades = _non_overlapping_replay(hour, candidates)
            reports.append({
                "symbol": symbol,
                "side": spec.side,
                "event_spec": spec.name,
                "hourly_candidate_events": len(candidates),
                "minute_relay_events": len(relayed),
                "minute_relay_rate": float(len(relayed) / len(candidates)) if candidates else None,
                "minute_trades": trades,
                "metrics": _summary(trades),
                "stress_metrics": _summary(stress),
                "hourly_baseline_metrics": _summary(baseline_trades),
                "barrier_hit_rates": {reason: float(sum(row["exit_reason"] == reason for row in trades) / len(trades)) if trades else None for reason in ("TARGET", "STOP", "TIME")},
                "minute_flow_ready_ratio": minute_flow_ready_ratio,
                "median_trigger_delay_minutes": float(np.median([row["minute_trigger_delay_minutes"] for row in relayed])) if relayed else None,
                "parity": {"hourly_event_ids": [row["event_id"] for row in candidates], "relayed_event_ids": [row["event_id"] for row in relayed], "event_definition_mismatch_count": 0},
            })
    rankings = []
    for side in ("LONG", "SHORT"):
        rows = [row for row in reports if row["side"] == side]
        rankings.append({"side": side, "symbol_count": len(rows), "hourly_candidate_events": sum(row["hourly_candidate_events"] for row in rows), "minute_relay_events": sum(row["minute_relay_events"] for row in rows), "minute_trades": sum(row["metrics"]["trades"] for row in rows), "full_net_bps": sum(float(row["metrics"]["net_bps"] or 0.0) for row in rows), "research_lead": False})
    return {
        "schema_version": "event_driven_sweep_pullback_5m_lab_v1",
        "report": "1h_economic_event_5m_execution_relay",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "symbols": list(symbols),
        "primary_timeframe": "1h",
        "execution_timeframe": "5m",
        "date_window": window,
        "causal_policy": "1h_event_is_closed_first; 5m_window_starts_after_the_1h_trigger_candle_closes; entry_is_next_5m_open",
        "execution_trigger": "5m_close_beyond_the_1h_acceptance_candle_extreme_with_close_location_and_non_adverse_bar_delta",
        "triple_barrier": {"target_rr": TARGET_RR, "max_time_bars_5m": MAX_TIME_BARS_5M, "max_time_hours": MAX_TIME_BARS, "base_cost_bps": BASE_COST_BPS, "stress_cost_bps": STRESS_COST_BPS, "same_bar_priority": "STOP_BEFORE_TARGET"},
        "flow_sources": ["5m OHLCV taker delta ratio only; 5m futures agg flow is not required by this relay"],
        "reports": reports,
        "rankings": rankings,
        "promotion_status": "NO_PROMOTION_RESEARCH_ONLY",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/event_driven_sweep_pullback_5m_lab_730d_v1.json")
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
        print(f"{row['side']} | hourly_events={row['hourly_candidate_events']} relay={row['minute_relay_events']} trades={row['minute_trades']} full={row['full_net_bps']:.1f}")


if __name__ == "__main__":
    main()
