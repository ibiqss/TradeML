# -*- coding: utf-8 -*-
"""Causal trigger repair research for the H120 high-vol LONG candidate.

The H120 impulse/pullback/reclaim result is attractive, but leading shifted
controls show that the original three-bar-high reclaim may expose the entry
too late.  This lab tests a small pre-registered set of earlier triggers that
are observable on the closed candle itself.  It never moves a known event
backward and never writes a shadow bundle.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.high_vol_long_impulse_pullback_lab import (  # noqa: E402
    BREAK_EVEN_RR,
    HORIZON_BARS,
    LEVERAGE,
    RISK_BUDGET_PCT,
    STOP_ATR,
    TRAILING_ACTIVATION_RR,
    TRAILING_ATR,
)
from analysis.strategy_factory.high_vol_state_transition_lab import SYMBOLS, build  # noqa: E402
from analysis.strategy_factory.regime_completion_pipeline import _monte_carlo, _replay, _shifted_review, _walk_forward  # noqa: E402
from analysis.strategy_factory.risk_contract import DEFAULT_COST_BUFFER_PCT, DEFAULT_MAX_STOP_PCT, DEFAULT_WALLET_UTILIZATION, apply_risk_sizing  # noqa: E402


SCOPE_DAYS = 180
SHIFT_GRID = (-48, -24, -12, -6, -1, 1, 6, 12, 24, 48)


def _risk(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    return apply_risk_sizing(
        rows,
        leverage=LEVERAGE,
        risk_budget_pct=RISK_BUDGET_PCT,
        wallet_utilization=DEFAULT_WALLET_UTILIZATION,
        cost_buffer_pct=DEFAULT_COST_BUFFER_PCT,
        max_stop_pct=DEFAULT_MAX_STOP_PCT,
    )


def _safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        item = float(value)
        return item if np.isfinite(item) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    return value


def _impulse(frame: pd.DataFrame, scope_start: pd.Timestamp) -> list[int]:
    mask = (
        (frame["atr_rel288"] >= 1.20)
        & (frame["ret48"] >= 0.015)
        & (frame["close"] > frame["high48_prev"])
        & (frame["close_location"] >= 0.60)
        & (frame["flow12"] >= 0.0)
    )
    return [int(i) for i in np.flatnonzero((mask & (frame.index >= scope_start)).fillna(False).to_numpy()) if int(i) + HORIZON_BARS < len(frame)]


def _events(frame: pd.DataFrame, scope_start: pd.Timestamp, mode: str) -> list[int]:
    chosen: list[int] = []
    last_exit = -10**9
    for impulse in _impulse(frame, scope_start):
        level = float(frame["high48_prev"].iloc[impulse])
        peak = float(frame["close"].iloc[impulse])
        if not np.isfinite(level + peak):
            continue
        trigger: int | None = None
        for current in range(impulse + 1, min(impulse + 13, len(frame) - 1)):
            pullback = (
                float(frame["low"].iloc[current]) <= peak * 0.9975
                and float(frame["close"].iloc[current]) >= level * 0.998
                and float(frame["close"].iloc[current]) < peak
            )
            if not pullback:
                continue
            flow = float(frame["flow12"].iloc[current])
            reclaim_high = float(frame["close"].iloc[current]) > float(frame["high"].iloc[max(0, current - 3) : current].max())
            if mode == "original":
                ok = reclaim_high and flow >= 0.02
            elif mode == "pullback_flow":
                ok = flow >= 0.02
            elif mode == "pullback_nonnegative":
                ok = flow >= 0.0
            elif mode == "pullback_next_flow":
                if current + 1 >= len(frame):
                    continue
                ok = (
                    float(frame["flow12"].iloc[current + 1]) >= 0.02
                    and float(frame["close"].iloc[current + 1]) > float(frame["close"].iloc[current])
                    and float(frame["low"].iloc[current + 1]) >= float(frame["low"].iloc[current])
                )
                if ok:
                    trigger = current + 1
                    break
                continue
            elif mode == "pullback_close_location":
                ok = flow >= 0.0 and float(frame["close_location"].iloc[current]) >= 0.60
            else:
                raise ValueError(f"unknown timing repair mode: {mode}")
            if ok:
                trigger = current
                break
        if trigger is not None and trigger > last_exit and trigger + HORIZON_BARS < len(frame):
            chosen.append(trigger)
            last_exit = trigger + HORIZON_BARS - 1
    return chosen


def _rows(frames: dict[str, pd.DataFrame], events: dict[str, list[int]], *, scenario: str = "base", stress: float | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        rows.extend(
            _replay(
                frame,
                events[symbol],
                side="LONG",
                horizon=HORIZON_BARS,
                stop_atr_mult=STOP_ATR,
                break_even_rr=BREAK_EVEN_RR,
                trailing_activation_rr=TRAILING_ACTIVATION_RR,
                trailing_atr_mult=TRAILING_ATR,
                timeframe="5m",
                leverage=LEVERAGE,
                required_context=("ohlcv", "oi", "aggtrade_flow"),
                scenario=scenario,
                stress=stress,
            )
        )
    return sorted(rows, key=lambda row: row["signal_time"])


def _evaluate(name: str, frames: dict[str, pd.DataFrame], scope_start: pd.Timestamp, scope_end: pd.Timestamp) -> dict[str, Any]:
    events = {symbol: _events(frame, scope_start, name) for symbol, frame in frames.items()}
    rows = _rows(frames, events)
    risk_rows, risk_metrics, risk_gates = _risk(rows)
    stress_rows = _rows(frames, events, scenario="stress", stress=30.0)
    _, stress_metrics, stress_gates = _risk(stress_rows)
    shifted: dict[str, Any] = {}
    for shift in SHIFT_GRID:
        shifted_events = {symbol: [i + shift for i in indices if 0 <= i + shift + HORIZON_BARS < len(frames[symbol])] for symbol, indices in events.items()}
        shifted[ str(shift)] = _risk(_rows(frames, shifted_events))[1]["full"]
    recent = [row for row in risk_rows if pd.Timestamp(row["signal_time"]) >= scope_end - pd.Timedelta(days=120)]
    holdout = [row for row in risk_rows if pd.Timestamp(row["signal_time"]) >= scope_end - pd.Timedelta(days=54)]
    shifted_review = _shifted_review(shifted, risk_metrics["full"])
    decision = "RESEARCH_MORE"
    if (
        not shifted_review["leaders"]
        and risk_metrics["full"]["net_return_bps"] > 0
        and risk_metrics["full"]["max_dd_pct"] <= 10.0
        and stress_metrics["full"]["net_return_bps"] > 0
        and stress_metrics["full"]["max_dd_pct"] <= 10.0
        and _walk_forward(risk_rows)["status"] == "PASS"
        and _monte_carlo(risk_rows)["status"] == "PASS"
        and risk_gates["risk_budget"]["status"] == "PASS"
        and risk_gates["liquidation_safety"]["status"] == "PASS"
        and stress_gates["risk_budget"]["status"] == "PASS"
    ):
        decision = "SHADOW_OBSERVATION_CANDIDATE"
    return {
        "events_by_symbol": {symbol: len(value) for symbol, value in events.items()},
        "metrics": {
            "full": risk_metrics["full"],
            "recent_120d": _risk(recent)[1]["full"],
            "holdout_54d": _risk(holdout)[1]["full"],
            "stress_30bps": stress_metrics["full"],
            "walk_forward": _walk_forward(risk_rows),
            "monte_carlo": _monte_carlo(risk_rows),
            "shifted_review": shifted_review,
        },
        "gates": {"risk_budget": risk_gates["risk_budget"], "liquidation_safety": risk_gates["liquidation_safety"], "stress_risk_budget": stress_gates["risk_budget"], "stress_liquidation_safety": stress_gates["liquidation_safety"]},
        "decision": decision,
    }


def build_report() -> dict[str, Any]:
    frames = {symbol: build(symbol) for symbol in SYMBOLS}
    for frame in frames.values():
        frame.index = pd.to_datetime(frame.index, utc=True)
        frame.sort_index(inplace=True)
    scope_end = min(pd.Timestamp(frame.index.max()) for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=SCOPE_DAYS)
    modes = ("original", "pullback_flow", "pullback_nonnegative", "pullback_next_flow", "pullback_close_location")
    results = {mode: _evaluate(mode, frames, scope_start, scope_end) for mode in modes}
    return {
        "schema_version": "high_vol_long_h120_timing_repair_lab_v1",
        "candidate_id": "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "scope": {"start": scope_start, "end": scope_end, "days": SCOPE_DAYS, "symbols": list(SYMBOLS)},
        "contract": {"timeframe": "5m", "horizon_bars": HORIZON_BARS, "entry": "closed signal N -> next 5M open N+1", "leverage": LEVERAGE, "risk_budget_pct": RISK_BUDGET_PCT, "stop_atr": STOP_ATR, "break_even_rr": BREAK_EVEN_RR, "trailing_activation_rr": TRAILING_ACTIVATION_RR, "trailing_atr": TRAILING_ATR},
        "modes": results,
        "decision": "RESEARCH_MORE",
        "warning": "Earlier trigger candidates are diagnostic until all contract, stress and timing gates pass; no shadow bundle is emitted.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/high_vol_long_h120_timing_repair_180d_20260814.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)
    for mode, result in report["modes"].items():
        full = result["metrics"]["full"]
        stress = result["metrics"]["stress_30bps"]
        print(mode, result["events_by_symbol"], "full", round(full["net_return_bps"], 1), round(full["pf"] or 0, 3), round(full["max_dd_pct"], 2), "stress", round(stress["net_return_bps"], 1), round(stress["max_dd_pct"], 2), "leaders", [x["shift_bars"] for x in result["metrics"]["shifted_review"]["leaders"]])


if __name__ == "__main__":
    main()
