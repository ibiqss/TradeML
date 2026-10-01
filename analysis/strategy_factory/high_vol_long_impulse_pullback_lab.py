# -*- coding: utf-8 -*-
"""Causal high-volatility LONG impulse/pullback/reclaim research lab.

This is a research artifact for the 180-day active universe.  It intentionally
does not register a runtime component or promote a shadow bundle.  The setup
is observed on a closed 5M candle, the entry is the following 5M open, and the
exit/risk contract is shared with the regime completion pipeline.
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

from analysis.strategy_factory.high_vol_long_continuation_lab import long_variants
from analysis.strategy_factory.high_vol_state_transition_lab import SYMBOLS, build
from analysis.strategy_factory.regime_completion_pipeline import _monte_carlo, _replay, _shifted_review, _walk_forward
from analysis.strategy_factory.risk_contract import (
    DEFAULT_COST_BUFFER_PCT,
    DEFAULT_MAX_STOP_PCT,
    DEFAULT_WALLET_UTILIZATION,
    apply_risk_sizing,
)


SCOPE_DAYS = 180
HORIZON_BARS = 120
STOP_ATR = 3.5
BREAK_EVEN_RR = 1.5
TRAILING_ACTIVATION_RR = 2.0
TRAILING_ATR = 1.5
LEVERAGE = 10.0
RISK_BUDGET_PCT = 0.05
SHIFT_GRID = (-120, -96, -48, -24, -12, 12, 24, 48, 96, 120)


def _safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    return value


def _event_indices(frame: pd.DataFrame, scope_start: pd.Timestamp) -> list[int]:
    """Return causal pullback/reclaim signal indices for one symbol."""

    value = frame.copy()
    value.index = pd.to_datetime(value.index, utc=True)
    impulse = (
        (value["atr_rel288"] >= 1.20)
        & (value["ret48"] >= 0.015)
        & (value["close"] > value["high48_prev"])
        & (value["close_location"] >= 0.60)
        & (value["flow12"] >= 0.0)
    )
    events: list[int] = []
    last_exit = -10**9
    for index in np.flatnonzero(impulse.fillna(False).to_numpy()):
        if index <= last_exit or value.index[index] < scope_start:
            continue
        level = float(value["high48_prev"].iloc[index])
        peak = float(value["close"].iloc[index])
        if not np.isfinite(level + peak):
            continue
        for trigger in range(index + 1, min(index + 13, len(value) - 1)):
            pullback = (
                float(value["low"].iloc[trigger]) <= peak * 0.9975
                and float(value["close"].iloc[trigger]) >= level * 0.998
                and float(value["close"].iloc[trigger]) < peak
            )
            reclaim = (
                float(value["close"].iloc[trigger])
                > float(value["high"].iloc[max(0, trigger - 3) : trigger].max())
                and float(value["flow12"].iloc[trigger]) >= 0.02
            )
            if pullback and reclaim:
                events.append(trigger)
                last_exit = trigger + HORIZON_BARS - 1
                break
    return events


def _risk(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return apply_risk_sizing(
        rows,
        leverage=LEVERAGE,
        risk_budget_pct=RISK_BUDGET_PCT,
        wallet_utilization=DEFAULT_WALLET_UTILIZATION,
        cost_buffer_pct=DEFAULT_COST_BUFFER_PCT,
        max_stop_pct=DEFAULT_MAX_STOP_PCT,
    )[1]


def _replay_rows(frames: dict[str, pd.DataFrame], indices: dict[str, list[int]], *, scenario: str = "base", stress: float | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        valid = [index for index in indices[symbol] if 0 <= index + HORIZON_BARS < len(frame)]
        rows.extend(
            _replay(
                frame,
                valid,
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


def build_report() -> dict[str, Any]:
    frames = {symbol: build(symbol) for symbol in SYMBOLS}
    for frame in frames.values():
        frame.index = pd.to_datetime(frame.index, utc=True)
    scope_end = min(pd.Timestamp(frame.index.max()) for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=SCOPE_DAYS)
    indices = {symbol: _event_indices(frame, scope_start) for symbol, frame in frames.items()}
    rows = _replay_rows(frames, indices)
    risk_rows, risk_metrics, risk_gates = apply_risk_sizing(
        rows,
        leverage=LEVERAGE,
        risk_budget_pct=RISK_BUDGET_PCT,
        wallet_utilization=DEFAULT_WALLET_UTILIZATION,
        cost_buffer_pct=DEFAULT_COST_BUFFER_PCT,
        max_stop_pct=DEFAULT_MAX_STOP_PCT,
    )
    stress_rows = _replay_rows(frames, indices, scenario="stress", stress=30.0)
    stress_metrics = _risk(stress_rows)
    recent_rows = [row for row in risk_rows if pd.Timestamp(row["signal_time"]) >= scope_end - pd.Timedelta(days=120)]
    holdout_rows = [row for row in risk_rows if pd.Timestamp(row["signal_time"]) >= scope_end - pd.Timedelta(days=54)]
    shifted: dict[str, Any] = {}
    for shift in SHIFT_GRID:
        shifted_indices = {
            symbol: [index + shift for index in indices[symbol] if 0 <= index + shift + HORIZON_BARS < len(frames[symbol])]
            for symbol in SYMBOLS
        }
        shifted[ str(shift)] = _risk(_replay_rows(frames, shifted_indices))
    actual_net = float(risk_metrics["full"]["net_return_bps"])
    better_shifted = [shift for shift, value in shifted.items() if float(value["full"]["net_return_bps"]) >= actual_net]
    shifted_review = _shifted_review(
        {shift: value["full"] for shift, value in shifted.items()},
        risk_metrics["full"],
    )
    recent = _risk(recent_rows)
    holdout = _risk(holdout_rows)
    decision = "RESEARCH_MORE"
    if (
        not better_shifted
        and risk_gates["risk_budget"]["status"] == "PASS"
        and risk_gates["liquidation_safety"]["status"] == "PASS"
        and risk_metrics["full"]["net_return_bps"] > 6000
        and risk_metrics["full"]["max_dd_pct"] <= 10.0
    ):
        decision = "SHADOW_OBSERVATION_CANDIDATE"
    return {
        "schema_version": "high_vol_long_impulse_pullback_lab_v1",
        "candidate_id": "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "scope": {"start": scope_start, "end": scope_end, "days": SCOPE_DAYS, "symbols": list(SYMBOLS)},
        "mechanism": {
            "setup": "high-volatility 48-bar upside impulse above the prior 48-bar high",
            "trigger": "within 12 closed 5M bars, pullback holds the breakout level and closes above the prior 3-bar high with flow12 >= 2%",
            "entry": "next 5M open",
            "exit": {"horizon_bars": HORIZON_BARS, "stop_atr": STOP_ATR, "break_even_rr": BREAK_EVEN_RR, "trailing_activation_rr": TRAILING_ACTIVATION_RR, "trailing_atr": TRAILING_ATR},
            "risk": {"leverage": LEVERAGE, "risk_budget_pct": RISK_BUDGET_PCT},
        },
        "events_by_symbol": {symbol: len(value) for symbol, value in indices.items()},
        "metrics": {
            "full": risk_metrics["full"],
            "recent_120d": recent["full"],
            "holdout_54d": holdout["full"],
            "stress_30bps": stress_metrics["full"],
            "walk_forward": _walk_forward(rows),
            "monte_carlo": _monte_carlo(rows),
            "shifted": shifted,
            "better_shifted": better_shifted,
            "shifted_review": shifted_review,
        },
        "gates": {
            "risk_budget": risk_gates["risk_budget"],
            "liquidation_safety": risk_gates["liquidation_safety"],
            "risk_performance": risk_gates["risk_performance"],
            "shifted_review": {
                "status": shifted_review["status"],
                "leaders": shifted_review["leaders"],
                "reason": shifted_review["instruction"],
            },
        },
        "decision": decision,
        "warning": "Shifted controls are diagnostic only; a leading shift requires a separate causal hypothesis before shadow.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/high_vol_long_impulse_pullback_h120_180d_20260814.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(report["candidate_id"], report["decision"], report["metrics"]["full"], report["metrics"]["better_shifted"])
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
