# -*- coding: utf-8 -*-
"""Bias-free flow-confirmation comparison for the active H120 LONG sleeve.

The frozen H120 impulse/pullback/reclaim is the control.  This lab changes
only the observable flow confirmation and preserves the active SOL+ETH,
10x/5%-risk, H120 protective exit contract.  It is research-only and never
emits or mutates a shadow bundle.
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
from analysis.strategy_factory.high_vol_state_transition_lab import build  # noqa: E402
from analysis.strategy_factory.regime_completion_pipeline import (  # noqa: E402
    _monte_carlo,
    _random_timing,
    _replay,
    _shifted_review,
    _walk_forward,
)
from analysis.strategy_factory.risk_contract import (  # noqa: E402
    DEFAULT_COST_BUFFER_PCT,
    DEFAULT_MAX_STOP_PCT,
    DEFAULT_WALLET_UTILIZATION,
    apply_risk_sizing,
)


SYMBOLS = ("SOL", "ETH")
SCOPE_DAYS = 180
HOLDOUT_DAYS = 54
SHIFT_GRID = (-48, -24, -12, -6, -1, 1, 6, 12, 24, 48)
MODES = (
    "control_flow12",
    "signal_bar_delta_positive",
    "next_bar_delta_positive",
    "next_bar_delta_positive_hold",
)


def _safe(value: Any) -> Any:
    if isinstance(value, (np.bool_,)):
        return bool(value)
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


def _risk(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    return apply_risk_sizing(
        rows,
        leverage=LEVERAGE,
        risk_budget_pct=RISK_BUDGET_PCT,
        wallet_utilization=DEFAULT_WALLET_UTILIZATION,
        cost_buffer_pct=DEFAULT_COST_BUFFER_PCT,
        max_stop_pct=DEFAULT_MAX_STOP_PCT,
    )


def _risk_projection(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project annotated rows into wallet-return units for WF/MC."""

    projected: list[dict[str, Any]] = []
    for raw in rows:
        row = dict(raw)
        row["price_net_return_bps"] = float(row.get("net_return_bps", 0.0) or 0.0)
        row["net_return_bps"] = float(row.get("risk_return_bps", 0.0) or 0.0)
        projected.append(row)
    return projected


def _impulse_mask(frame: pd.DataFrame) -> pd.Series:
    return (
        (frame["atr_rel288"] >= 1.20)
        & (frame["ret48"] >= 0.015)
        & (frame["close"] > frame["high48_prev"])
        & (frame["close_location"] >= 0.60)
        & (frame["flow12"] >= 0.0)
    ).fillna(False)


def _event_indices(frame: pd.DataFrame, scope_start: pd.Timestamp, mode: str) -> list[int]:
    """Return causal signal candles; `_replay` enters at the following open."""

    if mode not in MODES:
        raise ValueError(f"unknown H120 flow confirmation mode: {mode}")
    value = frame.copy()
    value.index = pd.to_datetime(value.index, utc=True)
    events: list[int] = []
    last_exit = -10**9
    for impulse in np.flatnonzero(_impulse_mask(value).to_numpy()):
        impulse = int(impulse)
        if impulse <= last_exit or value.index[impulse] < scope_start:
            continue
        level = float(value["high48_prev"].iloc[impulse])
        peak = float(value["close"].iloc[impulse])
        if not np.isfinite(level + peak):
            continue
        chosen: int | None = None
        for trigger in range(impulse + 1, min(impulse + 13, len(value) - 2)):
            trigger_close = float(value["close"].iloc[trigger])
            reclaim_level = float(value["high"].iloc[max(0, trigger - 3) : trigger].max())
            pullback = (
                float(value["low"].iloc[trigger]) <= peak * 0.9975
                and trigger_close >= level * 0.998
                and trigger_close < peak
            )
            reclaim = trigger_close > reclaim_level and float(value["flow12"].iloc[trigger]) >= 0.02
            if not (pullback and reclaim):
                continue
            if mode == "control_flow12":
                chosen = trigger
            elif mode == "signal_bar_delta_positive":
                chosen = trigger if float(value["flow"].iloc[trigger]) > 0.0 else None
            else:
                confirm = trigger + 1
                flow_ok = float(value["flow"].iloc[confirm]) > 0.0
                if mode == "next_bar_delta_positive":
                    chosen = confirm if flow_ok else None
                else:
                    hold_ok = (
                        float(value["close"].iloc[confirm]) >= reclaim_level
                        and float(value["close"].iloc[confirm]) >= trigger_close
                    )
                    chosen = confirm if flow_ok and hold_ok else None
            # The first valid frozen reclaim belongs to this impulse.  If its
            # confirmation fails, do not reinterpret a later candle from the
            # same impulse as a new setup.
            break
        if chosen is not None and chosen > last_exit:
            events.append(chosen)
            last_exit = chosen + HORIZON_BARS - 1
    return events


def _rows(
    frames: dict[str, pd.DataFrame],
    events: dict[str, list[int]],
    *,
    scenario: str = "base",
    stress: float | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        symbol_rows = _replay(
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
        for row in symbol_rows:
            row["symbol"] = symbol
        rows.extend(symbol_rows)
    return sorted(rows, key=lambda row: (row["signal_time"], row.get("symbol", "")))


def _period(rows: list[dict[str, Any]], start: pd.Timestamp) -> list[dict[str, Any]]:
    return [row for row in rows if pd.Timestamp(row["signal_time"]) >= start]


def _evaluate(
    mode: str,
    frames: dict[str, pd.DataFrame],
    scope_start: pd.Timestamp,
    scope_end: pd.Timestamp,
) -> dict[str, Any]:
    events = {symbol: _event_indices(frame, scope_start, mode) for symbol, frame in frames.items()}
    rows = _rows(frames, events)
    risk_rows, metrics, gates = _risk(rows)
    stress_rows = _rows(frames, events, scenario="stress", stress=30.0)
    _, stress_metrics, stress_gates = _risk(stress_rows)

    shifted: dict[str, Any] = {}
    for shift in SHIFT_GRID:
        shifted_events = {
            symbol: [index + shift for index in indices if 0 <= index + shift + HORIZON_BARS < len(frames[symbol])]
            for symbol, indices in events.items()
        }
        _, shifted_metrics, _ = _risk(_rows(frames, shifted_events))
        shifted[str(shift)] = shifted_metrics["full"]
    shifted_review = _shifted_review(shifted, metrics["full"])

    random_by_symbol: dict[str, Any] = {}
    for symbol, frame in frames.items():
        eligible = [
            int(index)
            for index in np.flatnonzero(np.asarray(frame.index >= scope_start))
            if int(index) + HORIZON_BARS < len(frame)
        ]
        if len(eligible) > 600:
            eligible = [eligible[int(i)] for i in np.linspace(0, len(eligible) - 1, 600, dtype=int)]
        random_by_symbol[symbol] = _random_timing(
            frame,
            events[symbol],
            eligible,
            side="LONG",
            horizon=HORIZON_BARS,
            timeframe="5m",
            stop_atr_mult=STOP_ATR,
            break_even_rr=BREAK_EVEN_RR,
            trailing_activation_rr=TRAILING_ACTIVATION_RR,
            trailing_atr_mult=TRAILING_ATR,
            leverage=LEVERAGE,
            risk_budget_pct=RISK_BUDGET_PCT,
            required_context=("ohlcv", "oi", "aggtrade_flow"),
        )

    projected = _risk_projection(risk_rows)
    recent_rows = _period(risk_rows, scope_end - pd.Timedelta(days=120))
    holdout_rows = _period(risk_rows, scope_end - pd.Timedelta(days=HOLDOUT_DAYS))
    _, recent_metrics, _ = _risk(recent_rows)
    _, holdout_metrics, _ = _risk(holdout_rows)
    wf = _walk_forward(projected)
    mc = _monte_carlo(projected)
    random_pass = all(result.get("status") in {"PASS", "INSUFFICIENT"} for result in random_by_symbol.values())
    decision = "RESEARCH_MORE"
    if (
        metrics["full"]["net_return_bps"] > 0
        and metrics["full"]["max_dd_pct"] <= 10.0
        and recent_metrics["full"]["net_return_bps"] > 0
        and holdout_metrics["full"]["net_return_bps"] > 0
        and stress_metrics["full"]["net_return_bps"] > 0
        and stress_metrics["full"]["max_dd_pct"] <= 10.0
        and wf["status"] == "PASS"
        and mc["status"] == "PASS"
        and not shifted_review["leaders"]
        and random_pass
        and gates["risk_budget"]["status"] == "PASS"
        and gates["liquidation_safety"]["status"] == "PASS"
        and stress_gates["risk_budget"]["status"] == "PASS"
    ):
        decision = "SHADOW_OBSERVATION_CANDIDATE"
    return {
        "entry_contract": "N+1 open" if mode in {"control_flow12", "signal_bar_delta_positive"} else "confirmation N+1 close -> N+2 open",
        "events_by_symbol": {symbol: len(indices) for symbol, indices in events.items()},
        "event_times_by_symbol": {
            symbol: [frames[symbol].index[index].isoformat() for index in indices]
            for symbol, indices in events.items()
        },
        "metrics": {
            "full": metrics["full"],
            "recent_120d": recent_metrics["full"],
            "holdout_54d": holdout_metrics["full"],
            "stress_30bps": stress_metrics["full"],
            "walk_forward": wf,
            "monte_carlo": mc,
            "shifted_review": shifted_review,
            "random_timing_by_symbol": random_by_symbol,
        },
        "gates": {
            "risk_budget": gates["risk_budget"],
            "liquidation_safety": gates["liquidation_safety"],
            "stress_risk_budget": stress_gates["risk_budget"],
            "stress_liquidation_safety": stress_gates["liquidation_safety"],
        },
        "decision": decision,
    }


def build_report() -> dict[str, Any]:
    frames = {symbol: build(symbol) for symbol in SYMBOLS}
    for frame in frames.values():
        frame.index = pd.to_datetime(frame.index, utc=True)
        frame.sort_index(inplace=True)
    scope_end = min(pd.Timestamp(frame.index.max()) for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=SCOPE_DAYS)
    results = {mode: _evaluate(mode, frames, scope_start, scope_end) for mode in MODES}
    known_forward_signals = {
        "ETH": pd.Timestamp("2026-08-20T17:25:00Z"),
        "SOL": pd.Timestamp("2026-08-21T09:45:00Z"),
    }
    forward_filter: dict[str, dict[str, bool]] = {}
    for symbol, timestamp in known_forward_signals.items():
        forward_filter[symbol] = {}
        for mode, result in results.items():
            forward_filter[symbol][mode] = timestamp.isoformat() in result["event_times_by_symbol"][symbol]
    return {
        "schema_version": "high_vol_long_h120_flow_confirmation_lab_v1",
        "candidate_id": "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "scope": {
            "start": scope_start,
            "end": scope_end,
            "days": SCOPE_DAYS,
            "symbols": list(SYMBOLS),
        },
        "frozen_contract": {
            "timeframe": "5m",
            "horizon_bars": HORIZON_BARS,
            "stop_atr": STOP_ATR,
            "break_even_rr": BREAK_EVEN_RR,
            "trailing_activation_rr": TRAILING_ACTIVATION_RR,
            "trailing_atr": TRAILING_ATR,
            "leverage": LEVERAGE,
            "risk_budget_pct": RISK_BUDGET_PCT,
            "costs": "5bps fee + 5bps slippage per side; stress adds 30bps",
        },
        "hypotheses": {
            "control_flow12": "frozen reclaim with flow12 >= 2%; enter N+1",
            "signal_bar_delta_positive": "control plus signal candle delta_ratio > 0; enter N+1",
            "next_bar_delta_positive": "control then next closed candle delta_ratio > 0; enter N+2",
            "next_bar_delta_positive_hold": "next candle delta_ratio > 0 and closes above both reclaim level and trigger close; enter N+2",
        },
        "known_forward_loss_filter": forward_filter,
        "modes": results,
        "decision": "COMPARE_ONLY_NO_BUNDLE",
        "warning": "No mode may replace the frozen shadow candidate without a separate versioned run, contract validation and runtime adapter parity test.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--save",
        default="analysis/reports/high_vol_long_h120_flow_confirmation_180d_20260821.json",
    )
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)
    for mode, result in report["modes"].items():
        full = result["metrics"]["full"]
        stress = result["metrics"]["stress_30bps"]
        print(
            mode,
            result["events_by_symbol"],
            "full",
            round(full["net_return_bps"], 1),
            "pf",
            round(full["pf"] or 0.0, 3),
            "dd",
            round(full["max_dd_pct"], 2),
            "stress",
            round(stress["net_return_bps"], 1),
            "wf",
            result["metrics"]["walk_forward"]["status"],
            "mc",
            result["metrics"]["monte_carlo"]["status"],
            "shift_leaders",
            [item["shift_bars"] for item in result["metrics"]["shifted_review"]["leaders"]],
            result["decision"],
        )


if __name__ == "__main__":
    main()
