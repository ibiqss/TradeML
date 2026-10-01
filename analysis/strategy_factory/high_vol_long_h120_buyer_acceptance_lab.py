# -*- coding: utf-8 -*-
"""Buyer-acceptance filters for the active H120 high-vol LONG mechanism.

Positive taker delta is not sufficient evidence that buyers won the auction.
This research-only lab freezes the original H120 signals and tests whether
aggressive buying (a) produced normal causal price impact and (b) achieved
acceptance above the latest qualifying impulse's breakout level.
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

from analysis.strategy_factory.high_vol_long_h120_flow_confirmation_lab import (  # noqa: E402
    HOLDOUT_DAYS,
    SHIFT_GRID,
    SYMBOLS,
    _period,
    _risk,
    _risk_projection,
    _rows,
    _safe,
)
from analysis.strategy_factory.high_vol_long_impulse_pullback_lab import (  # noqa: E402
    HORIZON_BARS,
    LEVERAGE,
    RISK_BUDGET_PCT,
    _event_indices as frozen_event_indices,
)
from analysis.strategy_factory.high_vol_state_transition_lab import build  # noqa: E402
from analysis.strategy_factory.regime_completion_pipeline import (  # noqa: E402
    _monte_carlo,
    _random_timing,
    _shifted_review,
    _walk_forward,
)


SCOPE_DAYS = 180
MODES = (
    "control",
    "latest_impulse_acceptance",
    "causal_price_flow_efficiency",
    "latest_impulse_plus_efficiency",
)


def _impulse_mask(frame: pd.DataFrame) -> pd.Series:
    return (
        (frame["atr_rel288"] >= 1.20)
        & (frame["ret48"] >= 0.015)
        & (frame["close"] > frame["high48_prev"])
        & (frame["close_location"] >= 0.60)
        & (frame["flow12"] >= 0.0)
    ).fillna(False)


def _acceptance_features(frame: pd.DataFrame) -> pd.DataFrame:
    value = frame.copy()
    ret1 = pd.to_numeric(value["close"], errors="coerce").pct_change()
    flow = pd.to_numeric(value["flow"], errors="coerce")
    # Restrict the benchmark to meaningfully aggressive positive-flow bars so
    # near-zero denominators cannot manufacture enormous efficiency values.
    efficiency = ret1.where(flow > 0.05) / flow.where(flow > 0.05)
    value["buyer_price_flow_efficiency"] = efficiency
    value["buyer_efficiency_median_288"] = efficiency.rolling(288, min_periods=72).median().shift(1)
    value["buyer_efficiency_accept"] = (
        (flow > 0.05)
        & (ret1 > 0.0)
        & (value["close"] > value["open"])
        & (value["close_location"] >= 0.60)
        & (value["buyer_price_flow_efficiency"] >= value["buyer_efficiency_median_288"])
    ).fillna(False)

    impulse = _impulse_mask(value).to_numpy(dtype=bool)
    latest_levels = np.full(len(value), np.nan, dtype=float)
    for signal in range(len(value)):
        candidates = np.flatnonzero(impulse[max(0, signal - 12) : signal])
        if len(candidates):
            latest_impulse = max(0, signal - 12) + int(candidates[-1])
            latest_levels[signal] = float(value["high48_prev"].iloc[latest_impulse])
    value["latest_impulse_breakout_level"] = latest_levels
    # The original pullback contract allows a 0.2% tolerance around its
    # breakout level. Preserve that declared tolerance for the latest level.
    value["latest_impulse_accept"] = (
        value["latest_impulse_breakout_level"].notna()
        & (value["close"] >= value["latest_impulse_breakout_level"] * 0.998)
    ).fillna(False)
    return value


def _filtered_events(frame: pd.DataFrame, scope_start: pd.Timestamp, mode: str) -> list[int]:
    if mode not in MODES:
        raise ValueError(f"unknown buyer-acceptance mode: {mode}")
    value = _acceptance_features(frame)
    control = frozen_event_indices(value, scope_start)
    if mode == "control":
        return control
    chosen: list[int] = []
    for index in control:
        latest_ok = bool(value["latest_impulse_accept"].iloc[index])
        efficiency_ok = bool(value["buyer_efficiency_accept"].iloc[index])
        if mode == "latest_impulse_acceptance" and latest_ok:
            chosen.append(index)
        elif mode == "causal_price_flow_efficiency" and efficiency_ok:
            chosen.append(index)
        elif mode == "latest_impulse_plus_efficiency" and latest_ok and efficiency_ok:
            chosen.append(index)
    return chosen


def _evaluate(
    mode: str,
    frames: dict[str, pd.DataFrame],
    scope_start: pd.Timestamp,
    scope_end: pd.Timestamp,
) -> dict[str, Any]:
    events = {symbol: _filtered_events(frame, scope_start, mode) for symbol, frame in frames.items()}
    rows = _rows(frames, events)
    risk_rows, metrics, gates = _risk(rows)
    _, stress_metrics, stress_gates = _risk(_rows(frames, events, scenario="stress", stress=30.0))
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
            stop_atr_mult=3.5,
            break_even_rr=1.5,
            trailing_activation_rr=2.0,
            trailing_atr_mult=1.5,
            leverage=LEVERAGE,
            risk_budget_pct=RISK_BUDGET_PCT,
            required_context=("ohlcv", "oi", "aggtrade_flow"),
        )

    _, recent_metrics, _ = _risk(_period(risk_rows, scope_end - pd.Timedelta(days=120)))
    _, holdout_metrics, _ = _risk(_period(risk_rows, scope_end - pd.Timedelta(days=HOLDOUT_DAYS)))
    projected = _risk_projection(risk_rows)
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
    known_signals = {
        "ETH": pd.Timestamp("2026-08-20T17:25:00Z"),
        "SOL": pd.Timestamp("2026-08-21T09:45:00Z"),
    }
    fake_filter: dict[str, dict[str, bool]] = {}
    diagnostics: dict[str, Any] = {}
    for symbol, timestamp in known_signals.items():
        fake_filter[symbol] = {
            mode: timestamp.isoformat() not in result["event_times_by_symbol"][symbol]
            for mode, result in results.items()
        }
        value = _acceptance_features(frames[symbol])
        row = value.loc[timestamp]
        diagnostics[symbol] = {
            "signal_time": timestamp,
            "delta_ratio": row["flow"],
            "close_location": row["close_location"],
            "price_flow_efficiency": row["buyer_price_flow_efficiency"],
            "prior_efficiency_median_288": row["buyer_efficiency_median_288"],
            "latest_impulse_breakout_level": row["latest_impulse_breakout_level"],
            "signal_close": row["close"],
            "latest_impulse_accept": row["latest_impulse_accept"],
            "buyer_efficiency_accept": row["buyer_efficiency_accept"],
        }
    return {
        "schema_version": "high_vol_long_h120_buyer_acceptance_lab_v1",
        "candidate_id": "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "scope": {"start": scope_start, "end": scope_end, "days": SCOPE_DAYS, "symbols": list(SYMBOLS)},
        "hypotheses": {
            "latest_impulse_acceptance": "signal close remains within the frozen 0.2% tolerance of the latest qualifying impulse breakout",
            "causal_price_flow_efficiency": "positive taker flow produces positive candle/close response with efficiency at or above its prior 288-bar median",
            "latest_impulse_plus_efficiency": "both independent buyer-acceptance conditions pass",
        },
        "known_forward_fake_filtered": fake_filter,
        "known_forward_diagnostics": diagnostics,
        "modes": results,
        "decision": "COMPARE_ONLY_NO_BUNDLE",
        "warning": "No active shadow artifact is mutated by this lab.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--save",
        default="analysis/reports/high_vol_long_h120_buyer_acceptance_180d_20260821.json",
    )
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)
    for mode, result in report["modes"].items():
        full = result["metrics"]["full"]
        recent = result["metrics"]["recent_120d"]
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
            "recent",
            round(recent["net_return_bps"], 1),
            "stress",
            round(stress["net_return_bps"], 1),
            "wf/mc",
            result["metrics"]["walk_forward"]["status"],
            result["metrics"]["monte_carlo"]["status"],
            "leaders",
            [item["shift_bars"] for item in result["metrics"]["shifted_review"]["leaders"]],
        )


if __name__ == "__main__":
    main()
