# -*- coding: utf-8 -*-
"""Causal audit for leading shifted controls in the high-vol LONG sleeve.

The H120 impulse/pullback/reclaim candidate has stronger -12/-24/-48 bar
controls.  This lab does not promote those controls.  It tests whether an
earlier, observable mechanism can reproduce the lead without using the future
reclaim event:

* market entry on every qualifying impulse;
* a breakout-level limit/retest entry;
* the same limit entry with a closed-candle reclaim confirmation;
* an OI-constrained impulse market entry.

All variants use the contract-native next-open replay for exits and the same
10x / 5% wallet-risk sizing contract.  A positive shifted result remains a
diagnostic until one of these causal variants survives the same risk and
robustness review.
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
    _risk,
)
from analysis.strategy_factory.high_vol_state_transition_lab import SYMBOLS, build  # noqa: E402
from analysis.strategy_factory.regime_completion_pipeline import _replay  # noqa: E402


SCOPE_DAYS = 180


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


def _non_overlap(indices: list[int], horizon: int = HORIZON_BARS) -> list[int]:
    chosen: list[int] = []
    last_exit = -10**9
    for index in sorted(set(int(item) for item in indices)):
        if index > last_exit:
            chosen.append(index)
            last_exit = index + int(horizon) - 1
    return chosen


def _impulse_indices(
    frame: pd.DataFrame,
    scope_start: pd.Timestamp,
    *,
    oi_max: float | None = None,
) -> list[int]:
    mask = (
        (frame["atr_rel288"] >= 1.20)
        & (frame["ret48"] >= 0.015)
        & (frame["close"] > frame["high48_prev"])
        & (frame["close_location"] >= 0.60)
        & (frame["flow12"] >= 0.0)
    )
    if oi_max is not None:
        mask &= pd.to_numeric(frame["oi48"], errors="coerce") <= float(oi_max)
    eligible = np.flatnonzero((mask & (frame.index >= scope_start)).fillna(False).to_numpy())
    eligible = [int(index) for index in eligible if int(index) + HORIZON_BARS < len(frame)]
    return _non_overlap(eligible)


def _limit_events(
    frame: pd.DataFrame,
    scope_start: pd.Timestamp,
    *,
    window_bars: int = 12,
    confirm_reclaim: bool = False,
) -> list[tuple[int, float]]:
    """Place a limit at the prior breakout level after a causal impulse."""

    impulses = _impulse_indices(frame, scope_start)
    events: list[tuple[int, float]] = []
    last_exit = -10**9
    for impulse in impulses:
        level = float(frame["high48_prev"].iloc[impulse])
        if not np.isfinite(level):
            continue
        fill: int | None = None
        for index in range(impulse + 1, min(impulse + 1 + int(window_bars), len(frame) - 1)):
            touched = float(frame["low"].iloc[index]) <= level
            reclaimed = float(frame["close"].iloc[index]) >= level and float(frame["flow12"].iloc[index]) >= 0.0
            if touched and (not confirm_reclaim or reclaimed):
                fill = index
                break
        if fill is not None and fill > last_exit and fill + HORIZON_BARS < len(frame):
            events.append((fill, level))
            last_exit = fill + HORIZON_BARS - 1
    return events


def _replay_events(
    frames: dict[str, pd.DataFrame],
    events: dict[str, list[tuple[int, float | None]]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for symbol, frame in frames.items():
        current = frame.copy()
        signals: list[int] = []
        for entry_index, entry_price in events.get(symbol, []):
            if entry_index <= 0 or entry_index + HORIZON_BARS >= len(current):
                continue
            if entry_price is not None:
                current.iloc[entry_index, current.columns.get_loc("open")] = float(entry_price)
            signals.append(int(entry_index) - 1)
        counts[symbol] = len(signals)
        rows.extend(
            _replay(
                current,
                signals,
                side="LONG",
                horizon=HORIZON_BARS,
                stop_atr_mult=STOP_ATR,
                break_even_rr=BREAK_EVEN_RR,
                trailing_activation_rr=TRAILING_ACTIVATION_RR,
                trailing_atr_mult=TRAILING_ATR,
                timeframe="5m",
                leverage=LEVERAGE,
                required_context=("ohlcv", "oi", "aggtrade_flow"),
            )
        )
    return sorted(rows, key=lambda row: row["signal_time"]), counts


def _metrics(rows: list[dict[str, Any]], scope_end: pd.Timestamp) -> dict[str, Any]:
    risk = _risk(rows)["full"]
    recent = [row for row in rows if pd.Timestamp(row["signal_time"]) >= scope_end - pd.Timedelta(days=120)]
    holdout = [row for row in rows if pd.Timestamp(row["signal_time"]) >= scope_end - pd.Timedelta(days=54)]
    return {
        "full": risk,
        "recent_120d": _risk(recent)["full"],
        "holdout_54d": _risk(holdout)["full"],
    }


def build_report() -> dict[str, Any]:
    frames = {symbol: build(symbol) for symbol in SYMBOLS}
    for frame in frames.values():
        frame.index = pd.to_datetime(frame.index, utc=True)
        frame.sort_index(inplace=True)
    scope_end = min(pd.Timestamp(frame.index.max()) for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=SCOPE_DAYS)

    hypotheses: dict[str, dict[str, Any]] = {}
    impulse_events = {
        # The impulse is observed only after its close.  Contract-native entry
        # is therefore the following candle open, not the impulse candle open.
        symbol: [(index + 1, None) for index in _impulse_indices(frame, scope_start) if index + 1 + HORIZON_BARS < len(frame)]
        for symbol, frame in frames.items()
    }
    hypotheses["impulse_market"] = {"events": impulse_events, "description": "every qualifying impulse, next 5M open"}
    hypotheses["impulse_oi48_le_1pct"] = {
        "events": {
            symbol: [(index + 1, None) for index in _impulse_indices(frame, scope_start, oi_max=0.01) if index + 1 + HORIZON_BARS < len(frame)]
            for symbol, frame in frames.items()
        },
        "description": "impulse with no more than 1% 48-bar OI expansion",
    }
    hypotheses["breakout_level_limit"] = {
        "events": {symbol: _limit_events(frame, scope_start) for symbol, frame in frames.items()},
        "description": "breakout-level limit fill within 12 bars",
    }
    hypotheses["breakout_level_limit_reclaim"] = {
        "events": {symbol: _limit_events(frame, scope_start, confirm_reclaim=True) for symbol, frame in frames.items()},
        "description": "breakout-level limit fill plus same-bar flow/reclaim confirmation",
    }

    results: dict[str, Any] = {}
    for name, spec in hypotheses.items():
        rows, counts = _replay_events(frames, spec["events"])
        metrics = _metrics(rows, scope_end)
        results[name] = {
            "description": spec["description"],
            "events_by_symbol": counts,
            "metrics": metrics,
            "risk_status": {
                "max_dd_pct": metrics["full"].get("max_dd_pct"),
                "risk_budget_violation_count": _risk(rows)["full"].get("risk_budget_violation_count", 0),
            },
            "decision": "RESEARCH_MORE",
        }

    return {
        "schema_version": "high_vol_long_shifted_causal_lab_v1",
        "candidate_id": "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "scope": {"start": scope_start, "end": scope_end, "days": SCOPE_DAYS, "symbols": list(SYMBOLS)},
        "contract": {
            "timeframe": "5m",
            "horizon_bars": HORIZON_BARS,
            "leverage": LEVERAGE,
            "risk_budget_pct": RISK_BUDGET_PCT,
            "stop_atr": STOP_ATR,
            "break_even_rr": BREAK_EVEN_RR,
            "trailing_activation_rr": TRAILING_ACTIVATION_RR,
            "trailing_atr": TRAILING_ATR,
        },
        "results": results,
        "interpretation": {
            "status": "RESEARCH_MORE",
            "reason": (
                "The earlier timing lead must be reconstructed causally. "
                "These variants are diagnostic and do not create a shadow bundle."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/high_vol_long_shifted_causal_180d_20260814.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)
    for name, result in report["results"].items():
        full = result["metrics"]["full"]
        print(name, result["events_by_symbol"], full)


if __name__ == "__main__":
    main()
