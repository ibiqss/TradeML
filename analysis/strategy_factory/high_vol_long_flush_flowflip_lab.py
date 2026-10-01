# -*- coding: utf-8 -*-
"""Research lab for a forced-flush/flow-flip LONG mechanism.

This lab deliberately tests a *different* mechanism from the parked H120
impulse family.  A high-volatility downside shock is treated as a possible
leverage flush, not as a continuation entry.  A failed breakdown (close back
above the prior 48-bar low) plus improving aggressive-flow and falling OI is
the confirmation.  BTC is context only; it is never traded by this candidate.

Every signal is observed on a closed 5M candle and entered at the next 5M
open through the contract-native replay engine.  The small variant table is
pre-registered for robustness research; it is not an optimizer and it never
creates a live configuration or shadow bundle.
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

from analysis.strategy_factory.high_vol_state_transition_lab import build
from analysis.strategy_factory.regime_completion_pipeline import (
    _monte_carlo,
    _replay,
    _shifted_review,
    _walk_forward,
)
from analysis.strategy_factory.risk_contract import (
    DEFAULT_COST_BUFFER_PCT,
    DEFAULT_MAX_STOP_PCT,
    DEFAULT_WALLET_UTILIZATION,
    apply_risk_sizing,
    risk_profile,
)


SCOPE_DAYS = 180
RECENT_DAYS = 120
HOLDOUT_DAYS = 54
TIMEFRAME = "5m"
HORIZON_BARS = 96
STOP_ATR = 3.5
BREAK_EVEN_RR = 1.5
TRAILING_ACTIVATION_RR = 2.0
TRAILING_ATR = 1.5
LEVERAGE = 10.0
RISK_BUDGET_PCT = 0.05
LOCAL_COOLDOWN_BARS = HORIZON_BARS
GLOBAL_COOLDOWN_BARS = 144  # 12 hours; one shared high-vol LONG sleeve cap.
TRADED_SYMBOLS = ("SOL", "ETH")
SHIFT_GRID = (-96, -48, -24, -12, -6, -1, 1, 6, 12, 24, 48, 96)


VARIANTS: dict[str, dict[str, float | str]] = {
    # The mechanism hypothesis chosen before looking at the exit results.
    "base_btc_delev": {"context": "base", "ret48": -0.010, "oi48": -0.002, "flow12": 0.020, "close_location": 0.60},
    # Pre-registered hardening checks: one condition is strengthened at a time.
    "strict_flow": {"context": "base", "ret48": -0.010, "oi48": -0.002, "flow12": 0.030, "close_location": 0.60},
    "strict_oi": {"context": "base", "ret48": -0.010, "oi48": -0.003, "flow12": 0.020, "close_location": 0.60},
    "strict_btc": {"context": "strict_btc", "ret48": -0.010, "oi48": -0.002, "flow12": 0.020, "close_location": 0.60},
    "strict_flush": {"context": "base", "ret48": -0.015, "oi48": -0.005, "flow12": 0.020, "close_location": 0.60},
    "strong_reclaim": {"context": "base", "ret48": -0.010, "oi48": -0.002, "flow12": 0.020, "close_location": 0.70},
    # A distinct causal timing hypothesis: the flush/reclaim is setup on N-1;
    # flow improvement and a one-candle hold confirm it on N, then entry is
    # still N+1.  This is not the oracle -1 shift.
    "delayed_flow_confirm": {"context": "base", "ret48": -0.010, "oi48": -0.002, "flow12": 0.020, "close_location": 0.60, "mode": "delayed"},
    "book_bid_absorption": {"context": "strict_btc", "ret48": -0.010, "oi48": -0.002, "flow12": 0.020, "close_location": 0.60, "confirm": "book"},
    "book_replenishment": {"context": "strict_btc", "ret48": -0.010, "oi48": -0.002, "flow12": 0.020, "close_location": 0.60, "confirm": "replenished"},
    "negative_funding": {"context": "strict_btc", "ret48": -0.010, "oi48": -0.002, "flow12": 0.020, "close_location": 0.60, "confirm": "funding"},
    "base_negative_funding": {"context": "base", "ret48": -0.010, "oi48": -0.002, "flow12": 0.020, "close_location": 0.60, "confirm": "funding"},
}


def _safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return value


def _context_mask(btc: pd.DataFrame, context: str) -> pd.Series:
    if context == "strict_btc":
        return (btc["ret48"] <= -0.010) & (btc["oi48"] <= -0.002)
    return (btc["ret48"] <= -0.005) & (btc["oi48"] <= -0.002)


def _raw_signal(frame: pd.DataFrame, btc_context: pd.Series, cfg: dict[str, float | str]) -> pd.Series:
    """Return a closed-candle signal; no future bar is inspected here."""

    setup = (
        (frame["atr_rel288"] >= 1.20)
        & (frame["ret48"] <= float(cfg["ret48"]))
        & (frame["oi48"] <= float(cfg["oi48"]))
    )
    sweep = frame["low"] <= frame["low48_prev"]
    reclaim = (
        sweep
        & (frame["close"] > frame["low48_prev"])
        & (frame["close_location"] >= float(cfg["close_location"]))
    )
    # flow_flip_up means the current closed 12-bar flow average has improved
    # relative to the previous 12-bar average.  It is causal at this candle.
    flow = frame["flow_flip_up"] & (frame["flow12"] >= float(cfg["flow12"]))
    context = btc_context.reindex(frame.index, method="ffill").fillna(False)
    confirmation = pd.Series(True, index=frame.index)
    if cfg.get("confirm") == "book":
        confirmation = frame["book_bid_side"]
    elif cfg.get("confirm") == "replenished":
        confirmation = frame["book_bid_side"] & frame["book_bid_replenished"]
    elif cfg.get("confirm") == "funding":
        confirmation = frame["funding_rate"] <= 0
    if cfg.get("mode") == "delayed":
        prior_setup = setup.shift(1).fillna(False) & reclaim.shift(1).fillna(False)
        hold = (frame["close"] > frame["close"].shift(1)) & (frame["low"] >= frame["low"].shift(1))
        return (prior_setup & flow & hold & context & confirmation).fillna(False)
    return (setup & reclaim & flow & context & confirmation).fillna(False)


def _local_events(frame: pd.DataFrame, signal: pd.Series, scope_start: pd.Timestamp) -> list[int]:
    candidates = [int(i) for i in np.flatnonzero(signal.to_numpy()) if frame.index[int(i)] >= scope_start]
    chosen: list[int] = []
    last = -10**9
    for index in candidates:
        if index - last >= LOCAL_COOLDOWN_BARS:
            chosen.append(index)
            last = index
    return chosen


def _global_cap(
    events_by_symbol: dict[str, list[int]],
    frames: dict[str, pd.DataFrame],
) -> dict[str, list[int]]:
    """Apply a deterministic portfolio-level 12h cap without lookahead."""

    candidates = sorted(
        ((frames[symbol].index[index], symbol, index) for symbol, indices in events_by_symbol.items() for index in indices),
        key=lambda item: (item[0], item[1]),
    )
    accepted: list[tuple[pd.Timestamp, str, int]] = []
    for timestamp, symbol, index in candidates:
        if accepted and timestamp - accepted[-1][0] < pd.Timedelta(minutes=5 * GLOBAL_COOLDOWN_BARS):
            continue
        accepted.append((timestamp, symbol, index))
    out = {symbol: [] for symbol in events_by_symbol}
    for _, symbol, index in accepted:
        out[symbol].append(index)
    return out


def _replay_rows(
    frames: dict[str, pd.DataFrame],
    events: dict[str, list[int]],
    *,
    scenario: str = "base",
    stress: float | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for symbol in TRADED_SYMBOLS:
        frame = frames[symbol]
        valid = [i for i in events.get(symbol, []) if 0 <= i + HORIZON_BARS < len(frame)]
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
                timeframe=TIMEFRAME,
                leverage=LEVERAGE,
                required_context=("ohlcv", "oi", "aggtrade_flow"),
                scenario=scenario,
                stress=stress,
            )
        )
    return sorted(rows, key=lambda row: row["signal_time"])


def _risk(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    return apply_risk_sizing(
        rows,
        leverage=LEVERAGE,
        risk_budget_pct=RISK_BUDGET_PCT,
        wallet_utilization=DEFAULT_WALLET_UTILIZATION,
        cost_buffer_pct=DEFAULT_COST_BUFFER_PCT,
        max_stop_pct=DEFAULT_MAX_STOP_PCT,
    )


def _early_reclaim_events(frames: dict[str, pd.DataFrame], cfg: dict[str, float | str], btc: pd.DataFrame, scope_start: pd.Timestamp) -> dict[str, list[int]]:
    """Test a genuine pre-trigger, rather than relabelling a shift.

    A ``-1`` control is only actionable when the preceding closed candle had
    observable setup evidence.  The least assumptive hypothesis is therefore
    the same shock/reclaim/context, but with *non-negative* flow and without
    requiring the later flow-flip confirmation.  It is evaluated as its own
    signal series; it never copies the future event index backwards.
    """

    context = _context_mask(btc, str(cfg["context"]))
    out: dict[str, list[int]] = {}
    for symbol in TRADED_SYMBOLS:
        frame = frames[symbol]
        setup = (
            (frame["atr_rel288"] >= 1.20)
            & (frame["ret48"] <= float(cfg["ret48"]))
            & (frame["oi48"] <= float(cfg["oi48"]))
        )
        sweep = frame["low"] <= frame["low48_prev"]
        reclaim = sweep & (frame["close"] > frame["low48_prev"]) & (frame["close_location"] >= float(cfg["close_location"]))
        pretrigger = setup & reclaim & (frame["flow12"] >= 0.0) & context.reindex(frame.index, method="ffill").fillna(False)
        out[symbol] = _local_events(frame, pretrigger.fillna(False), scope_start)
    return _global_cap(out, frames)


def _evaluate_variant(name: str, cfg: dict[str, float | str], frames: dict[str, pd.DataFrame], btc: pd.DataFrame, scope_start: pd.Timestamp, scope_end: pd.Timestamp) -> dict[str, Any]:
    context = _context_mask(btc, str(cfg["context"]))
    raw = {symbol: _raw_signal(frames[symbol], context, cfg) for symbol in TRADED_SYMBOLS}
    local = {symbol: _local_events(frames[symbol], raw[symbol], scope_start) for symbol in TRADED_SYMBOLS}
    events = _global_cap(local, frames)
    rows = _replay_rows(frames, events)
    risk_rows, risk_metrics, risk_gates = _risk(rows)
    stress_rows = _replay_rows(frames, events, scenario="stress", stress=30.0)
    _, stress_metrics, stress_gates = _risk(stress_rows)
    recent_rows = [row for row in risk_rows if pd.Timestamp(row["signal_time"]) >= scope_end - pd.Timedelta(days=RECENT_DAYS)]
    holdout_rows = [row for row in risk_rows if pd.Timestamp(row["signal_time"]) >= scope_end - pd.Timedelta(days=HOLDOUT_DAYS)]

    shifted: dict[str, Any] = {}
    for shift in SHIFT_GRID:
        shifted_events = {symbol: [i + shift for i in indices if 0 <= i + shift + HORIZON_BARS < len(frames[symbol])] for symbol, indices in events.items()}
        shifted_rows = _replay_rows(frames, shifted_events)
        shifted[ str(shift)] = _risk(shifted_rows)[1]["full"]
    shifted_review = _shifted_review(shifted, risk_metrics["full"])

    early_events = _early_reclaim_events(frames, cfg, btc, scope_start)
    early_rows = _replay_rows(frames, early_events)
    _, early_metrics, _ = _risk(early_rows)

    better_shifted = [int(item["shift_bars"]) for item in shifted_review["leaders"]]
    base = risk_metrics["full"]
    stress = stress_metrics["full"]
    # Shadow is deliberately conservative: the observation package may only
    # be emitted when both base and stress risk are bounded and no unresolved
    # leading-timing control remains.  The current lab will normally return
    # RESEARCH_MORE, which is the intended honest outcome.
    decision = "RESEARCH_MORE"
    if (
        not better_shifted
        and early_metrics["full"]["net_return_bps"] <= base["net_return_bps"]
        and base["net_return_bps"] > 0
        and base["max_dd_pct"] <= 10.0
        and stress["net_return_bps"] > 0
        and stress["max_dd_pct"] <= 10.0
        and risk_gates["risk_budget"]["status"] == "PASS"
        and risk_gates["liquidation_safety"]["status"] == "PASS"
        and stress_gates["risk_budget"]["status"] == "PASS"
        and _walk_forward(risk_rows)["status"] == "PASS"
        and _monte_carlo(risk_rows)["status"] == "PASS"
    ):
        decision = "SHADOW_OBSERVATION_CANDIDATE"
    return {
        "variant": name,
        "parameters": cfg,
        "events_by_symbol": {symbol: len(events.get(symbol, [])) for symbol in TRADED_SYMBOLS},
        "metrics": {
            "full": risk_metrics["full"],
            "recent_120d": _risk(recent_rows)[1]["full"],
            "holdout_54d": _risk(holdout_rows)[1]["full"],
            "stress_30bps": stress_metrics["full"],
            "walk_forward": _walk_forward(risk_rows),
            "monte_carlo": _monte_carlo(risk_rows),
            "shifted_review": shifted_review,
            "causal_pretrigger_reclaim_no_flowflip": early_metrics["full"],
        },
        "gates": {
            "risk_budget": risk_gates["risk_budget"],
            "liquidation_safety": risk_gates["liquidation_safety"],
            "stress_risk_budget": stress_gates["risk_budget"],
            "stress_liquidation_safety": stress_gates["liquidation_safety"],
            "shifted_review": {"status": shifted_review["status"], "leaders": better_shifted},
        },
        "decision": decision,
        "risk_profile": risk_profile(leverage=LEVERAGE, risk_budget_pct=RISK_BUDGET_PCT, wallet_utilization=DEFAULT_WALLET_UTILIZATION, cost_buffer_pct=DEFAULT_COST_BUFFER_PCT, max_stop_pct=DEFAULT_MAX_STOP_PCT),
    }


def build_report() -> dict[str, Any]:
    frames_all = {symbol: build(symbol) for symbol in ("SOL", "BTC", "ETH")}
    for symbol, frame in frames_all.items():
        frame.index = pd.to_datetime(frame.index, utc=True)
        frame.attrs["symbol"] = symbol
        frame.attrs["timeframe"] = TIMEFRAME
    frames = {symbol: frames_all[symbol] for symbol in TRADED_SYMBOLS}
    btc = frames_all["BTC"]
    scope_end = min(pd.Timestamp(frame.index.max()) for frame in frames_all.values())
    scope_start = scope_end - pd.Timedelta(days=SCOPE_DAYS)
    results = [_evaluate_variant(name, cfg, frames, btc, scope_start, scope_end) for name, cfg in VARIANTS.items()]
    results.sort(key=lambda item: (float(item["metrics"]["stress_30bps"]["net_return_bps"]), float(item["metrics"]["full"]["net_return_bps"])), reverse=True)
    best = results[0] if results else None
    return {
        "schema_version": "high_vol_long_flush_flowflip_lab_v1",
        "candidate_id": "HIGH_VOL_LONG_FLUSH_FLOWFLIP_SOL_ETH_5M_H96",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "scope": {"start": scope_start, "end": scope_end, "days": SCOPE_DAYS, "traded_symbols": list(TRADED_SYMBOLS), "context_symbol": "BTC"},
        "execution": {"timeframe": TIMEFRAME, "horizon_bars": HORIZON_BARS, "entry": "closed signal candle N -> next 5M open N+1", "leverage": LEVERAGE, "risk_budget_pct": RISK_BUDGET_PCT, "global_cooldown_bars": GLOBAL_COOLDOWN_BARS, "cost": {"base_bps": 20.0, "stress_extra_bps": 30.0}},
        "mechanism": {
            "setup": "5M high-volatility downside shock with falling OI, interpreted as forced long deleveraging",
            "trigger": "current closed candle sweeps prior 48-bar low, closes back above it, flow12 flips higher and clears threshold",
            "confirmation": "BTC 48-bar downside/deleveraging context; BTC is context only",
            "invalidation": "no reclaim, no OI capitulation, stale/missing context, or gap in closed candles",
            "exit": {"horizon_bars": HORIZON_BARS, "stop_atr": STOP_ATR, "break_even_rr": BREAK_EVEN_RR, "trailing_activation_rr": TRAILING_ACTIVATION_RR, "trailing_atr": TRAILING_ATR},
        },
        "variants": results,
        "best_by_stress": best["variant"] if best else None,
        "decision": "SHADOW_OBSERVATION_CANDIDATE" if any(item["decision"] == "SHADOW_OBSERVATION_CANDIDATE" for item in results) else "RESEARCH_MORE",
        "warning": "This lab is a research artifact. A shifted lead is diagnostic until the explicit early-causal replay explains it; no shadow bundle is emitted here.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/high_vol_long_flush_flowflip_180d_20260814.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print(report["candidate_id"], report["decision"], "best", report["best_by_stress"])
    for item in report["variants"]:
        full = item["metrics"]["full"]
        stress = item["metrics"]["stress_30bps"]
        print(item["variant"], item["events_by_symbol"], "full", round(full["net_return_bps"], 1), round(full["pf"] or 0, 3), round(full["max_dd_pct"], 2), "stress", round(stress["net_return_bps"], 1), round(stress["max_dd_pct"], 2), item["decision"], "shift", [x["shift_bars"] for x in item["metrics"]["shifted_review"]["leaders"]])
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
