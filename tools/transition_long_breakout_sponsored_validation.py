# -*- coding: utf-8 -*-
"""Research-only canonical validation of a sponsored Transition breakout.

This is deliberately separate from ``breakout_short_cover``.  The mechanism
requires an upside range acceptance with constructive flow and *non-declining
open interest* (new participation/sponsorship), plus peer support.  It is
pooled across BTC/ETH/SOL but never unions another mechanism and never writes
a candidate, bundle, live config, or shadow state.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
)
from tools.transition_episode_long_search import SYMBOLS, _load_frames, _prepare  # noqa: E402


REPORT_VERSION = "transition_long_breakout_sponsored_validation_v1"
REGIME = "TRANSITION"
WINDOWS = (24,)
HORIZONS = (1440, 2160, 2880, 3600)
PARAM_GRID = tuple(
    (rr, cl, flow)
    for rr in (1.0, 1.10)
    for cl in (0.55, 0.60)
    for flow in (-0.02, 0.0)
)


def _signals(frame: pd.DataFrame, rr: float, cl: float, flow: float, window: int, start: pd.Timestamp) -> pd.Series:
    condition = (
        (frame["close"] > frame["high48_prev"])
        & (frame["close_location"] >= cl)
        & (frame["range_ratio"] >= rr)
        & (frame["rvol20"] >= 1.0)
        & (frame["flow_delta"] >= flow)
        & (frame["oi_pct_6"] >= 0.0)
        & (frame["peer_basket_return_24"] >= 0.0)
    ).fillna(False).astype(bool)
    condition &= frame["transition_age"].between(1, int(window))
    return (condition & ~condition.shift(1).fillna(False) & (frame.index >= start)).astype(bool)


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_transition_sponsored_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=40.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(scope_days: int = 730, random_runs: int = 30) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    for symbol in SYMBOLS:
        frames[symbol] = _prepare(frames[symbol])
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    holdout_days = max(1, int(round(scope_days * 0.30)))
    data_snapshot = canonical_hash({s: {"rows": len(f), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: "aggtrade_oi_funding_1h" for s in SYMBOLS})
    results: list[dict[str, Any]] = []
    for rr, cl, flow in PARAM_GRID:
        for window in WINDOWS:
            for horizon in HORIZONS:
                signals = {s: _signals(frames[s], rr, cl, flow, window, start) for s in SYMBOLS}
                spec = ExperimentSpec(
                    experiment_id=f"transition_breakout_sponsored_rr{rr}_cl{cl}_flow{flow}_w{window}_h{horizon}",
                    candidate_id="TRANSITION_LONG_BREAKOUT_SPONSORED_VALIDATION",
                    candidate_version=REPORT_VERSION,
                    sleeve="transition_long_research",
                    side="LONG",
                    timeframe="1h",
                    regime_id=REGIME,
                    symbols=SYMBOLS,
                    execution_profile=_profile(horizon),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    data_snapshot_id=data_snapshot,
                    context_snapshot_id=context_snapshot,
                    holdout_days=holdout_days,
                    random_runs=max(10, int(random_runs)),
                    random_seed=20260902,
                    latency_grid=(0, 1, 2, 4),
                )
                result = evaluate_experiment(frames, signals, spec)
                result["mechanism_research"] = {
                    "mechanism": "breakout_sponsored",
                    "params": {"range_ratio_min": rr, "close_location_min": cl, "flow_delta_min": flow, "oi_pct_6_min": 0.0, "entry_window_bars": window, "horizon_bars": horizon},
                    "event_policy": "causal condition edge; canonical replay non-overlap",
                    "regime": REGIME,
                    "scope_days": int(scope_days),
                    "selection": "pre-declared neighborhood from independent coarse screen; no holdout/recent selection",
                }
                results.append(result)
                full = result.get("pooled", {}).get("full", {})
                hold = result.get("pooled", {}).get("holdout", {})
                print("rr", rr, "cl", cl, "flow", flow, "w", window, "h", horizon, "status", result.get("status"), "n", full.get("trade_count"), "net", round(float(full.get("net_return_bps") or 0.0), 1), "pf", full.get("pf"), "hold", round(float(hold.get("net_return_bps") or 0.0), 1), flush=True)
    results.sort(key=lambda r: float(r.get("pooled", {}).get("full", {}).get("net_return_bps") or 0.0), reverse=True)
    report = {
        "schema_version": REPORT_VERSION,
        "report": "TRANSITION_LONG_BREAKOUT_SPONSORED_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "regime": REGIME,
        "side": "LONG_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "start": start.isoformat(), "end": end.isoformat(), "holdout_days": holdout_days},
        "selection_policy": "pre-declared sponsored-breakout neighborhood; full canonical controls; no promotion",
        "grid": {"params": [list(x) for x in PARAM_GRID], "windows": list(WINDOWS), "horizons": list(HORIZONS)},
        "results": results,
    }
    report["report_hash"] = canonical_hash(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=30)
    parser.add_argument("--save", default="analysis/reports/transition_long_breakout_sponsored_validation_730d_20260902.json")
    args = parser.parse_args()
    path = save_report(run(max(180, int(args.scope_days)), max(10, int(args.random_runs))), args.save)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
