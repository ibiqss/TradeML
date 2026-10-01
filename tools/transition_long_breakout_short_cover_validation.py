# -*- coding: utf-8 -*-
"""Research-only full-contract validation of a Transition LONG mechanism.

The mechanism is deliberately narrow and pre-declared: a range breakout with
positive taker flow, falling OI (short-covering rather than fresh leverage),
non-positive funding, and peer support.  This module only produces an evidence
report; it never creates a candidate, bundle, live config, or shadow runtime.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402
from tools.transition_episode_long_search import SYMBOLS, _load_frames, _prepare  # noqa: E402


REPORT_VERSION = "transition_long_breakout_short_cover_validation_v1"
REGIME = "TRANSITION"
HORIZONS = (720, 960, 1440, 2160)
WINDOWS = (12, 24)
# Small, pre-declared neighborhood around the discovery mechanism.  It is not
# selected using holdout or recent results.
PARAM_GRID = tuple(
    (rr, cl, 0.5)
    for rr in (1.0, 1.1, 1.2)
    for cl in (0.55, 0.60)
)


def _signals(frame: pd.DataFrame, rr: float, cl: float, funding: float, window: int, start: pd.Timestamp) -> pd.Series:
    condition = (
        (frame["close"] > frame["high48_prev"])
        & (frame["close_location"] >= cl)
        & (frame["range_ratio"] >= rr)
        & (frame["rvol20"] >= 1.0)
        & (frame["flow_delta"] >= 0.0)
        & (frame["oi_pct_6"] <= 0.0)
        & (frame["funding_z_48"] <= funding)
        & (frame["peer_basket_return_24"] >= 0.0)
    ).fillna(False).astype(bool)
    # Keep the declared entry window meaningful: only the first N bars of a
    # causal Transition episode can activate the setup.
    condition &= frame["transition_age"].between(1, int(window))
    # A causal condition edge avoids repeatedly entering while the same
    # breakout remains true.  Canonical replay still applies non-overlap.
    return (condition & ~condition.shift(1).fillna(False) & (frame.index >= start)).astype(bool)


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_transition_short_cover_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=40.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(scope_days: int = 730, random_runs: int = 50) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    for symbol in SYMBOLS:
        frames[symbol] = _prepare(frames[symbol])
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    holdout_days = max(1, int(round(scope_days * 0.30)))
    snapshot = canonical_hash({s: {"rows": len(f), "end": f.index.max().isoformat()} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    for rr, cl, funding in PARAM_GRID:
        for window in WINDOWS:
            for horizon in HORIZONS:
                signals = {s: _signals(frames[s], rr, cl, funding, window, start) for s in SYMBOLS}
                spec = ExperimentSpec(
                    experiment_id=f"transition_breakout_short_cover_rr{rr}_cl{cl}_fund{funding}_w{window}_h{horizon}",
                    candidate_id="TRANSITION_BREAKOUT_SHORT_COVER_VALIDATION",
                    candidate_version=REPORT_VERSION,
                    sleeve="transition_long_research",
                    side="LONG",
                    timeframe="1h",
                    regime_id=REGIME,
                    symbols=SYMBOLS,
                    execution_profile=_profile(horizon),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    data_snapshot_id=snapshot,
                    context_snapshot_id=canonical_hash({s: "aggtrade_oi_funding_1h" for s in SYMBOLS}),
                    holdout_days=holdout_days,
                    random_runs=max(10, int(random_runs)),
                    random_seed=20260902,
                    latency_grid=(0, 1, 2, 4),
                )
                result = evaluate_experiment(frames, signals, spec)
                result["mechanism_research"] = {
                    "mechanism": "breakout_short_cover",
                    "params": {"range_ratio_min": rr, "close_location_min": cl, "funding_z_48_max": funding, "entry_window_bars": window},
                    "event_policy": "causal condition edge; canonical replay non-overlap",
                    "regime": REGIME,
                    "selection": "pre-declared neighborhood; no holdout/recent selection",
                    "scope_days": int(scope_days),
                }
                results.append(result)
                full = result.get("pooled", {}).get("full", {})
                hold = result.get("pooled", {}).get("holdout", {})
                print(
                    "rr", rr, "cl", cl, "fund", funding, "w", window, "h", horizon,
                    "status", result.get("status"), "n", full.get("trade_count"),
                    "net", round(float(full.get("net_return_bps") or 0.0), 1),
                    "pf", full.get("pf"), "hold", round(float(hold.get("net_return_bps") or 0.0), 1), flush=True,
                )
    report = {
        "schema_version": REPORT_VERSION,
        "report": "TRANSITION_LONG_BREAKOUT_SHORT_COVER_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "regime": REGIME,
        "side": "LONG_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "start": start.isoformat(), "holdout_days": holdout_days, "end": end.isoformat()},
        "selection_policy": "pre-declared causal neighborhood; holdout/recent descriptive only; no promotion",
        "grid": {"params": [list(x) for x in PARAM_GRID], "entry_windows": list(WINDOWS), "horizons": list(HORIZONS)},
        "results": results,
    }
    report["report_hash"] = canonical_hash(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/transition_long_breakout_short_cover_validation_730d_20260902.json")
    args = parser.parse_args()
    path = save_report(run(max(180, int(args.scope_days)), max(10, int(args.random_runs))), args.save)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
