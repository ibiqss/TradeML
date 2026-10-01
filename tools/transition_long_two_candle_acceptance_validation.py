# -*- coding: utf-8 -*-
"""Research-only validation of persistent Transition LONG acceptance.

The short-cover breakout is kept as a separate low-sample hypothesis.  This
lab tests a pre-declared family intended to answer a different question:
does a Transition move become more reliable when acceptance persists for two
closed candles, preferably after compression and with market/breadth support?

All predicates are causal at the signal candle.  This script only emits an
evidence report; it never creates candidates, bundles, live configs, or shadow
state.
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
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
)
from tools.transition_episode_long_search import SYMBOLS, _load_frames, _prepare  # noqa: E402


REPORT_VERSION = "transition_long_two_candle_acceptance_validation_v1"
REGIME = "TRANSITION"
HORIZONS = (720, 960, 1440)
WINDOWS = (24,)


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_transition_two_accept_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=40.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def _two_bar(frame: pd.DataFrame, *, high_col: str, cl: float, rr: float, mode: str) -> pd.Series:
    """Build one of four pre-registered two-candle acceptance mechanisms."""
    breakout_now = (
        (frame["close"] > frame[high_col])
        & (frame["close_location"] >= cl)
        & (frame["range_ratio"] >= rr)
        & (frame["rvol20"] >= 1.0)
    )
    # Previous candle must have already accepted the same level.  All values
    # are shifted only backward; no future bar is consulted.
    prior_accept = (
        (frame["close"].shift(1) > frame[high_col].shift(1))
        & (frame["close_location"].shift(1) >= 0.55)
        & (frame["rvol20"].shift(1) >= 0.8)
    )
    flow_persist = frame["flow_delta"].ge(0.0) & frame["flow_delta"].shift(1).ge(0.0)
    breadth_persist = frame["peer_basket_return_24"].ge(0.0) & frame["peer_basket_return_24"].shift(1).ge(0.0)
    relative_persist = frame["relative_strength_24"].ge(0.0) & frame["relative_strength_24"].shift(1).ge(0.0)
    vwap_persist = frame["close"].gt(frame["vwap24"]) & frame["close"].shift(1).gt(frame["vwap24"].shift(1)) & frame["vwap24_slope"].ge(0.0)
    compression_prior = frame["compression_ratio96"].shift(2).le(1.0) & frame["compression_ratio96"].shift(1).le(1.05)
    oi_sponsor = frame["oi_pct_6"].ge(0.0) & frame["oi_pct_6"].shift(1).ge(0.0)
    oi_cover = frame["oi_pct_6"].le(0.0) & frame["oi_pct_6"].shift(1).le(0.0)
    funding_ok = frame["funding_z_48"].le(1.0) & frame["funding_z_48"].shift(1).le(1.0)

    if mode == "acceptance_sponsor":
        condition = breakout_now & prior_accept & flow_persist & breadth_persist & oi_sponsor & funding_ok
    elif mode == "compression_acceptance":
        condition = breakout_now & prior_accept & compression_prior & flow_persist & breadth_persist
    elif mode == "vwap_breadth_acceptance":
        condition = breakout_now & prior_accept & vwap_persist & breadth_persist & relative_persist & flow_persist
    elif mode == "hybrid_cover_acceptance":
        condition = breakout_now & prior_accept & flow_persist & breadth_persist & oi_cover & funding_ok
    else:  # pragma: no cover - fixed catalog only
        raise ValueError(mode)
    # Edge trigger: do not generate repeated signals while the same condition
    # remains true.  The evaluator applies its own symbol-level non-overlap.
    return (condition & ~condition.shift(1).fillna(False)).fillna(False).astype(bool)


MODES = (
    "acceptance_sponsor",
    "compression_acceptance",
    "hybrid_cover_acceptance",
)
RANGE_LEVELS = ("high48_prev",)
THRESHOLDS = tuple((level, cl, rr) for level in RANGE_LEVELS for cl in (0.55, 0.60) for rr in (1.0, 1.10))


def _signal(frame: pd.DataFrame, level: str, cl: float, rr: float, mode: str, window: int, start: pd.Timestamp) -> pd.Series:
    condition = _two_bar(frame, high_col=level, cl=cl, rr=rr, mode=mode)
    regime = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index).eq(REGIME)
    age = frame.get("transition_age")
    if age is None:
        age = pd.Series(0, index=frame.index)
    condition &= regime & age.between(2, int(window)) & (frame.index >= start)
    return condition.fillna(False).astype(bool)


def run(scope_days: int = 730, random_runs: int = 20) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    for symbol in SYMBOLS:
        frames[symbol] = _prepare(frames[symbol])
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    holdout_days = max(1, int(round(scope_days * 0.30)))
    data_snapshot = canonical_hash({s: {"rows": len(f), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: "ohlcv_flow_oi_funding_1h" for s in SYMBOLS})
    results: list[dict[str, Any]] = []
    for mode in MODES:
        for level, cl, rr in THRESHOLDS:
            for window in WINDOWS:
                for horizon in HORIZONS:
                    signals = {s: _signal(frames[s], level, cl, rr, mode, window, start) for s in SYMBOLS}
                    spec = ExperimentSpec(
                        experiment_id=f"transition_two_accept_{mode}_{level}_cl{cl}_rr{rr}_w{window}_h{horizon}",
                        candidate_id="TRANSITION_LONG_TWO_CANDLE_ACCEPTANCE",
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
                        "mechanism": mode,
                        "params": {"range_level": level, "close_location_min": cl, "range_ratio_min": rr, "entry_window_bars": window, "horizon_bars": horizon},
                        "event_policy": "two consecutive closed-candle acceptance; causal edge; canonical non-overlap",
                        "regime": REGIME,
                        "scope_days": int(scope_days),
                        "selection": "pre-declared mechanism and neighborhood; no holdout/recent selection",
                    }
                    results.append(result)
                    full = result.get("pooled", {}).get("full", {})
                    hold = result.get("pooled", {}).get("holdout", {})
                    print(mode, level, "cl", cl, "rr", rr, "w", window, "h", horizon, "status", result.get("status"), "n", full.get("trade_count"), "net", round(float(full.get("net_return_bps") or 0.0), 1), "pf", full.get("pf"), "hold", round(float(hold.get("net_return_bps") or 0.0), 1), flush=True)
    results.sort(key=lambda r: float(r.get("pooled", {}).get("full", {}).get("net_return_bps") or 0.0), reverse=True)
    report = {
        "schema_version": REPORT_VERSION,
        "report": "TRANSITION_LONG_TWO_CANDLE_ACCEPTANCE_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "regime": REGIME,
        "side": "LONG_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "start": start.isoformat(), "end": end.isoformat(), "holdout_days": holdout_days},
        "selection_policy": "pre-declared two-candle causal acceptance grid; descriptive results only; no promotion",
        "grid": {"modes": list(MODES), "thresholds": [list(x) for x in THRESHOLDS], "windows": list(WINDOWS), "horizons": list(HORIZONS)},
        "results": results,
    }
    report["report_hash"] = canonical_hash(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=20)
    parser.add_argument("--save", default="analysis/reports/transition_long_two_candle_acceptance_validation_730d_20260902.json")
    args = parser.parse_args()
    path = save_report(run(max(180, int(args.scope_days)), max(10, int(args.random_runs))), args.save)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
