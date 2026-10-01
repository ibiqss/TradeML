"""Validate the strongest predeclared dry-up/reacceleration lead.

Research-only: uses the shared contract-native evaluator and emits evidence;
it never writes a candidate, bundle, approval, or runtime configuration.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report
from tools.transition_episode_long_search import _load_frames, SYMBOLS
from tools.transition_long_independent_mechanism_screen_v3 import _prepare


def _signal(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, *, dryup: float, reaccel: float, close_location: float, range_floor: float, oi_context: str) -> pd.Series:
    value = (
        (frame["transition_age"] >= 1)
        & (frame["rvol20"].shift(1) <= dryup)
        & (frame["rvol20"] >= reaccel)
        & (frame["range_ratio"] >= range_floor)
        & (frame["close"] > frame["ema12"])
        & (frame["close_location"] >= close_location)
        & (frame["flow_delta"] >= 0.0)
        & (frame["peer_basket_return_24"] >= 0.0)
        & (frame["ret6"] >= 0.0)
        & frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index).eq("TRANSITION")
    )
    value &= pd.Series(frame.index >= start, index=frame.index)
    value &= pd.Series(frame.index <= end, index=frame.index)
    if oi_context == "capitulation":
        value &= frame["oi_pct_6"] <= 0.0
    elif oi_context == "sponsorship":
        value &= frame["oi_pct_6"] >= 0.0
    return value.fillna(False)


def run(scope_days: int = 730, random_runs: int = 500, *, horizon: int = 960,
        dryup: float = 0.80, reaccel: float = 1.00, close_location: float = 0.60,
        range_floor: float = 0.90, oi_context: str = "none") -> dict:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prepare(frame) for symbol, frame in frames.items()}
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    signals = {symbol: _signal(frame, start, end, dryup=dryup, reaccel=reaccel,
                               close_location=close_location, range_floor=range_floor,
                               oi_context=oi_context) for symbol, frame in frames.items()}
    profile = ExecutionProfile(
        profile_id="transition_dryup_reaccel_h960_v1",
        timeframe="1h", horizon_bars=horizon,
        fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=30.0,
        leverage=1.0, sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=0,
    )
    spec = ExperimentSpec(
        experiment_id="transition_dryup_reaccel_w0_h960",
        candidate_id="TRANSITION_DRYUP_REACCEL_LONG",
        candidate_version="research_v1",
        sleeve="transition_long_research", side="LONG", timeframe="1h",
        regime_id="TRANSITION", symbols=SYMBOLS, execution_profile=profile,
        exit_spec=ExitSpec("fixed_960", horizon),
        data_snapshot_id=canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}),
        context_snapshot_id=canonical_hash({s: "aggtrade_oi_funding_1h" for s in SYMBOLS}),
        holdout_days=round(scope_days * 0.30), recent_days=120,
        random_runs=max(10, int(random_runs)), random_seed=20260902,
        latency_grid=(0, 1, 2, 4),
    )
    report = evaluate_experiment(frames, signals, spec)
    report["research_mechanism"] = {
        "name": "volume_dryup_reaccel",
        "definition": "previous closed-bar rvol20 <= 0.80, current rvol20 >= 1.00, range_ratio >= 0.90, close above EMA12, close_location >= 0.60, non-negative flow/peer/6-bar return",
        "entry_policy": "every causal signal after the prior position has exited; one position per symbol",
        "scope_days": scope_days, "horizon_bars": horizon, "dryup": dryup,
        "reaccel": reaccel, "close_location": close_location,
        "range_floor": range_floor, "oi_context": oi_context,
        "target_net_bps": 70000.0,
        "target_is_not_acceptance_gate": True,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=500)
    parser.add_argument("--horizon", type=int, default=960)
    parser.add_argument("--dryup", type=float, default=0.80)
    parser.add_argument("--reaccel", type=float, default=1.00)
    parser.add_argument("--close-location", type=float, default=0.60)
    parser.add_argument("--range-floor", type=float, default=0.90)
    parser.add_argument("--oi-context", choices=("none", "capitulation", "sponsorship"), default="none")
    parser.add_argument("--save", default="analysis/reports/transition_long_dryup_reaccel_candidate_validation_730d_20260902.json")
    args = parser.parse_args()
    report = run(max(180, args.scope_days), max(10, args.random_runs), horizon=args.horizon,
                 dryup=args.dryup, reaccel=args.reaccel, close_location=args.close_location,
                 range_floor=args.range_floor, oi_context=args.oi_context)
    path = save_report(report, args.save)
    pooled = report.get("pooled", {})
    print("Saved:", path)
    print("status", report.get("status"), "full", pooled.get("full"), "holdout", pooled.get("holdout"), "recent", pooled.get("recent_120d"), "stress", pooled.get("stress"))
    print("controls", report.get("controls"))


if __name__ == "__main__":
    main()
