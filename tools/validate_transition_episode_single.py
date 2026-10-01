# -*- coding: utf-8 -*-
"""Canonical validation of one predeclared Transition LONG episode family."""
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
from tools.validate_transition_episode_candidate import (
    MECHANISMS,
    REGIME,
    SYMBOLS,
    STRESS_EXTRA_BPS,
    _concentration,
    _episode_random_control,
    _full_monte_carlo,
    _full_walk_forward,
    _load_frames,
    _profile,
    _scope_signal,
    _shifted_controls,
    _prepare,
)


def run(scope_days: int = 1800, mechanism: str = "episode_ema_reacceleration", window: int = 12, horizon: int = 960, random_runs: int = 1000) -> dict:
    if mechanism not in MECHANISMS:
        raise ValueError(f"unknown mechanism: {mechanism}")
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    for symbol in SYMBOLS:
        frames[symbol] = _prepare(frames[symbol])
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    signals = {symbol: _scope_signal(frame, mechanism, int(window), start, end) for symbol, frame in frames.items()}
    profile = _profile(int(horizon))
    exit_spec = ExitSpec(f"fixed_{int(horizon)}", int(horizon))
    spec = ExperimentSpec(
        experiment_id=f"transition_episode_single_{mechanism}_w{window}_h{horizon}",
        candidate_id="TRANSITION_EPISODE_LONG_RESEARCH",
        candidate_version="single_validation_v1",
        sleeve="transition_long_research",
        side="LONG",
        timeframe="1h",
        regime_id=REGIME,
        symbols=SYMBOLS,
        execution_profile=profile,
        exit_spec=exit_spec,
        data_snapshot_id=canonical_hash({symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()} for symbol, frame in frames.items()}),
        context_snapshot_id=canonical_hash({symbol: "aggtrade_oi_funding_1h" for symbol in SYMBOLS}),
        holdout_days=round(scope_days * 0.30),
        recent_days=120,
        random_runs=max(10, int(random_runs)),
        random_seed=20260902,
        latency_grid=(0, 1, 2, 4),
    )
    result = evaluate_experiment(frames, signals, spec)
    trades = result.get("trades", [])
    result["research_mechanism"] = {"mechanism": mechanism, "entry_window_bars": int(window), "horizon_bars": int(horizon), "episode_policy": "first confirmation per Transition episode per symbol", "selection": "single predeclared validation", "target_net_bps": 70000.0, "target_is_not_acceptance_gate": True}
    result["concentration"] = _concentration(trades)
    result["full_walk_forward"] = _full_walk_forward(trades)
    result["full_monte_carlo"] = _full_monte_carlo(trades, runs=max(10, int(random_runs)))
    result["shifted_controls"] = _shifted_controls(frames, signals, profile, exit_spec)
    result["episode_random_control"] = _episode_random_control(frames, signals, int(window), int(horizon), start, end, runs=max(10, int(random_runs)))
    return {"schema_version": "transition_episode_single_validation_v1", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "scope": {"scope_days": int(scope_days), "start": start.isoformat(), "end": end.isoformat()}, "results": [result], "report_hash": canonical_hash([result])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=1800)
    parser.add_argument("--mechanism", choices=MECHANISMS, default="episode_ema_reacceleration")
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=960)
    parser.add_argument("--random-runs", type=int, default=1000)
    parser.add_argument("--save", default=None)
    args = parser.parse_args()
    report = run(max(180, args.scope_days), args.mechanism, max(1, args.window), max(24, args.horizon), max(10, args.random_runs))
    save = args.save or f"analysis/reports/transition_episode_single_{args.mechanism}_w{args.window}_h{args.horizon}_validation_1800d_20260902.json"
    path = save_report(report, save)
    result = report["results"][0]
    print("Saved:", path)
    print("pooled", result.get("pooled"))
    print("gates", result.get("gates"))
    print("episode_random", result.get("episode_random_control"))


if __name__ == "__main__":
    main()
