# -*- coding: utf-8 -*-
"""Canonical research-only validation for selected v2 Transition mechanisms."""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report
from tools import transition_episode_long_search as base
from tools.transition_long_mechanism_screen_v2 import _prepare
from tools.validate_transition_episode_candidate import _episode_random_control

MECHANISMS = ("sponsored_breakout", "sponsored_acceptance", "leader_expansion_sponsored", "flow_flip_expansion", "onset_bull")


def _signal(frame: pd.DataFrame, name: str, window: int = 24) -> pd.Series:
    f = _prepare(frame)
    if name == "sponsored_breakout":
        c = f["breakout"] & f["expansion"] & f["sponsorship"]
    elif name == "sponsored_acceptance":
        c = f["breakout"] & f["sponsorship"]
    elif name == "leader_expansion_sponsored":
        c = f["leader"] & f["expansion"] & (f["close"] > f["ema12"]) & f["strong_sponsorship"]
    elif name == "flow_flip_expansion":
        c = f["risk_on"] & f["flow_flip"] & f["expansion"] & (f["close"] > f["ema12"])
    elif name == "onset_bull":
        c = f["transition_age"].eq(1) & f["bull"]
    else:
        raise ValueError(name)
    positions = base._episode_positions(f, c, int(window))
    sig = pd.Series(False, index=f.index)
    if positions:
        sig.iloc[positions] = True
    return sig


def run(scope_days: int = 1800, horizon: int = 1440, random_runs: int = 250, mechanism: str | None = None, window: int = 24) -> dict:
    frames = base._load_frames(base.SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    signals = {s: _signal(frames[s], "sponsored_breakout", window) for s in base.SYMBOLS}
    end = min(f.index.max() for f in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    profile = ExecutionProfile(profile_id=f"transition_v2_h{horizon}_v1", timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=40.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"), entry_latency_bars=0)
    results = []
    selected = (mechanism,) if mechanism else MECHANISMS
    unknown = sorted(set(selected) - set(MECHANISMS))
    if unknown:
        raise ValueError(f"unknown mechanism(s): {unknown}")
    for name in selected:
        signals = {s: _signal(frames[s], name, window) for s in base.SYMBOLS}
        signals = {s: sig & sig.index.to_series().between(start, end) for s, sig in signals.items()}
        spec = ExperimentSpec(experiment_id=f"transition_v2_{name}_w24_h{horizon}", candidate_id=f"TRANSITION_V2_{name.upper()}", candidate_version="v2", sleeve="transition_long_research", side="LONG", timeframe="1h", regime_id="TRANSITION", symbols=base.SYMBOLS, execution_profile=profile, exit_spec=ExitSpec(f"fixed_{horizon}", int(horizon)), data_snapshot_id=canonical_hash({s: {"rows": len(f), "end": f.index.max().isoformat()} for s, f in frames.items()}), context_snapshot_id=canonical_hash({s: "aggtrade_oi_funding_1h" for s in base.SYMBOLS}), holdout_days=round(scope_days * .30), recent_days=120, random_runs=max(10, random_runs), random_seed=20260902, latency_grid=(0, 1, 2, 4))
        r = evaluate_experiment(frames, signals, spec)
        r["episode_random_control"] = _episode_random_control(frames, signals, int(window), int(horizon), start, end, runs=max(10, random_runs))
        r["research_mechanism"] = {"name": name, "entry_policy": f"one first-confirmation per transition episode, {window}-bar window", "scope_days": scope_days, "horizon_bars": horizon}
        results.append(r)
    return {"schema_version": "transition_v2_mechanism_validation_v1", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "results": results, "scope": {"scope_days": scope_days, "start": start.isoformat(), "end": end.isoformat()}, "report_hash": canonical_hash(results)}


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--scope-days", type=int, default=1800); p.add_argument("--horizon", type=int, default=1440); p.add_argument("--random-runs", type=int, default=250); p.add_argument("--mechanism", choices=MECHANISMS); p.add_argument("--window", type=int, default=24); p.add_argument("--save", default="analysis/reports/transition_v2_mechanism_validation_1800d_20260902.json"); a = p.parse_args()
    report = run(max(180, a.scope_days), max(24, a.horizon), max(10, a.random_runs), a.mechanism, max(1, a.window)); path = save_report(report, a.save); print(f"Saved: {path}")
    for r in report["results"]:
        p = r.get("pooled", {}); print(r["research_mechanism"]["name"], p.get("full"), "holdout", p.get("holdout"), "recent", p.get("recent_120d"), "stress", p.get("stress"), "gates", r.get("gates"))


if __name__ == "__main__": main()
