# -*- coding: utf-8 -*-
"""Canonical research-only validation for v3 Transition LONG families."""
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
from tools import transition_episode_long_search as base
from tools.transition_long_independent_mechanism_screen_v3 import _families, _positions, _prepare
from tools.validate_transition_episode_candidate import _episode_random_control

MECHANISMS = tuple(_families().keys())


def run(scope_days: int = 1800, horizon: int = 1440, random_runs: int = 1000, mechanism: str = "body_volume_acceptance", window: int = 36) -> dict:
    if mechanism not in MECHANISMS:
        raise ValueError(f"unknown mechanism: {mechanism}")
    frames = base._load_frames(base.SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    end = min(f.index.max() for f in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    signals = {}
    for symbol, frame in frames.items():
        f = frame.copy()
        # v3 families operate on the same closed-candle prepared feature set;
        # preserve original frame attrs for the contract evaluator.
        pf = _prepare(f)
        raw_signal = _families()[mechanism][1](pf).fillna(False).astype(bool)
        raw_signal &= pf.attrs["_contract_regime_table"]["regime_id"].reindex(pf.index).eq("TRANSITION")
        # The screen and the canonical validator must use the same declared
        # episode policy: first hit per symbol/Transition episode inside the
        # entry window.  Passing every qualifying candle here would silently
        # validate a different, denser strategy than the one screened.
        positions = _positions(pf, raw_signal, int(window), start, end)
        selected = pd.Series(False, index=pf.index)
        if positions:
            selected.iloc[positions] = True
        signals[symbol] = selected
        frames[symbol] = pf
    profile = ExecutionProfile(profile_id=f"transition_v3_{mechanism}_w{window}_h{horizon}_v1", timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=40.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))
    spec = ExperimentSpec(experiment_id=f"transition_v3_{mechanism}_w{window}_h{horizon}", candidate_id=f"TRANSITION_V3_{mechanism.upper()}", candidate_version="v3", sleeve="transition_long_research", side="LONG", timeframe="1h", regime_id="TRANSITION", symbols=base.SYMBOLS, execution_profile=profile, exit_spec=ExitSpec(f"fixed_{horizon}", int(horizon)), data_snapshot_id=canonical_hash({s: {"rows": len(f), "end": f.index.max().isoformat()} for s, f in frames.items()}), context_snapshot_id=canonical_hash({s: "aggtrade_oi_funding_1h" for s in base.SYMBOLS}), holdout_days=round(scope_days * .30), recent_days=120, random_runs=max(10, int(random_runs)), random_seed=20260902, latency_grid=(0, 1, 2, 4))
    result = evaluate_experiment(frames, signals, spec)
    result["episode_random_control"] = _episode_random_control(frames, signals, int(window), int(horizon), start, end, runs=max(10, int(random_runs)))
    result["research_mechanism"] = {"name": mechanism, "entry_policy": f"one first-confirmation per transition episode, {window}-bar window", "scope_days": scope_days, "horizon_bars": horizon}
    return {"schema_version": "transition_v3_mechanism_validation_v1", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "results": [result], "scope": {"scope_days": scope_days, "start": start.isoformat(), "end": end.isoformat()}, "report_hash": canonical_hash([result])}


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--scope-days", type=int, default=1800); p.add_argument("--horizon", type=int, default=1440); p.add_argument("--random-runs", type=int, default=1000); p.add_argument("--mechanism", choices=MECHANISMS, default="body_volume_acceptance"); p.add_argument("--window", type=int, default=36); p.add_argument("--save", default=None); a = p.parse_args()
    save = a.save or f"analysis/reports/transition_v3_{a.mechanism}_w{a.window}_h{a.horizon}_validation_1800d_20260902.json"
    report = run(max(180, a.scope_days), max(24, a.horizon), max(10, a.random_runs), a.mechanism, max(1, a.window)); path = save_report(report, save)
    r = report["results"][0]; print(f"Saved: {path}"); print(r["research_mechanism"], r["pooled"]); print("gates", r.get("gates")); print("episode_random", r.get("episode_random_control"))


if __name__ == "__main__":
    main()
