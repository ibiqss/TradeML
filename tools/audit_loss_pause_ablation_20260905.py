"""Isolate loss-pause causality on IDENTICAL model scores and trade paths.

Original (unpurged/in-sample) model is deliberately used only as a diagnostic
control, not as eligible economic evidence. No signal reference is replaced.
"""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.strategy_factory.research_experiment import summarize_rows
import tools.validate_transition_long_barrier_classifier_loss_pause as barrier
import tools.validate_transition_long_ranker_loss_pause as base


def archived_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    out = ROOT / "analysis/reports/backtest_audit_20260905"
    old_model = archived_module("audit_old_barrier", out / "before/validate_transition_long_barrier_classifier_loss_pause.py")
    old_pause = archived_module("audit_old_pause", out / "before/validate_transition_long_ranker_loss_pause.py")
    original_fit, causal_pause = barrier._fit_barrier_signal, base._apply_loss_pause
    result = {"status": "DIAGNOSTIC_ONLY_TRAINING_PNL_INCLUDED", "isolated_change": "loss_outcome_release_at_observation_time", "regimes": {}}
    try:
        barrier._fit_barrier_signal = old_model._fit_barrier_signal
        for regime, delay in (("SIDEWAYS_LOWVOL", 6), ("TRANSITION", 0)):
            captured = []
            def capture(rows, pause_hours):
                if not captured:
                    captured.extend(dict(r) for r in rows)
                return old_pause._apply_loss_pause(rows, pause_hours)
            base._apply_loss_pause = capture
            report = barrier.run(regime_id=regime, confirmation_delay=delay, pause_hours=36, random_runs=10)
            fixed = causal_pause(captured, 36)
            legacy = old_pause._apply_loss_pause(captured, 36)
            # Use the same source-scope end as the canonical historical data.
            end = min(pd.read_parquet(ROOT / f"data/historical/{s}USDT_1h.parquet").pipe(lambda f: pd.to_datetime(f['timestamp'], utc=True).max() if 'timestamp' in f else pd.to_datetime(f.index, utc=True).max()) for s in ("BTC", "ETH", "SOL"))
            cutoff = end - pd.Timedelta(days=219)
            result["regimes"][regime] = {
                "unfiltered_count": len(captured),
                "old_full": summarize_rows(legacy), "causal_full": summarize_rows(fixed),
                "old_post_train": summarize_rows([r for r in legacy if pd.to_datetime(r['signal_time'], utc=True) >= cutoff]),
                "causal_post_train": summarize_rows([r for r in fixed if pd.to_datetime(r['signal_time'], utc=True) >= cutoff]),
            }
            print(regime, json.dumps(result["regimes"][regime]), flush=True)
    finally:
        barrier._fit_barrier_signal, base._apply_loss_pause = original_fit, causal_pause
    target = out / "loss_pause_controlled_ablation.json"
    with target.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)


if __name__ == "__main__":
    main()
