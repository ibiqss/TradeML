"""Small, pre-registered SIDEWAYS latency neighborhood scan.

This is a research-only utility.  It reuses one causal score model and prints
contract summaries; it never creates a strategy candidate, bundle, or live
configuration.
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

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import _features, _scope, _target, _train_model  # noqa: E402

SYMBOLS = ("BTC", "ETH", "SOL")


def make_profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_ranker_target_h{horizon}_v1",
        timeframe="1h", horizon_bars=horizon, fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="60,72,84,96")
    ap.add_argument("--quantiles", default="0.75,0.80,0.85")
    ap.add_argument("--random-runs", type=int, default=100)
    ap.add_argument("--save", required=True)
    a = ap.parse_args()
    horizons = [int(x) for x in a.horizons.split(",") if x.strip()]
    quantiles = [float(x) for x in a.quantiles.split(",") if x.strip()]
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    regime_tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, 730)
    results = []
    # Maps are deliberately a small neighborhood around the per-symbol
    # train/full-delay maxima, not an unrestricted optimizer.
    maps = [
        {"BTC": b, "ETH": e, "SOL": s}
        for b, e, s in ((2, 4, 4), (4, 4, 4), (5, 5, 6), (5, 4, 6),
                        (5, 5, 5), (6, 5, 6), (4, 5, 6), (5, 4, 5),
                        (6, 4, 6), (2, 5, 6), (4, 5, 5), (6, 5, 5))
    ]
    for horizon in horizons:
        signals_by_q = {}
        for q in quantiles:
            signals = {}
            for symbol, frame in frames.items():
                mask = regime_tables[symbol]["regime_id"].reindex(frame.index).eq("SIDEWAYS_LOWVOL").fillna(False)
                x = _features(frame); y = _target(frame, horizon)
                train_mask = mask & (frame.index >= start) & (frame.index < split) & y.notna()
                _, scores, _ = _train_model(x, y, train_mask)
                threshold = float(scores.loc[train_mask].quantile(q))
                signals[symbol] = mask & (scores >= threshold) & (frame.index >= start) & (frame.index < end)
            signals_by_q[q] = signals
        for q, signals in signals_by_q.items():
            for latency_map in maps:
                spec = ExperimentSpec(
                    experiment_id=f"batch_sideways_h{horizon}_q{q:.2f}_{latency_map['BTC']}_{latency_map['ETH']}_{latency_map['SOL']}",
                    candidate_id="SHORT_70K_BATCH_SIDEWAYS_LATENCY",
                    candidate_version="batch_scan_v1", sleeve="regime_short_research",
                    side="SHORT", timeframe="1h", regime_id="SIDEWAYS_LOWVOL",
                    symbols=SYMBOLS, execution_profile=make_profile(horizon),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    data_snapshot_id=canonical_hash({s: len(frames[s]) for s in SYMBOLS}),
                    context_snapshot_id=canonical_hash({"family": "causal_ranker", "horizon": horizon, "quantile": q, "latency_map": latency_map}),
                    recent_days=120, holdout_days=219, random_runs=max(10, a.random_runs),
                    random_seed=20260902, base_latency_bars=0,
                    symbol_latency_bars=latency_map, latency_grid=(0, 1, 2, 4),
                )
                r = evaluate_experiment(frames, signals, spec)
                p = r.get("pooled", {})
                f, recent, hold = p.get("full", {}), p.get("recent_120d", {}), p.get("holdout", {})
                results.append({
                    "horizon": horizon, "quantile": q, "latency_map": latency_map,
                    "status": r.get("status"), "full": f, "recent": recent, "holdout": hold,
                    "wf": r.get("walk_forward"), "mc": r.get("monte_carlo"),
                    "gates": {k: (v.get("status") if isinstance(v, dict) else v) for k, v in r.get("gates", {}).items()},
                })
                print(horizon, q, latency_map, r.get("status"), round(float(f.get("net_return_bps") or 0), 1), r.get("walk_forward", {}).get("positive_windows"), round(float(r.get("monte_carlo", {}).get("p05_final_bps") or 0), 1), flush=True)
    Path(a.save).parent.mkdir(parents=True, exist_ok=True)
    Path(a.save).write_text(json.dumps({"schema_version": "batch_sideways_latency_scan_v1", "research_only": True, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", a.save)


if __name__ == "__main__":
    main()
