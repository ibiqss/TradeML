from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.temporal_validation import purged_training_mask, evaluation_contract
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
    save_report,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import _features, _scope, _target, _train_model  # noqa: E402

SYMBOLS = ("BTC", "ETH", "SOL")


def profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_ranker_target_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regime", required=True, choices=("SIDEWAYS_LOWVOL", "TRANSITION"))
    parser.add_argument("--horizon", required=True, type=int)
    parser.add_argument("--quantile", required=True, type=float)
    parser.add_argument("--random-runs", type=int, default=1000)
    parser.add_argument("--latency-map", default="", help="optional causal signal wait by symbol, e.g. BTC:2,ETH:4,SOL:4")
    parser.add_argument("--hard-stop-bps", type=float, default=None, help="optional pre-registered catastrophic hard stop")
    parser.add_argument("--save", required=True)
    args = parser.parse_args()

    latency_map = {item.split(":", 1)[0].upper(): int(item.split(":", 1)[1]) for item in args.latency_map.split(",") if item.strip() and ":" in item}

    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    regime_tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, 730)
    signals: dict[str, pd.Series] = {}
    selected: dict[str, dict[str, float]] = {}
    for symbol, frame in frames.items():
        mask = regime_tables[symbol]["regime_id"].reindex(frame.index).eq(args.regime).fillna(False)
        x = _features(frame); y = _target(frame, args.horizon)
        train_mask = mask & purged_training_mask(frame.index, start, split, args.horizon) & y.notna()
        _, scores, _ = _train_model(x, y, train_mask)
        threshold = float(scores.loc[train_mask].quantile(args.quantile))
        # Keep the signal timestamp intact and declare the causal wait in the
        # execution spec.  The evaluator then re-applies the regime at the
        # original signal and uses the same wait for backtest/latency parity.
        signals[symbol] = mask & (scores >= threshold) & (frame.index >= split) & (frame.index < end)
        selected[symbol] = {"quantile": float(args.quantile), "threshold": threshold}

    data_snapshot = canonical_hash({s: {"rows": len(frames[s]), "start": frames[s].index.min().isoformat(), "end": frames[s].index.max().isoformat()} for s in SYMBOLS})
    context_snapshot = canonical_hash({"features": "causal_ranker", "regime": args.regime, "horizon": args.horizon, "quantile": args.quantile})
    spec = ExperimentSpec(
        experiment_id=f"short_70k_targeted_ranker_{args.regime}_{args.horizon}_q{args.quantile:.2f}",
        candidate_id="SHORT_70K_TARGETED_CAUSAL_RANKER",
        candidate_version="targeted_quantile_scan_v1",
        sleeve="regime_short_research",
        side="SHORT",
        timeframe="1h",
        regime_id=args.regime,
        symbols=SYMBOLS,
        execution_profile=profile(args.horizon),
        exit_spec=ExitSpec(
            f"fixed_{args.horizon}" if args.hard_stop_bps is None else f"fixed_{args.horizon}_hard_stop_{int(args.hard_stop_bps)}",
            args.horizon,
            hard_stop_bps=args.hard_stop_bps,
        ),
        data_snapshot_id=data_snapshot,
        context_snapshot_id=canonical_hash({"base": context_snapshot, "latency_map": latency_map}),
        recent_days=120,
        holdout_days=219,
        random_runs=max(10, int(args.random_runs)),
        random_seed=20260902,
        base_latency_bars=0,
        symbol_latency_bars=latency_map or None,
        latency_grid=(0, 1, 2, 4),
    )
    result = evaluate_experiment(frames, signals, spec)
    result["evaluation_contract"] = evaluation_contract(split)
    result["mechanism_research"] = {"family": "causal_ranker_quantile_targeted", "regime": args.regime, "horizon_bars": args.horizon, "quantile": args.quantile, "selected_by_symbol": selected, "signal_wait_bars_by_symbol": latency_map, "hard_stop_bps": args.hard_stop_bps, "selection": "train_only_quantile_scan", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
    report = {"schema_version": "short_70k_targeted_ranker_v1", "report": "SHORT_70K_TARGETED_RANKER", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "scope": {"timeframe": "1h", "scope_days": 730, "regime": args.regime, "symbols": list(SYMBOLS)}, "result": result, "report_hash": canonical_hash(result)}
    path = save_report(report, args.save)
    pooled = result.get("pooled", {})
    print(f"Saved: {path}")
    print("status", result.get("status"), "gates", {k: (v.get("status") if isinstance(v, dict) else v) for k, v in result.get("gates", {}).items()})
    for window in ("full", "recent_120d", "holdout", "stress"):
        print(window, pooled.get(window))
    print("monte_carlo", result.get("monte_carlo"), "walk_forward", result.get("walk_forward"), "latency", result.get("latency_controls"))


if __name__ == "__main__":
    main()
