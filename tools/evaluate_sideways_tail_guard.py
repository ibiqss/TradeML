"""Research-only two-stage SIDEWAYS SHORT ranker with a train-only tail guard.

The base causal ranker chooses high expected-return events.  A second
classifier is fit only on the training segment to estimate the probability of
a negative forward return; only the least-risk events among the base signals
are retained.  No candidate, bundle, or live configuration is produced.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import _features, _scope, _target, _train_model  # noqa: E402

SYMBOLS = ("BTC", "ETH", "SOL")


def profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_tail_guard_h{horizon}_v1",
        timeframe="1h", horizon_bars=horizon, fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=72)
    ap.add_argument("--rank-quantile", type=float, default=0.80)
    ap.add_argument("--guard-quantile", type=float, default=0.90,
                    help="train quantile of loss probability retained (higher keeps more signals)")
    ap.add_argument("--latency-map", default="BTC:5,ETH:5,SOL:6")
    ap.add_argument("--random-runs", type=int, default=1000)
    ap.add_argument("--save", required=True)
    a = ap.parse_args()
    latency_map = {x.split(":", 1)[0].upper(): int(x.split(":", 1)[1]) for x in a.latency_map.split(",") if ":" in x}
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    regimes = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, 730)
    signals: dict[str, pd.Series] = {}
    selected: dict[str, dict[str, float]] = {}
    for symbol, frame in frames.items():
        mask = regimes[symbol]["regime_id"].reindex(frame.index).eq("SIDEWAYS_LOWVOL").fillna(False)
        x = _features(frame); y = _target(frame, a.horizon)
        train = mask & (frame.index >= start) & (frame.index < split) & y.notna()
        _, score, _ = _train_model(x, y, train)
        rank_threshold = float(score.loc[train].quantile(a.rank_quantile))
        base_train = train & (score >= rank_threshold)
        labels = (y.loc[train] < 0.0).astype(int)
        # A small deterministic regularized classifier; no OOS rows enter fit.
        clf = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.05, max_leaf_nodes=7,
            l2_regularization=2.0, random_state=20260902,
        )
        x_train = x.loc[train].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        clf.fit(x_train, labels)
        loss_prob = pd.Series(np.nan, index=frame.index, dtype=float)
        usable = x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        loss_prob.loc[usable.index] = clf.predict_proba(usable)[:, 1]
        guard_threshold = float(loss_prob.loc[base_train].quantile(a.guard_quantile))
        # Retain low-risk base events.  The probability cutoff is selected
        # exclusively from training base events.
        signals[symbol] = mask & (score >= rank_threshold) & (loss_prob <= guard_threshold) & (frame.index >= start) & (frame.index < end)
        selected[symbol] = {
            "rank_quantile": a.rank_quantile, "rank_threshold": rank_threshold,
            "guard_quantile": a.guard_quantile, "guard_loss_probability_threshold": guard_threshold,
            "train_base_events": int(base_train.sum()),
            "train_retained_events": int((base_train & (loss_prob <= guard_threshold)).sum()),
        }
    spec = ExperimentSpec(
        experiment_id=f"short_70k_sideways_tail_guard_h{a.horizon}_q{a.rank_quantile:.2f}_g{a.guard_quantile:.2f}",
        candidate_id="SHORT_70K_SIDEWAYS_TAIL_GUARD",
        candidate_version="tail_guard_train_only_v1", sleeve="regime_short_research",
        side="SHORT", timeframe="1h", regime_id="SIDEWAYS_LOWVOL", symbols=SYMBOLS,
        execution_profile=profile(a.horizon), exit_spec=ExitSpec(f"fixed_{a.horizon}", a.horizon),
        data_snapshot_id=canonical_hash({s: len(frames[s]) for s in SYMBOLS}),
        context_snapshot_id=canonical_hash({"base": "causal_ranker", "tail_guard": "negative_return_classifier", "selected": selected, "latency_map": latency_map}),
        recent_days=120, holdout_days=219, random_runs=max(10, a.random_runs),
        random_seed=20260902, base_latency_bars=0, symbol_latency_bars=latency_map,
        latency_grid=(0, 1, 2, 4),
    )
    result = evaluate_experiment(frames, signals, spec)
    result["mechanism_research"] = {
        "family": "causal_ranker_train_only_tail_guard", "regime": "SIDEWAYS_LOWVOL",
        "horizon_bars": a.horizon, "rank_quantile": a.rank_quantile,
        "guard_quantile": a.guard_quantile, "selected_by_symbol": selected,
        "signal_wait_bars_by_symbol": latency_map, "selection": "train_only_rank_and_loss_probability_guard",
        "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True,
    }
    report = {"schema_version": "short_70k_sideways_tail_guard_v1", "report": "SHORT_70K_SIDEWAYS_TAIL_GUARD", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "scope": {"timeframe": "1h", "scope_days": 730, "regime": "SIDEWAYS_LOWVOL", "symbols": list(SYMBOLS)}, "result": result, "report_hash": canonical_hash(result)}
    path = save_report(report, a.save)
    pooled = result.get("pooled", {})
    print("Saved", path, "status", result.get("status"), "gates", {k: (v.get("status") if isinstance(v, dict) else v) for k, v in result.get("gates", {}).items()})
    for w in ("full", "recent_120d", "holdout", "stress"):
        print(w, pooled.get(w))
    print("wf", result.get("walk_forward"), "mc", result.get("monte_carlo"))


if __name__ == "__main__":
    main()
