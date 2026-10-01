from __future__ import annotations

"""Canonical replay for a train-only SIDEWAYS per-symbol feature guard."""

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
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import _features, _scope  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker_symbol_latency_profile import _base_ranker  # noqa: E402

SYMBOLS = ("BTC", "ETH", "SOL")
SETUP_SHIFT = {"BTC": 0, "ETH": 0, "SOL": 1}


def profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id=f"closed_candle_next_open_short_sideways_symbol_guard_h{horizon}_v1", timeframe="1h", horizon_bars=horizon, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=96)
    ap.add_argument("--regime-persistence", type=int, default=1, help="require this many consecutive closed SIDEWAYS bars before a signal")
    ap.add_argument("--feature", required=True)
    ap.add_argument("--direction", choices=("ge", "le"), required=True)
    ap.add_argument("--guard-quantile", type=float, required=True)
    ap.add_argument("--guard-symbols", default="BTC,ETH,SOL")
    ap.add_argument("--extra-guard", action="append", default=[], help="additional train-only guard as feature:direction:quantile")
    ap.add_argument("--latency-map", default="BTC:0,ETH:0,SOL:0")
    ap.add_argument("--random-runs", type=int, default=10000)
    ap.add_argument("--save", required=True)
    a = ap.parse_args()
    horizon = int(a.horizon)
    guard_symbols = {x.strip().upper() for x in a.guard_symbols.split(",") if x.strip()}
    latency_map = {x.split(":", 1)[0].upper(): int(x.split(":", 1)[1]) for x in a.latency_map.split(",") if ":" in x}
    extra_guards: list[tuple[str, str, float]] = []
    for raw_guard in a.extra_guard:
        parts = raw_guard.split(":")
        if len(parts) != 3 or parts[1] not in {"ge", "le"}:
            raise SystemExit(f"invalid --extra-guard {raw_guard!r}; expected feature:ge|le:quantile")
        extra_guards.append((parts[0], parts[1], float(parts[2])))

    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, 730)
    signals: dict[str, pd.Series] = {}
    selected: dict[str, object] = {}
    for s, frame in frames.items():
        mask = tables[s]["regime_id"].reindex(frame.index).eq("SIDEWAYS_LOWVOL").fillna(False)
        persistence = max(1, int(a.regime_persistence))
        if persistence > 1:
            mask = mask.rolling(persistence, min_periods=persistence).sum().eq(persistence)
        x = _features(frame)
        base, rank_meta = _base_ranker(frame, mask, horizon=horizon, start=start, split=split, end=end)
        shifted = base.astype(bool).shift(SETUP_SHIFT[s], fill_value=False)
        train_mask = mask & (frame.index >= start) & (frame.index < split)
        col = x.get(a.feature, pd.Series(np.nan, index=frame.index))
        threshold = float(col.loc[train_mask].quantile(a.guard_quantile))
        keep = col.ge(threshold) if a.direction == "ge" else col.le(threshold)
        guard_meta = []
        if s in guard_symbols:
            guard_meta.append({"feature": a.feature, "direction": a.direction, "quantile": a.guard_quantile, "threshold": threshold})
            for feature, direction, quantile in extra_guards:
                extra_col = x.get(feature, pd.Series(np.nan, index=frame.index))
                extra_threshold = float(extra_col.loc[train_mask].quantile(quantile))
                extra_keep = extra_col.ge(extra_threshold) if direction == "ge" else extra_col.le(extra_threshold)
                keep = keep & extra_keep.fillna(False)
                guard_meta.append({"feature": feature, "direction": direction, "quantile": quantile, "threshold": extra_threshold})
        signals[s] = shifted & mask & keep.fillna(False) if s in guard_symbols else shifted & mask
        signals[s] = signals[s] & (frame.index >= start) & (frame.index < end)
        selected[s] = {"setup_shift_bars": SETUP_SHIFT[s], "ranker": rank_meta, "guard_applied": s in guard_symbols, "guard_feature": a.feature if s in guard_symbols else None, "guard_direction": a.direction if s in guard_symbols else None, "guard_quantile": a.guard_quantile if s in guard_symbols else None, "guard_threshold": threshold if s in guard_symbols else None, "extra_guards": guard_meta[1:] if s in guard_symbols else [], "train_base_events": int((train_mask & shifted).sum()), "train_retained_events": int((train_mask & signals[s]).sum())}

    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({"base": "causal_score_only_ranker", "setup_shift": SETUP_SHIFT, "regime_persistence": max(1, int(a.regime_persistence)), "guard": {"feature": a.feature, "direction": a.direction, "quantile": a.guard_quantile, "symbols": sorted(guard_symbols)}, "latency_map": latency_map})
    guard_suffix = "".join(f"_{f}_{d}_q{q:.2f}" for f, d, q in extra_guards)
    spec = ExperimentSpec(experiment_id=f"short_70k_sideways_symbol_guard_{a.feature}_{a.direction}_q{a.guard_quantile:.2f}{guard_suffix}_h{horizon}", candidate_id="SHORT_70K_SIDEWAYS_SYMBOL_GUARD", candidate_version="symbol_guard_train_only_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id="SIDEWAYS_LOWVOL", symbols=SYMBOLS, execution_profile=profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, recent_days=120, holdout_days=219, random_runs=max(10, a.random_runs), random_seed=20260902, base_latency_bars=0, symbol_latency_bars=latency_map or None, latency_grid=(0, 1, 2, 4))
    result = evaluate_experiment(frames, signals, spec)
    result["mechanism_research"] = {"family": "causal_ranker_coin_setup_shift_feature_guard_stack" if extra_guards else "causal_ranker_coin_setup_shift_feature_guard", "regime": "SIDEWAYS_LOWVOL", "horizon_bars": horizon, "setup_shifts": SETUP_SHIFT, "regime_persistence_bars": max(1, int(a.regime_persistence)), "feature": a.feature, "direction": a.direction, "guard_quantile": a.guard_quantile, "extra_guards": [{"feature": f, "direction": d, "quantile": q} for f, d, q in extra_guards], "guard_symbols": sorted(guard_symbols), "signal_wait_bars_by_symbol": latency_map, "selected_by_symbol": selected, "selection": "train_only_ranker_then_train_only_feature_guard_stack", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
    report = {"schema_version": "short_70k_sideways_symbol_guard_v1", "report": "SHORT_70K_SIDEWAYS_SYMBOL_GUARD", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "scope": {"timeframe": "1h", "scope_days": 730, "regime": "SIDEWAYS_LOWVOL", "symbols": list(SYMBOLS)}, "result": result, "report_hash": canonical_hash(result)}
    path = save_report(report, a.save)
    p = result["pooled"]
    print("Saved", path, "status", result["status"], "gates", {k: (v.get("status") if isinstance(v, dict) else v) for k, v in result.get("gates", {}).items()})
    for w in ("full", "recent_120d", "holdout", "stress"):
        print(w, p.get(w))
    print("wf", result.get("walk_forward"), "mc", result.get("monte_carlo"), "latency", result.get("latency_controls"))


if __name__ == "__main__":
    main()
