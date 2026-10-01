# -*- coding: utf-8 -*-
"""Exact score-only ranker with an explicit per-symbol latency profile.

Unlike a signal shift, this preserves the ranker's signal candle and records
the coin-specific execution delay in ``ExperimentSpec.symbol_latency_bars``.
The delay is selected from train outcomes only; the evaluator then compares
each coin against the same latency grid and applies all durability gates.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import QUANTILES, SYMBOLS, _features, _scope, _target, _train_model  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = tuple(SHORT_ACTIVE_REGIMES); HORIZONS = (48, 96); DELAYS = (0, 1, 2, 4); SCOPE_DAYS = 730; TARGET_BPS = 70_000.0
# Prefer the most latency-robust (later) choice when its train expectancy is
# within this small pre-registered neighborhood of the train optimum.  This
# avoids selecting a brittle single-bar timing peak while never inspecting
# holdout/recent/full results.
LATENCY_TIE_TOLERANCE = 0.05


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id=f"closed_candle_next_open_short_causal_ranker_symbol_latency_profile_h{int(horizon)}_v1", timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"), entry_latency_bars=0)


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool) & (frame.index >= start) & (frame.index < end); return list(non_overlapping_event_index(frame, mask, int(horizon)))


def _value(frame: pd.DataFrame, timestamp: pd.Timestamp, horizon: int, latency: int = 0) -> float | None:
    pos = int(frame.index.get_loc(timestamp)); entry_pos = pos + 1 + int(latency); exit_pos = entry_pos + int(horizon) - 1
    if exit_pos >= len(frame): return None
    entry = float(frame["open"].iloc[entry_pos]); close = float(frame["close"].iloc[exit_pos])
    if not np.isfinite(entry) or entry <= 0 or not np.isfinite(close): return None
    return float((entry - close) / entry * 10_000.0 - 20.0)


def _stats(values: list[float]) -> dict[str, Any]:
    a = np.asarray(values, dtype=float); a = a[np.isfinite(a)]
    if not len(a): return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    pos = float(a[a > 0].sum()); neg = float(-a[a < 0].sum()); return {"trades": int(len(a)), "net_bps": float(a.sum()), "pf": float(pos / neg) if neg else None, "avg_bps": float(a.mean())}


def _base_ranker(frame: pd.DataFrame, mask: pd.Series, *, horizon: int, start: pd.Timestamp, split: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.Series, dict[str, Any]]:
    x = _features(frame); y = _target(frame, horizon); train_mask = mask & (frame.index >= start) & (frame.index < split) & y.notna();
    try: _, scores, medians = _train_model(x, y, train_mask)
    except ValueError: return pd.Series(False, index=frame.index), {}
    options = []
    for quantile in QUANTILES:
        threshold = float(scores.loc[train_mask].quantile(quantile)); signal = mask & (scores >= threshold) & (frame.index >= start) & (frame.index < end); vals = [_value(frame, ts, horizon) for ts in _events(frame, signal, horizon, start, split)]; vals = [v for v in vals if v is not None]; options.append({"quantile": float(quantile), "threshold": threshold, "train": _stats(vals)})
    eligible = [o for o in options if int(o["train"]["trades"]) >= 20]; choice = max(eligible or options, key=lambda o: float(o["train"].get("net_bps") or -1e18)); signal = mask & (scores >= float(choice["threshold"])) & (frame.index >= start) & (frame.index < end)
    return signal.fillna(False).astype(bool), {"quantile": choice["quantile"], "threshold": choice["threshold"], "train": choice["train"]}


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True); frames = {s: _prep(raw[s], s) for s in SYMBOLS}; tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}; start, split, end = _scope(frames, scope_days); data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}); validations = []; selected: dict[str, Any] = {}
    for regime in REGIMES:
        selected[regime] = {}
        for horizon in HORIZONS:
            base: dict[str, pd.Series] = {}; masks: dict[str, pd.Series] = {}; meta: dict[str, Any] = {}; delay_selection: dict[str, Any] = {}
            for symbol, frame in frames.items():
                mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False); masks[symbol] = mask; signal, rank_meta = _base_ranker(frame, mask, horizon=horizon, start=start, split=split, end=end); base[symbol] = signal; meta[symbol] = rank_meta; tested = []
                events = _events(frame, signal, horizon, start, end)
                for delay in DELAYS:
                    vals = [_value(frame, ts, horizon, delay) for ts in events if ts < split]; vals = [v for v in vals if v is not None]; tested.append({"delay_bars": int(delay), "train": _stats(vals)})
                eligible = [r for r in tested if int(r["train"]["trades"]) >= 20]
                pool = eligible or tested
                best_train = max(float(r["train"].get("net_bps") or -1e18) for r in pool)
                near_optimal = [r for r in pool if float(r["train"].get("net_bps") or -1e18) >= best_train * (1.0 - LATENCY_TIE_TOLERANCE)]
                # Prefer the earliest delay within the train neighborhood.  It
                # is the least assumption about an unobserved intrabar move,
                # while the tolerance prevents a brittle single-bar peak from
                # being treated as a genuine timing edge.
                pick = min(near_optimal, key=lambda r: int(r["delay_bars"]))
                delay_selection[symbol] = {"selected": pick, "tested": tested, "selection_rule": f"min_delay_within_{LATENCY_TIE_TOLERANCE:.0%}_of_train_best"}
            delays = {s: int(v["selected"]["delay_bars"]) for s, v in delay_selection.items()}; selected[regime][str(horizon)] = {"ranker": meta, "delay_selection": delay_selection, "symbol_latency_bars": delays}
            spec = ExperimentSpec(experiment_id=f"short_70k_causal_ranker_symbol_latency_profile_{regime}_{horizon}", candidate_id="SHORT_70K_CAUSAL_RANKER_SYMBOL_LATENCY_PROFILE", candidate_version="short_70k_causal_ranker_symbol_latency_profile_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=canonical_hash({"base": "causal_score_only_ranker", "delays": list(DELAYS), "selection": "train_only_per_symbol"}), recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=DELAYS, symbol_latency_bars=delays)
            signals = base; result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"family": "causal_score_ranker_symbol_latency_profile", "regime": regime, "horizon_bars": int(horizon), "symbol_latency_bars": delays, "selection": "exact_score_only_ranker_and per-symbol latency train_only", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}; validations.append(result)
    return {"schema_version": "short_70k_causal_ranker_symbol_latency_profile_v1", "report": "SHORT_70K_CAUSAL_RANKER_SYMBOL_LATENCY_PROFILE", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"base": "causal_score_only_ranker", "horizons": list(HORIZONS), "delays": list(DELAYS), "latency_tie_tolerance": LATENCY_TIE_TOLERANCE, "selection": "train_only_per_symbol; min_delay_within_train_neighborhood", "target_bps_per_regime": TARGET_BPS, "no_promotion": True}, "selected_by_regime": selected, "canonical_validation": validations, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selected, "validation": [(v.get("status"), v.get("mechanism_research", {}).get("regime"), v.get("mechanism_research", {}).get("horizon_bars")) for v in validations], "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=50); parser.add_argument("--save", default="analysis/reports/short_70k_causal_ranker_symbol_latency_profile_1h_730d_20260901.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}"); [print(r.get("mechanism_research", {}).get("regime"), r.get("mechanism_research", {}).get("horizon_bars"), r.get("pooled", {}).get("full", {}).get("trade_count"), round(float(r.get("pooled", {}).get("full", {}).get("net_return_bps") or 0), 1), round(float(r.get("pooled", {}).get("recent_120d", {}).get("net_return_bps") or 0), 1), round(float(r.get("pooled", {}).get("holdout", {}).get("net_return_bps") or 0), 1), r.get("status"), r.get("hard_failures")) for r in report["canonical_validation"]]


if __name__ == "__main__": main()
