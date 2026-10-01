# -*- coding: utf-8 -*-
"""Tail-aware joint context ranker for the three-coin SHORT scope.

This bounded experiment combines a train-only score quantile with at most one
pre-registered context gate per symbol.  Options are ranked on chronological
train-fold expectancy with a weak-fold penalty; full/recent/holdout and all
controls are evaluated only after the choice is frozen.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import HORIZONS, QUANTILES, SYMBOLS, _features, _scope, _target, _train_model  # noqa: E402
from analysis.strategy_factory.short_70k_ranker_context_gate import GATE_CATALOG, GATE_QUANTILES, _profile  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = SHORT_ACTIVE_REGIMES
SCOPE_DAYS = 730
KEEP_OPTIONS = 6


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool); mask &= (frame.index >= start) & (frame.index < end)
    marker = pd.Series(False, index=frame.index); positions = np.flatnonzero(mask.to_numpy()); last = len(frame) - int(horizon) - 1
    valid = [int(p) for p in positions if int(p) <= last]
    if not valid: return []
    marker.iloc[valid] = True
    return list(non_overlapping_event_index(frame, marker, int(horizon)))


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> list[float]:
    out: list[float] = []
    for event in events:
        pos = int(frame.index.get_loc(event))
        if pos + int(horizon) >= len(frame): continue
        entry = float(frame["open"].iloc[pos + 1]); exit_price = float(frame["close"].iloc[pos + int(horizon)])
        if np.isfinite(entry) and entry > 0 and np.isfinite(exit_price): out.append((entry - exit_price) / entry * 10_000.0 - 20.0)
    return out


def _stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float); arr = arr[np.isfinite(arr)]
    return {"trades": int(len(arr)), "net_bps": float(arr.sum()) if len(arr) else 0.0, "avg_bps": float(arr.mean()) if len(arr) else 0.0}


def _option_signal(model: dict[str, Any], option: dict[str, Any]) -> pd.Series:
    signal = model["regime_mask"] & (model["scores"] >= float(option["score_threshold"]))
    column = option.get("gate_column")
    if column:
        values = pd.to_numeric(model["features"].get(column, np.nan), errors="coerce")
        threshold = float(option["gate_threshold"])
        gate = values >= threshold if option.get("gate_direction") == "ge" else values <= threshold
        signal &= gate.fillna(False)
    return signal.fillna(False)


def _make_options(frame: pd.DataFrame, model: dict[str, Any], horizon: int, start: pd.Timestamp, split: pd.Timestamp) -> list[dict[str, Any]]:
    train_index = frame.index[(model["regime_mask"] & (frame.index >= start) & (frame.index < split)).fillna(False)]
    if len(train_index) < 60: return []
    edges = pd.date_range(train_index.min(), train_index.max() + pd.Timedelta(seconds=1), periods=4, tz=train_index.tz)
    options: list[dict[str, Any]] = []
    for quantile in QUANTILES:
        score_threshold = float(model["scores"].loc[train_index].quantile(float(quantile)))
        for gate_name, column, direction in GATE_CATALOG:
            gate_thresholds = (None,) if column is None else tuple(float(model["features"][column].loc[train_index].quantile(q)) for q in GATE_QUANTILES)
            for gate_quantile, gate_threshold in zip((None,) if column is None else GATE_QUANTILES, gate_thresholds):
                option = {"quantile": float(quantile), "score_threshold": score_threshold, "gate": gate_name, "gate_column": column, "gate_direction": direction, "gate_quantile": gate_quantile, "gate_threshold": gate_threshold}
                signal = _option_signal(model, option); folds: list[dict[str, float]] = []
                for left, right in zip(edges[:-1], edges[1:]):
                    folds.append(_stats(_values(frame, _events(frame, signal, horizon, max(start, left), min(split, right)), horizon)))
                valid = [f for f in folds if int(f["trades"]) >= 6]
                if len(valid) < 3: continue
                avg = np.asarray([f["avg_bps"] for f in valid], dtype=float)
                option["folds"] = folds; option["stability_score"] = float(np.median(avg) + 0.25 * np.min(avg)); option["train"] = _stats(_values(frame, _events(frame, signal, horizon, start, split), horizon)); options.append(option)
    options.sort(key=lambda item: (float(item["stability_score"]), float(item["train"]["avg_bps"]), int(item["train"]["trades"])), reverse=True)
    return options[:KEEP_OPTIONS]


def _choose_combo(frames: dict[str, pd.DataFrame], models: dict[str, dict[str, Any]], horizon: int, start: pd.Timestamp, split: pd.Timestamp) -> dict[str, Any] | None:
    indexes = [frame.index[(models[s]["regime_mask"] & (frame.index >= start) & (frame.index < split)).fillna(False)] for s, frame in frames.items()]
    union = pd.DatetimeIndex(sorted(set().union(*(set(index) for index in indexes))))
    if len(union) < 90: return None
    edges = pd.date_range(union.min(), union.max() + pd.Timedelta(seconds=1), periods=4, tz=union.tz)
    choices = [models[s]["options"] for s in SYMBOLS]
    best: dict[str, Any] | None = None
    for combo in itertools.product(*choices):
        folds: list[dict[str, float]] = []
        for left, right in zip(edges[:-1], edges[1:]):
            pooled: list[float] = []
            for symbol, option in zip(SYMBOLS, combo):
                signal = _option_signal(models[symbol], option); pooled.extend(_values(frames[symbol], _events(frames[symbol], signal, horizon, max(start, left), min(split, right)), horizon))
            folds.append(_stats(pooled))
        valid = [f for f in folds if int(f["trades"]) >= 20]
        if len(valid) < 3: continue
        avg = np.asarray([f["avg_bps"] for f in valid], dtype=float); score = float(np.median(avg) + 0.25 * np.min(avg))
        candidate = {"choices": {s: o for s, o in zip(SYMBOLS, combo)}, "folds": folds, "stability_score": score}
        if best is None or (score, sum(int(f["trades"]) for f in folds)) > (float(best["stability_score"]), sum(int(f["trades"]) for f in best["folds"])): best = candidate
    return best


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 100, horizons: tuple[int, ...] = HORIZONS) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True); frames = {s: _prep(raw[s], s) for s in SYMBOLS}; tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}; start, split, end = _scope(frames, scope_days); selected: dict[str, dict[str, Any]] = {}; validations: list[dict[str, Any]] = []
    for regime in REGIMES:
        selected[regime] = {}
        for horizon in horizons:
            models: dict[str, dict[str, Any]] = {}
            for symbol, frame in frames.items():
                x = _features(frame); y = _target(frame, int(horizon)); regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False); train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & y.notna()
                try: _, scores, _ = _train_model(x, y, train_mask)
                except ValueError: continue
                model = {"scores": scores, "regime_mask": regime_mask, "features": x}; model["options"] = _make_options(frame, model, int(horizon), start, split); models[symbol] = model
            if len(models) != len(SYMBOLS) or any(not models[s]["options"] for s in SYMBOLS): continue
            combo = _choose_combo(frames, models, int(horizon), start, split)
            if combo is None: continue
            selected[regime][str(int(horizon))] = combo
            signals = {s: (_option_signal(models[s], combo["choices"][s]) & (frames[s].index >= start) & (frames[s].index < end)).fillna(False) for s in SYMBOLS}
            spec = ExperimentSpec(experiment_id=f"short_70k_tail_context_{regime}_{int(horizon)}", candidate_id="SHORT_70K_TAIL_CONTEXT_RANKER", candidate_version="short_70k_tail_context_ranker_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(int(horizon)), exit_spec=ExitSpec(f"fixed_{int(horizon)}", int(horizon)), data_snapshot_id=canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}), context_snapshot_id=canonical_hash({"features": list(_features(frames[SYMBOLS[0]]).columns), "selection": "joint_train_fold_stability_with_one_context_gate"}), recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4))
            result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"family": "causal_ml_ranker_joint_tail_context_stability", "regime": regime, "horizon_bars": int(horizon), "selected_by_symbol": combo["choices"], "train_folds": combo["folds"], "train_stability_score": combo["stability_score"], "selection": "joint_BTC_ETH_SOL_train_only_fold_stability_with_one_preregistered_context_gate", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}; validations.append(result)
    return {"schema_version": "short_70k_tail_context_ranker_v1", "report": "SHORT_70K_TAIL_CONTEXT_RANKER", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": scope_days, "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"model": "HistGradientBoostingRegressor", "selection": "joint_train_only_fold_stability_with_one_context_gate", "horizons": list(horizons), "quantiles": list(QUANTILES), "gate_catalog": [x[0] for x in GATE_CATALOG], "target_bps_per_regime": 70000.0, "no_promotion": True}, "selected_by_regime": selected, "canonical_validation": validations, "target": {"net_return_bps_per_regime": 70000.0, "meaning": "research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selected, "validation": [(r.get("status"), r.get("mechanism_research", {}).get("regime"), r.get("mechanism_research", {}).get("horizon_bars")) for r in validations]})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=100); parser.add_argument("--horizons", default=','.join(str(x) for x in HORIZONS)); parser.add_argument("--save", default="analysis/reports/short_70k_tail_context_ranker_1h_730d_20260901.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), horizons=tuple(int(x) for x in str(args.horizons).split(',') if x.strip())); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for r in report["canonical_validation"]:
        m = r["mechanism_research"]; p = r["pooled"]; print(m["regime"], m["horizon_bars"], "n", p["full"]["trade_count"], "full", round(p["full"]["net_return_bps"], 1), "recent", round(p["recent_120d"]["net_return_bps"], 1), "hold", round(p["holdout"]["net_return_bps"], 1), "mc", r.get("monte_carlo", {}).get("p05_final_bps"), "status", r["status"], "fails", r.get("hard_failures"))


if __name__ == "__main__": main()
