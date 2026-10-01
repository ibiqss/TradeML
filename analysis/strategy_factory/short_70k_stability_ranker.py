# -*- coding: utf-8 -*-
"""Train-stability SHORT ranker probe.

Unlike the earlier mean-return ranker, this screen chooses each symbol's score
quantile using only chronological sub-folds inside the training window.  It is
still exploratory: the untouched recent/holdout, latency, random, WF and MC
checks are run by the canonical evaluator and no candidate/bundle is made.
"""

from __future__ import annotations

import argparse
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
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
    save_report,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import (  # noqa: E402
    HORIZONS,
    QUANTILES,
    SYMBOLS,
    _features,
    _scope,
    _target,
    _train_model,
)
from analysis.strategy_factory.short_70k_ranker_context_gate import _profile  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = SHORT_ACTIVE_REGIMES
SCOPE_DAYS = 730
SOURCE = "train_only_chronological_stability_score"


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    positions = np.flatnonzero(mask.to_numpy())
    last = len(frame) - int(horizon) - 1
    marker = pd.Series(False, index=frame.index)
    valid = [int(p) for p in positions if int(p) <= last]
    if not valid:
        return []
    marker.iloc[valid] = True
    return list(non_overlapping_event_index(frame, marker, int(horizon)))


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> list[float]:
    values: list[float] = []
    for event in events:
        pos = int(frame.index.get_loc(event))
        if pos + int(horizon) >= len(frame):
            continue
        entry = float(frame["open"].iloc[pos + 1]); exit_price = float(frame["close"].iloc[pos + int(horizon)])
        if np.isfinite(entry) and entry > 0 and np.isfinite(exit_price):
            values.append((entry - exit_price) / entry * 10_000.0 - 20.0)
    return values


def _stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float); arr = arr[np.isfinite(arr)]
    return {"trades": int(len(arr)), "net_bps": float(arr.sum()) if len(arr) else 0.0, "avg_bps": float(arr.mean()) if len(arr) else 0.0}


def _stable_choice(frame: pd.DataFrame, regime_mask: pd.Series, scores: pd.Series, horizon: int, start: pd.Timestamp, split: pd.Timestamp) -> dict[str, Any] | None:
    train_index = frame.index[(regime_mask & (frame.index >= start) & (frame.index < split)).fillna(False)]
    if len(train_index) < 60:
        return None
    thresholds = [(float(q), float(scores.loc[train_index].quantile(float(q)))) for q in QUANTILES]
    train_start, train_end = train_index.min(), train_index.max()
    edges = pd.date_range(train_start, train_end + pd.Timedelta(seconds=1), periods=4, tz=train_start.tz)
    choices: list[dict[str, Any]] = []
    for quantile, threshold in thresholds:
        signal = regime_mask & (scores >= threshold)
        folds: list[dict[str, float]] = []
        for left, right in zip(edges[:-1], edges[1:]):
            ev = _events(frame, signal, horizon, max(start, left), min(split, right))
            folds.append(_stats(_values(frame, ev, horizon)))
        valid = [f for f in folds if int(f["trades"]) >= 8]
        if len(valid) < 3:
            continue
        avg = np.asarray([f["avg_bps"] for f in valid], dtype=float)
        # Stability is intentionally a train-only, low-capacity objective: the
        # weakest fold matters, with a small trade-count tie breaker.
        score = float(np.median(avg) + 0.25 * np.min(avg))
        choices.append({"quantile": quantile, "threshold": threshold, "folds": folds, "stability_score": score, "train": _stats(_values(frame, _events(frame, signal, horizon, start, split), horizon))})
    if not choices:
        return None
    return max(choices, key=lambda item: (float(item["stability_score"]), float(item["train"]["avg_bps"]), int(item["train"]["trades"])))


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 100, horizons: tuple[int, ...] = HORIZONS) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    selected: dict[str, dict[str, dict[str, Any]]] = {}
    models: dict[tuple[str, str, int], tuple[pd.Series, pd.Series, dict[str, Any]]] = {}
    for regime in REGIMES:
        selected[regime] = {}
        for symbol, frame in frames.items():
            regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
            x = _features(frame)
            for horizon in horizons:
                y = _target(frame, int(horizon)); train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & y.notna()
                try:
                    _, scores, medians = _train_model(x, y, train_mask)
                except ValueError:
                    continue
                choice = _stable_choice(frame, regime_mask, scores, int(horizon), start, split)
                if choice is not None:
                    models[(regime, symbol, int(horizon))] = (scores, regime_mask, choice)
        for horizon in horizons:
            picks = {s: models[(regime, s, int(horizon))][2] for s in SYMBOLS if (regime, s, int(horizon)) in models}
            if len(picks) == len(SYMBOLS):
                selected[regime][str(int(horizon))] = picks

    validations: list[dict[str, Any]] = []
    for regime in REGIMES:
        for horizon in horizons:
            picks = selected.get(regime, {}).get(str(int(horizon)))
            if not picks:
                continue
            signals: dict[str, pd.Series] = {}
            for symbol, frame in frames.items():
                scores, regime_mask, choice = models[(regime, symbol, int(horizon))]
                signals[symbol] = (regime_mask & (scores >= float(choice["threshold"])) & (frame.index >= start) & (frame.index < end)).fillna(False)
            spec = ExperimentSpec(
                experiment_id=f"short_70k_stability_ranker_{regime}_{int(horizon)}",
                candidate_id="SHORT_70K_STABILITY_RANKER",
                candidate_version="short_70k_stability_ranker_v1",
                sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS,
                execution_profile=_profile(int(horizon)), exit_spec=ExitSpec(f"fixed_{int(horizon)}", int(horizon)),
                data_snapshot_id=canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}),
                context_snapshot_id=canonical_hash({"features": list(_features(frames[SYMBOLS[0]]).columns), "selection": SOURCE}),
                recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4),
            )
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": "causal_ml_ranker_train_stability", "regime": regime, "horizon_bars": int(horizon), "selected_by_symbol": {s: {"quantile": picks[s]["quantile"], "threshold": picks[s]["threshold"], "stability_score": picks[s]["stability_score"], "folds": picks[s]["folds"]} for s in SYMBOLS}, "selection": SOURCE, "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
            validations.append(result)
    return {"schema_version": "short_70k_stability_ranker_v1", "report": "SHORT_70K_STABILITY_RANKER", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": scope_days, "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"model": "HistGradientBoostingRegressor", "selection": SOURCE, "horizons": list(horizons), "quantiles": list(QUANTILES), "target_bps_per_regime": 70000.0, "no_promotion": True}, "selected_by_regime": selected, "canonical_validation": validations, "target": {"net_return_bps_per_regime": 70000.0, "meaning": "research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selected, "validation": [(r.get("status"), r.get("mechanism_research", {}).get("regime"), r.get("mechanism_research", {}).get("horizon_bars")) for r in validations]})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=100); parser.add_argument("--horizons", default=','.join(str(x) for x in HORIZONS)); parser.add_argument("--save", default="analysis/reports/short_70k_stability_ranker_1h_730d_20260901.json"); args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), horizons=tuple(int(x) for x in str(args.horizons).split(',') if x.strip()))
    path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for r in report["canonical_validation"]:
        m = r["mechanism_research"]; p = r["pooled"]; print(m["regime"], m["horizon_bars"], "n", p["full"]["trade_count"], "full", round(p["full"]["net_return_bps"], 1), "recent", round(p["recent_120d"]["net_return_bps"], 1), "hold", round(p["holdout"]["net_return_bps"], 1), "status", r["status"], "fails", r.get("hard_failures"))


if __name__ == "__main__":
    main()
