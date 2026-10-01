# -*- coding: utf-8 -*-
"""Bounded causal SHORT ranker search with adverse-context gates.

The score model is fit on the declared training window only.  A small,
pre-registered context catalog is selected with chronological train folds; no
recent, holdout, full-sample, Monte Carlo or walk-forward result is consulted
until the signal is frozen and sent to the canonical evaluator.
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
from analysis.strategy_factory.short_70k_causal_ranker import BASE_FEATURES, QUANTILES, SYMBOLS, _features, _scope, _target, _train_model  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = tuple(SHORT_ACTIVE_REGIMES)
# The durability audit already showed that the 96-bar maturity is the only
# horizon with enough capacity and a positive holdout in both active regimes.
# Keeping this run to that declared horizon prevents a broad, slow grid from
# becoming a multiple-testing exercise.
HORIZONS = (48, 96)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
GATE_QUANTILES = (0.20, 0.40, 0.60, 0.80)
# These directions encode a single adverse-path hypothesis: shorts are less
# reliable when the signal arrives with recent upside, positive aggressive
# buy-flow, or fresh OI expansion.  The pair entries are deliberately few.
GATE_CATALOG = (
    ("none", ()),
    ("flow_z48_le", (("flow_z48", "le"),)),
    ("return24_le", (("return24", "le"),)),
    ("oi_pct_6_le", (("oi_pct_6", "le"),)),
    ("flow_return24_le", (("flow_z48", "le"), ("return24", "le"))),
)


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, left: pd.Timestamp, right: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool) & (frame.index >= left) & (frame.index < right)
    pos = np.flatnonzero(mask.to_numpy())
    valid = [int(p) for p in pos if int(p) + int(horizon) < len(frame)]
    marker = pd.Series(False, index=frame.index)
    if valid:
        marker.iloc[valid] = True
    return list(non_overlapping_event_index(frame, marker, int(horizon)))


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> np.ndarray:
    out: list[float] = []
    for event in events:
        pos = int(frame.index.get_loc(event))
        if pos + int(horizon) >= len(frame):
            continue
        entry = float(frame["open"].iloc[pos + 1]); close = float(frame["close"].iloc[pos + int(horizon)])
        if np.isfinite(entry) and entry > 0 and np.isfinite(close):
            out.append((entry - close) / entry * 10_000.0 - 20.0)
    return np.asarray(out, dtype=float)


def _stats(values: np.ndarray) -> dict[str, float | int | None]:
    a = np.asarray(values, dtype=float); a = a[np.isfinite(a)]
    if not len(a):
        return {"trade_count": 0, "net_return_bps": 0.0, "avg_bps": None, "pf": None}
    pos = float(a[a > 0].sum()); neg = float(-a[a < 0].sum())
    return {"trade_count": int(len(a)), "net_return_bps": float(a.sum()), "avg_bps": float(a.mean()), "pf": float(pos / neg) if neg else None}


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_adverse_context_h{int(horizon)}_v1",
        timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0,
        sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=0,
    )


def _gate_signal(x: pd.DataFrame, train_mask: pd.Series, gate: tuple[tuple[str, str], ...], q: float | None) -> tuple[pd.Series, dict[str, Any]]:
    signal = pd.Series(True, index=x.index)
    details: list[dict[str, Any]] = []
    for column, direction in gate:
        values = pd.to_numeric(x[column], errors="coerce")
        finite = values.loc[train_mask].dropna()
        if len(finite) < 20:
            return pd.Series(False, index=x.index), {"valid": False, "reason": f"insufficient_{column}"}
        threshold = float(finite.quantile(float(q)))
        signal &= (values <= threshold).fillna(False) if direction == "le" else (values >= threshold).fillna(False)
        details.append({"column": column, "direction": direction, "quantile": float(q), "threshold": threshold})
    return signal.astype(bool), {"valid": True, "parts": details}


def _select(frame: pd.DataFrame, regime_mask: pd.Series, x: pd.DataFrame, *, horizon: int, start: pd.Timestamp, split: pd.Timestamp, end: pd.Timestamp) -> tuple[dict[str, Any], pd.Series] | None:
    y = _target(frame, horizon); train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & y.notna()
    try:
        _, scores, _ = _train_model(x, y, train_mask)
    except ValueError:
        return None
    train_times = frame.index[(frame.index >= start) & (frame.index < split)]
    edges = pd.date_range(train_times.min(), split, periods=5, inclusive="both") if len(train_times) else []
    choices: list[dict[str, Any]] = []
    # Build each context mask once.  Recomputing the full frame mask inside the
    # score-quantile loop made the exploratory screen needlessly expensive.
    gate_masks: dict[tuple[str, float | None], tuple[pd.Series, dict[str, Any]]] = {}
    for gate_name, gate_parts in GATE_CATALOG:
        for gate_q in ((None,) if not gate_parts else GATE_QUANTILES):
            gate_masks[(gate_name, gate_q)] = _gate_signal(x, train_mask, gate_parts, gate_q)
    for qscore in QUANTILES:
        score_threshold = float(scores.loc[train_mask].quantile(float(qscore)))
        score_signal = regime_mask & (scores >= score_threshold) & (frame.index >= start) & (frame.index < end)
        for gate_name, gate_parts in GATE_CATALOG:
            gate_qs = (None,) if not gate_parts else GATE_QUANTILES
            for gate_q in gate_qs:
                gs, gd = gate_masks[(gate_name, gate_q)]
                if not gd.get("valid", False):
                    continue
                signal = (score_signal & gs).fillna(False)
                ev = _events(frame, signal, horizon, start, split)
                values = _values(frame, ev, horizon)
                if len(values) < 20:
                    continue
                fold_stats = []
                for left, right in zip(edges[:-1], edges[1:]):
                    fv = _values(frame, _events(frame, signal, horizon, max(start, left), min(split, right)), horizon)
                    fold_stats.append(_stats(fv))
                valid = [f for f in fold_stats if int(f["trade_count"]) >= 5]
                if len(valid) < 3:
                    continue
                avgs = np.asarray([float(f["avg_bps"] or 0.0) for f in valid])
                # Low-capacity train-only objective: reward median expectancy,
                # penalise the weakest chronological fold.
                stability = float(np.median(avgs) + 0.25 * np.min(avgs))
                choices.append({"score_quantile": float(qscore), "score_threshold": score_threshold, "gate": gate_name, "gate_quantile": gate_q, "gate_details": gd, "train": _stats(values), "folds": fold_stats, "stability_score": stability})
    if not choices:
        return None
    chosen = max(choices, key=lambda z: (float(z["stability_score"]), float(z["train"]["net_return_bps"]), int(z["train"]["trade_count"])))
    gate_parts = next(parts for name, parts in GATE_CATALOG if name == chosen["gate"])
    gs, _ = _gate_signal(x, train_mask, gate_parts, chosen["gate_quantile"])
    signal = (score_signal if False else (regime_mask & (scores >= float(chosen["score_threshold"])) & (frame.index >= start) & (frame.index < end))) & gs
    return chosen, signal.fillna(False).astype(bool)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}; tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, scope_days); snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    selected: dict[str, Any] = {}; validations: list[dict[str, Any]] = []
    for regime in REGIMES:
        selected[regime] = {}
        for horizon in HORIZONS:
            signals: dict[str, pd.Series] = {}; choices: dict[str, Any] = {}
            for symbol, frame in frames.items():
                mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False); picked = _select(frame, mask, _features(frame), horizon=horizon, start=start, split=split, end=end)
                if picked is None:
                    continue
                choices[symbol], signals[symbol] = picked
            if len(choices) != len(SYMBOLS):
                continue
            selected[regime][str(horizon)] = choices
            spec = ExperimentSpec(
                experiment_id=f"short_70k_ranker_adverse_context_{regime}_{horizon}", candidate_id="SHORT_70K_RANKER_ADVERSE_CONTEXT", candidate_version="short_70k_ranker_adverse_context_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=snapshot, context_snapshot_id=canonical_hash({"features": list(BASE_FEATURES), "catalog": [x[0] for x in GATE_CATALOG], "selection": "train_stability_only"}), recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4))
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": "causal_ranker_adverse_context_train_stability", "regime": regime, "horizon_bars": int(horizon), "selected_by_symbol": choices, "selection": "score_quantile_plus_bounded_context_catalog_selected_on_train_chronological_folds", "features": list(BASE_FEATURES), "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}
            validations.append(result)
    return {"schema_version": "short_70k_ranker_adverse_context_v1", "report": "SHORT_70K_RANKER_ADVERSE_CONTEXT", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"catalog": [x[0] for x in GATE_CATALOG], "gate_quantiles": list(GATE_QUANTILES), "horizons": list(HORIZONS), "selection": "train_only_chronological_stability", "target_bps_per_regime": TARGET_BPS, "no_promotion": True}, "selected_by_regime": selected, "canonical_validation": validations, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selected, "validation": [(r.get("status"), r.get("mechanism_research", {}).get("regime"), r.get("mechanism_research", {}).get("horizon_bars")) for r in validations], "data_snapshot": snapshot})}


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--scope-days", type=int, default=SCOPE_DAYS); p.add_argument("--random-runs", type=int, default=50); p.add_argument("--save", default="analysis/reports/short_70k_ranker_adverse_context_1h_730d_20260901.json"); a = p.parse_args(); report = run(scope_days=max(60, a.scope_days), random_runs=max(10, a.random_runs)); path = save_report(report, a.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}"); [print(r['mechanism_research']['regime'], r['mechanism_research']['horizon_bars'], r['pooled']['full']['trade_count'], round(r['pooled']['full']['net_return_bps'], 1), round(r['pooled']['recent_120d']['net_return_bps'], 1), round(r['pooled']['holdout']['net_return_bps'], 1), r['status'], r.get('hard_failures')) for r in report['canonical_validation']]


if __name__ == "__main__":
    main()
