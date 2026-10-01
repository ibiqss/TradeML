# -*- coding: utf-8 -*-
"""Train-only HGB ranker with a bounded two-feature context gate.

The prior context-gate study allowed one feature.  This follow-up tests a
small pre-registered set of orthogonal pairs (structure, positioning, flow or
cross-asset context) and chooses the pair/quantiles by chronological training
fold stability only.  It is an exploratory SHORT report and never creates a
candidate or a shadow bundle.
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

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
    save_report,
    summarize_rows,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import (  # noqa: E402
    _features,
    _scope,
    _target,
    _train_model,
)
from analysis.strategy_factory.short_70k_ranker_context_gate import _profile  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = SHORT_ACTIVE_REGIMES
HORIZONS = (48, 96, 144)
GATE_QUANTILES = (0.20, 0.40, 0.60, 0.80)
SCOPE_DAYS = 730
MIN_TRAIN_FOLD_TRADES = 8

# Pair catalog is fixed before validation.  The first member is a price
# structure/extension feature, the second is independent participation/context.
PAIR_CATALOG = (
    ("range_position48", "oi_pct_6"),
    ("range_position48", "flow_z48"),
    ("range_position48", "relative_strength_24"),
    ("range_position48", "return24"),
    ("z48", "oi_pct_6"),
    ("z48", "flow_z48"),
    ("z48", "relative_strength_24"),
    ("close_ema24_gap", "oi_pct_6"),
    ("close_ema24_gap", "flow_z48"),
    ("ema24_ema96_gap", "oi_pct_6"),
    ("ema24_ema96_gap", "flow_z48"),
    ("return24", "oi_pct_6"),
    ("return24", "flow_z48"),
    ("relative_strength_24", "oi_pct_6"),
    ("relative_strength_24", "flow_z48"),
)


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    positions = np.flatnonzero(mask.to_numpy())
    last = len(frame) - int(horizon) - 1
    valid = [int(p) for p in positions if int(p) <= last]
    if not valid:
        return []
    marker = pd.Series(False, index=frame.index)
    marker.iloc[valid] = True
    # Avoid importing private event helpers; this is the canonical first-event
    # contract used by the evaluator.
    from analysis.strategy_factory.event_study_core import non_overlapping_event_index
    return list(non_overlapping_event_index(frame, marker, int(horizon)))


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> list[float]:
    values: list[float] = []
    for ts in events:
        pos = int(frame.index.get_loc(ts))
        if pos + int(horizon) >= len(frame):
            continue
        entry = float(frame["open"].iloc[pos + 1]); close = float(frame["close"].iloc[pos + int(horizon)])
        if np.isfinite(entry) and entry > 0 and np.isfinite(close):
            values.append((entry - close) / entry * 10000.0 - 20.0)
    return values


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None}
    arr = np.asarray(values, dtype=float); pos = float(arr[arr > 0].sum()); neg = float(-arr[arr < 0].sum())
    return {"trades": int(len(arr)), "net_bps": float(arr.sum()), "avg_bps": float(arr.mean()), "pf": float(pos / neg) if neg else None}


def _direction(feature: str, regime: str) -> str:
    # For a SHORT score, high extension/relative strength/OI is normally
    # supportive; weak-flow/negative trend is supportive in the opposite tail.
    if feature in {"range_position48", "z48", "close_ema24_gap", "relative_strength_24", "return24", "oi_pct_6"}:
        return "ge"
    return "le"


def _choose(frame: pd.DataFrame, score: pd.Series, x: pd.DataFrame, mask: pd.Series, horizon: int, start: pd.Timestamp, split: pd.Timestamp) -> dict[str, Any] | None:
    train_mask = mask & (frame.index >= start) & (frame.index < split)
    if train_mask.sum() < 100:
        return None
    edges = pd.date_range(frame.index[train_mask].min(), split, periods=5)
    options: list[dict[str, Any]] = []
    for pair in PAIR_CATALOG:
        thresholds = []
        valid_pair = True
        for feature in pair:
            values = pd.to_numeric(x[feature], errors="coerce").loc[train_mask].dropna()
            if len(values) < 30:
                valid_pair = False; break
            thresholds.append((feature, [(q, float(values.quantile(q))) for q in GATE_QUANTILES]))
        if not valid_pair:
            continue
        for q1 in GATE_QUANTILES:
            for q2 in GATE_QUANTILES:
                t1 = dict(thresholds[0][1])[q1]; t2 = dict(thresholds[1][1])[q2]
                d1 = _direction(pair[0], str(mask.name or "")); d2 = _direction(pair[1], str(mask.name or ""))
                g1 = x[pair[0]] >= t1 if d1 == "ge" else x[pair[0]] <= t1
                g2 = x[pair[1]] >= t2 if d2 == "ge" else x[pair[1]] <= t2
                signal = mask & (score >= float(score.loc[train_mask].quantile(0.55))) & g1.fillna(False) & g2.fillna(False)
                folds: list[dict[str, Any]] = []
                for left, right in zip(edges[:-1], edges[1:]):
                    ev = _events(frame, signal, horizon, max(start, left), min(split, right))
                    folds.append(_stats(_values(frame, ev, horizon)))
                valid = [fold for fold in folds if int(fold["trades"]) >= MIN_TRAIN_FOLD_TRADES]
                if len(valid) < 3:
                    continue
                avg = np.asarray([float(fold["avg_bps"]) for fold in valid], dtype=float)
                options.append({"pair": pair, "q1": q1, "q2": q2, "threshold1": t1, "threshold2": t2, "direction1": d1, "direction2": d2, "score_quantile": 0.55, "folds": folds, "stability_score": float(np.median(avg) + 0.25 * np.min(avg))})
    return max(options, key=lambda item: (item["stability_score"], item["q1"], item["q2"])) if options else None


def _signal(frame: pd.DataFrame, x: pd.DataFrame, mask: pd.Series, choice: dict[str, Any], score: pd.Series, start: pd.Timestamp, split: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    train_mask = mask & (frame.index >= start) & (frame.index < split)
    score_threshold = float(score.loc[train_mask].quantile(float(choice["score_quantile"])))
    a, b = choice["pair"]
    ga = x[a] >= float(choice["threshold1"]) if choice["direction1"] == "ge" else x[a] <= float(choice["threshold1"])
    gb = x[b] >= float(choice["threshold2"]) if choice["direction2"] == "ge" else x[b] <= float(choice["threshold2"])
    return (mask & (score >= score_threshold) & ga.fillna(False) & gb.fillna(False) & (frame.index >= start) & (frame.index < end)).fillna(False).astype(bool)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 250) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(f, s) for s, f in raw.items()}
    tables = {s: classify_regimes(f, timeframe="1h") for s, f in frames.items()}
    start, split, end = _scope(frames, scope_days)
    validations: list[dict[str, Any]] = []
    selections: dict[str, Any] = {}
    for regime in REGIMES:
        selections[regime] = {}
        for horizon in HORIZONS:
            choices: dict[str, Any] = {}; signals: dict[str, pd.Series] = {}
            for symbol, frame in frames.items():
                mask = tables[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False)
                x = _features(frame); y = _target(frame, horizon); train_mask = mask & (frame.index >= start) & (frame.index < split) & y.notna()
                try:
                    _, score, _ = _train_model(x, y, train_mask)
                except ValueError:
                    continue
                choice = _choose(frame, score, x, mask, horizon, start, split)
                if choice is None:
                    continue
                choices[symbol] = choice; signals[symbol] = _signal(frame, x, mask, choice, score, start, split, end)
            if len(choices) != len(SYMBOLS):
                continue
            selections[regime][str(horizon)] = {s: {k: v for k, v in c.items() if k != "folds"} | {"folds": c["folds"]} for s, c in choices.items()}
            spec = ExperimentSpec(
                experiment_id=f"short_70k_ranker_pair_gate_{regime}_{horizon}", candidate_id="SHORT_70K_RANKER_PAIR_GATE_RESEARCH", candidate_version="short_70k_ranker_pair_gate_v1",
                sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS,
                execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                data_snapshot_id=canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}),
                context_snapshot_id=canonical_hash({"pair_catalog": PAIR_CATALOG, "selection": "train_fold_stability", "regime": regime, "horizon": horizon}),
                recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4),
            )
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": "causal_ml_ranker_pair_gate", "regime": regime, "horizon_bars": horizon, "selected_by_symbol": selections[regime][str(horizon)], "selection": "train_only_hgb_score_plus_pre_registered_pair_chronological_stability", "pair_catalog": PAIR_CATALOG, "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
            validations.append(result)
    return {
        "schema_version": "short_70k_ranker_pair_gate_v1", "report": "SHORT_70K_RANKER_PAIR_GATE_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)},
        "search_policy": {"pair_catalog": PAIR_CATALOG, "horizons": list(HORIZONS), "gate_quantiles": list(GATE_QUANTILES), "selection": "train_only_chronological_stability", "target_bps_per_regime": 70000.0, "no_promotion": True}, "selected_by_regime": selections, "canonical_validation": validations,
        "target": {"net_return_bps_per_regime": 70000.0, "meaning": "research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selections, "validation": [(r.get("status"), r.get("mechanism_research", {}).get("regime"), r.get("mechanism_research", {}).get("horizon_bars")) for r in validations]}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=250); parser.add_argument("--save", default="analysis/reports/short_70k_ranker_pair_gate_1h_730d_20260901.json"); args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for result in report["canonical_validation"]:
        m = result["mechanism_research"]; p = result["pooled"]; print(m["regime"],m["horizon_bars"],p["full"]["trade_count"],round(float(p["full"]["net_return_bps"]),1),round(float(p["recent_120d"]["net_return_bps"]),1),round(float(p["holdout"]["net_return_bps"]),1),result["status"],result.get("hard_failures"))


if __name__ == "__main__":
    main()
