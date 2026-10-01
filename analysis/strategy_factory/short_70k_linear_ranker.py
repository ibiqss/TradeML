# -*- coding: utf-8 -*-
"""Low-complexity causal SHORT ranker used as a durability probe.

Unlike the gradient-boosted discovery ranker, this experiment fits one
regularised linear model per symbol/regime/horizon on the train segment only.
The score threshold is also selected on that segment.  It is intentionally
small and transparent: the purpose is to test whether the 70k observation
survives a model with much less capacity, not to create a candidate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExitSpec,
    ExperimentSpec,
    classify_regimes,
    evaluate_experiment,
    save_report,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import _features, _profile, _scope, _stats, _values  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (48, 96, 144, 192, 288)
QUANTILES = (0.60, 0.70, 0.80, 0.90)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def _target(frame: pd.DataFrame, horizon: int) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    exit_price = pd.to_numeric(frame["close"], errors="coerce").shift(-int(horizon))
    return (entry - exit_price) / entry * 10_000.0 - 20.0


def _fit_scores(features: pd.DataFrame, target: pd.Series, mask: pd.Series) -> pd.Series:
    train_index = features.index[mask & target.notna()]
    if len(train_index) < 40:
        raise ValueError("insufficient training rows")
    medians = features.loc[train_index].median().fillna(0.0)
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    model.fit(features.loc[train_index].fillna(medians).fillna(0.0), target.loc[train_index].to_numpy(dtype=float))
    return pd.Series(model.predict(features.fillna(medians).fillna(0.0)), index=features.index, dtype=float)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 100, top_per_regime: int = 3) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    models: dict[tuple[str, str, int], tuple[pd.Series, pd.Series, float, dict[str, Any]]] = {}
    for regime in SHORT_ACTIVE_REGIMES:
        for symbol, frame in frames.items():
            features = _features(frame)
            regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
            for horizon in HORIZONS:
                target = _target(frame, horizon)
                train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & target.notna()
                try:
                    scores = _fit_scores(features, target, train_mask)
                except ValueError:
                    continue
                train_scores = scores.loc[train_mask]
                choices: list[tuple[float, float, dict[str, Any]]] = []
                for quantile in QUANTILES:
                    threshold = float(train_scores.quantile(quantile))
                    signal = regime_mask & (scores >= threshold) & (frame.index >= start) & (frame.index < end)
                    events = _events(frame, signal, horizon, start, end)
                    train_events = [event for event in events if event < split]
                    train_stats = _stats(_values(frame, train_events, horizon))
                    choices.append((quantile, threshold, train_stats))
                choices = [choice for choice in choices if int(choice[2].get("trades") or 0) >= 20] or choices
                chosen = max(choices, key=lambda choice: float(choice[2].get("net_bps") or -1e18))
                models[(regime, symbol, int(horizon))] = (regime_mask, scores, chosen[1], {"quantile": chosen[0], "threshold": chosen[1]})

    results: list[dict[str, Any]] = []
    for regime in SHORT_ACTIVE_REGIMES:
        ranked: list[tuple[float, int, dict[str, Any], dict[str, pd.Series]]] = []
        for horizon in HORIZONS:
            signals: dict[str, pd.Series] = {}
            selected: dict[str, Any] = {}
            for symbol, frame in frames.items():
                item = models.get((regime, symbol, int(horizon)))
                if item is None:
                    continue
                regime_mask, scores, threshold, selection = item
                signals[symbol] = regime_mask & (scores >= threshold) & (frame.index >= start) & (frame.index < end)
                selected[symbol] = selection
            if not signals:
                continue
            train_values: list[float] = []
            for symbol, frame in frames.items():
                signal = signals.get(symbol)
                if signal is None:
                    continue
                events = _events(frame, signal, horizon, start, end)
                train_values.extend(_values(frame, [event for event in events if event < split], horizon))
            train_net = float(np.asarray(train_values, dtype=float).sum()) if train_values else -1e18
            ranked.append((train_net, int(horizon), selected, signals))
        for _, horizon, selected, signals in sorted(ranked, key=lambda item: (-item[0], item[1]))[: max(1, int(top_per_regime))]:
            spec = ExperimentSpec(
                experiment_id=f"short_70k_linear_ranker_{regime}_{horizon}",
                candidate_id="SHORT_70K_LINEAR_RANKER",
                candidate_version="short_70k_linear_ranker_v1",
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=regime,
                symbols=SYMBOLS,
                execution_profile=_profile(horizon),
                exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                data_snapshot_id=canonical_hash({symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()} for symbol, frame in frames.items()}),
                context_snapshot_id=canonical_hash({"features": list(_features(frames[SYMBOLS[0]]).columns), "model": "ridge_alpha_10"}),
                recent_days=120,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=max(10, int(random_runs)),
                random_seed=20260901,
                base_latency_bars=0,
                latency_grid=(0, 1, 2, 4),
            )
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {
                "family": "causal_linear_ranker",
                "regime": regime,
                "horizon_bars": horizon,
                "selected_by_symbol": selected,
                "selection": "train_only_ridge_score_quantile",
                "features": list(_features(frames[SYMBOLS[0]]).columns),
                "target_net_return_bps": TARGET_BPS,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)

    return {
        "schema_version": "short_70k_linear_ranker_v1",
        "report": "SHORT_70K_LINEAR_RANKER",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(SHORT_ACTIVE_REGIMES)},
        "search_policy": {"model": "Ridge(alpha=10)", "horizons": list(HORIZONS), "quantiles": list(QUANTILES), "selection": "train_only_per_symbol_model_and_score_quantile", "target_bps_per_regime": TARGET_BPS, "no_promotion": True},
        "canonical_validation": results,
        "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "separate research target, not an acceptance gate"},
        "report_hash": canonical_hash({"results": [(r.get("status"), r.get("mechanism_research", {}).get("regime"), r.get("mechanism_research", {}).get("horizon_bars")) for r in results]}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--top-per-regime", type=int, default=3)
    parser.add_argument("--save", default="analysis/reports/short_70k_linear_ranker_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), top_per_regime=max(1, int(args.top_per_regime)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for result in report["canonical_validation"]:
        meta = result["mechanism_research"]
        full = result["pooled"]["full"]
        print(meta["regime"], meta["horizon_bars"], "n", full["trade_count"], "full", round(full["net_return_bps"], 1), "recent", round(result["pooled"]["recent_120d"]["net_return_bps"], 1), "hold", round(result["pooled"]["holdout"]["net_return_bps"], 1), "status", result["status"], "fails", result.get("hard_failures"))


if __name__ == "__main__":
    main()
