# -*- coding: utf-8 -*-
"""Pre-registered hard-stop grid on the direct causal ranker.

The ranker thresholds and signals are frozen from the train-only score model;
only a small catastrophe-stop grid is tested through the canonical evaluator.
This is not a promotion or bundle generator.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import SYMBOLS, _scope  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker_symbol_latency_profile import _base_ranker, _profile  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = tuple(SHORT_ACTIVE_REGIMES)
HORIZONS = (48, 96)
STOPS = (None, 250.0, 300.0, 350.0, 400.0, 500.0, 600.0, 700.0, 900.0)


def run(*, scope_days: int = 730, random_runs: int = 50, only_regime: str | None = None, only_horizon: int | None = None) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}; tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}; start, split, end = _scope(frames, scope_days)
    snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    validations: list[dict[str, Any]] = []; selected: dict[str, Any] = {}
    regimes = tuple(x for x in REGIMES if only_regime is None or x == only_regime)
    horizons = tuple(x for x in HORIZONS if only_horizon is None or int(x) == int(only_horizon))
    for regime in regimes:
        selected[regime] = {}
        for horizon in horizons:
            signals: dict[str, pd.Series] = {}; metadata: dict[str, Any] = {}
            for symbol, frame in frames.items():
                mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                signal, meta = _base_ranker(frame, mask, horizon=horizon, start=start, split=split, end=end)
                signals[symbol] = signal; metadata[symbol] = {k: v for k, v in meta.items() if k != "medians"}
            selected[regime][str(horizon)] = metadata
            for stop in STOPS:
                name = f"fixed_{horizon}" if stop is None else f"fixed_{horizon}_hard_stop_{int(stop)}"
                spec = ExperimentSpec(
                    experiment_id=f"short_70k_direct_ranker_stop_{regime}_{horizon}_{stop or 'none'}", candidate_id="SHORT_70K_DIRECT_RANKER_STOP", candidate_version="short_70k_direct_ranker_stop_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(name, horizon, hard_stop_bps=stop), data_snapshot_id=snapshot, context_snapshot_id=canonical_hash({"base": "causal_score_only_ranker", "stop_grid": STOPS}), recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4),
                )
                result = evaluate_experiment(frames, signals, spec)
                result["mechanism_research"] = {"family": "causal_score_only_ranker_hard_stop_grid", "regime": regime, "horizon_bars": int(horizon), "hard_stop_bps": stop, "selection": "ranker_thresholds_and_stop_grid_pre_registered; no holdout/full selection", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
                validations.append(result)
    return {"schema_version": "short_70k_direct_ranker_stop_grid_v1", "report": "SHORT_70K_DIRECT_RANKER_STOP_GRID", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(regimes)}, "search_policy": {"base": "exact_causal_score_only_ranker", "horizons": list(horizons), "hard_stop_bps": list(STOPS), "selection": "pre_registered_stop_grid_only", "target_bps_per_regime": 70000.0, "no_promotion": True}, "selected_by_regime": selected, "canonical_validation": validations, "target": {"net_return_bps_per_regime": 70000.0, "meaning": "research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selected, "validation": [(r.get("status"), r.get("mechanism_research", {}).get("regime"), r.get("mechanism_research", {}).get("horizon_bars"), r.get("mechanism_research", {}).get("hard_stop_bps")) for r in validations], "data_snapshot": snapshot})}


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--scope-days", type=int, default=730); p.add_argument("--random-runs", type=int, default=50); p.add_argument("--only-regime", default=None); p.add_argument("--only-horizon", type=int, default=None); p.add_argument("--save", default="analysis/reports/short_70k_direct_ranker_stop_grid_1h_730d_20260901.json"); a = p.parse_args(); report = run(scope_days=max(60, a.scope_days), random_runs=max(10, a.random_runs), only_regime=a.only_regime, only_horizon=a.only_horizon); path = save_report(report, a.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}"); [print(r['mechanism_research']['regime'],r['mechanism_research']['horizon_bars'],r['mechanism_research']['hard_stop_bps'],r['pooled']['full']['trade_count'],round(r['pooled']['full']['net_return_bps'],1),round(r['pooled']['recent_120d']['net_return_bps'],1),round(r['pooled']['holdout']['net_return_bps'],1),r['status'],r.get('hard_failures')) for r in report['canonical_validation']]


if __name__ == "__main__": main()
