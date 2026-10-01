# -*- coding: utf-8 -*-
"""Causal time-thesis protection on the direct Transition SHORT ranker.

The frozen signal is unchanged.  A position is closed only after a minimum
age when its signed SHORT return is adverse and buy-flow remains adverse for a
declared persistence window.  The grid is pre-registered and evaluated by the
canonical durability gates.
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


REGIME = "TRANSITION"
HORIZON = 48
# (arm age, confirm signed return threshold, persistence bars)
GRID = ((8, 0.0, 2), (12, 0.0, 2), (16, 0.0, 2), (12, -50.0, 2), (12, -100.0, 2), (12, -100.0, 3), (16, -100.0, 3), (16, -150.0, 3))


def run(*, scope_days: int = 730, random_runs: int = 50) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}; tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}; start, split, end = _scope(frames, scope_days)
    snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    signals: dict[str, pd.Series] = {}; ranker_meta: dict[str, Any] = {}
    for symbol, frame in frames.items():
        mask = tables[symbol]["regime_id"].reindex(frame.index).eq(REGIME).fillna(False); signals[symbol], meta = _base_ranker(frame, mask, horizon=HORIZON, start=start, split=split, end=end); ranker_meta[symbol] = {k: v for k, v in meta.items() if k != "medians"}
    validations: list[dict[str, Any]] = []
    for arm, threshold, persistence in GRID:
        spec = ExperimentSpec(
            experiment_id=f"short_70k_direct_ranker_time_thesis_{REGIME}_{HORIZON}_{arm}_{int(threshold)}_{persistence}", candidate_id="SHORT_70K_DIRECT_RANKER_TIME_THESIS", candidate_version="short_70k_direct_ranker_time_thesis_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=REGIME, symbols=SYMBOLS, execution_profile=_profile(HORIZON), exit_spec=ExitSpec(f"time_thesis_{arm}_{int(threshold)}_{persistence}", HORIZON, time_arm_bars=int(arm), time_confirm_bars=None, time_persistence_bars=int(persistence), time_arm_threshold_bps=0.0, time_confirm_threshold_bps=float(threshold), time_mode="flow_neg", time_confirmation_mode="rolling"), data_snapshot_id=snapshot, context_snapshot_id=canonical_hash({"base": "causal_score_only_ranker", "time_thesis_grid": GRID}), recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4),
        )
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {"family": "causal_score_only_ranker_time_thesis_protection", "regime": REGIME, "horizon_bars": HORIZON, "time_arm_bars": int(arm), "time_confirm_threshold_bps": float(threshold), "time_persistence_bars": int(persistence), "selection": "frozen_direct_ranker; pre_registered causal time/flow grid", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
        validations.append(result)
    return {"schema_version": "short_70k_direct_ranker_time_thesis_v1", "report": "SHORT_70K_DIRECT_RANKER_TIME_THESIS", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regime": REGIME}, "search_policy": {"base": "exact_causal_score_only_ranker", "grid": [list(x) for x in GRID], "selection": "pre_registered_time_thesis_grid", "target_bps": 70000.0, "no_promotion": True}, "ranker": ranker_meta, "canonical_validation": validations, "report_hash": canonical_hash({"grid": GRID, "validation": [(r.get("status"), r.get("hard_failures")) for r in validations], "data_snapshot": snapshot})}


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--scope-days", type=int, default=730); p.add_argument("--random-runs", type=int, default=50); p.add_argument("--save", default="analysis/reports/short_70k_direct_ranker_time_thesis_transition_h48_1h_730d_20260901.json"); a = p.parse_args(); report = run(scope_days=max(60, a.scope_days), random_runs=max(10, a.random_runs)); path = save_report(report, a.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}"); [print(r['mechanism_research']['time_arm_bars'],r['mechanism_research']['time_confirm_threshold_bps'],r['mechanism_research']['time_persistence_bars'],r['pooled']['full']['trade_count'],round(r['pooled']['full']['net_return_bps'],1),round(r['pooled']['recent_120d']['net_return_bps'],1),round(r['pooled']['holdout']['net_return_bps'],1),r['status'],r.get('hard_failures')) for r in report['canonical_validation']]


if __name__ == "__main__": main()
