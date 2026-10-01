# -*- coding: utf-8 -*-
"""Pre-registered coin setup-confirmation shift for the exact causal ranker.

This is a parity experiment, not a new score search: the score-only ranker
and thresholds are identical to the near-qualified study.  The hypothesis is
that SOL requires one additional closed-bar confirmation while BTC/ETH do
not.  The shifted signal is causal and the evaluator remains the source of
truth for every durability gate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker_symbol_latency_profile import _base_ranker  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import SYMBOLS, _scope  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = tuple(SHORT_ACTIVE_REGIMES); HORIZONS = (48, 96); SCOPE_DAYS = 730; TARGET_BPS = 70_000.0
SETUP_SHIFTS = {"BTC": 0, "ETH": 0, "SOL": 1}


def _shift(signal: pd.Series, regime_mask: pd.Series, delay: int, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    carried = signal.astype(bool).shift(int(delay), fill_value=False)
    return (carried & regime_mask.astype(bool) & (signal.index >= start) & (signal.index < end)).fillna(False).astype(bool)


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id=f"closed_candle_next_open_short_coin_setup_shift_h{int(horizon)}_v1", timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"), entry_latency_bars=0)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True); frames = {s: _prep(raw[s], s) for s in SYMBOLS}; tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}; start, split, end = _scope(frames, scope_days); data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}); validations = []; selected: dict[str, Any] = {}
    for regime in REGIMES:
        selected[regime] = {}
        for horizon in HORIZONS:
            signals: dict[str, pd.Series] = {}; meta: dict[str, Any] = {}
            for symbol, frame in frames.items():
                mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False); base, rank_meta = _base_ranker(frame, mask, horizon=horizon, start=start, split=split, end=end); signals[symbol] = _shift(base, mask, int(SETUP_SHIFTS[symbol]), start, end); meta[symbol] = {"setup_shift_bars": int(SETUP_SHIFTS[symbol]), "ranker": rank_meta}
            selected[regime][str(horizon)] = meta
            spec = ExperimentSpec(experiment_id=f"short_70k_causal_ranker_coin_setup_shift_{regime}_{horizon}", candidate_id="SHORT_70K_CAUSAL_RANKER_COIN_SETUP_SHIFT", candidate_version="short_70k_causal_ranker_coin_setup_shift_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=canonical_hash({"base": "causal_score_only_ranker", "setup_shifts": SETUP_SHIFTS, "selection": "pre_registered_causal_confirmation"}), recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4))
            result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"family": "causal_ranker_coin_setup_confirmation_shift", "regime": regime, "horizon_bars": int(horizon), "setup_shifts": SETUP_SHIFTS, "selection": "pre_registered_coin_microstructure_hypothesis; no PnL-based full-sample timing", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}; validations.append(result)
    return {"schema_version": "short_70k_causal_ranker_coin_setup_shift_v1", "report": "SHORT_70K_CAUSAL_RANKER_COIN_SETUP_SHIFT", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"base": "causal_score_only_ranker", "setup_shifts": SETUP_SHIFTS, "selection": "pre_registered_causal_confirmation", "target_bps_per_regime": TARGET_BPS, "no_promotion": True}, "selected_by_regime": selected, "canonical_validation": validations, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selected, "validation": [(v.get("status"), v.get("mechanism_research", {}).get("regime"), v.get("mechanism_research", {}).get("horizon_bars")) for v in validations], "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=50); parser.add_argument("--save", default="analysis/reports/short_70k_causal_ranker_coin_setup_shift_1h_730d_20260901.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}"); [print(r.get("mechanism_research", {}).get("regime"), r.get("mechanism_research", {}).get("horizon_bars"), r.get("pooled", {}).get("full", {}).get("trade_count"), round(float(r.get("pooled", {}).get("full", {}).get("net_return_bps") or 0), 1), round(float(r.get("pooled", {}).get("recent_120d", {}).get("net_return_bps") or 0), 1), round(float(r.get("pooled", {}).get("holdout", {}).get("net_return_bps") or 0), 1), r.get("status"), r.get("hard_failures")) for r in report["canonical_validation"]]


if __name__ == "__main__": main()
