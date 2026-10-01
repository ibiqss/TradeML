# -*- coding: utf-8 -*-
"""Hard-stop stress grid on the near-qualified causal SHORT ranker.

The score-only ranker and the pre-registered BTC/ETH/SOL setup shift are held
fixed.  Only a small, declared catastrophic price-distance stop is varied;
each row remains subject to every canonical durability gate.  This is a
research artifact, not a candidate generator.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import SYMBOLS, _scope  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker_coin_setup_shift import SETUP_SHIFTS, _profile, _shift  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker_symbol_latency_profile import _base_ranker  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = tuple(SHORT_ACTIVE_REGIMES); HORIZONS = (48, 96); STOPS = (None, 400.0, 500.0, 600.0, 700.0, 800.0, 1000.0); SCOPE_DAYS = 730; TARGET_BPS = 70_000.0


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 10, only_regime: str | None = None, only_horizon: int | None = None) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True); frames = {s: _prep(raw[s], s) for s in SYMBOLS}; tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}; start, split, end = _scope(frames, scope_days); data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}); validations: list[dict[str, Any]] = []; selection: dict[str, Any] = {}
    regimes = tuple(regime for regime in REGIMES if only_regime is None or regime == only_regime)
    horizons = tuple(horizon for horizon in HORIZONS if only_horizon is None or int(horizon) == int(only_horizon))
    for regime in regimes:
        selection[regime] = {}
        for horizon in horizons:
            signals: dict[str, pd.Series] = {}; ranker_meta: dict[str, Any] = {}
            for symbol, frame in frames.items():
                mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False); base, meta = _base_ranker(frame, mask, horizon=horizon, start=start, split=split, end=end); signals[symbol] = _shift(base, mask, SETUP_SHIFTS[symbol], start, end); ranker_meta[symbol] = {key: value for key, value in meta.items() if key != "medians"}
            selection[regime][str(horizon)] = {"setup_shifts": SETUP_SHIFTS, "ranker": ranker_meta}
            for stop in STOPS:
                name = f"fixed_{horizon}" if stop is None else f"fixed_{horizon}_hard_stop_{int(stop)}"
                spec = ExperimentSpec(experiment_id=f"short_70k_coin_setup_shift_stop_{regime}_{horizon}_{stop or 'none'}", candidate_id="SHORT_70K_COIN_SETUP_SHIFT_STOP_GRID", candidate_version="short_70k_coin_setup_shift_stop_grid_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(name, horizon, hard_stop_bps=stop), data_snapshot_id=data_snapshot, context_snapshot_id=canonical_hash({"base": "causal_score_only_ranker", "setup_shifts": SETUP_SHIFTS, "hard_stop_grid": STOPS}), recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4))
                result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"family": "causal_ranker_coin_setup_shift_hard_stop_grid", "regime": regime, "horizon_bars": int(horizon), "setup_shifts": SETUP_SHIFTS, "hard_stop_bps": stop, "selection": "signal and setup shift fixed; stop values pre_registered", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}; validations.append(result)
    return {"schema_version": "short_70k_coin_setup_shift_stop_grid_v1", "report": "SHORT_70K_COIN_SETUP_SHIFT_STOP_GRID", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(regimes)}, "search_policy": {"base": "exact_score_only_ranker", "setup_shifts": SETUP_SHIFTS, "hard_stop_grid_bps": list(STOPS), "selection": "no_stop_selected_from_holdout_or_recent", "target_bps_per_regime": TARGET_BPS, "no_promotion": True}, "selected_by_regime": selection, "canonical_validation": validations, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "research target, not an acceptance gate"}, "report_hash": canonical_hash({"selection": selection, "validation": [(v.get("status"), v.get("mechanism_research", {}).get("regime"), v.get("mechanism_research", {}).get("horizon_bars"), v.get("mechanism_research", {}).get("hard_stop_bps")) for v in validations], "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=10); parser.add_argument("--only-regime", default=None); parser.add_argument("--only-horizon", type=int, default=None); parser.add_argument("--save", default="analysis/reports/short_70k_causal_ranker_coin_setup_shift_stop_grid_1h_730d_20260901.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), only_regime=args.only_regime, only_horizon=args.only_horizon); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}"); [print(r.get("mechanism_research", {}).get("regime"), r.get("mechanism_research", {}).get("horizon_bars"), r.get("mechanism_research", {}).get("hard_stop_bps"), r.get("pooled", {}).get("full", {}).get("trade_count"), round(float(r.get("pooled", {}).get("full", {}).get("net_return_bps") or 0), 1), round(float(r.get("pooled", {}).get("recent_120d", {}).get("net_return_bps") or 0), 1), round(float(r.get("pooled", {}).get("holdout", {}).get("net_return_bps") or 0), 1), r.get("status"), r.get("hard_failures")) for r in report["canonical_validation"]]


if __name__ == "__main__": main()
