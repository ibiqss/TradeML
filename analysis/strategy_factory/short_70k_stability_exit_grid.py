# -*- coding: utf-8 -*-
"""Hard-stop durability probe on the train-stability SHORT ranker.

The signal/quantile selection is frozen from the stability-ranker report; this
experiment changes no entry feature and only measures whether a bounded
catastrophe stop repairs the loss tail without sacrificing the gates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, ExperimentSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import _features, _scope, _target, _train_model  # noqa: E402
from analysis.strategy_factory.short_70k_ranker_context_gate import _profile  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = SHORT_ACTIVE_REGIMES
HORIZON = 96
SCOPE_DAYS = 730
STOPS = (300.0, 500.0, 700.0, 900.0, 1200.0, 1500.0)
SOURCE = "analysis/reports/short_70k_stability_ranker_1h_730d_20260901.json"


def run(*, stops: tuple[float, ...] = STOPS, random_runs: int = 100) -> dict[str, Any]:
    source = json.loads(Path(SOURCE).read_text(encoding="utf-8"))
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, SCOPE_DAYS)
    models: dict[tuple[str, str], tuple[pd.Series, pd.Series, dict[str, Any]]] = {}
    for regime in REGIMES:
        picks = source.get("selected_by_regime", {}).get(regime, {}).get(str(HORIZON), {})
        if not isinstance(picks, dict) or len(picks) != len(SYMBOLS):
            continue
        for symbol, frame in frames.items():
            choice = picks.get(symbol)
            if not isinstance(choice, dict) or "threshold" not in choice:
                continue
            x = _features(frame); y = _target(frame, HORIZON)
            regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
            train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & y.notna()
            try:
                _, scores, _ = _train_model(x, y, train_mask)
            except ValueError:
                continue
            models[(regime, symbol)] = (scores, regime_mask, choice)
    results: list[dict[str, Any]] = []
    for regime in REGIMES:
        if any((regime, s) not in models for s in SYMBOLS):
            continue
        signals = {s: (models[(regime, s)][1] & (models[(regime, s)][0] >= float(models[(regime, s)][2]["threshold"])) & (frames[s].index >= start) & (frames[s].index < end)).fillna(False) for s in SYMBOLS}
        for stop in stops:
            exit_spec = ExitSpec(f"fixed_{HORIZON}_hard_stop_{int(stop)}", HORIZON, hard_stop_bps=float(stop))
            spec = ExperimentSpec(
                experiment_id=f"short_70k_stability_exit_{regime}_{int(stop)}", candidate_id="SHORT_70K_STABILITY_EXIT_GRID", candidate_version="short_70k_stability_exit_grid_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS,
                execution_profile=_profile(HORIZON), exit_spec=exit_spec,
                data_snapshot_id=canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}), context_snapshot_id=canonical_hash({"source": SOURCE, "stop": exit_spec.to_dict()}),
                recent_days=120, holdout_days=219, random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4),
            )
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": "causal_ml_ranker_train_stability_hard_stop", "regime": regime, "horizon_bars": HORIZON, "hard_stop_bps": float(stop), "source_report": SOURCE, "selection": "stability_ranker_choice_frozen; exit_only_grid", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
            results.append(result)
    return {"schema_version": "short_70k_stability_exit_grid_v1", "report": "SHORT_70K_STABILITY_EXIT_GRID", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": SCOPE_DAYS, "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "source_report": SOURCE, "search_policy": {"horizon": HORIZON, "hard_stops_bps": list(stops), "exit_only": True, "no_promotion": True}, "canonical_validation": results, "target": {"net_return_bps_per_regime": 70000.0, "meaning": "research target, not an acceptance gate"}, "report_hash": canonical_hash({"source": SOURCE, "results": [(r.get("status"), r.get("mechanism_research", {}).get("regime"), r.get("mechanism_research", {}).get("hard_stop_bps")) for r in results]})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--stops", default=','.join(str(x) for x in STOPS)); parser.add_argument("--random-runs", type=int, default=100); parser.add_argument("--save", default="analysis/reports/short_70k_stability_exit_grid_1h_730d_20260901.json"); args = parser.parse_args()
    report = run(stops=tuple(float(x) for x in str(args.stops).split(',') if x.strip()), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for r in report["canonical_validation"]:
        m = r["mechanism_research"]; p = r["pooled"]; print(m["regime"], m["hard_stop_bps"], "n", p["full"]["trade_count"], "full", round(p["full"]["net_return_bps"], 1), "recent", round(p["recent_120d"]["net_return_bps"], 1), "hold", round(p["holdout"]["net_return_bps"], 1), "mc", r.get("monte_carlo", {}).get("p05_final_bps"), "status", r["status"], "fails", r.get("hard_failures"))


if __name__ == "__main__":
    main()
