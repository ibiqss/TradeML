# -*- coding: utf-8 -*-
"""Causal hard-stop grid on the closest SHORT ranker observations.

The ranker and its per-symbol context choices are frozen from the existing
train-only report.  This script changes only the executable exit profile and
replays every variant through the canonical evaluator.  It is a durability
probe, never a promotion or shadow-bundle generator.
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
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExitSpec,
    ExperimentSpec,
    classify_regimes,
    evaluate_experiment,
    save_report,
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
SCOPE_DAYS = 730
DEFAULT_HORIZONS = (96,)
DEFAULT_STOPS = (300.0, 500.0, 700.0, 900.0, 1200.0, 1500.0)
SOURCE_REPORT = "analysis/reports/short_70k_ranker_context_gate_1h_730d_20260901.json"


def _signals_for_choice(
    frames: dict[str, pd.DataFrame],
    tables: dict[str, pd.DataFrame],
    choices: dict[str, Any],
    *,
    regime: str,
    horizon: int,
    start: pd.Timestamp,
    split: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[str, pd.Series]:
    signals: dict[str, pd.Series] = {}
    for symbol, frame in frames.items():
        choice = choices.get(symbol)
        if not isinstance(choice, dict):
            continue
        x = _features(frame)
        regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
        y = _target(frame, horizon)
        train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & y.notna()
        try:
            _, scores, _ = _train_model(x, y, train_mask)
        except ValueError:
            continue
        signal = regime_mask & (scores >= float(choice["score_threshold"])) & (frame.index >= start) & (frame.index < end)
        column = choice.get("gate_column")
        if column:
            values = pd.to_numeric(x[column], errors="coerce")
            threshold = float(choice["gate_threshold"])
            signal &= (values >= threshold if choice.get("gate_direction") == "ge" else values <= threshold).fillna(False)
        signals[symbol] = signal.fillna(False).astype(bool)
    return signals


def run(*, horizons: tuple[int, ...] = DEFAULT_HORIZONS, stops: tuple[float, ...] = DEFAULT_STOPS, random_runs: int = 100) -> dict[str, Any]:
    source = json.loads(Path(SOURCE_REPORT).read_text(encoding="utf-8"))
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, SCOPE_DAYS)
    results: list[dict[str, Any]] = []
    selected = source.get("selected_by_regime", {})
    for regime in REGIMES:
        for horizon in horizons:
            choices = selected.get(regime, {}).get(str(int(horizon)))
            if not isinstance(choices, dict) or len(choices) != len(SYMBOLS):
                continue
            signals = _signals_for_choice(frames, tables, choices, regime=regime, horizon=horizon, start=start, split=split, end=end)
            if len(signals) != len(SYMBOLS):
                continue
            for stop in stops:
                profile = _profile(horizon)
                exit_spec = ExitSpec(f"fixed_{horizon}_hard_stop_{int(stop)}", horizon, hard_stop_bps=float(stop))
                spec = ExperimentSpec(
                    experiment_id=f"short_70k_ranker_exit_grid_{regime}_{horizon}_{int(stop)}",
                    candidate_id="SHORT_70K_RANKER_EXIT_GRID",
                    candidate_version="short_70k_ranker_exit_grid_v1",
                    sleeve="regime_short_research",
                    side="SHORT",
                    timeframe="1h",
                    regime_id=regime,
                    symbols=SYMBOLS,
                    execution_profile=profile,
                    exit_spec=exit_spec,
                    data_snapshot_id=canonical_hash({symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()} for symbol, frame in frames.items()}),
                    context_snapshot_id=canonical_hash({"source_report": SOURCE_REPORT, "exit": exit_spec.to_dict()}),
                    recent_days=120,
                    holdout_days=219,
                    random_runs=max(10, int(random_runs)),
                    random_seed=20260901,
                    base_latency_bars=0,
                    latency_grid=(0, 1, 2, 4),
                )
                result = evaluate_experiment(frames, signals, spec)
                result["mechanism_research"] = {
                    "family": "causal_ml_ranker_context_gate_hard_stop_grid",
                    "regime": regime,
                    "horizon_bars": horizon,
                    "hard_stop_bps": float(stop),
                    "source_report": SOURCE_REPORT,
                    "selection": "ranker_and_context_choice_frozen_from_train_only_report; exit_only_grid",
                    "target_net_return_bps": 70000.0,
                    "target_is_not_acceptance_gate": True,
                }
                results.append(result)
    return {
        "schema_version": "short_70k_ranker_exit_grid_v1",
        "report": "SHORT_70K_RANKER_EXIT_GRID",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": SCOPE_DAYS, "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)},
        "source_report": SOURCE_REPORT,
        "search_policy": {"horizons": list(horizons), "hard_stops_bps": list(stops), "exit_only": True, "no_promotion": True},
        "canonical_validation": results,
        "target": {"net_return_bps_per_regime": 70000.0, "meaning": "research target, not an acceptance gate"},
        "report_hash": canonical_hash({"source_report": SOURCE_REPORT, "results": [(r.get("status"), r.get("mechanism_research", {}).get("regime"), r.get("mechanism_research", {}).get("hard_stop_bps")) for r in results]}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizons", default="96")
    parser.add_argument("--stops", default="300,500,700,900,1200,1500")
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--save", default="analysis/reports/short_70k_ranker_exit_grid_1h_730d_20260901.json")
    args = parser.parse_args()
    horizons = tuple(int(value) for value in str(args.horizons).split(",") if value.strip())
    stops = tuple(float(value) for value in str(args.stops).split(",") if value.strip())
    report = run(horizons=horizons, stops=stops, random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for result in report["canonical_validation"]:
        meta = result["mechanism_research"]; full = result["pooled"]["full"]; p = result["pooled"]
        print(meta["regime"], meta["horizon_bars"], meta["hard_stop_bps"], "n", full["trade_count"], "full", round(full["net_return_bps"], 1), "recent", round(p["recent_120d"]["net_return_bps"], 1), "hold", round(p["holdout"]["net_return_bps"], 1), "mc", result.get("monte_carlo", {}).get("p05_final_bps"), "status", result["status"], "fails", result.get("hard_failures"))


if __name__ == "__main__":
    main()
