# -*- coding: utf-8 -*-
"""Causal structural-stop durability probe for the frozen SHORT ranker.

This is a research-only overlay.  The ranker/context choices are loaded from
the pre-existing train-only report; only the executable SHORT invalidation
level is varied.  Results still go through the common evaluator and all
durability gates (including the 80-trade gate) remain authoritative.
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
from analysis.strategy_factory.short_70k_ranker_exit_grid import _signals_for_choice  # noqa: E402
from analysis.strategy_factory.short_70k_ranker_context_gate import _profile  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import _scope  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = SHORT_ACTIVE_REGIMES
SCOPE_DAYS = 730
HORIZON = 96
SOURCE_REPORT = "analysis/reports/short_70k_ranker_context_gate_1h_730d_20260901.json"
LEVELS = ("signal_high", "prev_high", "high20_prev", "high48_prev")
BUFFERS = (0.0, 0.5, 1.0)


def run(*, levels: tuple[str, ...] = LEVELS, buffers: tuple[float, ...] = BUFFERS, random_runs: int = 100) -> dict[str, Any]:
    source = json.loads(Path(SOURCE_REPORT).read_text(encoding="utf-8"))
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, SCOPE_DAYS)
    selected = source.get("selected_by_regime", {})
    results: list[dict[str, Any]] = []
    for regime in REGIMES:
        choices = selected.get(regime, {}).get(str(HORIZON))
        if not isinstance(choices, dict) or len(choices) != len(SYMBOLS):
            continue
        signals = _signals_for_choice(frames, tables, choices, regime=regime, horizon=HORIZON, start=start, split=split, end=end)
        if len(signals) != len(SYMBOLS):
            continue
        for level in levels:
            for buffer in buffers:
                exit_spec = ExitSpec(
                    name=f"structural_{level}_atr{buffer:g}_h{HORIZON}",
                    horizon_bars=HORIZON,
                    stop_policy="structural_plus_time",
                    structural_level=level,
                    structural_buffer_atr=float(buffer),
                    structural_trigger="intrabar",
                    structural_activation_bars=0,
                    catastrophic_stop_pct=0.10,
                    time_arm_bars=999,
                    time_confirm_bars=1,
                    time_persistence_bars=999,
                    time_mode="flow_neg",
                    time_confirmation_mode="checkpoint",
                )
                spec = ExperimentSpec(
                    experiment_id=f"short_70k_structural_{regime}_{level}_{buffer:g}",
                    candidate_id="SHORT_70K_STRUCTURAL_STOP_GRID",
                    candidate_version="short_70k_structural_stop_grid_v1",
                    sleeve="regime_short_research",
                    side="SHORT",
                    timeframe="1h",
                    regime_id=regime,
                    symbols=SYMBOLS,
                    execution_profile=_profile(HORIZON),
                    exit_spec=exit_spec,
                    data_snapshot_id=canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}),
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
                    "family": "causal_ml_ranker_context_gate_structural_stop",
                    "regime": regime,
                    "horizon_bars": HORIZON,
                    "structural_level": level,
                    "structural_buffer_atr": float(buffer),
                    "source_report": SOURCE_REPORT,
                    "selection": "ranker_and_context_choice_frozen_from_train_only_report; structural_exit_only_grid",
                    "target_net_return_bps": 70000.0,
                    "target_is_not_acceptance_gate": True,
                }
                results.append(result)
    return {
        "schema_version": "short_70k_structural_stop_grid_v1",
        "report": "SHORT_70K_STRUCTURAL_STOP_GRID",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": SCOPE_DAYS, "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)},
        "source_report": SOURCE_REPORT,
        "search_policy": {"horizon": HORIZON, "levels": list(levels), "buffers_atr": list(buffers), "exit_only": True, "no_promotion": True},
        "canonical_validation": results,
        "target": {"net_return_bps_per_regime": 70000.0, "meaning": "research target, not an acceptance gate"},
        "report_hash": canonical_hash({"source_report": SOURCE_REPORT, "results": [(r.get("status"), r.get("mechanism_research", {}).get("regime"), r.get("mechanism_research", {}).get("structural_level"), r.get("mechanism_research", {}).get("structural_buffer_atr")) for r in results]}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", default=",".join(LEVELS))
    parser.add_argument("--buffers", default=",".join(str(x) for x in BUFFERS))
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--save", default="analysis/reports/short_70k_structural_stop_grid_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(
        levels=tuple(x.strip() for x in str(args.levels).split(",") if x.strip()),
        buffers=tuple(float(x) for x in str(args.buffers).split(",") if x.strip()),
        random_runs=max(10, int(args.random_runs)),
    )
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for result in report["canonical_validation"]:
        meta = result["mechanism_research"]
        pooled = result["pooled"]
        full = pooled["full"]
        print(meta["regime"], meta["structural_level"], meta["structural_buffer_atr"], "n", full["trade_count"], "full", round(full["net_return_bps"], 1), "recent", round(pooled["recent_120d"]["net_return_bps"], 1), "hold", round(pooled["holdout"]["net_return_bps"], 1), "stress", round(result.get("stress", {}).get("net_return_bps", 0.0), 1), "mc", result.get("monte_carlo", {}).get("p05_final_bps"), "status", result["status"], "fails", result.get("hard_failures"))


if __name__ == "__main__":
    main()
