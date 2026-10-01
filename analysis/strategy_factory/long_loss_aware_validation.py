# -*- coding: utf-8 -*-
"""Exact loss-aware validation for the strongest causal LONG candidates.

This is deliberately a small, pre-registered shortlist rather than another
parameter optimiser.  Each candidate is replayed by the canonical contract
with 100 Monte-Carlo paths; the report adds loss-tail and winner/loss balance
metrics so selection cannot be made on net bps alone.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.long_alpha_mechanism_grid_research import (
    HORIZON_BARS, REGIME, SYMBOLS, _candidate_configs, _mask_from_config, _profile, _scope_frames,
)
from analysis.strategy_factory.long_temporal_context_research import _temporal_mask
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report

REPORT_VERSION = "long_loss_aware_validation_v1"

# Shortlist was fixed after the broad causal screen.  It contains the best
# gross candidate, and close alternatives with materially lower loss tails.
SHORTLIST = (
    ("temporal_43k", 369, {"return48_max": .05, "return72_max": .05, "return96_max": .06, "prior_range48_max": .90, "prior_shift": 3}),
    ("risk_42k", 369, {"return48_max": .05, "return72_max": .03, "return96_max": .06, "prior_range48_max": .90, "prior_shift": 3}),
    ("risk_42k_flow", 279, {"return48_max": .05, "return72_max": .03, "return96_max": .06, "prior_range48_max": .90, "prior_shift": 3}),
    ("mc_pass_40k", 288, {"return48_max": .03, "return72_max": .05, "return96_max": .06, "prior_range48_max": .90, "prior_shift": 3}),
    ("mc_pass_low_tail", 288, {"return48_max": .03, "return72_max": .03, "return96_max": .06, "prior_range48_max": .90, "prior_shift": 3}),
)


def _loss_summary(result: dict) -> dict:
    rows = result.get("trades", [])
    returns = np.asarray([float(row.get("net_return_bps", np.nan)) for row in rows], dtype=float)
    returns = returns[np.isfinite(returns)]
    losers = returns[returns < 0]
    winners = returns[returns > 0]
    sorted_losers = np.sort(losers)
    loss_abs = float(-losers.sum()) if len(losers) else 0.0
    bottom10 = float(-sorted_losers[:10].sum()) if len(sorted_losers) >= 10 else loss_abs
    bottom50 = float(-sorted_losers[:50].sum()) if len(sorted_losers) >= 50 else loss_abs
    full = result.get("pooled", {}).get("full", {})
    return {
        "trade_count": int(len(returns)),
        "winner_count": int(len(winners)),
        "loser_count": int(len(losers)),
        "winner_bps": float(winners.sum()) if len(winners) else 0.0,
        "loss_bps_abs": loss_abs,
        "avg_loser_bps": float(losers.mean()) if len(losers) else None,
        "p05_loser_bps": float(np.quantile(losers, .05)) if len(losers) else None,
        "worst_loser_bps": float(losers.min()) if len(losers) else None,
        "bottom10_loss_bps_abs": bottom10,
        "bottom50_loss_bps_abs": bottom50,
        "bottom10_loss_share": float(bottom10 / loss_abs) if loss_abs else None,
        "net_to_loss_ratio": float(full.get("net_return_bps", 0.0) / loss_abs) if loss_abs else None,
        "full_net_return_bps": full.get("net_return_bps"),
        "full_pf": full.get("pf"),
        "full_max_dd_bps": full.get("max_dd_bps"),
    }


def run(*, random_runs: int = 100, scope_days: int = 730) -> dict:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=scope_days)
    _scope_frames(frames, scope_start)
    configs = _candidate_configs()
    snapshot = canonical_hash({symbol: str(frame.index.max()) for symbol, frame in frames.items()})
    results = []
    for rank, (name, config_index, rule) in enumerate(SHORTLIST, 1):
        config = configs[config_index]
        signals = {}
        for symbol, frame in frames.items():
            signal = _temporal_mask(frame, _mask_from_config(frame, config), rule)
            signal.loc[signal.index < scope_start] = False
            signals[symbol] = signal
        spec = ExperimentSpec(
            experiment_id=f"long_loss_aware_{rank:02d}_730d",
            candidate_id="LONG_LOSS_AWARE_SHORTLIST",
            candidate_version=REPORT_VERSION,
            sleeve="regime_long_research",
            side="LONG",
            timeframe="1h",
            regime_id=REGIME,
            symbols=SYMBOLS,
            execution_profile=_profile(4),
            exit_spec=ExitSpec("fixed_48", HORIZON_BARS),
            data_snapshot_id=snapshot,
            context_snapshot_id=canonical_hash({s: "all_context" for s in SYMBOLS}),
            base_latency_bars=4,
            latency_grid=(0, 1, 2, 4),
            holdout_days=219,
            random_runs=max(100, int(random_runs)),
        )
        result = evaluate_experiment(frames, signals, spec)
        result["loss_aware"] = {"shortlist_name": name, "config_index": config_index, "base_config": config, "temporal_rule": rule, "metrics": _loss_summary(result), "research_only": True}
        results.append(result)
    return {"schema_version": REPORT_VERSION, "report": "LONG_LOSS_AWARE_VALIDATION", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "scope": {"scope_days": scope_days, "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat()}, "selection": {"selection_basis": "fixed shortlist from causal broad screen", "shortlist_size": len(SHORTLIST), "loss_metrics_are_descriptive": True}, "results": results, "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/long_loss_aware_validation_730d_20260828.json")
    args = parser.parse_args()
    report = run(random_runs=max(100, args.random_runs), scope_days=max(180, args.scope_days))
    save_report(report, args.save)
    for result in report["results"]:
        m = result["loss_aware"]["metrics"]
        print(result["loss_aware"]["shortlist_name"], "net=", round(m["full_net_return_bps"], 1), "pf=", round(m["full_pf"], 3), "dd=", round(m["full_max_dd_bps"], 1), "loss=", round(m["loss_bps_abs"], 1), "bottom10=", round(m["bottom10_loss_bps_abs"], 1), "ratio=", round(m["net_to_loss_ratio"], 3), "hard=", result.get("hard_failures"))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
