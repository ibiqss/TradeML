# -*- coding: utf-8 -*-
"""Full-contract validation for a predeclared TRANSITION LONG shortlist.

This is research-only.  It evaluates the candidates identified in the
transition discovery report with the canonical replay and writes one explicit
comparison report; it never creates a candidate, shadow bundle, or live file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.regime_mechanism_search import (  # noqa: E402
    _full_spec,
    _hypotheses,
    _load_frames,
)
from analysis.strategy_factory.research_experiment import ExitSpec, evaluate_experiment, save_report  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
FAMILIES = (
    "transition_acceptance_breakout_long",
    "transition_relative_strength_leader_long",
    "transition_pullback_reclaim_long",
    "transition_sweep_reclaim_long",
    "transition_trend_reacceleration_long",
)
EXIT_NAMES = ("fixed_24", "fixed_48")


def run(scope_days: int, save_path: str | Path) -> dict:
    frames = _load_frames(
        SYMBOLS,
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=True,
    )
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = table

    hypotheses = [
        item for item in _hypotheses()
        if item.side == "LONG" and item.regime == "TRANSITION" and item.family in FAMILIES
    ]
    exits = {name: ExitSpec(name, int(name.rsplit("_", 1)[1])) for name in EXIT_NAMES}
    results = []
    for hypothesis in hypotheses:
        for exit_spec in exits.values():
            signals = {}
            for symbol, frame in frames.items():
                signal = hypothesis.signal_fn(frame).fillna(False).astype(bool)
                signals[symbol] = signal & (frame.index >= scope_start)
            result = evaluate_experiment(
                frames,
                signals,
                _full_spec(
                    hypothesis,
                    exit_spec,
                    SYMBOLS,
                    frames,
                    holdout_days=max(1, int(round(scope_days * 0.30))),
                ),
            )
            result["mechanism_research"] = {
                "family": hypothesis.family,
                "mechanism": hypothesis.mechanism,
                "params": hypothesis.params,
                "regime": "TRANSITION",
                "selection": "predeclared transition-long shortlist; no PnL selection",
            }
            results.append(result)
    results.sort(
        key=lambda item: float(item.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e99),
        reverse=True,
    )
    report = {
        "schema_version": "transition_long_shortlist_validation_v1",
        "report": "TRANSITION_LONG_SHORTLIST_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "symbols": list(SYMBOLS),
        "scope": {
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "regime": "TRANSITION",
            "recent_days": 120,
            "holdout_days": max(1, int(round(scope_days * 0.30))),
        },
        "shortlist_policy": {
            "families": list(FAMILIES),
            "exits": list(EXIT_NAMES),
            "selection": "predeclared mechanisms; results are for review, not promotion",
        },
        "results": results,
    }
    save_report(report, save_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/transition_long_shortlist_validation_730d_20260902.json")
    args = parser.parse_args()
    report = run(max(60, int(args.scope_days)), args.save)
    for result in report["results"]:
        meta = result["mechanism_research"]
        full = result.get("pooled", {}).get("full", {})
        recent = result.get("pooled", {}).get("recent_120d", {})
        holdout = result.get("pooled", {}).get("holdout", {})
        stress = result.get("pooled", {}).get("stress", {})
        print(
            meta["family"],
            meta["params"],
            result.get("spec", {}).get("exit_spec", {}).get("name"),
            "status=", result.get("status"),
            "full=", full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1),
            "recent=", round(float(recent.get("net_return_bps") or 0.0), 1),
            "holdout=", round(float(holdout.get("net_return_bps") or 0.0), 1),
            "stress=", round(float(stress.get("net_return_bps") or 0.0), 1),
        )


if __name__ == "__main__":
    main()
