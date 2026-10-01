# -*- coding: utf-8 -*-
"""Full-contract validation for the strongest new SIDEWAYS_LOWVOL SHORT idea.

This is intentionally separate from the discovery lab.  It validates the
ETH/SOL buy-effort/no-acceptance hypothesis without creating any candidate or
shadow artifact.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.regime_mechanism_search import (
    _full_spec,
    _load_frames,
)
from analysis.strategy_factory.research_experiment import ExitSpec, evaluate_experiment, save_report
from analysis.strategy_factory.sideways_lowvol_short_new_mechanism_lab import _new_hypotheses


def run_validation(symbols: tuple[str, ...] = ("ETH", "SOL")) -> dict:
    frames = _load_frames(
        symbols,
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=False,
    )
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - __import__("pandas").Timedelta(days=730)
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = table
    hypothesis = next(item for item in _new_hypotheses() if item.family == "buy_effort_no_acceptance_short")
    signals = {
        symbol: hypothesis.signal_fn(frame).fillna(False).astype(bool) & (frame.index >= scope_start)
        for symbol, frame in frames.items()
    }
    exit_spec = ExitSpec("fixed_48", 48)
    spec = _full_spec(hypothesis, exit_spec, symbols, frames)
    result = evaluate_experiment(frames, signals, spec)
    return {
        "schema_version": "sideways_lowvol_short_new_mechanism_validation_v1",
        "report": "SIDEWAYS_LOWVOL_SHORT_NEW_MECHANISM_VALIDATION",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "hypothesis": {
            "family": hypothesis.family,
            "side": hypothesis.side,
            "regime": hypothesis.regime,
            "mechanism": hypothesis.mechanism,
            "params": hypothesis.params,
        },
        "symbols": list(symbols),
        "scope": {
            "scope_days": 730,
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "recent_days": spec.recent_days,
            "holdout_days": spec.holdout_days,
        },
        "validation": result,
        "report_hash": canonical_hash(result),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=["ETH", "SOL"])
    parser.add_argument("--save", default="analysis/reports/sideways_lowvol_short_new_mechanism_validation_20260826_eth_sol_v1.json")
    args = parser.parse_args()
    report = run_validation(tuple(str(item).upper() for item in args.symbols))
    path = save_report(report, args.save)
    validation = report["validation"]
    print(f"{report['report']} | status={validation.get('status')}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
