# -*- coding: utf-8 -*-
"""Research-only full validation for the next SIDEWAYS_LOWVOL SHORT families.

This module deliberately does not create a candidate, shadow bundle, active
strategy or live configuration.  It takes the pre-registered positioning and
failed-auction hypotheses from ``sideways_lowvol_short_mechanism_lab_v4`` and
evaluates every declared exit under the contract-native, non-overlapping
engine.  The purpose is to search for a real high-return mechanism without
letting coarse or overlapping event counts select the answer.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _full_spec, _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.sideways_lowvol_short_mechanism_lab_v4 import (  # noqa: E402
    _attach_positioning,
    _hypotheses,
)


REGIME = "SIDEWAYS_LOWVOL"
SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HOLDOUT_DAYS = 219
EXIT_GRID = (
    ExitSpec("fixed_12", 12),
    ExitSpec("fixed_16", 16),
    ExitSpec("fixed_24", 24),
    ExitSpec("fixed_48", 48),
    ExitSpec("protected_2atr_1r_24", 24, stop_atr_mult=2.0, target_rr=1.0),
)


def _profile(exit_spec: ExitSpec) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_short20k_v1",
        timeframe="1h",
        horizon_bars=exit_spec.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(*, scope_days: int = SCOPE_DAYS) -> dict[str, Any]:
    frames = _load_frames(
        SYMBOLS,
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=True,
    )
    for symbol, frame in frames.items():
        _attach_positioning(frame, symbol)

    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = table

    hypotheses = _hypotheses()
    context_snapshot = canonical_hash(
        {
            symbol: {
                "oi_source": frames[symbol].attrs.get("oi_source", "unknown"),
                "positioning_columns": [
                    "positioning_funding_z48",
                    "positioning_premium_z96",
                    "positioning_premium_delta4_bps",
                    "positioning_basis_z96",
                    "positioning_basis_delta4_bps",
                ],
            }
            for symbol in SYMBOLS
        }
    )

    results: list[dict[str, Any]] = []
    for hypothesis in hypotheses:
        for exit_spec in EXIT_GRID:
            base_spec = _full_spec(
                hypothesis,
                exit_spec,
                SYMBOLS,
                frames,
                holdout_days=HOLDOUT_DAYS,
            )
            spec = replace(
                base_spec,
                experiment_id=f"short20k_{hypothesis.hypothesis_id}_{exit_spec.name}",
                candidate_id="SIDEWAYS_LOWVOL_SHORT_20K_MECHANISM_RESEARCH",
                candidate_version="short_20k_nonoverlap_v1",
                execution_profile=_profile(exit_spec),
                context_snapshot_id=context_snapshot,
                random_runs=250,
            )
            signals = {
                symbol: hypothesis.signal_fn(frames[symbol]).fillna(False).astype(bool)
                for symbol in SYMBOLS
            }
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {
                "family": hypothesis.family,
                "hypothesis_id": hypothesis.hypothesis_id,
                "mechanism": hypothesis.mechanism,
                "params": hypothesis.params,
                "selection": "pre_registered_full_exit_grid",
                "target_net_bps": 20000.0,
            }
            results.append(result)

    coverage = {
        symbol: {
            "bars": int((frames[symbol].index >= scope_start).sum()),
            "oi_non_null": int(frames[symbol].loc[frames[symbol].index >= scope_start, "open_interest"].notna().sum()),
            "funding_non_null": int(frames[symbol].loc[frames[symbol].index >= scope_start, "funding_rate"].notna().sum()),
            "oi_source": frames[symbol].attrs.get("oi_source", "unknown"),
        }
        for symbol in SYMBOLS
    }
    return {
        "schema_version": "short_20k_mechanism_research_v1",
        "report": "SIDEWAYS_LOWVOL_SHORT_20K_MECHANISM_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {
            "symbols": list(SYMBOLS),
            "regime": REGIME,
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "holdout_days": HOLDOUT_DAYS,
            "recent_days": 120,
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
        },
        "target": {
            "net_return_bps": 20000.0,
            "meaning": "research target, not an acceptance gate",
            "quality_gates_remain_required": True,
        },
        "execution_contract": {
            "profile_family": "closed_candle_next_open_10x_short20k_v1",
            "non_overlapping_policy": "first_signal_wins_per_symbol",
            "base_and_stress_separate": True,
        },
        "context_coverage": coverage,
        "hypotheses": [
            {"family": item.family, "hypothesis_id": item.hypothesis_id, "mechanism": item.mechanism, "params": item.params}
            for item in hypotheses
        ],
        "results": results,
        "report_hash": canonical_hash({"results": results, "coverage": coverage}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument(
        "--save",
        default="analysis/reports/short_20k_sideways_lowvol_full_v1_nonoverlap.json",
    )
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)))
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
