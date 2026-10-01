# -*- coding: utf-8 -*-
"""Bounded OI/context gauntlet for the SIDEWAYS_LOWVOL SHORT.

The raw relative-strength fade produced the highest historical return, but its
controls were not clean.  This module keeps that mechanism and execution
contract fixed while testing a small, pre-registered set of context rules.
It is deliberately research-only: it does not write a candidate, registry,
shadow bundle, or live configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.sideways_lowvol_hardening_lab import (
    SYMBOLS,
    _bool,
    _load_frames,
    _relative_strength_setup,
    _spec,
)
from analysis.strategy_factory.research_experiment import ExitSpec, evaluate_experiment, save_report


REGIME = "SIDEWAYS_LOWVOL"
SCOPE_DAYS = 730
HOLDOUT_DAYS = 219
TIMEFRAME = "1h"


def _scope_frames(frames: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=SCOPE_DAYS)
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = table
    return frames, start, end


def _context_variants(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Return a bounded, mechanism-preserving context family.

    Thresholds are fixed before looking at the result.  The first six variants
    keep the same signal candle and only add context; the final variant is an
    explicitly causal next-closed-candle confirmation.
    """

    setup = _relative_strength_setup(frame)
    oi = frame["oi_pct_6"]
    funding = frame["funding_z_48"]
    variants = {
        "base": setup,
        "oi_noncontracting": setup & (oi >= 0.0),
        "funding_positive": setup & (funding >= 0.0),
        "oi_funding_crowding": setup & (oi >= 0.0) & (funding >= 0.0),
        # A small fixed OI expansion floor tests whether a genuine crowding
        # build-up is more useful than merely non-contracting OI.
        "oi_funding_expansion": setup & (oi >= 0.003) & (funding >= 0.0),
        # Flow is already non-positive in setup; this only accepts flow that
        # is weak relative to its own 48h distribution, without changing the
        # relative-strength mechanism.
        "oi_funding_negative_flow_z": setup & (oi >= 0.0) & (funding >= 0.0) & (frame["flow_z48"] <= 0.0),
        # The setup is an alert and the next closed candle must confirm the
        # fade.  Entry remains the following open under the shared contract.
        "oi_funding_causal_confirm1": (
            setup.shift(1)
            & (oi >= 0.0)
            & (funding >= 0.0)
            & (frame["close"] <= frame["close"].shift(1))
            & (frame["flow_delta"] <= 0.0)
            & (frame["relative_strength_24"] < frame["relative_strength_24"].shift(1))
        ),
    }
    return {name: _bool(value) for name, value in variants.items()}


def run(*, data_dir: str | Path, micro_dir: str | Path, context_dir: str | Path) -> dict[str, Any]:
    frames, scope_start, scope_end = _scope_frames(
        _load_frames(SYMBOLS, data_dir, micro_dir, context_dir, allow_derived_oi=True)
    )
    signals = {symbol: _context_variants(frame) for symbol, frame in frames.items()}
    variants = tuple(next(iter(signals.values())).keys())
    exits = (ExitSpec("fixed_24", 24), ExitSpec("fixed_48", 48), ExitSpec("protected_2atr_1r_24", 24, stop_atr_mult=2.0, target_rr=1.0))

    experiments: list[dict[str, Any]] = []
    for variant in variants:
        for exit_spec in exits:
            candidate_id = "SIDEWAYS_LOWVOL_RELATIVE_STRENGTH_FADE_SHORT_CONTEXT_GAUNTLET"
            signal_map = {symbol: signals[symbol][variant] for symbol in SYMBOLS}
            result = evaluate_experiment(
                frames,
                signal_map,
                replace(
                    _spec(candidate_id, "SHORT", variant, exit_spec, frames),
                    candidate_version="context_gauntlet_v1",
                ),
            )
            result["hardening"] = {
                "side": "SHORT",
                "mechanism": "relative_strength_fade",
                "context_variant": variant,
                "exit": exit_spec.to_dict(),
                "selection": "pre_registered_bounded_context_gauntlet",
            }
            experiments.append(result)

    coverage = {
        symbol: {
            "bars": int(len(frame.loc[frame.index >= scope_start])),
            "oi_non_null": int(frame.loc[frame.index >= scope_start, "open_interest"].notna().sum()),
            "funding_non_null": int(frame.loc[frame.index >= scope_start, "funding_rate"].notna().sum()),
            "flow_non_null": int(frame.loc[frame.index >= scope_start, "flow_delta"].notna().sum()),
            "oi_source": frame.attrs.get("oi_source"),
        }
        for symbol, frame in frames.items()
    }
    return {
        "schema_version": "sideways_lowvol_short_context_gauntlet_v1",
        "report": "SIDEWAYS_LOWVOL_SHORT_CONTEXT_GAUNTLET",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {
            "symbols": list(SYMBOLS),
            "timeframe": TIMEFRAME,
            "regime": REGIME,
            "scope_days": SCOPE_DAYS,
            "holdout_days": HOLDOUT_DAYS,
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
        },
        "context_policy": {
            "mechanism_frozen": "relative_strength_fade",
            "oi_source": "historical_metrics_5m_resampled+direct_1h",
            "variants_pre_registered": list(variants),
            "thresholds": {"oi_noncontracting": 0.0, "oi_expansion": 0.003, "funding_positive": 0.0, "flow_z_upper": 0.0},
            "post_hoc_selection": False,
        },
        "context_coverage": coverage,
        "experiments": experiments,
        "report_hash": canonical_hash({"scope": [scope_start.isoformat(), scope_end.isoformat()], "experiments": experiments}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--context-dir", default="data/futures_context")
    parser.add_argument("--save", default="analysis/reports/sideways_lowvol_short_context_gauntlet_10x_holdout219_v1.json")
    args = parser.parse_args()
    report = run(data_dir=args.data_dir, micro_dir=args.micro_dir, context_dir=args.context_dir)
    save_report(report, args.save)
    print(json.dumps({"saved": args.save, "experiments": len(report["experiments"]), "coverage": report["context_coverage"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
