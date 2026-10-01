# -*- coding: utf-8 -*-
"""Validate the bounded, symbol-aware timing repair for the low-vol SHORT.

This is a research-only follow-up to the hardening matrix.  It intentionally
records that the per-symbol delays were selected from an earlier diagnostic;
the resulting PASS from the contract evaluator is therefore not a promotion
decision until an independently locked forward window is available.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.sideways_lowvol_hardening_lab import (
    _bool,
    _load_frames,
    _relative_strength_setup,
    _spec,
)
from analysis.strategy_factory.research_experiment import ExitSpec, evaluate_experiment, save_report


SYMBOLS = ("BTC", "ETH", "SOL")


def run(*, data_dir: str | Path, micro_dir: str | Path, context_dir: str | Path) -> dict:
    frames = _load_frames(SYMBOLS, data_dir, micro_dir, context_dir, allow_derived_oi=True)
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=730)
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = table

    # The delays are an explicit diagnostic repair, not an optimizer loop:
    # BTC follows the one-bar lead, ETH the two-bar lead, SOL keeps canonical
    # timing because its unshifted event was already best.
    delays = {"BTC": 1, "ETH": 2, "SOL": 0}
    signals = {}
    for symbol, frame in frames.items():
        setup = _bool(
            _relative_strength_setup(frame)
            & (frame["relative_strength_24"] >= 0.01)
            & (frame["oi_pct_6"] >= 0.0)
            & (frame["funding_z_48"] >= 0.0)
        )
        delay = delays[symbol]
        if delay:
            signal = (
                setup.shift(delay)
                & (frame["close"] <= frame["close"].shift(1))
                & (frame["flow_delta"] <= 0.0)
                & (frame["relative_strength_24"] < frame["relative_strength_24"].shift(1))
            )
        else:
            signal = setup
        signals[symbol] = _bool(signal)

    spec = replace(
        _spec(
            "SIDEWAYS_LOWVOL_RELATIVE_STRENGTH_FADE_SHORT_STRONG_TIMING_REPAIR",
            "SHORT",
            "relative_strength_strong_oi_crowding_symbol_timing",
            ExitSpec("fixed_48", 48),
            frames,
        ),
        random_runs=250,
    )
    result = evaluate_experiment(frames, signals, spec)
    # Preserve the evaluator result but make the research caveat explicit: the
    # evaluator treats an insufficient WF sample as non-failing, while this
    # repair must not be called shadow-ready until WF has enough observations.
    result["hardening"] = {
        "side": "SHORT",
        "variant": "relative_strength_strong_oi_crowding_symbol_timing",
        "symbol_delays": delays,
        "post_hoc_selection": True,
        "promotion_status": "RESEARCH_MORE",
        "reason": "delay map was derived from the prior latency diagnostic; walk-forward is insufficient at current sample size",
    }
    result["status"] = "RESEARCH_MORE"
    return {
        "schema_version": "sideways_lowvol_short_timing_repair_v1",
        "report": "SIDEWAYS_LOWVOL_SHORT_TIMING_REPAIR",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {
            "symbols": list(SYMBOLS),
            "timeframe": "1h",
            "scope_days": 730,
            "holdout_days": 219,
            "scope_start": start.isoformat(),
            "scope_end": end.isoformat(),
        },
        "timing_repair": {
            "delays_by_symbol": delays,
            "selection": "bounded diagnostic from preceding hardening matrix; not searched on holdout",
        },
        "result": result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--context-dir", default="data/futures_context")
    parser.add_argument("--save", default="analysis/reports/sideways_lowvol_short_timing_repair_10x_holdout219_v1.json")
    args = parser.parse_args()
    save_report(run(data_dir=args.data_dir, micro_dir=args.micro_dir, context_dir=args.context_dir), args.save)
    print(args.save)


if __name__ == "__main__":
    main()
