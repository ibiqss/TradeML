# -*- coding: utf-8 -*-
"""Research-only gauntlet for alternative SIDEWAYS_LOWVOL SHORT mechanisms.

The existing relative-strength fade is retained only as a reference.  This
run evaluates other pre-registered mechanism families from
``regime_mechanism_search`` with the historical OI context available.  It uses
one fixed 48-bar exit so that a high-return mechanism is not manufactured by
mixing signal and exit selection.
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

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.regime_mechanism_search import (
    _full_spec,
    _hypotheses,
    _load_frames,
)
from analysis.strategy_factory.research_experiment import ExitSpec, evaluate_experiment, save_report


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "SIDEWAYS_LOWVOL"
SCOPE_DAYS = 730
HOLDOUT_DAYS = 219
EXIT = ExitSpec("fixed_48", 48)


def _selected_hypotheses() -> list[Any]:
    """Select representative values without using performance for selection."""

    candidates = [
        ("range_upper_reversion_short", {"z_ceiling": 1.0, "close_location": 0.42, "flow_min": 0.02}),
        ("range_upper_reversion_short", {"z_ceiling": 1.35, "close_location": 0.30, "flow_min": 0.02}),
        ("sweep_flow_confirm_short", {"confirm_delay": 1.0, "flow_floor": 0.0, "close_location": 0.50}),
        ("sweep_flow_confirm_short", {"confirm_delay": 2.0, "flow_floor": 0.0, "close_location": 0.50}),
        ("sweep_flow_confirm_short", {"confirm_delay": 3.0, "flow_floor": 0.0, "close_location": 0.50}),
        ("midrange_reversion_short", {"z_extreme": 0.75, "flow_floor": 0.0, "midline_reclaim": 0.50}),
        ("midrange_reversion_short", {"z_extreme": 1.0, "flow_floor": 0.0, "midline_reclaim": 0.50}),
        ("compression_breakout_acceptance_short", {"compression_ratio96_max": 0.70, "flow_min": 0.02, "range_expansion": 1.05, "close_location": 0.60}),
        ("compression_breakout_acceptance_short", {"compression_ratio96_max": 0.85, "flow_min": 0.02, "range_expansion": 1.05, "close_location": 0.60}),
        ("range_position_momentum_short", {"range_position_floor": 0.60, "flow_floor": 0.0, "rvol_floor": 0.80}),
        ("range_position_momentum_short", {"range_position_floor": 0.70, "flow_floor": 0.0, "rvol_floor": 0.80}),
        ("buy_absorption_reject_short", {"large_buy_quantile": 0.95, "flow_min_50k": 0.02, "close_location": 0.45}),
        ("upper_reject_no_asia_short", {"close_location": 0.30, "rvol_floor": 0.85}),
    ]
    all_items = [item for item in _hypotheses() if item.side == "SHORT" and item.regime == REGIME]
    selected = []
    for family, params in candidates:
        match = next((item for item in all_items if item.family == family and item.params == params), None)
        if match is None:
            raise RuntimeError(f"pre-registered hypothesis not found: {family} {params}")
        selected.append(match)
    return selected


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_mechanism_gauntlet_v1",
        timeframe="1h",
        horizon_bars=EXIT.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def _context_signal(frame: pd.DataFrame, hypothesis: Any, context: str) -> pd.Series:
    base = hypothesis.signal_fn(frame).fillna(False).astype(bool)
    if context == "base":
        return base
    if context == "oi_noncontracting":
        return (base & (frame["oi_pct_6"] >= 0.0)).fillna(False).astype(bool)
    raise ValueError(context)


def run(*, data_dir: str | Path, micro_dir: str | Path, context_dir: str | Path) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, data_dir, micro_dir, context_dir, allow_derived_oi=True)
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=SCOPE_DAYS)
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = table

    profile = _profile()
    selected = _selected_hypotheses()
    contexts = ("base", "oi_noncontracting")
    experiments: list[dict[str, Any]] = []
    context_snapshot = canonical_hash({symbol: {"oi_source": frames[symbol].attrs.get("oi_source"), "columns": ["open_interest", "oi_pct_6", "funding_rate", "flow_delta"]} for symbol in SYMBOLS})
    for hypothesis in selected:
        for context in contexts:
            signals = {symbol: _context_signal(frames[symbol], hypothesis, context) for symbol in SYMBOLS}
            spec = replace(
                _full_spec(hypothesis, EXIT, SYMBOLS, frames, holdout_days=HOLDOUT_DAYS),
                candidate_id="SIDEWAYS_LOWVOL_ALTERNATIVE_SHORT_MECHANISM_GAUNTLET",
                candidate_version="mechanism_gauntlet_v1",
                execution_profile=profile,
                context_snapshot_id=context_snapshot,
                random_runs=250,
            )
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_gauntlet"] = {
                "family": hypothesis.family,
                "hypothesis_id": hypothesis.hypothesis_id,
                "mechanism": hypothesis.mechanism,
                "params": hypothesis.params,
                "context": context,
                "selection": "pre_registered_representative_mechanism_values",
                "reference_exit": EXIT.to_dict(),
            }
            experiments.append(result)

    coverage = {
        symbol: {
            "bars": int(len(frames[symbol].loc[frames[symbol].index >= start])),
            "oi_non_null": int(frames[symbol].loc[frames[symbol].index >= start, "open_interest"].notna().sum()),
            "oi_source": frames[symbol].attrs.get("oi_source"),
        }
        for symbol in SYMBOLS
    }
    return {
        "schema_version": "sideways_lowvol_short_mechanism_gauntlet_v1",
        "report": "SIDEWAYS_LOWVOL_ALTERNATIVE_SHORT_MECHANISMS",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {
            "symbols": list(SYMBOLS),
            "regime": REGIME,
            "timeframe": "1h",
            "scope_days": SCOPE_DAYS,
            "holdout_days": HOLDOUT_DAYS,
            "scope_start": start.isoformat(),
            "scope_end": end.isoformat(),
        },
        "execution_contract": profile.to_dict(),
        "selection_policy": {
            "mechanisms": "range reversion, failed-auction confirmation, midrange reversion, compression acceptance, range-position momentum, buy absorption reject, upper reject",
            "contexts": list(contexts),
            "exit": EXIT.to_dict(),
            "post_hoc_selection": False,
        },
        "context_coverage": coverage,
        "experiments": experiments,
        "report_hash": canonical_hash({"experiments": experiments, "coverage": coverage}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--context-dir", default="data/futures_context")
    parser.add_argument("--save", default="analysis/reports/sideways_lowvol_short_mechanism_gauntlet_10x_holdout219_v1.json")
    args = parser.parse_args()
    report = run(data_dir=args.data_dir, micro_dir=args.micro_dir, context_dir=args.context_dir)
    save_report(report, args.save)
    print(json.dumps({"saved": args.save, "experiments": len(report["experiments"]), "coverage": report["context_coverage"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
