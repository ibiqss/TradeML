# -*- coding: utf-8 -*-
"""Full-contract check of four distinct SIDEWAYS_LOWVOL SHORT stories.

These hypotheses already existed in the research tree but their historical
run used the sparse direct 1h OI path.  This adapter reruns them with the
correct historical metrics-backed context and keeps the result diagnostic.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.regime_mechanism_search import _full_spec, _load_frames
from analysis.strategy_factory.research_experiment import ExitSpec, evaluate_experiment, save_report
from analysis.strategy_factory.sideways_lowvol_short_new_mechanism_lab import _new_hypotheses


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "SIDEWAYS_LOWVOL"
SCOPE_DAYS = 730
HOLDOUT_DAYS = 219
EXIT = ExitSpec("fixed_48", 48)


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_new_mechanism_gauntlet_v1",
        timeframe="1h",
        horizon_bars=EXIT.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(*, data_dir: str | Path, micro_dir: str | Path, context_dir: str | Path) -> dict:
    frames = _load_frames(SYMBOLS, data_dir, micro_dir, context_dir, allow_derived_oi=True)
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=SCOPE_DAYS)
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = table

    context_snapshot = canonical_hash({symbol: {"oi_source": frames[symbol].attrs.get("oi_source"), "columns": ["open_interest", "oi_pct_6", "funding_rate", "flow_delta"]} for symbol in SYMBOLS})
    profile = _profile()
    experiments: list[dict] = []
    for hypothesis in _new_hypotheses():
        for context in ("base", "oi_noncontracting"):
            signals = {}
            for symbol in SYMBOLS:
                base = hypothesis.signal_fn(frames[symbol]).fillna(False).astype(bool)
                if context == "oi_noncontracting":
                    base &= frames[symbol]["oi_pct_6"] >= 0.0
                signals[symbol] = base.fillna(False).astype(bool)
            spec = replace(
                _full_spec(hypothesis, EXIT, SYMBOLS, frames, holdout_days=HOLDOUT_DAYS),
                candidate_id="SIDEWAYS_LOWVOL_NEW_SHORT_MECHANISM_GAUNTLET",
                candidate_version="new_mechanism_gauntlet_v1",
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
                "selection": "pre_registered_new_mechanism_replay",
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
        "schema_version": "sideways_lowvol_short_new_mechanism_gauntlet_v1",
        "report": "SIDEWAYS_LOWVOL_NEW_SHORT_MECHANISMS",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {"symbols": list(SYMBOLS), "regime": REGIME, "timeframe": "1h", "scope_days": SCOPE_DAYS, "holdout_days": HOLDOUT_DAYS, "scope_start": start.isoformat(), "scope_end": end.isoformat()},
        "execution_contract": profile.to_dict(),
        "selection_policy": {"mechanism_set": "failed auction confirmation, buy effort no acceptance, funding exhaustion, cross-asset leader exhaustion", "contexts": ["base", "oi_noncontracting"], "exit": EXIT.to_dict(), "post_hoc_selection": False},
        "context_coverage": coverage,
        "experiments": experiments,
        "report_hash": canonical_hash({"experiments": experiments, "coverage": coverage}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--context-dir", default="data/futures_context")
    parser.add_argument("--save", default="analysis/reports/sideways_lowvol_short_new_mechanism_gauntlet_10x_holdout219_v1.json")
    args = parser.parse_args()
    report = run(data_dir=args.data_dir, micro_dir=args.micro_dir, context_dir=args.context_dir)
    save_report(report, args.save)
    print(json.dumps({"saved": args.save, "experiments": len(report["experiments"]), "coverage": report["context_coverage"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
