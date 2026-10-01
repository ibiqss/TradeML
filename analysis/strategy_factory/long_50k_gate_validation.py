# -*- coding: utf-8 -*-
"""Full contract validation for the strongest causal 50k loss gate probe."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.long_50k_trade_autopsy import (  # noqa: E402
    SOURCE_REPORT,
    _choice_masks,
    _load_frames,
)
from analysis.strategy_factory.long_alpha_mechanism_grid_research import _feature_arrays, _profile, _scope_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402


def run(*, random_runs: int = 100, variant: str = "oi24_loc") -> dict:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    frames = _load_frames(("BTC", "ETH", "SOL"), "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    _scope_frames(frames, pd.Timestamp(source["scope"]["scope_start"]))
    masks = _choice_masks(frames, source)
    # This is a single predeclared conjunction from the causal autopsy.  It is
    # not a future-label gate: both fields are known on the closed signal bar.
    # High 24h OI expansion while the candle closes near the top of its 48h
    # range is the crowded/late-long pocket; exclude it for every symbol.
    for symbol in ("BTC", "ETH", "SOL"):
        arrays = _feature_arrays(frames[symbol])
        crowded = (arrays["oi24"] >= 0.01573935165636603) & (arrays["loc"] >= 0.6739822100581487)
        relative_thresholds = {
            "oi24_loc_relative": -0.0002,
            "oi24_loc_relative_m015": -0.015,
            "oi24_loc_relative_m01": -0.01,
        }
        if variant in relative_thresholds:
            exclude = crowded | (arrays["relative"] <= relative_thresholds[variant])
        else:
            exclude = crowded
        masks[symbol] = masks[symbol] & ~exclude
    signals = {symbol: pd.Series(masks[symbol], index=frames[symbol].index) for symbol in frames}
    source_spec = source["results"][0]["spec"]
    profile = _profile(4)
    spec = ExperimentSpec(
        experiment_id=f"long_50k_{variant}_loss_gate_730d",
        candidate_id="LONG_50K_CAUSAL_LOSS_GATE",
        candidate_version=f"long_50k_{variant}_exclusion_v1",
        sleeve="regime_long_research",
        side="LONG",
        timeframe="1h",
        regime_id="ALL_CONTEXT",
        symbols=("BTC", "ETH", "SOL"),
        execution_profile=profile,
        exit_spec=ExitSpec("fixed_48", 48),
        data_snapshot_id=source_spec.get("data_snapshot_id", ""),
        context_snapshot_id=source_spec.get("context_snapshot_id", ""),
        base_latency_bars=4,
        latency_grid=(0, 1, 2, 4),
        holdout_days=219,
        random_runs=int(random_runs),
        random_seed=20260813,
    )
    report = evaluate_experiment(frames, signals, spec)
    report["research_only"] = True
    report["strategy_candidate_generation"] = False
    report["live_promotion"] = False
    report["mechanism_research"] = {
        "family": "causal_loss_separator",
        "gate": (
            "exclude any symbol when (signal oi_pct_24 >= 0.01573935165636603 AND signal close_location >= 0.6739822100581487)"
            + (f" OR signal relative_strength_24 <= {relative_thresholds[variant]}" if variant in relative_thresholds else "")
        ),
        "gate_fields": ["oi_pct_24", "close_location"] + (["relative_strength_24"] if variant in relative_thresholds else []),
        "source_autopsy": str(Path("analysis/reports/long_50k_trade_autopsy_730d_20260828.json")),
        "selection_warning": "thresholds were discovered descriptively; holdout/test are attached for falsification and no promotion is implied",
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--variant", choices=["oi24_loc", "oi24_loc_relative", "oi24_loc_relative_m015", "oi24_loc_relative_m01"], default="oi24_loc")
    parser.add_argument("--save", default="analysis/reports/long_50k_oi24_loc_loss_gate_validation_730d_20260828.json")
    args = parser.parse_args()
    report = run(random_runs=args.random_runs, variant=args.variant)
    save_report(report, ROOT / args.save)
    print(json.dumps({
        "status": report.get("status"),
        "pooled": report.get("pooled"),
        "gates": report.get("gates"),
        "hard_failures": report.get("hard_failures"),
        "saved": args.save,
    }, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
