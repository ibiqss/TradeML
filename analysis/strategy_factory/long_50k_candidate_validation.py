# -*- coding: utf-8 -*-
"""Full controls for predeclared 50k LONG loss-control candidates.

Candidates in this file are fixed before validation.  It is intentionally
separate from the exploratory screens so that entry-gate results (including
entry-candle context) receive the same holdout, stress, random, Monte Carlo,
and walk-forward treatment as the original family.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import SOURCE_REPORT, _choice_masks, _load_frames  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_gate_search import _apply_candidate, _build_arrays  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import _profile, _scope_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_candidate_validation_730d_20260828.json"


def _candidate_set() -> dict[str, list[dict[str, Any]]]:
    stable_oi = {
        "scope": "ALL",
        "mode": "and",
        "conditions": [
            {"feature": "signal_oi24", "operator": "ge", "threshold": 0.015206055703053495},
            {"feature": "signal_loc", "operator": "ge", "threshold": 0.6612886007229974},
        ],
    }
    return {
        "baseline": [],
        "stable_oi24_loc_dev": [stable_oi],
        "stable_oi24_loc_plus_eth_flow": [
            stable_oi,
            {"scope": "ETH", "mode": "single", "conditions": [{"feature": "signal_flow_z", "operator": "ge", "threshold": 1.607618}]},
        ],
        "eth_flow_only": [
            {"scope": "ETH", "mode": "single", "conditions": [{"feature": "signal_flow_z", "operator": "ge", "threshold": 1.607618}]},
        ],
    }


def run(*, random_runs: int = 100, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    frames = _load_frames(("BTC", "ETH", "SOL"), "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    _scope_frames(frames, pd.Timestamp(source["scope"]["scope_start"]))
    arrays = _build_arrays(frames)
    source_spec = source["results"][0]["spec"]
    candidates = _candidate_set()
    results: dict[str, Any] = {}
    for name, gates in candidates.items():
        masks = _choice_masks(frames, source)
        for gate in gates:
            _apply_candidate(masks, arrays, gate)
        signals = {symbol: pd.Series(masks[symbol], index=frames[symbol].index) for symbol in frames}
        spec = ExperimentSpec(
            experiment_id=f"long_50k_candidate_validation_{name}_730d",
            candidate_id="LONG_50K_LOSS_CONTROL_CANDIDATE",
            candidate_version=f"{name}_v1",
            sleeve="regime_long_research",
            side="LONG",
            timeframe="1h",
            regime_id="ALL_CONTEXT",
            symbols=("BTC", "ETH", "SOL"),
            execution_profile=_profile(4),
            exit_spec=ExitSpec("fixed_48", 48),
            data_snapshot_id=source_spec.get("data_snapshot_id", ""),
            context_snapshot_id=source_spec.get("context_snapshot_id", ""),
            base_latency_bars=4,
            latency_grid=(0, 1, 2, 4),
            holdout_days=219,
            random_runs=max(10, int(random_runs)),
            random_seed=20260813,
        )
        report = evaluate_experiment(frames, signals, spec)
        report["research_only"] = True
        report["strategy_candidate_generation"] = False
        report["live_promotion"] = False
        report["mechanism_research"] = {
            "family": "50k_loss_control_predeclared",
            "gates": gates,
            "source_autopsy": str(Path("analysis/reports/long_50k_trade_autopsy_730d_20260828.json")),
            "selection_warning": "Predeclared from causal/chronological analysis; controls are falsification evidence only.",
        }
        results[name] = report
    output = {
        "schema_version": "long_50k_candidate_validation_v1",
        "report": "LONG_50K_CANDIDATE_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash")},
        "candidates": {name: gates for name, gates in candidates.items()},
        "results": results,
    }
    output["report_hash"] = canonical_hash({"source": output["source"], "candidates": output["candidates"], "statuses": {name: value.get("status") for name, value in results.items()}})
    save_report(output, save_path)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    output = run(random_runs=max(10, int(args.random_runs)), save_path=Path(args.save))
    for name, report in output["results"].items():
        pooled = report.get("pooled", {})
        full = pooled.get("full", {})
        print(name, "status=", report.get("status"), "n=", full.get("trade_count"), "net=", round(float(full.get("net_return_bps", 0.0)), 2), "loss=", round(float(full.get("loss_bps_abs", 0.0)), 2), "PF=", round(float(full.get("profit_factor", 0.0)), 3), "WF=", report.get("gates", {}).get("walk_forward", {}).get("positive_windows"), "MC=", report.get("gates", {}).get("monte_carlo", {}).get("status"))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
