# -*- coding: utf-8 -*-
"""Full control validation for predeclared 50k loss-gate combinations."""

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
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS, _feature_arrays, _profile, _scope_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_loss_gate_combo_validation_730d_20260828.json"


def _condition(arrays: dict[str, np.ndarray], name: str, operator: str, threshold: float) -> np.ndarray:
    key = name.removeprefix("signal_")
    values = arrays[key]
    finite = np.isfinite(values)
    return finite & ((values >= threshold) if operator == "ge" else (values <= threshold))


def _combos() -> list[dict[str, Any]]:
    crowded = {"scope": "ALL", "name": "oi24_loc", "mode": "and", "conditions": [{"feature": "signal_oi24", "operator": "ge", "threshold": 0.01573935165636603}, {"feature": "signal_loc", "operator": "ge", "threshold": 0.6739822100581487}]}
    relative = {"scope": "ALL", "name": "relative_m015", "mode": "single", "conditions": [{"feature": "signal_relative", "operator": "le", "threshold": -0.015}]}
    eth_momentum = {"scope": "ETH", "name": "eth_ret24_slope", "mode": "and", "conditions": [{"feature": "signal_ret24", "operator": "le", "threshold": 0.026170612680254494}, {"feature": "signal_slope", "operator": "ge", "threshold": 0.00630162665603735}]}
    eth_funding_upper = {"scope": "ETH", "name": "eth_funding_upper", "mode": "and", "conditions": [{"feature": "signal_funding_z", "operator": "le", "threshold": 1.1556804857960055}, {"feature": "signal_upper", "operator": "le", "threshold": 0.30101206328054797}]}
    range_flow = {"scope": "ALL", "name": "range_flow", "mode": "and", "conditions": [{"feature": "signal_range", "operator": "ge", "threshold": 0.9962721893491129}, {"feature": "signal_flow_z", "operator": "ge", "threshold": 1.2249967139409836}]}
    return [
        {"name": "oi24_loc_plus_eth_ret24_slope_plus_relative_m015", "gates": [crowded, eth_momentum, relative]},
        {"name": "oi24_loc_plus_eth_ret24_slope", "gates": [crowded, eth_momentum]},
        {"name": "oi24_loc_plus_eth_funding_upper", "gates": [crowded, eth_funding_upper]},
        {"name": "oi24_loc_plus_range_flow", "gates": [crowded, range_flow]},
        {"name": "eth_ret24_slope_plus_relative_m015", "gates": [eth_momentum, relative]},
    ]


def _apply_gate(masks: dict[str, np.ndarray], arrays: dict[str, dict[str, np.ndarray]], gate: dict[str, Any]) -> None:
    scope = gate["scope"]
    targets = SYMBOLS if scope == "ALL" else (scope,)
    for symbol in targets:
        parts = [_condition(arrays[symbol], c["feature"], c["operator"], float(c["threshold"])) for c in gate["conditions"]]
        excluded = parts[0]
        for part in parts[1:]:
            excluded = excluded & part if gate["mode"] == "and" else excluded | part
        masks[symbol] &= ~excluded


def _loss(values: list[dict[str, Any]]) -> float:
    series = pd.Series([float(row.get("net_return_bps", 0.0)) for row in values])
    return float(-series[series < 0].sum())


def run(*, save: Path = SAVE_DEFAULT, top: int = 5, random_runs: int = 100) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    _scope_frames(frames, pd.Timestamp(source["scope"]["scope_start"]))
    base_masks = _choice_masks(frames, source)
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for symbol in SYMBOLS:
        arrays[symbol] = dict(_feature_arrays(frames[symbol]))
        close = pd.to_numeric(frames[symbol]["close"], errors="coerce")
        arrays[symbol]["return6"] = close.pct_change(6).to_numpy(dtype=float)
        arrays[symbol]["return12"] = close.pct_change(12).to_numpy(dtype=float)
    source_result = source["results"][0]
    results: list[dict[str, Any]] = []
    for rank, combo in enumerate(_combos()[: max(1, int(top))], start=1):
        masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
        for gate in combo["gates"]:
            _apply_gate(masks, arrays, gate)
        spec = ExperimentSpec(
            experiment_id=f"long_50k_loss_gate_combo_{rank}",
            candidate_id="LONG_50K_LOSS_GATE_COMBO",
            candidate_version=f"combo_{combo['name']}_v1",
            sleeve="regime_long_research",
            side="LONG",
            timeframe="1h",
            regime_id="ALL_CONTEXT",
            symbols=SYMBOLS,
            execution_profile=_profile(4),
            exit_spec=ExitSpec("fixed_48", HORIZON_BARS),
            data_snapshot_id=source_result["spec"].get("data_snapshot_id", ""),
            context_snapshot_id=source_result["spec"].get("context_snapshot_id", ""),
            base_latency_bars=4,
            latency_grid=(0, 1, 2, 4),
            holdout_days=219,
            random_runs=max(10, int(random_runs)),
            random_seed=20260813,
        )
        report = evaluate_experiment(frames, {symbol: pd.Series(masks[symbol], index=frames[symbol].index) for symbol in SYMBOLS}, spec)
        report["research_only"] = True
        report["strategy_candidate_generation"] = False
        report["live_promotion"] = False
        report["mechanism_research"] = {"family": "predeclared_loss_gate_combo", "combo": combo, "selection_warning": "combination was selected from an exploratory screen; walk-forward is required before any observation decision"}
        results.append({"rank": rank, "combo": combo, "validation": report, "loss_bps": _loss(report.get("trades", []))})
    output = {
        "schema_version": "long_50k_loss_gate_combo_validation_v1",
        "report": "LONG_50K_LOSS_GATE_COMBO_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash")},
        "random_runs": int(random_runs),
        "results": results,
    }
    output["report_hash"] = canonical_hash({"source": output["source"], "results": [{"rank": x["rank"], "combo": x["combo"], "status": x["validation"].get("status"), "gates": x["validation"].get("gates")} for x in results]})
    save_report(output, save)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--random-runs", type=int, default=100)
    args = parser.parse_args()
    report = run(save=Path(args.save), top=max(1, int(args.top)), random_runs=max(10, int(args.random_runs)))
    for item in report["results"]:
        val = item["validation"]
        full = val.get("pooled", {}).get("full", {})
        holdout = val.get("pooled", {}).get("holdout", {})
        stress = val.get("pooled", {}).get("stress", {})
        gates = val.get("gates", {})
        print(item["rank"], item["combo"]["name"], "status=", val.get("status"), "n=", full.get("trade_count"), "net=", round(float(full.get("net_return_bps", 0.0)), 2), "loss=", round(item["loss_bps"], 2), "holdout=", round(float(holdout.get("net_return_bps", 0.0)), 2), "stress=", round(float(stress.get("net_return_bps", 0.0)), 2), "WF=", gates.get("walk_forward", {}).get("positive_windows"), "MC=", gates.get("monte_carlo", {}).get("status"))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
