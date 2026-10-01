# -*- coding: utf-8 -*-
"""Full validation for exact-replay combinations from the 50k gate search."""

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
from analysis.strategy_factory.long_50k_loss_separator_deep_search import _array_condition  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import HORIZON_BARS, SYMBOLS, _feature_arrays, _profile, _scope_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402


COMBO_DEFAULT = ROOT / "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_loss_gate_combo_search_validation_730d_20260828.json"


def _apply(masks: dict[str, np.ndarray], arrays: dict[str, dict[str, np.ndarray]], candidate: dict[str, Any]) -> None:
    scope = str(candidate["scope"])
    targets = SYMBOLS if scope == "ALL" else (scope,)
    for symbol in targets:
        parts = [_array_condition(arrays[symbol], item) for item in candidate["conditions"]]
        excluded = parts[0]
        for part in parts[1:]:
            excluded = excluded & part if str(candidate["mode"]) == "and" else excluded | part
        masks[symbol] &= ~excluded


def _loss(rows: list[dict[str, Any]]) -> float:
    values = pd.Series([float(row.get("net_return_bps", 0.0)) for row in rows])
    return float(-values[values < 0].sum())


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT, top: int = 5, random_runs: int = 100) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    combo_report = json.loads(combo_path.read_text(encoding="utf-8"))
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
    for rank, candidate in enumerate(combo_report.get("results", [])[: max(1, int(top))], start=1):
        masks = {symbol: base_masks[symbol].copy() for symbol in SYMBOLS}
        for gate in candidate.get("gates", []):
            _apply(masks, arrays, gate)
        spec = ExperimentSpec(
            experiment_id=f"long_50k_loss_gate_combo_search_{rank}",
            candidate_id="LONG_50K_LOSS_GATE_COMBO_SEARCH",
            candidate_version=f"combo_search_{rank}_{canonical_hash(candidate)[:12]}",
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
        report["mechanism_research"] = {
            "family": "deep_gate_combo_search",
            "screen_candidate": candidate,
            "selection_warning": "combination was selected from an executed-trade screen; this remains falsification evidence until an untouched chronological run is available",
        }
        results.append({"rank": rank, "screen_candidate": candidate, "validation": report, "loss_bps": _loss(report.get("trades", []))})
    output = {
        "schema_version": "long_50k_loss_gate_combo_search_validation_v1",
        "report": "LONG_50K_LOSS_GATE_COMBO_SEARCH_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "combo_search": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash"), "combo_search_hash": combo_report.get("report_hash")},
        "selection": {"top": int(top), "random_runs": int(random_runs), "note": "exploratory screen shortlist; no promotion"},
        "results": results,
    }
    output["report_hash"] = canonical_hash({"source": output["source"], "results": [{"rank": x["rank"], "screen_candidate": x["screen_candidate"], "status": x["validation"].get("status"), "gates": x["validation"].get("gates")} for x in results]})
    save_report(output, save_path)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--random-runs", type=int, default=100)
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save), top=max(1, int(args.top)), random_runs=max(10, int(args.random_runs)))
    for item in report["results"]:
        validation = item["validation"]
        pooled = validation.get("pooled", {})
        full = pooled.get("full", {})
        holdout = pooled.get("holdout", {})
        stress = pooled.get("stress", {})
        gates = validation.get("gates", {})
        print(item["rank"], [x["screen_indices"] for x in [item["screen_candidate"]]], "status=", validation.get("status"), "n=", full.get("trade_count"), "net=", round(float(full.get("net_return_bps", 0.0)), 2), "loss=", round(item["loss_bps"], 2), "holdout=", round(float(holdout.get("net_return_bps", 0.0)), 2), "stress=", round(float(stress.get("net_return_bps", 0.0)), 2), "WF=", gates.get("walk_forward", {}).get("positive_windows"), "MC=", gates.get("monte_carlo", {}).get("status"))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
