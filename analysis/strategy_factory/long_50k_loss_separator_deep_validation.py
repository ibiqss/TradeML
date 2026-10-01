# -*- coding: utf-8 -*-
"""Full validation for shortlisted causal loss-separator screen results.

This consumes the research-only deep screen and replays each selected gate
from the frozen rank-1 masks.  It is intentionally separate from the screen
so a row-level pocket cannot be mistaken for an exact execution result.
No strategy registry, active config, or shadow bundle is written.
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
from analysis.strategy_factory.long_50k_trade_autopsy import (  # noqa: E402
    SOURCE_REPORT,
    _choice_masks,
    _load_frames,
)
from analysis.strategy_factory.long_alpha_mechanism_grid_research import (  # noqa: E402
    HORIZON_BARS,
    SYMBOLS,
    _feature_arrays,
    _profile,
    _scope_frames,
)
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402


DEEP_DEFAULT = ROOT / "analysis/reports/long_50k_loss_separator_deep_search_730d_20260828.json"
SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_loss_separator_deep_validation_730d_20260828.json"


def _feature_key(name: str) -> str:
    return name.removeprefix("signal_")


def _condition_array(arrays: dict[str, np.ndarray], condition: dict[str, Any]) -> np.ndarray:
    key = _feature_key(str(condition["feature"]))
    values = arrays.get(key)
    if values is None:
        raise KeyError(f"missing replay feature {condition['feature']} ({key})")
    finite = np.isfinite(values)
    threshold = float(condition["threshold"])
    if condition["operator"] == "ge":
        return finite & (values >= threshold)
    if condition["operator"] == "le":
        return finite & (values <= threshold)
    raise ValueError(f"unsupported operator {condition['operator']}")


def _apply_candidate(
    masks: dict[str, np.ndarray],
    arrays: dict[str, dict[str, np.ndarray]],
    candidate: dict[str, Any],
) -> dict[str, np.ndarray]:
    output = {symbol: masks[symbol].copy() for symbol in SYMBOLS}
    scope = str(candidate["scope"])
    targets = SYMBOLS if scope == "ALL" else (scope,)
    for symbol in targets:
        conditions = [_condition_array(arrays[symbol], item) for item in candidate["conditions"]]
        excluded = conditions[0]
        if str(candidate["mode"]) == "and":
            for condition in conditions[1:]:
                excluded &= condition
        elif str(candidate["mode"]) == "or":
            for condition in conditions[1:]:
                excluded |= condition
        output[symbol] &= ~excluded
    return output


def run(*, deep_path: Path = DEEP_DEFAULT, save_path: Path = SAVE_DEFAULT, top: int = 5, random_runs: int = 100) -> dict[str, Any]:
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    deep = json.loads(deep_path.read_text(encoding="utf-8"))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    _scope_frames(frames, pd.Timestamp(source["scope"]["scope_start"]))
    base_masks = _choice_masks(frames, source)
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for symbol in SYMBOLS:
        arrays[symbol] = dict(_feature_arrays(frames[symbol]))
        close = pd.to_numeric(frames[symbol]["close"], errors="coerce")
        arrays[symbol]["return6"] = close.pct_change(6).to_numpy(dtype=float)
        arrays[symbol]["return12"] = close.pct_change(12).to_numpy(dtype=float)

    shortlist = deep.get("results", [])[: max(1, int(top))]
    source_result = source["results"][0]
    results: list[dict[str, Any]] = []
    for index, candidate in enumerate(shortlist, start=1):
        masks = _apply_candidate(base_masks, arrays, candidate)
        profile = _profile(4)
        spec = ExperimentSpec(
            experiment_id=f"long_50k_deep_loss_separator_{index}",
            candidate_id="LONG_50K_DEEP_LOSS_SEPARATOR",
            candidate_version=f"deep_screen_{index}_{candidate['candidate_key'][:12]}",
            sleeve="regime_long_research",
            side="LONG",
            timeframe="1h",
            regime_id="ALL_CONTEXT",
            symbols=SYMBOLS,
            execution_profile=profile,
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
            "family": "deep_causal_loss_separator_screen",
            "scope": candidate["scope"],
            "mode": candidate["mode"],
            "conditions": candidate["conditions"],
            "screen_diagnostic": candidate.get("diagnostic"),
            "source_screen": str(deep_path.relative_to(ROOT)).replace("\\", "/"),
            "selection_warning": "conditions were selected from executed trades; this full report is falsification evidence, not an unbiased final estimate",
        }
        results.append({
            "rank": index,
            "screen": candidate,
            "validation": report,
        })

    output = {
        "schema_version": "long_50k_loss_separator_deep_validation_v1",
        "report": "LONG_50K_LOSS_SEPARATOR_DEEP_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"baseline_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"), "deep_screen": str(deep_path.relative_to(ROOT)).replace("\\", "/"), "source_report_hash": source.get("report_hash"), "deep_screen_hash": deep.get("report_hash")},
        "selection": {"top": int(top), "random_runs": int(random_runs), "note": "top candidates are exploratory; not selected for live/shadow"},
        "results": results,
    }
    output["report_hash"] = canonical_hash({"source": output["source"], "results": [{"rank": item["rank"], "screen": item["screen"], "status": item["validation"].get("status"), "gates": item["validation"].get("gates")} for item in results]})
    save_report(output, save_path)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deep", default=str(DEEP_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--random-runs", type=int, default=100)
    args = parser.parse_args()
    report = run(deep_path=Path(args.deep), save_path=Path(args.save), top=max(1, int(args.top)), random_runs=max(10, int(args.random_runs)))
    print("DEEP_VALIDATION")
    for item in report["results"]:
        validation = item["validation"]
        pooled = validation.get("pooled", {})
        full = pooled.get("full", {})
        gates = validation.get("gates", {})
        print(
            item["rank"],
            item["screen"]["scope"],
            item["screen"]["mode"],
            [(c["feature"], c["operator"], round(float(c["threshold"]), 6)) for c in item["screen"]["conditions"]],
            "status=", validation.get("status"),
            "n=", full.get("trade_count"),
            "net=", round(float(full.get("net_return_bps", 0.0)), 2),
            "pf=", round(float(full.get("pf", 0.0)), 2),
            "loss=", round(float(-full.get("gross_loser_bps", 0.0)), 2),
            "WF=", gates.get("walk_forward", {}).get("status"),
            "MC=", gates.get("monte_carlo", {}).get("status"),
        )
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
