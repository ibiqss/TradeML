# -*- coding: utf-8 -*-
"""Search safe break-even/trailing exits for a continuation candidate.

The grid is research-only.  It produces no shadow bundle; the selected
variant must be sent through the regime completion pipeline so its immutable
manifest and runtime component are checked.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash, write_json_atomic
from analysis.strategy_factory.leveraged_exit_grid import CANDIDATE_SYMBOLS, _robust, _score
from analysis.strategy_factory.regime_completion_pipeline import _evaluate, _features, _scope


def _csv(value: str, cast):
    return tuple(cast(item.strip()) for item in value.split(",") if item.strip() and item.strip().lower() not in {"none", "null"})


def run(*, candidate: str, leverage: float, horizons: tuple[int, ...], stops: tuple[float, ...], break_evens: tuple[float, ...], activations: tuple[float, ...], trailing_atrs: tuple[float, ...], output: str | Path) -> dict[str, Any]:
    frames = _features()
    start, end = _scope(frames)
    symbols = CANDIDATE_SYMBOLS[candidate]
    candidate_frames = {symbol: frames[symbol] for symbol in symbols}
    rows: list[dict[str, Any]] = []
    for horizon in horizons:
        for stop in stops:
            for break_even in break_evens:
                for activation in activations:
                    for trailing_atr in trailing_atrs:
                        result = _evaluate(candidate, candidate_frames, start, end, leverage=leverage, horizon_override=horizon, stop_override=stop, target_override=None, break_even_override=break_even, trailing_activation_override=activation, trailing_atr_override=trailing_atr)
                        metrics = result["metrics"]
                        rows.append({
                            "horizon": int(horizon),
                            "stop_atr": float(stop),
                            "break_even_rr": float(break_even),
                            "trailing_activation_rr": float(activation),
                            "trailing_atr": float(trailing_atr),
                            "robust": _robust(result),
                            "score": _score(result),
                            "full": metrics["full"],
                            "recent_120d": metrics["recent_120d"],
                            "holdout_54d": metrics["holdout_54d"],
                            "stress_30bps": metrics["stress_30bps"],
                            "margin_full": metrics["margin_full"],
                            "margin_recent_120d": metrics["margin_recent_120d"],
                            "margin_holdout_54d": metrics["margin_holdout_54d"],
                            "margin_stress_30bps": metrics["margin_stress_30bps"],
                            "gates": result["gates"],
                        })
    rows.sort(key=lambda row: (row["robust"], row["score"]), reverse=True)
    selected = next((row for row in rows if row["robust"]), rows[0] if rows else None)
    payload = {
        "schema_version": "continuation_exit_grid_v1",
        "candidate": candidate,
        "leverage": float(leverage),
        "scope": {"start": start.isoformat(), "end": end.isoformat()},
        "search_space": {"horizons": list(horizons), "stop_atr": list(stops), "break_even_rr": list(break_evens), "trailing_activation_rr": list(activations), "trailing_atr": list(trailing_atrs)},
        "selection_policy": "robust gates first, then margin return/stress/holdout with drawdown and horizon penalty; research ordering only",
        "selected": selected,
        "results": rows,
    }
    payload["grid_hash"] = canonical_hash(payload)
    write_json_atomic(output, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", default="HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_H576")
    parser.add_argument("--leverage", type=float, default=10.0)
    parser.add_argument("--horizons", default="192,384,576,768")
    parser.add_argument("--stops", default="2.5,3,3.5")
    parser.add_argument("--break-evens", default="0.75,1")
    parser.add_argument("--activations", default="1,1.5,2")
    parser.add_argument("--trailing-atrs", default="2,3,4")
    parser.add_argument("--save", default="analysis/reports/continuation_exit_grid.json")
    args = parser.parse_args()
    result = run(candidate=args.candidate, leverage=args.leverage, horizons=_csv(args.horizons, int), stops=_csv(args.stops, float), break_evens=_csv(args.break_evens, float), activations=_csv(args.activations, float), trailing_atrs=_csv(args.trailing_atrs, float), output=args.save)
    print(json.dumps({"selected": result.get("selected"), "count": len(result["results"]), "grid_hash": result["grid_hash"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
