# -*- coding: utf-8 -*-
"""Reproducible exit/risk search for a declared regime candidate.

This module only evaluates combinations.  It never writes a shadow bundle or
changes a runtime allowlist; the selected combination must still go through
``regime_completion_pipeline.py`` to produce a versioned artifact.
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
from analysis.strategy_factory.regime_completion_pipeline import _evaluate, _features, _scope


CANDIDATE_SYMBOLS = {
    "SIDEWAYS_LONG_SELL_SWEEP_CLOSE_20_H16": ("SOL", "ETH"),
    "SIDEWAYS_LONG_SELL_SWEEP_FLOW_CONFIRM_H16": ("SOL", "ETH"),
    "SIDEWAYS_LONG_SELL_SWEEP_DELAY2_H16": ("SOL", "ETH"),
    "SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM_H48": ("SOL", "BTC"),
    "HIGH_VOL_LONG_SWEEP_FLIP_5M_H96": ("SOL", "BTC"),
    "HIGH_VOL_LONG_SWEEP_FLIP_CONFIRM_5M_H96": ("SOL", "BTC"),
    "HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_H576": ("BTC", "ETH"),
}


def _csv(value: str, cast):
    return tuple(cast(item.strip()) for item in value.split(",") if item.strip())


def _robust(result: dict[str, Any]) -> bool:
    gates = result["gates"]
    required = ("full_pf", "recent_positive", "holdout_positive", "stress_positive", "no_better_shifted", "random_timing", "walk_forward", "monte_carlo")
    base = all(gates.get(key, {}).get("status") == "PASS" for key in required)
    if float(result.get("metrics", {}).get("leverage", 1.0) or 1.0) > 1.0:
        return base and all(gates.get(key, {}).get("status") == "PASS" for key in ("risk_budget", "liquidation_safety", "safety_pass"))
    return base


def _score(result: dict[str, Any]) -> float:
    """Rank robust variants without hiding drawdown or horizon cost.

    The score is a research ordering only; it is deliberately not a
    promotion rule.  For a fixed leverage search, posted-margin bps make the
    ranking explicit while the raw price-return metrics remain visible in
    every result row.
    """

    metrics = result["metrics"]
    dimension = "risk_sized" if float(metrics.get("leverage", 1.0) or 1.0) > 1.0 else "margin"
    recent_key = f"{dimension}_recent_120d" if dimension == "risk_sized" else "margin_recent_120d"
    holdout_key = f"{dimension}_holdout_54d" if dimension == "risk_sized" else "margin_holdout_54d"
    stress_key = f"{dimension}_stress_30bps" if dimension == "risk_sized" else "margin_stress_30bps"
    full_key = f"{dimension}_full" if dimension == "risk_sized" else "margin_full"
    def _value(key: str, field: str) -> float:
        payload = metrics.get(key, {}) or {}
        # Risk summaries carry contract metadata plus a nested ``full``
        # summary; legacy margin summaries are already flat.
        payload = payload.get("full", payload) if isinstance(payload, dict) else {}
        return float(payload.get(field) or 0.0)

    recent = _value(recent_key, "net_return_bps")
    holdout = _value(holdout_key, "net_return_bps")
    stress = _value(stress_key, "net_return_bps")
    dd = _value(full_key, "max_dd_bps")
    horizon = float(metrics.get("horizon_bars") or 0.0)
    dd_penalty = max(0.0, dd - 3000.0) * 0.35
    return 0.45 * recent + 0.25 * holdout + 0.30 * stress - dd_penalty - horizon * 3.0


def run(*, candidate: str, leverage: float, horizons: tuple[int, ...], stops: tuple[float, ...], targets: tuple[float, ...], output: str | Path) -> dict[str, Any]:
    frames = _features()
    start, end = _scope(frames)
    try:
        symbols = CANDIDATE_SYMBOLS[candidate]
    except KeyError as exc:
        raise ValueError(f"candidate has no declared symbol family: {candidate}") from exc
    candidate_frames = {symbol: frames[symbol] for symbol in symbols}
    results: list[dict[str, Any]] = []
    for horizon in horizons:
        for stop in stops:
            for target in targets:
                result = _evaluate(candidate, candidate_frames, start, end, leverage=leverage, horizon_override=horizon, stop_override=stop, target_override=target)
                row = {
                    "horizon": int(horizon),
                    "stop_atr": float(stop),
                    "target_rr": float(target),
                    "robust": _robust(result),
                    "score": _score(result),
                    "full": result["metrics"]["full"],
                    "recent_120d": result["metrics"]["recent_120d"],
                    "holdout_54d": result["metrics"]["holdout_54d"],
                    "stress_30bps": result["metrics"]["stress_30bps"],
                    "margin_full": result["metrics"]["margin_full"],
                    "margin_recent_120d": result["metrics"]["margin_recent_120d"],
                    "margin_holdout_54d": result["metrics"]["margin_holdout_54d"],
                    "margin_stress_30bps": result["metrics"]["margin_stress_30bps"],
                    "risk_sized_full": result["metrics"].get("risk_sized_full"),
                    "risk_sized_recent_120d": result["metrics"].get("risk_sized_recent_120d"),
                    "risk_sized_holdout_54d": result["metrics"].get("risk_sized_holdout_54d"),
                    "risk_sized_stress_30bps": result["metrics"].get("risk_sized_stress_30bps"),
                    "gates": result["gates"],
                }
                results.append(row)
    results.sort(key=lambda row: (row["robust"], row["score"]), reverse=True)
    selected = next((row for row in results if row["robust"]), results[0] if results else None)
    payload = {
        "schema_version": "leveraged_exit_grid_v1",
        "candidate": candidate,
        "leverage": float(leverage),
        "scope": {"start": start.isoformat(), "end": end.isoformat()},
        "search_space": {"horizons": list(horizons), "stop_atr": list(stops), "target_rr": list(targets)},
        "selection_policy": "robust gates first, then return/stress/holdout with drawdown and horizon penalty; research ordering only",
        "selected": selected,
        "results": results,
    }
    payload["grid_hash"] = canonical_hash(payload)
    write_json_atomic(output, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", default="SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM_H48")
    parser.add_argument("--leverage", type=float, default=10.0)
    parser.add_argument("--horizons", default="4,6,8,12,16,24")
    parser.add_argument("--stops", default="1.5,2,2.5,3")
    parser.add_argument("--targets", default="0.5,1,1.5")
    parser.add_argument("--save", default="analysis/reports/leveraged_exit_grid.json")
    args = parser.parse_args()
    result = run(candidate=args.candidate, leverage=args.leverage, horizons=_csv(args.horizons, int), stops=_csv(args.stops, float), targets=_csv(args.targets, float), output=args.save)
    selected = result.get("selected") or {}
    print(json.dumps({"selected": selected, "count": len(result["results"]), "grid_hash": result["grid_hash"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
