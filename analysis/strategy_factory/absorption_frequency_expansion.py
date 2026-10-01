# -*- coding: utf-8 -*-
"""Frozen frequency-expansion study for the 10k sell absorption motif.

Goal: increase event count only through mechanism-preserving variants:
sell-pressure percentile, liquidity reference, and reclaim close quality.
This is not an optimizer and does not produce strategy candidates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.council_absorption_edge_study import (  # noqa: E402
    _fixed_horizon_diagnostics,
    build_frame as _council_frame,
)
from analysis.strategy_factory.forced_flow_edge_discovery import (  # noqa: E402
    MIN_EVENTS,
    MIN_EVENTS_PER_30D,
    MIN_MFE_MAE,
    NULL_RUNS,
    Candidate,
    _events,
    _json_safe,
    evaluate,
)


def build_frame():
    frame = _council_frame()
    frame["low50_prev"] = frame["low"].rolling(50, min_periods=50).min().shift(1)
    frame["sell_p90_10k_240"] = frame["agg_large_sell_quote_10k"].rolling(240, min_periods=120).quantile(0.90).shift(1)
    frame["sell_p85_10k_240"] = frame["agg_large_sell_quote_10k"].rolling(240, min_periods=120).quantile(0.85).shift(1)
    frame["date"] = frame.index.date
    prev = frame.groupby("date").agg(prev_low=("low", "min")).shift(1)
    frame = frame.join(prev, on="date")
    return frame


def candidates() -> list[Candidate]:
    out: list[Candidate] = []

    def add(name, pressure_level, level_name, close_threshold, fn):
        out.append(
            Candidate(
                name=name,
                side="LONG",
                trapped_actor="aggressive 10k+ sellers failing to hold a liquidity sweep",
                pressure_source=f"large 10k sell pressure {pressure_level} while price reclaims {level_name}",
                observable_signal="agg_large_sell_quote_10k, large_delta_ratio_10k, liquidity level, close_location",
                release_trigger=f"sell pressure {pressure_level}, large_delta_ratio_10k < -0.03, sweep and reclaim {level_name}, close_location >= {close_threshold}",
                trade="LONG because passive buyers absorbed aggressive sellers at a liquidity level",
                fn=fn,
            )
        )

    # Baseline re-declared for side-by-side comparison.
    add(
        "baseline_p95_20h_cl55",
        "p95",
        "prior 20h low",
        "0.55",
        lambda f: (f.agg_large_sell_quote_10k > f.large_sell_p95_10k_240)
        & (f.large_delta_ratio_10k < -0.03)
        & (f.low < f.low20_prev)
        & (f.close > f.low20_prev)
        & (f.close_location >= 0.55),
    )
    add(
        "pressure_p90_20h_cl55",
        "p90",
        "prior 20h low",
        "0.55",
        lambda f: (f.agg_large_sell_quote_10k > f.sell_p90_10k_240)
        & (f.large_delta_ratio_10k < -0.03)
        & (f.low < f.low20_prev)
        & (f.close > f.low20_prev)
        & (f.close_location >= 0.55),
    )
    add(
        "pressure_p85_20h_cl55",
        "p85",
        "prior 20h low",
        "0.55",
        lambda f: (f.agg_large_sell_quote_10k > f.sell_p85_10k_240)
        & (f.large_delta_ratio_10k < -0.03)
        & (f.low < f.low20_prev)
        & (f.close > f.low20_prev)
        & (f.close_location >= 0.55),
    )
    add(
        "pressure_p90_20h_cl50",
        "p90",
        "prior 20h low",
        "0.50",
        lambda f: (f.agg_large_sell_quote_10k > f.sell_p90_10k_240)
        & (f.large_delta_ratio_10k < -0.03)
        & (f.low < f.low20_prev)
        & (f.close > f.low20_prev)
        & (f.close_location >= 0.50),
    )
    add(
        "pressure_p90_50h_cl55",
        "p90",
        "prior 50h low",
        "0.55",
        lambda f: (f.agg_large_sell_quote_10k > f.sell_p90_10k_240)
        & (f.large_delta_ratio_10k < -0.03)
        & (f.low < f.low50_prev)
        & (f.close > f.low50_prev)
        & (f.close_location >= 0.55),
    )
    add(
        "pressure_p90_prevday_cl55",
        "p90",
        "previous day low",
        "0.55",
        lambda f: (f.agg_large_sell_quote_10k > f.sell_p90_10k_240)
        & (f.large_delta_ratio_10k < -0.03)
        & (f.low < f.prev_low)
        & (f.close > f.prev_low)
        & (f.close_location >= 0.55),
    )
    add(
        "pressure_p90_any_liquidity_cl55",
        "p90",
        "20h or 50h or previous day low",
        "0.55",
        lambda f: (f.agg_large_sell_quote_10k > f.sell_p90_10k_240)
        & (f.large_delta_ratio_10k < -0.03)
        & (
            ((f.low < f.low20_prev) & (f.close > f.low20_prev))
            | ((f.low < f.low50_prev) & (f.close > f.low50_prev))
            | ((f.low < f.prev_low) & (f.close > f.prev_low))
        )
        & (f.close_location >= 0.55),
    )
    return out


def _score_fixed_exit(diag: dict[str, Any]) -> dict[str, Any]:
    best = None
    for horizon, stats in diag.items():
        pf = stats.get("profit_factor")
        if pf is None:
            continue
        item = {"horizon": horizon, **stats}
        if best is None or float(pf) > float(best["profit_factor"]):
            best = item
    return best or {}


def build_report() -> dict[str, Any]:
    frame = build_frame()
    candidate_list = candidates()
    results = []
    for candidate in candidate_list:
        result = evaluate(frame, candidate)
        ev = _events(frame, candidate.fn(frame))
        diag = _fixed_horizon_diagnostics(frame, ev, candidate.side)
        result["fixed_horizon_exits"] = diag
        result["best_fixed_horizon_exit"] = _score_fixed_exit(diag)
        result["frequency_expansion_label"] = _classify_expansion(result)
        results.append(result)

    viable = [
        r["name"]
        for r in results
        if r["events"] >= MIN_EVENTS
        and r["null"]["passed"]
        and r["best_fixed_horizon_exit"].get("profit_factor", 0) >= 1.2
        and r["best_fixed_horizon_exit"].get("total_pnl_bps", 0) > 0
    ]
    return {
        "schema_version": "absorption_frequency_expansion_v1",
        "report": "SOL_1H_ABSORPTION_FREQUENCY_EXPANSION",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "data": {
            "rows": int(len(frame)),
            "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(),
            "microstructure_ready_ratio": float(frame["agg_trade_count"].notna().mean()),
        },
        "gates": {
            "min_events": MIN_EVENTS,
            "min_events_per_30d": MIN_EVENTS_PER_30D,
            "null_runs": NULL_RUNS,
            "mfe_mae_min": MIN_MFE_MAE,
        },
        "results": results,
        "summary": {
            "viable_for_deeper_validation": viable,
            "best_by_pf": sorted(
                [
                    {
                        "name": r["name"],
                        "events": r["events"],
                        "per30": r["cadence"]["events_per_30d"],
                        "null_passed": r["null"]["passed"],
                        "best_exit": r["best_fixed_horizon_exit"],
                        "label": r["frequency_expansion_label"],
                    }
                    for r in results
                ],
                key=lambda x: x["best_exit"].get("profit_factor", -1) if x["best_exit"] else -1,
                reverse=True,
            ),
        },
    }


def _classify_expansion(result: dict[str, Any]) -> str:
    events = int(result["events"])
    per30 = float(result["cadence"]["events_per_30d"])
    null_ok = bool(result["null"]["passed"])
    best = result.get("best_fixed_horizon_exit", {})
    pf = best.get("profit_factor")
    pnl = best.get("total_pnl_bps", 0)
    if events >= MIN_EVENTS and per30 >= MIN_EVENTS_PER_30D and null_ok and pf is not None and pf >= 1.2 and pnl > 0:
        return "FREQUENCY_AND_EDGE_SURVIVE"
    if events >= MIN_EVENTS and null_ok and pf is not None and pf >= 1.2 and pnl > 0:
        return "EDGE_SURVIVES_BUT_STILL_SPARSE"
    if events > 62 and (not null_ok or pf is None or pf < 1.2):
        return "FREQUENCY_DILUTES_EDGE"
    return "TOO_SPARSE_OR_WEAK"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/absorption_frequency_expansion_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} | viable={len(report['summary']['viable_for_deeper_validation'])} "
        f"tested={len(report['results'])}"
    )
    for result in report["results"]:
        best = result["best_fixed_horizon_exit"]
        print(
            f"{result['name']}: {result['frequency_expansion_label']} | events={result['events']} | "
            f"per30={result['cadence']['events_per_30d']:.2f} | null={result['null']['passed']} | "
            f"fwd16={result['forward_16']['mean_bps']:.2f} | best_pf={best.get('profit_factor')} "
            f"h={best.get('horizon')} | label={result['frequency_expansion_label']}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
