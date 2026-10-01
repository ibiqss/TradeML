# -*- coding: utf-8 -*-
"""Context filter study for the SOL 1h 10k sell-absorption motif.

The base signal is frozen: pressure_p90_any_liquidity_cl55. This study tests
single context gates and a few pre-defined combinations. It does not optimize
thresholds or create strategy candidates.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.absorption_frequency_expansion import build_frame as _absorption_frame  # noqa: E402
from analysis.strategy_factory.council_absorption_edge_study import _fixed_horizon_diagnostics  # noqa: E402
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


@dataclass(frozen=True)
class ContextFilter:
    name: str
    description: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _load_symbol(symbol: str, data_dir: str | Path = "data/historical") -> pd.DataFrame:
    df = pd.read_parquet(Path(data_dir) / f"{symbol}USDT_1h.parquet")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index().add_prefix(f"{symbol.lower()}_")


def build_frame() -> pd.DataFrame:
    frame = _absorption_frame()
    btc = _load_symbol("BTC")
    eth = _load_symbol("ETH")
    frame = frame.join([btc, eth], how="left")
    frame["hour"] = frame.index.hour
    frame["session"] = np.select([frame["hour"] < 8, frame["hour"] < 16], ["Asia", "Europe"], default="US")

    frame["btc_ret4"] = np.log(frame["btc_close"]).diff().rolling(4, min_periods=4).sum()
    frame["eth_ret4"] = np.log(frame["eth_close"]).diff().rolling(4, min_periods=4).sum()
    frame["basket_ret4"] = 0.5 * frame["btc_ret4"] + 0.5 * frame["eth_ret4"]
    frame["basket_impulse_z"] = frame["basket_ret4"] / frame["basket_ret4"].rolling(240, min_periods=120).std()
    frame["sol_ret4"] = np.log(frame["close"]).diff().rolling(4, min_periods=4).sum()
    frame["sol_vs_basket_4"] = frame["sol_ret4"] - frame["basket_ret4"]

    frame["delta3"] = frame["delta_ratio"].rolling(3, min_periods=3).sum()
    frame["large_delta3_10k"] = frame["large_delta_ratio_10k"].rolling(3, min_periods=3).sum()
    frame["delta_divergence_positive"] = frame["delta3"] > -0.05
    frame["size_divergence_absorption"] = (frame["large_delta_ratio_10k"] < -0.03) & (frame["agg_delta_ratio"] > frame["large_delta_ratio_10k"] + 0.03)
    frame["participation_ok"] = frame["rvol20"] >= 0.8
    frame["premium_discount_context"] = frame["premium_z96"] < -0.5
    frame["premium_extreme_discount_context"] = frame["premium_z96"] < -1.0
    frame["cross_market_tailwind"] = frame["basket_impulse_z"] > 0.25
    frame["cross_market_not_headwind"] = frame["basket_impulse_z"] > -0.50
    frame["sol_underperforming_basket"] = frame["sol_vs_basket_4"] < 0.0
    frame["europe_or_us"] = frame["session"] != "Asia"
    return frame


def base_signal(frame: pd.DataFrame) -> pd.Series:
    return (
        (frame.agg_large_sell_quote_10k > frame.sell_p90_10k_240)
        & (frame.large_delta_ratio_10k < -0.03)
        & (
            ((frame.low < frame.low20_prev) & (frame.close > frame.low20_prev))
            | ((frame.low < frame.low50_prev) & (frame.close > frame.low50_prev))
            | ((frame.low < frame.prev_low) & (frame.close > frame.prev_low))
        )
        & (frame.close_location >= 0.55)
    )


def filters() -> list[ContextFilter]:
    return [
        ContextFilter("base_no_extra_filter", "Frozen pressure_p90_any_liquidity_cl55 baseline", lambda f: pd.Series(True, index=f.index)),
        ContextFilter("size_divergence", "10k large sellers more negative than total agg delta", lambda f: f.size_divergence_absorption),
        ContextFilter("delta_not_confirming_selloff", "3h total delta is not strongly negative", lambda f: f.delta_divergence_positive),
        ContextFilter("participation_ok", "RVOL is not dry", lambda f: f.participation_ok),
        ContextFilter("premium_discount", "Perp premium is below its 96h mean", lambda f: f.premium_discount_context),
        ContextFilter("premium_extreme_discount", "Perp premium is at least mildly stretched negative", lambda f: f.premium_extreme_discount_context),
        ContextFilter("cross_market_tailwind", "BTC/ETH basket has positive 4h impulse", lambda f: f.cross_market_tailwind),
        ContextFilter("cross_market_not_headwind", "BTC/ETH basket is not dumping against the long", lambda f: f.cross_market_not_headwind),
        ContextFilter("sol_underperforming_basket", "SOL has lagged BTC/ETH over 4h before reclaim", lambda f: f.sol_underperforming_basket),
        ContextFilter("europe_or_us", "Avoid Asia-only liquidity events", lambda f: f.europe_or_us),
        ContextFilter(
            "size_divergence_and_not_headwind",
            "Size divergence plus BTC/ETH not headwind",
            lambda f: f.size_divergence_absorption & f.cross_market_not_headwind,
        ),
        ContextFilter(
            "premium_discount_and_not_headwind",
            "Perp discount plus BTC/ETH not headwind",
            lambda f: f.premium_discount_context & f.cross_market_not_headwind,
        ),
        ContextFilter(
            "participation_and_not_headwind",
            "RVOL participation plus BTC/ETH not headwind",
            lambda f: f.participation_ok & f.cross_market_not_headwind,
        ),
        ContextFilter(
            "size_divergence_premium_not_headwind",
            "Size divergence, perp discount, and BTC/ETH not headwind",
            lambda f: f.size_divergence_absorption & f.premium_discount_context & f.cross_market_not_headwind,
        ),
    ]


def _candidate_for_filter(ctx: ContextFilter) -> Candidate:
    return Candidate(
        name=f"absorption_{ctx.name}",
        side="LONG",
        trapped_actor="aggressive 10k+ sellers failing to hold liquidity sweep",
        pressure_source="p90 10k sell pressure at 20h/50h/previous-day liquidity reclaim",
        observable_signal="agg_large_sell_quote_10k, large_delta_ratio_10k, liquidity reclaim, context filter",
        release_trigger=f"base absorption signal plus {ctx.name}: {ctx.description}",
        trade="LONG because passive buyers absorbed forced/aggressive sell flow under context gate",
        fn=lambda f, ctx=ctx: base_signal(f) & ctx.fn(f),
    )


def _score_best_exit(diag: dict[str, Any]) -> dict[str, Any]:
    best = None
    for horizon, stats in diag.items():
        pf = stats.get("profit_factor")
        if pf is None:
            continue
        item = {"horizon": horizon, **stats}
        if best is None or float(pf) > float(best["profit_factor"]):
            best = item
    return best or {}


def _classify(result: dict[str, Any]) -> str:
    events = int(result["events"])
    per30 = float(result["cadence"]["events_per_30d"])
    null_ok = bool(result["null"]["passed"])
    best = result.get("best_fixed_horizon_exit", {})
    pf = best.get("profit_factor")
    pnl = best.get("total_pnl_bps", 0)
    if events < 50:
        return "TOO_SPARSE"
    if not null_ok:
        return "FILTER_KILLS_NULL_EDGE"
    if pf is None or pf < 1.2 or pnl <= 0:
        return "FILTER_KILLS_EXIT_EDGE"
    if events >= MIN_EVENTS and per30 >= MIN_EVENTS_PER_30D and pf >= 1.2:
        return "ACTIVE_FILTER_CANDIDATE"
    if events >= MIN_EVENTS and pf >= 1.2:
        return "SNIPER_FILTER_CANDIDATE"
    return "RARE_FILTER_CANDIDATE"


def build_report() -> dict[str, Any]:
    frame = build_frame()
    results = []
    for ctx in filters():
        candidate = _candidate_for_filter(ctx)
        result = evaluate(frame, candidate)
        ev = _events(frame, candidate.fn(frame))
        diag = _fixed_horizon_diagnostics(frame, ev, candidate.side)
        result["context_filter"] = {"name": ctx.name, "description": ctx.description}
        result["fixed_horizon_exits"] = diag
        result["best_fixed_horizon_exit"] = _score_best_exit(diag)
        result["context_filter_label"] = _classify(result)
        results.append(result)

    return {
        "schema_version": "absorption_context_filter_study_v1",
        "report": "SOL_1H_ABSORPTION_CONTEXT_FILTER_STUDY",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "data": {
            "rows": int(len(frame)),
            "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(),
            "microstructure_ready_ratio": float(frame["agg_trade_count"].notna().mean()),
        },
        "base_signal": {
            "name": "pressure_p90_any_liquidity_cl55",
            "description": "p90 10k sell pressure, large_delta_ratio_10k < -0.03, 20h/50h/prev-day low reclaim, close_location >= 0.55",
        },
        "gates": {
            "min_events": MIN_EVENTS,
            "min_events_per_30d": MIN_EVENTS_PER_30D,
            "null_runs": NULL_RUNS,
            "mfe_mae_min": MIN_MFE_MAE,
        },
        "results": results,
        "summary": {
            "sniper_candidates": [r["name"] for r in results if r["context_filter_label"] == "SNIPER_FILTER_CANDIDATE"],
            "active_candidates": [r["name"] for r in results if r["context_filter_label"] == "ACTIVE_FILTER_CANDIDATE"],
            "best_by_pf": sorted(
                [
                    {
                        "name": r["name"],
                        "events": r["events"],
                        "per30": r["cadence"]["events_per_30d"],
                        "null_passed": r["null"]["passed"],
                        "best_exit": r["best_fixed_horizon_exit"],
                        "label": r["context_filter_label"],
                    }
                    for r in results
                ],
                key=lambda x: x["best_exit"].get("profit_factor", -1) if x["best_exit"] else -1,
                reverse=True,
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/absorption_context_filter_study_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} | active={len(report['summary']['active_candidates'])} "
        f"sniper={len(report['summary']['sniper_candidates'])} tested={len(report['results'])}"
    )
    for r in report["results"]:
        best = r["best_fixed_horizon_exit"]
        fwd16 = r["forward_16"]["mean_bps"]
        fwd16_text = f"{fwd16:.2f}" if fwd16 is not None else "NA"
        print(
            f"{r['context_filter']['name']}: {r['context_filter_label']} | events={r['events']} | "
            f"per30={r['cadence']['events_per_30d']:.2f} | null={r['null']['passed']} | "
            f"fwd16={fwd16_text} | best_pf={best.get('profit_factor')} "
            f"h={best.get('horizon')}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
