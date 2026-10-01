# -*- coding: utf-8 -*-
"""Council-specified absorption edge study for SOLUSDT 1h.

Tests the explicit critique-driven mechanism:
large aggressive flow + passive absorption + futures pressure context.

No optimization, no live output, no strategy candidate generation.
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

from analysis.strategy_factory.forced_flow_edge_discovery import (  # noqa: E402
    MIN_EVENTS,
    MIN_EVENTS_PER_30D,
    MIN_MFE_MAE,
    NULL_RUNS,
    Candidate,
    _events,
    _json_safe,
    build_frame as _base_build_frame,
    evaluate,
)


def build_frame():
    frame = _base_build_frame()
    notional = frame["agg_trade_quote_volume"]

    frame["large_delta_ratio_10k"] = (
        frame["agg_large_delta_quote_10k"] / notional.replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).clip(-1.0, 1.0)
    frame["large_sell_share_10k"] = (
        frame["agg_large_sell_quote_10k"] / notional.replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).clip(0.0, 1.0)
    frame["large_buy_share_10k"] = (
        frame["agg_large_buy_quote_10k"] / notional.replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).clip(0.0, 1.0)
    frame["large_sell_p95_10k_240"] = frame["agg_large_sell_quote_10k"].rolling(240, min_periods=120).quantile(0.95).shift(1)
    frame["large_buy_p95_10k_240"] = frame["agg_large_buy_quote_10k"].rolling(240, min_periods=120).quantile(0.95).shift(1)
    frame["large_delta_3_10k"] = frame["large_delta_ratio_10k"].rolling(3, min_periods=3).sum()
    frame["large_delta_8_10k"] = frame["large_delta_ratio_10k"].rolling(8, min_periods=8).sum()
    frame["funding_negative_3"] = (frame["funding_rate"] < 0).rolling(3, min_periods=3).sum().eq(3)
    frame["funding_positive_3"] = (frame["funding_rate"] > 0).rolling(3, min_periods=3).sum().eq(3)
    return frame


def candidates() -> list[Candidate]:
    out: list[Candidate] = []

    def add(name, side, actor, pressure, signal, trigger, trade, fn):
        out.append(Candidate(name, side, actor, pressure, signal, trigger, trade, fn))

    add(
        "council_10k_sell_absorption_reclaim_long",
        "LONG",
        "aggressive 10k+ sellers at local lows",
        "large sell delta is negative, but price sweeps and reclaims the prior 20h low",
        "large_delta_ratio_10k, agg_large_sell_quote_10k, low20_prev, close_location",
        "large_sell_quote_10k > rolling p95, large_delta_ratio_10k < -0.03, low < low20_prev, close > low20_prev, close_location >= 0.55",
        "LONG because passive buyers absorbed aggressive sellers",
        lambda f: (f.agg_large_sell_quote_10k > f.large_sell_p95_10k_240)
        & (f.large_delta_ratio_10k < -0.03)
        & (f.low < f.low20_prev)
        & (f.close > f.low20_prev)
        & (f.close_location >= 0.55),
    )
    add(
        "council_10k_buy_absorption_reject_short",
        "SHORT",
        "aggressive 10k+ buyers at local highs",
        "large buy delta is positive, but price sweeps and loses the prior 20h high",
        "large_delta_ratio_10k, agg_large_buy_quote_10k, high20_prev, close_location",
        "large_buy_quote_10k > rolling p95, large_delta_ratio_10k > 0.03, high > high20_prev, close < high20_prev, close_location <= 0.45",
        "SHORT because passive sellers absorbed aggressive buyers",
        lambda f: (f.agg_large_buy_quote_10k > f.large_buy_p95_10k_240)
        & (f.large_delta_ratio_10k > 0.03)
        & (f.high > f.high20_prev)
        & (f.close < f.high20_prev)
        & (f.close_location <= 0.45),
    )
    add(
        "council_short_squeeze_absorption_long",
        "LONG",
        "negative-funding shorts paying to stay short",
        "shorts are paying funding, perp basis is deeply discounted, and aggressive sells are absorbed",
        "funding_rate, premium_z96, large_delta_ratio_10k, agg_large_sell_quote_50k, low20_prev",
        "funding < 0, premium_z96 < -1.5, sell pressure spike, low sweep and reclaim with close_location > 0.60",
        "LONG because crowded shorts fail to break price lower and may be forced to cover",
        lambda f: (f.funding_rate < 0)
        & (f.premium_z96 < -1.5)
        & (f.agg_large_sell_quote_50k > f.large_sell_p95_240)
        & (f.large_delta_ratio_10k < -0.02)
        & (f.low < f.low20_prev)
        & (f.close > f.low20_prev)
        & (f.close_location > 0.60),
    )
    add(
        "council_long_unwind_absorption_short",
        "SHORT",
        "positive-funding longs paying to stay long",
        "longs are paying funding, perp basis is rich, and aggressive buys are absorbed",
        "funding_rate, premium_z96, large_delta_ratio_10k, agg_large_buy_quote_50k, high20_prev",
        "funding > 0, premium_z96 > 1.5, buy pressure spike, high sweep and rejection with close_location < 0.40",
        "SHORT because crowded longs fail to break price higher and may unwind",
        lambda f: (f.funding_rate > 0)
        & (f.premium_z96 > 1.5)
        & (f.agg_large_buy_quote_50k > f.large_buy_p95_240)
        & (f.large_delta_ratio_10k > 0.02)
        & (f.high > f.high20_prev)
        & (f.close < f.high20_prev)
        & (f.close_location < 0.40),
    )
    add(
        "council_negative_premium_sell_absorption_long",
        "LONG",
        "perp sellers over-discounting SOL",
        "premium is deeply negative and 10k+ sell flow cannot hold a local breakdown",
        "premium_z96, large_delta_ratio_10k, low20_prev, close_location",
        "premium_z96 < -1.5, large_delta_ratio_10k < -0.03, low sweep, close reclaim",
        "LONG because perp sellers overpay for downside that fails",
        lambda f: (f.premium_z96 < -1.5)
        & (f.large_delta_ratio_10k < -0.03)
        & (f.low < f.low20_prev)
        & (f.close > f.low20_prev)
        & (f.close_location >= 0.55),
    )
    add(
        "council_positive_premium_buy_absorption_short",
        "SHORT",
        "perp buyers over-paying SOL",
        "premium is deeply positive and 10k+ buy flow cannot hold a local breakout",
        "premium_z96, large_delta_ratio_10k, high20_prev, close_location",
        "premium_z96 > 1.5, large_delta_ratio_10k > 0.03, high sweep, close rejection",
        "SHORT because perp buyers overpay for upside that fails",
        lambda f: (f.premium_z96 > 1.5)
        & (f.large_delta_ratio_10k > 0.03)
        & (f.high > f.high20_prev)
        & (f.close < f.high20_prev)
        & (f.close_location <= 0.45),
    )
    return out


def _fixed_horizon_diagnostics(frame, events, side: str) -> dict[str, Any]:
    direction = 1 if side == "LONG" else -1
    entry = frame["open"].shift(-1)
    out: dict[str, Any] = {}
    for horizon in (4, 8, 12, 16, 24):
        exit_price = frame["close"].shift(-horizon)
        pnl = (((exit_price - entry) / entry) * 10000.0 * direction - 20.0).reindex(events).dropna().to_numpy()
        if len(pnl) == 0:
            out[str(horizon)] = {"trades": 0}
            continue
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        gross_win = float(wins.sum()) if len(wins) else 0.0
        gross_loss = float(abs(losses.sum())) if len(losses) else 0.0
        equity = np.cumsum(pnl)
        dd = np.maximum.accumulate(equity) - equity
        out[str(horizon)] = {
            "trades": int(len(pnl)),
            "total_pnl_bps": float(pnl.sum()),
            "avg_pnl_bps": float(pnl.mean()),
            "profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else None,
            "win_rate": float((pnl > 0).mean()),
            "max_drawdown_bps": float(dd.max()) if len(dd) else 0.0,
        }
    return out


def build_report() -> dict[str, Any]:
    frame = build_frame()
    candidate_list = candidates()
    results = [evaluate(frame, candidate) for candidate in candidate_list]
    diagnostics = {}
    by_name = {candidate.name: candidate for candidate in candidate_list}
    for result in results:
        if (
            result["events"] >= 50
            and result["null"]["passed"]
            and result["mfe_mae"]["ratio"] is not None
            and result["mfe_mae"]["ratio"] >= 1.0
        ):
            candidate = by_name[result["name"]]
            diagnostics[result["name"]] = _fixed_horizon_diagnostics(frame, _events(frame, candidate.fn(frame)), candidate.side)

    return {
        "schema_version": "council_absorption_edge_study_v1",
        "report": "SOL_1H_COUNCIL_ABSORPTION_EDGE_STUDY",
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
        "diagnostic_fixed_horizon_exits": diagnostics,
        "summary": {
            "passed": [r["name"] for r in results if r["decision"] == "DEVAM"],
            "killed": [r["name"] for r in results if r["decision"] == "KILL"],
            "diagnostic_followups": list(diagnostics.keys()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/council_absorption_edge_study_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} | passed={len(report['summary']['passed'])} "
        f"killed={len(report['summary']['killed'])} diagnostics={len(report['summary']['diagnostic_followups'])}"
    )
    for result in report["results"]:
        print(
            f"{result['name']}: {result['decision']} | events={result['events']} | "
            f"per30={result['cadence']['events_per_30d']:.2f} | "
            f"real={result['null']['real_mean_bps']:.2f} p90={result['null']['p90']:.2f} | "
            f"mfe/mae={result['mfe_mae']['ratio']} | failed={','.join(result['failed'])}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
