# -*- coding: utf-8 -*-
"""Recent-regime edge search for SOL/BTC/ETH 1h microstructure motifs.

Research-only. Focuses on the last 180 days / 120 days instead of full-history
dominance. This script does not create blueprints, live configs, approved
strategies, or strategy candidates.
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

from analysis.strategy_factory.cross_asset_sniper_validation import build_asset_frame  # noqa: E402
from analysis.strategy_factory.event_study_core import EventStudyConfig, event_index, pnl_for_events, summarize_pnl  # noqa: E402
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
DELAY_GRID = (0, 1, 2, 3, 4, 5, 6)
EXIT_GRID = (6, 8, 12, 16, 20, 24)
RECENT_DAYS = 180
HOLDOUT_DAYS = 120
RANDOM_RUNS = 150


@dataclass(frozen=True)
class Motif:
    name: str
    side: str
    mechanism: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _range_expansion(frame: pd.DataFrame) -> pd.Series:
    return frame["range"] / frame["range"].rolling(20, min_periods=5).mean()


def _motifs() -> list[Motif]:
    return [
        Motif(
            "sell_absorption_reclaim_long",
            "LONG",
            "Large sell pressure sweeps downside liquidity but closes back above the swept level.",
            lambda f: (f.session != "Asia")
            & (f.agg_large_sell_quote_10k > f.sell_p90_10k_240)
            & (f.large_delta_ratio_10k < -0.03)
            & (
                ((f.low < f.low20_prev) & (f.close > f.low20_prev))
                | ((f.low < f.low50_prev) & (f.close > f.low50_prev))
                | ((f.low < f.prev_low) & (f.close > f.prev_low))
            )
            & (f.close_location >= 0.55),
        ),
        Motif(
            "buy_absorption_reject_short",
            "SHORT",
            "Large buy pressure sweeps upside liquidity but closes back below the swept level.",
            lambda f: (f.session != "Asia")
            & (f.agg_large_buy_quote_50k > f.large_buy_p95_240)
            & (f.large_delta_ratio_50k > 0.02)
            & ((f.high > f.high20_prev) & (f.close < f.high20_prev))
            & (f.close_location <= 0.45),
        ),
        Motif(
            "sell_acceptance_breakdown_short",
            "SHORT",
            "Large sell pressure is accepted below local lows instead of absorbed.",
            lambda f: (f.agg_large_sell_quote_50k > f.large_sell_p95_240)
            & (f.close < f.low20_prev)
            & (_range_expansion(f) >= 1.05)
            & (f.close_location <= 0.40)
            & (f.taker_buy_ratio <= 0.48),
        ),
        Motif(
            "buy_acceptance_breakout_long",
            "LONG",
            "Large buy pressure is accepted above local highs instead of rejected.",
            lambda f: (f.agg_large_buy_quote_50k > f.large_buy_p95_240)
            & (f.close > f.high20_prev)
            & (_range_expansion(f) >= 1.05)
            & (f.close_location >= 0.60)
            & (f.taker_buy_ratio >= 0.52),
        ),
        Motif(
            "deep_reclaim_no_asia_long",
            "LONG",
            "Non-Asia lower sweep/reclaim with strong close, less dependent on large-flow percentile.",
            lambda f: (f.session != "Asia")
            & ((f.low < f.low20_prev) & (f.close > f.low20_prev))
            & (f.close_location >= 0.70)
            & (f.rvol20 >= 0.85),
        ),
        Motif(
            "upper_reject_no_asia_short",
            "SHORT",
            "Non-Asia upper sweep/reject with weak close, less dependent on large-flow percentile.",
            lambda f: (f.session != "Asia")
            & ((f.high > f.high20_prev) & (f.close < f.high20_prev))
            & (f.close_location <= 0.30)
            & (f.rvol20 >= 0.85),
        ),
    ]


def _signal(frame: pd.DataFrame, motif: Motif, delay: int) -> pd.Series:
    return motif.fn(frame).shift(delay).fillna(False).astype(bool)


def _pnl(frame: pd.DataFrame, signal: pd.Series, side: str, exit_bars: int) -> pd.Series:
    cfg = EventStudyConfig(horizon=exit_bars, side=side, cost_model="dynamic", random_runs=RANDOM_RUNS)
    events = event_index(frame, signal, cfg.horizon)
    vals = pnl_for_events(frame, events, cfg)
    return pd.Series(vals, index=events[: len(vals)]).sort_index()


def _drawdown_pct(ret: pd.Series) -> float | None:
    if ret.empty:
        return None
    equity = 1.0 + ret.cumsum()
    dd = (equity.cummax() - equity) / equity.cummax()
    return float(dd.max() * 100.0)


def _window_stats(pnl_bps: pd.Series, start: pd.Timestamp) -> dict[str, Any]:
    sub = pnl_bps[pnl_bps.index >= start]
    stats = summarize_pnl(sub.to_numpy(dtype=float))
    ret = sub / 10000.0
    stats["return_pct_noncomp"] = float(ret.sum() * 100.0) if len(ret) else None
    stats["max_dd_pct_noncomp"] = _drawdown_pct(ret)
    stats["events_per_30d"] = float(len(sub) / max(1.0, (pnl_bps.index.max() - start) / pd.Timedelta(days=30))) if len(pnl_bps) else 0.0
    return stats


def _score(row: dict[str, Any]) -> float:
    recent = row["recent_180d"]
    holdout = row["recent_120d"]
    trades = recent.get("trades") or 0
    pf = recent.get("profit_factor") or 0.0
    ret = recent.get("return_pct_noncomp") or -999.0
    dd = recent.get("max_dd_pct_noncomp") or 0.0
    holdout_ret = holdout.get("return_pct_noncomp") or -999.0
    if trades < 8 or pf < 1.15 or ret <= 0 or holdout_ret <= 0:
        return -10**9
    return float(ret * 100.0 + 20.0 * (pf - 1.0) - 10.0 * dd + holdout_ret * 25.0)


def _controls(frame: pd.DataFrame, motif: Motif, delay: int, exit_bars: int, recent_start: pd.Timestamp, real_recent_total: float | None) -> dict[str, Any]:
    signal = _signal(frame, motif, delay)
    cfg = EventStudyConfig(horizon=exit_bars, side=motif.side, cost_model="dynamic", random_runs=RANDOM_RUNS, shift_bars=(-4, -2, -1, 1, 2, 4))
    shifted = {}
    for shift in cfg.shift_bars:
        shifted_signal = signal.shift(shift).fillna(False).astype(bool)
        shifted_pnl = _pnl(frame, shifted_signal, motif.side, exit_bars)
        shifted[str(shift)] = _window_stats(shifted_pnl, recent_start)
    better_shifted = [
        key for key, value in shifted.items()
        if value.get("total_pnl_bps") is not None
        and real_recent_total is not None
        and value["total_pnl_bps"] >= real_recent_total
    ]

    eligible = frame.index[(frame.index >= recent_start) & (frame.index < frame.index.max() - pd.Timedelta(hours=exit_bars + 1))]
    real_n = int((_pnl(frame, signal, motif.side, exit_bars).index >= recent_start).sum())
    rng = np.random.default_rng(20260526)
    random_totals = []
    if real_n > 0 and len(eligible) > real_n:
        for _ in range(RANDOM_RUNS):
            sampled = pd.Index(rng.choice(eligible.to_numpy(), size=real_n, replace=False)).sort_values()
            cfg_random = EventStudyConfig(horizon=exit_bars, side=motif.side, cost_model="dynamic")
            vals = pnl_for_events(frame, sampled, cfg_random)
            random_totals.append(float(np.sum(vals)) if len(vals) else np.nan)
    random_series = pd.Series(random_totals).dropna()
    random_p90 = float(random_series.quantile(0.90)) if len(random_series) else None
    return {
        "better_shifted": better_shifted,
        "random_total_p90_bps": random_p90,
        "status": "PASS" if not better_shifted and random_p90 is not None and real_recent_total is not None and real_recent_total > random_p90 else "FAIL",
        "shifted": shifted,
    }


def evaluate_symbol(symbol: str, top_n: int = 8) -> dict[str, Any]:
    frame = build_asset_frame(symbol)
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = frame.index.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    rows = []
    for motif in _motifs():
        for delay in DELAY_GRID:
            signal = _signal(frame, motif, delay)
            for exit_bars in EXIT_GRID:
                pnl = _pnl(frame, signal, motif.side, exit_bars)
                if pnl.empty:
                    continue
                row = {
                    "symbol": symbol,
                    "motif": motif.name,
                    "side": motif.side,
                    "mechanism": motif.mechanism,
                    "delay_bars": delay,
                    "exit_bars": exit_bars,
                    "full": _window_stats(pnl, pnl.index.min()),
                    "recent_180d": _window_stats(pnl, recent_start),
                    "recent_120d": _window_stats(pnl, holdout_start),
                }
                row["score"] = _score(row)
                rows.append(row)
    ranked = sorted(rows, key=lambda item: item["score"], reverse=True)
    controlled = []
    for row in ranked[:top_n]:
        row = dict(row)
        row["controls"] = _controls(
            frame,
            next(m for m in _motifs() if m.name == row["motif"]),
            int(row["delay_bars"]),
            int(row["exit_bars"]),
            recent_start,
            row["recent_180d"].get("total_pnl_bps"),
        )
        row["recent_decision"] = "RECENT_EDGE_RESEARCH_ONLY" if row["score"] > -10**8 and row["controls"]["status"] == "PASS" else "RESEARCH_MORE"
        controlled.append(row)
    return {
        "symbol": symbol,
        "data": {
            "rows": int(len(frame)),
            "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(),
            "recent_start": recent_start.isoformat(),
            "holdout_start": holdout_start.isoformat(),
        },
        "top_recent_candidates": controlled,
    }


def build_report() -> dict[str, Any]:
    symbols = [evaluate_symbol(symbol) for symbol in SYMBOLS]
    return {
        "schema_version": "recent_regime_edge_search_v1",
        "report": "SOL_BTC_ETH_1H_RECENT_REGIME_EDGE_SEARCH",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "recent_days": RECENT_DAYS,
        "holdout_days": HOLDOUT_DAYS,
        "delay_grid": list(DELAY_GRID),
        "exit_grid": list(EXIT_GRID),
        "symbols": symbols,
        "summary": {
            symbol["symbol"]: [
                {
                    "motif": row["motif"],
                    "decision": row["recent_decision"],
                    "delay": row["delay_bars"],
                    "exit": row["exit_bars"],
                    "recent_return_pct": row["recent_180d"]["return_pct_noncomp"],
                    "recent_pf": row["recent_180d"]["profit_factor"],
                    "recent_trades": row["recent_180d"]["trades"],
                    "holdout_return_pct": row["recent_120d"]["return_pct_noncomp"],
                    "controls": row["controls"]["status"],
                }
                for row in symbol["top_recent_candidates"][:3]
            ]
            for symbol in symbols
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/recent_regime_edge_search_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | recent_days={RECENT_DAYS}")
    for symbol, rows in report["summary"].items():
        print(symbol)
        for row in rows:
            print(
                f"  {row['motif']} delay={row['delay']} exit={row['exit']} {row['decision']} "
                f"trades={row['recent_trades']} ret={row['recent_return_pct']:.2f}% "
                f"PF={row['recent_pf']} holdout={row['holdout_return_pct']:.2f}% controls={row['controls']}"
            )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
