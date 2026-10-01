# -*- coding: utf-8 -*-
"""Accepted forced-flow continuation lab for SOL/BTC/ETH 1h.

Research question:
When large market-order flow is not absorbed but accepted by price, does the
next tradable window continue in the same direction?

This is not a strategy generator. It produces a research-only report and does
not create blueprints, strategy candidates, approved strategies, or live config.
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

from analysis.strategy_factory.absorption_portfolio_validation import (  # noqa: E402
    _monte_carlo,
    _scenario_stress,
    _walk_forward,
)
from analysis.strategy_factory.cross_asset_sniper_validation import build_asset_frame  # noqa: E402
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.motif_backtest import MotifBacktestConfig, run_motif_backtest, summarize_motif_trades  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
RECENT_DAYS = 180
HOLDOUT_DAYS = 120
RANDOM_RUNS = 80
TOP_HEAVY_CHECKS = 8
SHIFT_BARS = (-8, -4, -2, -1, 1, 2, 4, 8)
INITIAL_CAPITAL = 10_000.0


@dataclass(frozen=True)
class MotifCandidate:
    name: str
    symbol: str
    side: str
    exit_bars: int
    trapped_actor: str
    observable_pressure: str
    release_trigger: str
    trade: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _prep(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["large_buy_p90_240"] = out["agg_large_buy_quote_50k"].rolling(240, min_periods=120).quantile(0.90).shift(1)
    out["large_buy_p95_240"] = out["agg_large_buy_quote_50k"].rolling(240, min_periods=120).quantile(0.95).shift(1)
    out["large_sell_p90_240"] = out["agg_large_sell_quote_50k"].rolling(240, min_periods=120).quantile(0.90).shift(1)
    out["large_sell_p95_240"] = out["agg_large_sell_quote_50k"].rolling(240, min_periods=120).quantile(0.95).shift(1)
    out["large_delta_3"] = out["large_delta_ratio_50k"].rolling(3, min_periods=3).sum()
    out["large_delta_6"] = out["large_delta_ratio_50k"].rolling(6, min_periods=4).sum()
    out["range_expansion_ratio"] = _safe_div(out["range"], out["range"].rolling(20, min_periods=5).mean())
    out["accepted_up"] = (
        (out["close"] > out["high20_prev"])
        & (out["close_location"] >= 0.65)
        & (out["range_expansion_ratio"] >= 1.05)
    )
    out["accepted_down"] = (
        (out["close"] < out["low20_prev"])
        & (out["close_location"] <= 0.35)
        & (out["range_expansion_ratio"] >= 1.05)
    )
    out["followthrough_up_1h"] = out["accepted_up"].shift(1).fillna(False) & (out["close"] > out["high"].shift(1))
    out["followthrough_down_1h"] = out["accepted_down"].shift(1).fillna(False) & (out["close"] < out["low"].shift(1))
    out["multi_bar_buy_pressure"] = (out["large_delta_6"] > 0.08) & (out["close"] >= out["high"].rolling(6, min_periods=4).max().shift(1))
    out["multi_bar_sell_pressure"] = (out["large_delta_6"] < -0.08) & (out["close"] <= out["low"].rolling(6, min_periods=4).min().shift(1))
    return out


def build_frames() -> dict[str, pd.DataFrame]:
    return {symbol: _prep(build_asset_frame(symbol)) for symbol in SYMBOLS}


def candidates() -> list[MotifCandidate]:
    specs: list[MotifCandidate] = []
    for symbol in SYMBOLS:
        specs.extend(
            [
                MotifCandidate(
                    name="large_buy_acceptance_long",
                    symbol=symbol,
                    side="LONG",
                    exit_bars=16,
                    trapped_actor="shorts fading a large buy impulse that gets accepted above prior highs",
                    observable_pressure="50k buy flow p90/p95, positive large delta, upward price acceptance",
                    release_trigger="close above prior 20h high with strong close location",
                    trade="LONG continuation because aggressive buying was accepted, not rejected",
                    fn=lambda f: (f["agg_large_buy_quote_50k"] > f["large_buy_p90_240"])
                    & (f["large_delta_ratio_50k"] > 0.01)
                    & f["accepted_up"]
                    & (f["taker_buy_ratio"] >= 0.52),
                ),
                MotifCandidate(
                    name="large_sell_acceptance_short",
                    symbol=symbol,
                    side="SHORT",
                    exit_bars=16,
                    trapped_actor="longs fading a large sell impulse that gets accepted below prior lows",
                    observable_pressure="50k sell flow p90/p95, negative large delta, downward price acceptance",
                    release_trigger="close below prior 20h low with weak close location",
                    trade="SHORT continuation because aggressive selling was accepted, not rejected",
                    fn=lambda f: (f["agg_large_sell_quote_50k"] > f["large_sell_p90_240"])
                    & (f["large_delta_ratio_50k"] < -0.01)
                    & f["accepted_down"]
                    & (f["taker_buy_ratio"] <= 0.48),
                ),
                MotifCandidate(
                    name="large_buy_acceptance_followthrough_long",
                    symbol=symbol,
                    side="LONG",
                    exit_bars=16,
                    trapped_actor="shorts waiting for breakout failure after buy-flow acceptance",
                    observable_pressure="accepted upside forced flow, then next bar keeps accepting higher",
                    release_trigger="one-bar followthrough after accepted buy impulse",
                    trade="LONG only after acceptance is confirmed by followthrough",
                    fn=lambda f: f["followthrough_up_1h"]
                    & (f["large_delta_ratio_50k"].shift(1) > 0.005)
                    & (f["close_location"] >= 0.55),
                ),
                MotifCandidate(
                    name="large_sell_acceptance_followthrough_short",
                    symbol=symbol,
                    side="SHORT",
                    exit_bars=16,
                    trapped_actor="longs waiting for breakdown failure after sell-flow acceptance",
                    observable_pressure="accepted downside forced flow, then next bar keeps accepting lower",
                    release_trigger="one-bar followthrough after accepted sell impulse",
                    trade="SHORT only after acceptance is confirmed by followthrough",
                    fn=lambda f: f["followthrough_down_1h"]
                    & (f["large_delta_ratio_50k"].shift(1) < -0.005)
                    & (f["close_location"] <= 0.45),
                ),
                MotifCandidate(
                    name="multi_bar_buy_pressure_acceptance_long",
                    symbol=symbol,
                    side="LONG",
                    exit_bars=24,
                    trapped_actor="persistent short faders against multi-hour buy pressure",
                    observable_pressure="3-6h cumulative large buy delta with price accepting highs",
                    release_trigger="multi-bar buy pressure closes at/above local 6h high",
                    trade="LONG continuation while buy pressure remains accepted",
                    fn=lambda f: f["multi_bar_buy_pressure"]
                    & (f["close_location"] >= 0.60)
                    & (f["delta_ratio"] >= -0.02),
                ),
                MotifCandidate(
                    name="multi_bar_sell_pressure_acceptance_short",
                    symbol=symbol,
                    side="SHORT",
                    exit_bars=24,
                    trapped_actor="persistent long faders against multi-hour sell pressure",
                    observable_pressure="3-6h cumulative large sell delta with price accepting lows",
                    release_trigger="multi-bar sell pressure closes at/below local 6h low",
                    trade="SHORT continuation while sell pressure remains accepted",
                    fn=lambda f: f["multi_bar_sell_pressure"]
                    & (f["close_location"] <= 0.40)
                    & (f["delta_ratio"] <= 0.02),
                ),
            ]
        )
    return specs


def _motif_config(exit_bars: int) -> MotifBacktestConfig:
    return MotifBacktestConfig(
        initial_capital=INITIAL_CAPITAL,
        position_fraction=1.0,
        max_bars=exit_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stop_atr_mult=None,
        take_profit_atr_mult=None,
        allow_compounding=False,
    )


def _recent_trades(trades: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    if trades.empty:
        return trades
    return trades[pd.to_datetime(trades["signal_time"]) >= start].copy()


def _summary(trades: pd.DataFrame, start: pd.Timestamp | None = None) -> dict[str, Any]:
    return summarize_motif_trades(trades if start is None else _recent_trades(trades, start), INITIAL_CAPITAL)


def _pnl_series(trades: pd.DataFrame) -> pd.Series:
    if trades.empty:
        return pd.Series(index=pd.DatetimeIndex([], name="signal_time"), dtype=float)
    out = trades.copy()
    out["signal_time"] = pd.to_datetime(out["signal_time"])
    return pd.Series(out["pnl"].to_numpy(dtype=float), index=out["signal_time"]).sort_index()


def _shifted_controls(frame: pd.DataFrame, signal: pd.Series, spec: MotifCandidate, recent_start: pd.Timestamp, real_pnl: float | None) -> dict[str, Any]:
    shifted = {}
    for shift in SHIFT_BARS:
        shifted_signal = signal.shift(shift).fillna(False).astype(bool)
        _, trades = run_motif_backtest(frame, shifted_signal, default_side=spec.side, config=_motif_config(spec.exit_bars))
        shifted[str(shift)] = _summary(trades, recent_start)
    better = [
        key
        for key, value in shifted.items()
        if real_pnl is not None and value.get("total_pnl") is not None and value["total_pnl"] >= real_pnl
    ]
    return {"better_shifted": better, "shifted": shifted}


def _random_controls(frame: pd.DataFrame, signal: pd.Series, spec: MotifCandidate, recent_start: pd.Timestamp, real_pnl: float | None) -> dict[str, Any]:
    real_n = int((signal.fillna(False).astype(bool) & (signal.index >= recent_start)).sum())
    eligible = frame.index[(frame.index >= recent_start) & (frame.index < frame.index.max() - pd.Timedelta(hours=spec.exit_bars + 1))]
    if real_n <= 0 or len(eligible) <= real_n:
        return {"runs": 0, "status": "FAIL", "total_pnl": {"p90": None}}
    rng = np.random.default_rng(20260527)
    totals = []
    for _ in range(RANDOM_RUNS):
        sampled = pd.Index(rng.choice(eligible.to_numpy(), size=real_n, replace=False))
        random_signal = pd.Series(False, index=frame.index)
        random_signal.loc[sampled] = True
        _, trades = run_motif_backtest(frame, random_signal, default_side=spec.side, config=_motif_config(spec.exit_bars))
        totals.append(_summary(trades, recent_start)["total_pnl"])
    vals = pd.Series(totals).dropna()
    p90 = float(vals.quantile(0.90)) if len(vals) else None
    return {
        "runs": RANDOM_RUNS,
        "same_recent_signal_count": real_n,
        "status": "PASS" if p90 is not None and real_pnl is not None and real_pnl > p90 else "FAIL",
        "total_pnl": {
            "p10": float(vals.quantile(0.10)) if len(vals) else None,
            "p50": float(vals.quantile(0.50)) if len(vals) else None,
            "p90": p90,
            "p95": float(vals.quantile(0.95)) if len(vals) else None,
        },
    }


def _monthly(trades: pd.DataFrame, start: pd.Timestamp) -> dict[str, Any]:
    sub = _recent_trades(trades, start)
    if sub.empty:
        return {}
    sub["month"] = pd.to_datetime(sub["signal_time"]).dt.to_period("M")
    return {str(month): summarize_motif_trades(group, INITIAL_CAPITAL) for month, group in sub.groupby("month")}


def _classify(row: dict[str, Any]) -> tuple[str, list[str]]:
    failed: list[str] = []
    recent = row["recent_180d"]
    holdout = row["recent_120d"]
    if recent["trades"] < 30:
        failed.append("recent_trades")
    if recent["total_pnl"] <= 0:
        failed.append("recent_pnl")
    if recent["profit_factor"] is None or recent["profit_factor"] < 1.25:
        failed.append("recent_pf")
    if holdout["total_pnl"] <= 0:
        failed.append("holdout_pnl")
    if recent["mfe_mae_ratio"] is None or recent["mfe_mae_ratio"] < 1.20:
        failed.append("mfe_mae")
    if row["shifted_controls"]["better_shifted"]:
        failed.append("shifted_controls_competitive")
    if row["random_controls"]["status"] != "PASS":
        failed.append("random_controls")
    if row["walk_forward_recent"]["status"] != "PASS":
        failed.append("walk_forward")
    if row["monte_carlo_recent"]["status"] != "PASS":
        failed.append("monte_carlo")
    if row["scenario_stress_recent"]["status"] != "PASS":
        failed.append("scenario_stress")
    if not failed:
        return "ACCEPTED_FLOW_PASS_RESEARCH_ONLY", []
    if recent["total_pnl"] > 0:
        return "ACCEPTED_FLOW_RESEARCH_MORE", failed
    return "ACCEPTED_FLOW_KILL", failed


def evaluate_candidate(frame: pd.DataFrame, spec: MotifCandidate, *, heavy_checks: bool = True) -> dict[str, Any]:
    signal = spec.fn(frame).fillna(False).astype(bool)
    summary, trades = run_motif_backtest(frame, signal, default_side=spec.side, config=_motif_config(spec.exit_bars))
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = frame.index.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    recent = _summary(trades, recent_start)
    pnl = _pnl_series(trades)
    recent_pnl = pnl[pnl.index >= recent_start] if not pnl.empty else pnl
    row: dict[str, Any] = {
        "symbol": spec.symbol,
        "name": spec.name,
        "side": spec.side,
        "exit_bars": spec.exit_bars,
        "definition": {
            "trapped_actor": spec.trapped_actor,
            "observable_pressure": spec.observable_pressure,
            "release_trigger": spec.release_trigger,
            "trade": spec.trade,
        },
        "signal_count_full": int(signal.sum()),
        "full": summary,
        "recent_180d": recent,
        "recent_120d": _summary(trades, holdout_start),
        "monthly_recent": _monthly(trades, recent_start),
    }
    if heavy_checks:
        row.update(
            {
                "shifted_controls": _shifted_controls(frame, signal, spec, recent_start, recent["total_pnl"]),
                "random_controls": _random_controls(frame, signal, spec, recent_start, recent["total_pnl"]),
                "walk_forward_recent": _walk_forward(recent_pnl, windows=6),
                "monte_carlo_recent": _monte_carlo(recent_pnl, runs=500),
                "scenario_stress_recent": _scenario_stress(recent_pnl),
            }
        )
    else:
        row.update(
            {
                "shifted_controls": {"better_shifted": ["not_run_fast_screen"]},
                "random_controls": {"status": "NOT_RUN"},
                "walk_forward_recent": {"status": "NOT_RUN"},
                "monte_carlo_recent": {"status": "NOT_RUN"},
                "scenario_stress_recent": {"status": "NOT_RUN"},
            }
        )
    decision, failed = _classify(row)
    row["decision"] = decision
    row["failed_checks"] = failed
    return row


def build_report(symbols: tuple[str, ...] = SYMBOLS) -> dict[str, Any]:
    frames = build_frames()
    specs = [spec for spec in candidates() if spec.symbol in symbols]
    fast_rows = [evaluate_candidate(frames[spec.symbol], spec, heavy_checks=False) for spec in specs]
    fast_rows.sort(
        key=lambda row: (
            (row["recent_180d"].get("trades") or 0) < 10,
            -(row["recent_180d"].get("total_pnl") or -10**9),
        )
    )
    selected = {row["symbol"] + "::" + row["name"] for row in fast_rows[:TOP_HEAVY_CHECKS]}
    results = []
    for spec in specs:
        key = spec.symbol + "::" + spec.name
        if key in selected:
            results.append(evaluate_candidate(frames[spec.symbol], spec, heavy_checks=True))
        else:
            row = next(item for item in fast_rows if item["symbol"] + "::" + item["name"] == key)
            row["decision"] = "FAST_SCREEN_ONLY"
            row["failed_checks"] = ["heavy_checks_not_run"]
            results.append(row)
    results.sort(
        key=lambda row: (
            row["decision"] != "ACCEPTED_FLOW_PASS_RESEARCH_ONLY",
            -(row["recent_180d"].get("total_pnl") or -10**9),
        )
    )
    return {
        "schema_version": "accepted_forced_flow_lab_v1",
        "report": "SOL_BTC_ETH_1H_ACCEPTED_FORCED_FLOW_CONTINUATION",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "recent_days": RECENT_DAYS,
        "holdout_days": HOLDOUT_DAYS,
        "contract": "motif-native: N signal -> N+1 open, fixed-time exit, no trailing, non-overlap",
        "top_heavy_checks": TOP_HEAVY_CHECKS,
        "results": results,
        "summary": {
            "passed": [row["symbol"] + "::" + row["name"] for row in results if row["decision"] == "ACCEPTED_FLOW_PASS_RESEARCH_ONLY"],
            "research_more": [row["symbol"] + "::" + row["name"] for row in results if row["decision"] == "ACCEPTED_FLOW_RESEARCH_MORE"],
            "killed": [row["symbol"] + "::" + row["name"] for row in results if row["decision"] == "ACCEPTED_FLOW_KILL"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Accepted forced-flow continuation lab")
    parser.add_argument("--save", default="analysis/reports/accepted_forced_flow_lab_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    print(f"{report['report']} | rows={len(report['results'])}")
    for row in report["results"]:
        recent = row["recent_180d"]
        print(
            f"{row['symbol']} {row['name']}: {row['decision']} "
            f"trades={recent['trades']} pnl={recent['total_pnl_pct']} "
            f"PF={recent['profit_factor']} failed={','.join(row['failed_checks'])}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
