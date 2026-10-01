# -*- coding: utf-8 -*-
"""Validation gauntlet for the top motif-backtest replay candidates.

This promotes nothing. It takes the strongest motif-native replay rows and runs
the missing gates: shifted controls, random controls, walk-forward, Monte Carlo,
scenario stress, holdout, and path quality.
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
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.motif_backtest import MotifBacktestConfig, run_motif_backtest, summarize_motif_trades  # noqa: E402
from analysis.strategy_factory.new_mine_edge_search import build_frames  # noqa: E402
from analysis.strategy_factory.relative_failure_gauntlet import specs as relative_specs  # noqa: E402
from analysis.strategy_factory.sniper_timing_diagnostics import (  # noqa: E402
    _compression_precursor_short,
    build_asset_frame,
)


RECENT_DAYS = 180
HOLDOUT_DAYS = 120
RANDOM_RUNS = 300
SHIFT_BARS = (-8, -4, -2, -1, 1, 2, 4, 8)
INITIAL_CAPITAL = 10_000.0


@dataclass(frozen=True)
class GauntletSpec:
    name: str
    symbol: str
    side: str
    exit_bars: int
    family: str
    mechanism_note: str
    frame_key: str
    fn: Callable[[pd.DataFrame], pd.Series]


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


def _pnl_series(trades: pd.DataFrame) -> pd.Series:
    if trades.empty:
        return pd.Series(dtype=float)
    out = trades.copy()
    out["signal_time"] = pd.to_datetime(out["signal_time"])
    return pd.Series(out["pnl"].to_numpy(dtype=float), index=out["signal_time"]).sort_index()


def _recent_summary(trades: pd.DataFrame, start: pd.Timestamp) -> dict[str, Any]:
    if trades.empty:
        return summarize_motif_trades(trades, INITIAL_CAPITAL)
    sub = trades[pd.to_datetime(trades["signal_time"]) >= start].copy()
    return summarize_motif_trades(sub, INITIAL_CAPITAL)


def _shifted_controls(frame: pd.DataFrame, signal: pd.Series, spec: GauntletSpec, recent_start: pd.Timestamp, real_pnl: float | None) -> dict[str, Any]:
    shifted: dict[str, Any] = {}
    for shift in SHIFT_BARS:
        shifted_signal = signal.shift(shift).fillna(False).astype(bool)
        _, trades = run_motif_backtest(frame, shifted_signal, default_side=spec.side, config=_motif_config(spec.exit_bars))
        shifted[str(shift)] = _recent_summary(trades, recent_start)
    better = [
        key
        for key, value in shifted.items()
        if real_pnl is not None and value.get("total_pnl") is not None and value["total_pnl"] >= real_pnl
    ]
    return {"better_shifted": better, "shifted": shifted}


def _random_controls(frame: pd.DataFrame, signal: pd.Series, spec: GauntletSpec, recent_start: pd.Timestamp, real_pnl: float | None) -> dict[str, Any]:
    real_n = int((signal.fillna(False).astype(bool) & (signal.index >= recent_start)).sum())
    eligible = frame.index[(frame.index >= recent_start) & (frame.index < frame.index.max() - pd.Timedelta(hours=spec.exit_bars + 1))]
    if real_n <= 0 or len(eligible) <= real_n:
        return {"runs": 0, "total_pnl": {"p90": None}, "status": "FAIL"}
    rng = np.random.default_rng(20260527)
    totals = []
    for _ in range(RANDOM_RUNS):
        sampled = pd.Index(rng.choice(eligible.to_numpy(), size=real_n, replace=False))
        random_signal = pd.Series(False, index=frame.index)
        random_signal.loc[sampled] = True
        _, trades = run_motif_backtest(frame, random_signal, default_side=spec.side, config=_motif_config(spec.exit_bars))
        recent = _recent_summary(trades, recent_start)
        totals.append(recent["total_pnl"])
    vals = pd.Series(totals).dropna()
    p90 = float(vals.quantile(0.90)) if len(vals) else None
    return {
        "runs": RANDOM_RUNS,
        "same_recent_signal_count": real_n,
        "total_pnl": {
            "p10": float(vals.quantile(0.10)) if len(vals) else None,
            "p50": float(vals.quantile(0.50)) if len(vals) else None,
            "p90": p90,
            "p95": float(vals.quantile(0.95)) if len(vals) else None,
        },
        "status": "PASS" if p90 is not None and real_pnl is not None and real_pnl > p90 else "FAIL",
    }


def _monthly(trades: pd.DataFrame, start: pd.Timestamp) -> dict[str, Any]:
    if trades.empty:
        return {}
    sub = trades[pd.to_datetime(trades["signal_time"]) >= start].copy()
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
    if recent["profit_factor"] is None or recent["profit_factor"] < 1.20:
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
        return "MOTIF_GAUNTLET_PASS_RESEARCH_ONLY", []
    if recent["total_pnl"] > 0:
        return "MOTIF_GAUNTLET_RESEARCH_MORE", failed
    return "MOTIF_GAUNTLET_KILL", failed


def specs() -> list[GauntletSpec]:
    rel = {item.name: item for item in relative_specs()}
    sol_rel = rel["sol_relative_weakness_failure_long"]
    return [
        GauntletSpec(
            name="sol_relative_weakness_failure_long_delay0_exit16",
            symbol="SOL",
            side="LONG",
            exit_bars=16,
            family="relative_failure_raw",
            mechanism_note="SOL underperforms BTC/ETH basket but fails weak close; replay looked strong but prior timing controls were weak.",
            frame_key="new",
            fn=lambda f, spec=sol_rel: spec.fn(f),
        ),
        GauntletSpec(
            name="sol_compression_precursor_near_low_short_fixed24",
            symbol="SOL",
            side="SHORT",
            exit_bars=24,
            family="compression_forced_flow",
            mechanism_note="Compression near prior low with large sell pressure before formal breakdown.",
            frame_key="timing",
            fn=_compression_precursor_short,
        ),
        GauntletSpec(
            name="sol_relative_weakness_failure_long_delay2_exit16",
            symbol="SOL",
            side="LONG",
            exit_bars=16,
            family="relative_failure_raw",
            mechanism_note="Same SOL relative weakness context, delayed 2 bars.",
            frame_key="new",
            fn=lambda f, spec=sol_rel: spec.fn(f).shift(2).fillna(False).astype(bool),
        ),
        GauntletSpec(
            name="sol_relative_weakness_failure_long_delay2_exit24",
            symbol="SOL",
            side="LONG",
            exit_bars=24,
            family="relative_failure_raw",
            mechanism_note="Same SOL relative weakness context, delayed 2 bars and 24h fixed exit.",
            frame_key="new",
            fn=lambda f, spec=sol_rel: spec.fn(f).shift(2).fillna(False).astype(bool),
        ),
    ]


def _frames() -> dict[str, dict[str, pd.DataFrame]]:
    new_frames = build_frames()
    timing_frames = {symbol: build_asset_frame(symbol) for symbol in ("SOL",)}
    return {"new": new_frames, "timing": timing_frames}


def evaluate_spec(frame: pd.DataFrame, spec: GauntletSpec) -> dict[str, Any]:
    signal = spec.fn(frame).fillna(False).astype(bool)
    summary, trades = run_motif_backtest(frame, signal, default_side=spec.side, config=_motif_config(spec.exit_bars))
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = frame.index.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    recent = _recent_summary(trades, recent_start)
    holdout = _recent_summary(trades, holdout_start)
    pnl = _pnl_series(trades)
    recent_pnl = pnl[pnl.index >= recent_start]
    shifted = _shifted_controls(frame, signal, spec, recent_start, recent["total_pnl"])
    randoms = _random_controls(frame, signal, spec, recent_start, recent["total_pnl"])
    row: dict[str, Any] = {
        "name": spec.name,
        "symbol": spec.symbol,
        "side": spec.side,
        "family": spec.family,
        "exit_bars": spec.exit_bars,
        "mechanism_note": spec.mechanism_note,
        "signal_count_full": int(signal.sum()),
        "full": summary,
        "recent_180d": recent,
        "recent_120d": holdout,
        "monthly_recent": _monthly(trades, recent_start),
        "shifted_controls": shifted,
        "random_controls": randoms,
        "walk_forward_recent": _walk_forward(recent_pnl, windows=6),
        "monte_carlo_recent": _monte_carlo(recent_pnl, runs=500),
        "scenario_stress_recent": _scenario_stress(recent_pnl),
    }
    decision, failed = _classify(row)
    row["decision"] = decision
    row["failed_checks"] = failed
    return row


def build_report() -> dict[str, Any]:
    frames = _frames()
    results = [evaluate_spec(frames[spec.frame_key][spec.symbol], spec) for spec in specs()]
    return {
        "schema_version": "motif_replay_gauntlet_v1",
        "report": "SOL_1H_TOP_MOTIF_REPLAY_GAUNTLET",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "contract": "motif-native: N signal -> N+1 open, fixed-time exit, no trailing, non-overlap",
        "recent_days": RECENT_DAYS,
        "holdout_days": HOLDOUT_DAYS,
        "results": results,
        "summary": {
            "passed": [row["name"] for row in results if row["decision"] == "MOTIF_GAUNTLET_PASS_RESEARCH_ONLY"],
            "research_more": [row["name"] for row in results if row["decision"] == "MOTIF_GAUNTLET_RESEARCH_MORE"],
            "killed": [row["name"] for row in results if row["decision"] == "MOTIF_GAUNTLET_KILL"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Top motif replay gauntlet")
    parser.add_argument("--save", default="analysis/reports/motif_replay_gauntlet_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    print(f"{report['report']} | rows={len(report['results'])}")
    for row in report["results"]:
        recent = row["recent_180d"]
        print(
            f"{row['name']}: {row['decision']} trades={recent['trades']} "
            f"pnl={recent['total_pnl_pct']} PF={recent['profit_factor']} "
            f"failed={','.join(row['failed_checks'])}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
