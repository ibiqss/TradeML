# -*- coding: utf-8 -*-
"""Consistency audit for one frozen ETH forced-flow SHORT candidate.

Candidate:
    Downtrend + accepted 20h low breakdown + abnormal 50k aggressive selling
    + weak close, entered next 1h open, fixed 24h exit.

The objective is consistency and signal identity, not maximum PnL.
Research-only; no live or promotion artifacts are produced.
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

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.motif_backtest import (  # noqa: E402
    MotifBacktestConfig,
    run_motif_backtest,
    summarize_motif_trades,
)
from analysis.strategy_factory.per_coin_alpha_scout_lab import _prep  # noqa: E402
from analysis.strategy_factory.pure_long_context_target_search import context_frame  # noqa: E402


SYMBOL = "ETH"
SIDE = "SHORT"
EXIT_BARS = 24
RANDOM_RUNS = 500
SHIFTS = (-8, -4, -2, -1, 1, 2, 4, 8)
TRAIN_END = pd.Timestamp("2026-01-01")


def build_frame() -> pd.DataFrame:
    return _prep(context_frame(SYMBOL)).sort_index()


def eligible_regime(frame: pd.DataFrame) -> pd.Series:
    return (
        (frame["ema55"] < frame["ema200"])
        & (frame["close"] < frame["ema55"])
        & (frame["close"] < frame["low20_prev"])
        & (frame["close_location"] <= 0.45)
    ).fillna(False)


def candidate_signal(frame: pd.DataFrame) -> pd.Series:
    return (
        eligible_regime(frame)
        & (frame["agg_large_sell_quote_50k"] > frame["large_sell_p95_240"])
    ).fillna(False)


def anti_signal(frame: pd.DataFrame) -> pd.Series:
    rolling_median = frame["agg_large_sell_quote_50k"].rolling(240, min_periods=120).median()
    return (
        eligible_regime(frame)
        & (frame["agg_large_sell_quote_50k"] <= rolling_median)
    ).fillna(False)


def _run(frame: pd.DataFrame, signal: pd.Series, *, extra_cost_bps: float = 0.0) -> pd.DataFrame:
    _, trades = run_motif_backtest(
        frame,
        signal,
        default_side=SIDE,
        config=MotifBacktestConfig(
            initial_capital=10_000.0,
            position_fraction=1.0,
            max_bars=EXIT_BARS,
            fee_bps_per_side=5.0 + extra_cost_bps / 2.0,
            slippage_bps_per_side=5.0,
            allow_compounding=False,
        ),
    )
    return trades


def _slice(trades: pd.DataFrame, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> pd.DataFrame:
    if trades.empty:
        return trades.copy()
    times = pd.to_datetime(trades["signal_time"])
    mask = pd.Series(True, index=trades.index)
    if start is not None:
        mask &= times >= start
    if end is not None:
        mask &= times < end
    return trades[mask].copy()


def _summary(trades: pd.DataFrame) -> dict[str, Any]:
    return summarize_motif_trades(trades, initial_capital=10_000.0)


def _short_returns(frame: pd.DataFrame) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1) * 0.9995
    exit_price = pd.to_numeric(frame["close"], errors="coerce").shift(-EXIT_BARS) * 1.0005
    return (entry - exit_price) / entry * 10000.0 - 10.0


def _sample_non_overlap(
    positions: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    selected: list[int] = []
    for candidate in rng.permutation(positions):
        value = int(candidate)
        if all(abs(value - prior) > EXIT_BARS for prior in selected):
            selected.append(value)
            if len(selected) == count:
                return np.sort(np.asarray(selected, dtype=int))
    return np.asarray([], dtype=int)


def matched_random_control(frame: pd.DataFrame, real_trades: pd.DataFrame) -> dict[str, Any]:
    returns = _short_returns(frame)
    regime = eligible_regime(frame)
    event_times = pd.DatetimeIndex(pd.to_datetime(real_trades["signal_time"]))
    real = returns.reindex(event_times).dropna()
    eligible_positions = np.flatnonzero((regime & returns.notna()).to_numpy())
    rng = np.random.default_rng(20260703)
    totals = []
    for _ in range(RANDOM_RUNS):
        sampled = _sample_non_overlap(eligible_positions, len(real), rng)
        if len(sampled) == len(real):
            totals.append(float(returns.iloc[sampled].sum()))
    null = pd.Series(totals, dtype=float)
    real_total = float(real.sum())
    return {
        "status": (
            "PASS"
            if len(null) and real_total > float(null.quantile(0.90))
            else "FAIL"
        ),
        "runs": int(len(null)),
        "real_total_bps": real_total,
        "null_total_bps": {
            "p50": float(null.quantile(0.50)) if len(null) else None,
            "p90": float(null.quantile(0.90)) if len(null) else None,
            "p95": float(null.quantile(0.95)) if len(null) else None,
        },
        "empirical_p_value": (
            float((null.ge(real_total).sum() + 1) / (len(null) + 1))
            if len(null)
            else None
        ),
    }


def shifted_controls(frame: pd.DataFrame, base_signal: pd.Series, real: dict[str, Any]) -> dict[str, Any]:
    rows = {}
    better = []
    for shift in SHIFTS:
        trades = _run(frame, base_signal.shift(shift).fillna(False))
        summary = _summary(trades)
        rows[str(shift)] = summary
        if summary["total_pnl"] >= real["total_pnl"]:
            better.append(str(shift))
    return {
        "status": "PASS" if not better else "FAIL",
        "better_or_equal_shifts": better,
        "rows": rows,
    }


def walk_forward(trades: pd.DataFrame, windows: int = 6) -> dict[str, Any]:
    ordered = trades.sort_values("signal_time")
    chunks = np.array_split(np.arange(len(ordered)), windows)
    rows = []
    for index, chunk in enumerate(chunks, start=1):
        sub = ordered.iloc[chunk]
        summary = _summary(sub)
        rows.append(
            {
                "window": index,
                "start": pd.Timestamp(sub["signal_time"].min()).isoformat(),
                "end": pd.Timestamp(sub["signal_time"].max()).isoformat(),
                **summary,
            }
        )
    positive = sum(row["total_pnl"] > 0.0 for row in rows)
    return {
        "status": "PASS" if positive >= 4 and rows[-1]["total_pnl"] > 0.0 else "FAIL",
        "positive_windows": int(positive),
        "latest_window_positive": bool(rows[-1]["total_pnl"] > 0.0),
        "rows": rows,
    }


def monte_carlo(trades: pd.DataFrame, runs: int = 1000) -> dict[str, Any]:
    values = pd.to_numeric(trades["net_return_bps"], errors="coerce").dropna().to_numpy(dtype=float)
    if len(values) < 30:
        return {"status": "FAIL", "runs": 0}
    rng = np.random.default_rng(20260703)
    totals = []
    max_drawdowns = []
    for _ in range(runs):
        sample = rng.choice(values, size=len(values), replace=True)
        totals.append(float(sample.sum()))
        equity = 1.0 + np.cumsum(sample / 10000.0)
        drawdown = (np.maximum.accumulate(equity) - equity) / np.maximum.accumulate(equity)
        max_drawdowns.append(float(drawdown.max() * 100.0))
    return {
        "status": (
            "PASS"
            if float(np.quantile(totals, 0.05)) > 0.0
            and float(np.quantile(max_drawdowns, 0.95)) <= 30.0
            else "FAIL"
        ),
        "runs": runs,
        "p05_total_bps": float(np.quantile(totals, 0.05)),
        "p95_max_drawdown_pct": float(np.quantile(max_drawdowns, 0.95)),
    }


def build_report() -> dict[str, Any]:
    frame = build_frame()
    signal = candidate_signal(frame)
    trades = _run(frame, signal)
    stress_trades = _run(frame, signal, extra_cost_bps=20.0)
    anti_trades = _run(frame, anti_signal(frame))
    full = _summary(trades)
    train = _summary(_slice(trades, end=TRAIN_END))
    validation = _summary(_slice(trades, start=TRAIN_END))
    stress = _summary(stress_trades)
    anti = _summary(anti_trades)
    years = {
        str(year): _summary(
            _slice(
                trades,
                start=pd.Timestamp(f"{year}-01-01"),
                end=pd.Timestamp(f"{year + 1}-01-01"),
            )
        )
        for year in (2024, 2025, 2026)
    }
    shifts = shifted_controls(frame, signal, full)
    randoms = matched_random_control(frame, trades)
    wf = walk_forward(trades)
    mc = monte_carlo(trades)
    gates = {
        "full_trades_80": full["trades"] >= 80,
        "full_pf_1_20": (full["profit_factor"] or 0.0) >= 1.20,
        "train_positive": train["total_pnl_pct"] > 0.0,
        "train_pf_1_20": (train["profit_factor"] or 0.0) >= 1.20,
        "validation_trades_20": validation["trades"] >= 20,
        "validation_positive": validation["total_pnl_pct"] > 0.0,
        "validation_pf_1_20": (validation["profit_factor"] or 0.0) >= 1.20,
        "every_year_positive": all(row["total_pnl_pct"] > 0.0 for row in years.values()),
        "stress_positive": stress["total_pnl_pct"] > 0.0,
        "mfe_mae_1_20": (full["mfe_mae_ratio"] or 0.0) >= 1.20,
        "shifted_controls": shifts["status"] == "PASS",
        "matched_random": randoms["status"] == "PASS",
        "anti_signal_underperforms": (
            full["total_pnl_pct"] / max(full["trades"], 1)
            > anti["total_pnl_pct"] / max(anti["trades"], 1)
        ),
        "walk_forward": wf["status"] == "PASS",
        "monte_carlo": mc["status"] == "PASS",
    }
    return {
        "schema_version": "consistent_short_candidate_v1",
        "report": "ETH_1H_LARGE_SELL_ACCEPTED_BREAKDOWN_SHORT_CONSISTENCY",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "symbol": SYMBOL,
        "side": SIDE,
        "mechanism": "In an established downtrend, abnormal 50k aggressive selling that closes below the prior 20h low with a weak close is accepted forced-flow continuation.",
        "entry": "closed signal N -> N+1 open",
        "exit": {"type": "fixed_time", "bars": EXIT_BARS},
        "costs": {"fee_bps_per_side": 5.0, "slippage_bps_per_side": 5.0},
        "full": full,
        "train_pre_2026": train,
        "validation_2026": validation,
        "year_stats": years,
        "stress_extra_20bps": stress,
        "anti_signal": anti,
        "shifted_controls": shifts,
        "matched_random_control": randoms,
        "walk_forward": wf,
        "monte_carlo": mc,
        "gates": gates,
        "failed_gates": [name for name, passed in gates.items() if not passed],
        "decision": "CONSISTENT_INDEPENDENT_STRATEGY_RESEARCH_ONLY" if all(gates.values()) else "RESEARCH_MORE_OR_KILL",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--save",
        default="analysis/reports/consistent_short_candidate_report.json",
    )
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} decision={report['decision']} "
        f"trades={report['full']['trades']} pnl={report['full']['total_pnl_pct']:.2f}% "
        f"PF={report['full']['profit_factor']} failed={','.join(report['failed_gates'])}"
    )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
