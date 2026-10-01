# -*- coding: utf-8 -*-
"""Gauntlet for relative-strength/weakness failure motifs.

Research-only. This studies the new mine found by new_mine_edge_search:

- ETH relative_strength_failure_short
- SOL relative_weakness_failure_long

The goal is not to force a strategy. ETH is validated as a recent-regime
candidate. SOL is tested for timing repair; if shifted entries remain superior,
it is not accepted.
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

from analysis.strategy_factory.absorption_portfolio_validation import _monte_carlo, _scenario_stress, _walk_forward  # noqa: E402
from analysis.strategy_factory.event_study_core import EventStudyConfig, event_index, pnl_for_events, summarize_pnl  # noqa: E402
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.motif_backtest import MotifBacktestConfig, run_motif_backtest  # noqa: E402
from analysis.strategy_factory.new_mine_edge_search import build_frames  # noqa: E402


RECENT_DAYS = 180
HOLDOUT_DAYS = 120
RANDOM_RUNS = 250
MIN_RECENT_TRADES = 50
MIN_RECENT_PF = 1.20


@dataclass(frozen=True)
class RelativeSpec:
    symbol: str
    name: str
    side: str
    description: str
    fn: Callable[[pd.DataFrame], pd.Series]


def specs() -> list[RelativeSpec]:
    return [
        RelativeSpec(
            symbol="ETH",
            name="eth_relative_strength_failure_short",
            side="SHORT",
            description="ETH outperforms BTC/SOL basket but fails to hold a strong close.",
            fn=lambda f: (f.relative_z96 > 1.75) & (f.close_location <= 0.45) & (f.taker_buy_ratio < 0.53),
        ),
        RelativeSpec(
            symbol="SOL",
            name="sol_relative_weakness_failure_long",
            side="LONG",
            description="SOL underperforms BTC/ETH basket but fails to hold a weak close.",
            fn=lambda f: (f.relative_z96 < -1.75) & (f.close_location >= 0.55) & (f.taker_buy_ratio > 0.47),
        ),
    ]


def _pnl(frame: pd.DataFrame, signal: pd.Series, side: str, exit_bars: int) -> pd.Series:
    _, trades = run_motif_backtest(
        frame,
        signal,
        default_side=side,
        config=MotifBacktestConfig(
            initial_capital=10_000.0,
            position_fraction=1.0,
            max_bars=exit_bars,
            fee_bps_per_side=5.0,
            slippage_bps_per_side=5.0,
            allow_compounding=False,
        ),
    )
    if trades.empty:
        return pd.Series(dtype=float)
    return pd.Series(
        pd.to_numeric(trades["net_return_bps"], errors="coerce").to_numpy(dtype=float),
        index=pd.to_datetime(trades["signal_time"]),
    ).dropna().sort_index()


def _fixed_net_bps(frame: pd.DataFrame, side: str, exit_bars: int) -> pd.Series:
    entry_raw = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    exit_raw = pd.to_numeric(frame["close"], errors="coerce").shift(-exit_bars)
    if side == "LONG":
        entry = entry_raw * 1.0005
        exit_price = exit_raw * 0.9995
        gross = (exit_price - entry) / entry
    else:
        entry = entry_raw * 0.9995
        exit_price = exit_raw * 1.0005
        gross = (entry - exit_price) / entry
    return gross * 10000.0 - 10.0


def _sample_non_overlapping_positions(
    positions: np.ndarray,
    count: int,
    exit_bars: int,
    rng: np.random.Generator,
) -> np.ndarray:
    selected: list[int] = []
    for candidate in rng.permutation(positions):
        value = int(candidate)
        if all(abs(value - prior) > exit_bars for prior in selected):
            selected.append(value)
            if len(selected) == count:
                return np.sort(np.asarray(selected, dtype=int))
    return np.asarray([], dtype=int)


def _stats(pnl: pd.Series, start: pd.Timestamp | None = None) -> dict[str, Any]:
    sub = pnl if start is None else pnl[pnl.index >= start]
    out = summarize_pnl(sub.to_numpy(dtype=float))
    if sub.empty:
        out.update({"return_pct_noncomp": None, "max_dd_pct_noncomp": None})
        return out
    ret = sub / 10000.0
    equity = 1.0 + ret.cumsum()
    dd = (equity.cummax() - equity) / equity.cummax()
    out["return_pct_noncomp"] = float(ret.sum() * 100.0)
    out["max_dd_pct_noncomp"] = float(dd.max() * 100.0)
    return out


def _controls(frame: pd.DataFrame, signal: pd.Series, side: str, exit_bars: int, recent_start: pd.Timestamp, real_total: float | None) -> dict[str, Any]:
    shifted = {}
    for shift in (-8, -4, -2, -1, 1, 2, 4, 8):
        shifted_signal = signal.shift(shift).fillna(False).astype(bool)
        shifted[str(shift)] = _stats(_pnl(frame, shifted_signal, side, exit_bars), recent_start)
    better_shifted = [
        key
        for key, value in shifted.items()
        if value.get("total_pnl_bps") is not None
        and real_total is not None
        and value["total_pnl_bps"] >= real_total
    ]

    real_n = int((_pnl(frame, signal, side, exit_bars).index >= recent_start).sum())
    fixed_net = _fixed_net_bps(frame, side, exit_bars)
    eligible_mask = (frame.index >= recent_start) & fixed_net.notna()
    eligible_positions = np.flatnonzero(eligible_mask)
    rng = np.random.default_rng(20260527)
    totals = []
    if real_n > 0 and len(eligible_positions) > real_n:
        for _ in range(RANDOM_RUNS):
            sampled = _sample_non_overlapping_positions(
                eligible_positions,
                real_n,
                exit_bars,
                rng,
            )
            totals.append(float(fixed_net.iloc[sampled].sum()) if len(sampled) == real_n else np.nan)
    randoms = pd.Series(totals).dropna()
    p90 = float(randoms.quantile(0.90)) if len(randoms) else None
    p95 = float(randoms.quantile(0.95)) if len(randoms) else None
    return {
        "status": "PASS" if not better_shifted and p90 is not None and real_total is not None and real_total > p90 else "FAIL",
        "better_shifted": better_shifted,
        "random_total_p90_bps": p90,
        "random_total_p95_bps": p95,
        "shifted": shifted,
    }


def _monthly(pnl: pd.Series, start: pd.Timestamp) -> dict[str, Any]:
    sub = pnl[pnl.index >= start]
    if sub.empty:
        return {}
    return {str(period): _stats(group) for period, group in sub.groupby(sub.index.to_period("M"))}


def _evaluate_variant(
    frame: pd.DataFrame,
    spec: RelativeSpec,
    delay: int,
    exit_bars: int,
    *,
    expensive_checks: bool = False,
) -> dict[str, Any]:
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = frame.index.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    signal = spec.fn(frame).shift(delay).fillna(False).astype(bool)
    pnl = _pnl(frame, signal, spec.side, exit_bars)
    recent = _stats(pnl, recent_start)
    holdout = _stats(pnl, holdout_start)
    full = _stats(pnl)
    row = {
        "symbol": spec.symbol,
        "name": spec.name,
        "side": spec.side,
        "delay_bars": delay,
        "exit_bars": exit_bars,
        "description": spec.description,
        "full": full,
        "recent_180d": recent,
        "recent_120d": holdout,
        "monthly_recent": _monthly(pnl, recent_start),
    }
    if expensive_checks:
        row["controls"] = _controls(frame, signal, spec.side, exit_bars, recent_start, recent.get("total_pnl_bps"))
        row["walk_forward_recent"] = _walk_forward(pnl[pnl.index >= recent_start])
        row["monte_carlo_recent"] = _monte_carlo(pnl[pnl.index >= recent_start], runs=300)
        row["scenario_stress_recent"] = _scenario_stress(pnl[pnl.index >= recent_start])
    return row


def _classify(row: dict[str, Any]) -> tuple[str, list[str]]:
    failed: list[str] = []
    recent = row["recent_180d"]
    holdout = row["recent_120d"]
    if (recent.get("trades") or 0) < MIN_RECENT_TRADES:
        failed.append("recent_trades")
    if recent.get("profit_factor") is None or recent["profit_factor"] < MIN_RECENT_PF:
        failed.append("recent_pf")
    if recent.get("total_pnl_bps") is None or recent["total_pnl_bps"] <= 0:
        failed.append("recent_pnl")
    if holdout.get("total_pnl_bps") is None or holdout["total_pnl_bps"] <= 0:
        failed.append("holdout_pnl")
    if row.get("controls", {}).get("status") != "PASS":
        failed.append("controls")
    if row.get("walk_forward_recent", {}).get("status") != "PASS":
        failed.append("walk_forward")
    if row.get("monte_carlo_recent", {}).get("status") != "PASS":
        failed.append("monte_carlo")
    if row.get("scenario_stress_recent", {}).get("status") != "PASS":
        failed.append("scenario_stress")
    if not failed:
        return "RECENT_GAUNTLET_PASS_RESEARCH_ONLY", []
    if row.get("controls", {}).get("better_shifted"):
        return ("TIMING_REPAIR_NEEDED", failed) if row["recent_180d"].get("total_pnl_bps", 0) > 0 else ("KILL", failed)
    if row["recent_180d"].get("total_pnl_bps", 0) > 0:
        return "RESEARCH_MORE", failed
    return "KILL", failed


def _score(row: dict[str, Any]) -> float:
    recent = row["recent_180d"]
    holdout = row["recent_120d"]
    ret = recent.get("return_pct_noncomp") or -999.0
    pf = recent.get("profit_factor") or 0.0
    holdout_ret = holdout.get("return_pct_noncomp") or -999.0
    dd = recent.get("max_dd_pct_noncomp") or 0.0
    controls_bonus = 0.0
    if "controls" in row:
        controls_bonus = 250.0 if row["controls"]["status"] == "PASS" else -500.0
    return float(ret * 100.0 + holdout_ret * 25.0 + 25.0 * (pf - 1.0) - 8.0 * dd + controls_bonus)


def evaluate_spec(frame: pd.DataFrame, spec: RelativeSpec) -> dict[str, Any]:
    rows = []
    for delay in (0, 1, 2, 3, 4, 6, 8):
        for exit_bars in (8, 12, 16, 20, 24, 32):
            row = _evaluate_variant(frame, spec, delay, exit_bars, expensive_checks=False)
            row["score"] = _score(row)
            rows.append(row)
    fast_ranked = sorted(rows, key=lambda item: item["score"], reverse=True)
    checked = []
    for candidate in fast_ranked[:10]:
        row = _evaluate_variant(
            frame,
            spec,
            int(candidate["delay_bars"]),
            int(candidate["exit_bars"]),
            expensive_checks=True,
        )
        decision, failed = _classify(row)
        row["decision"] = decision
        row["failed"] = failed
        row["score"] = _score(row)
        checked.append(row)
    ranked = sorted(checked, key=lambda item: item["score"], reverse=True)
    accepted = [row for row in ranked if row["decision"] == "RECENT_GAUNTLET_PASS_RESEARCH_ONLY"]
    return {
        "symbol": spec.symbol,
        "name": spec.name,
        "description": spec.description,
        "best_decision": accepted[0]["decision"] if accepted else ranked[0]["decision"],
        "best": accepted[0] if accepted else ranked[0],
        "top_10": ranked[:10],
    }


def build_report() -> dict[str, Any]:
    frames = build_frames()
    results = [evaluate_spec(frames[spec.symbol], spec) for spec in specs()]
    return {
        "schema_version": "relative_failure_gauntlet_v1",
        "report": "SOL_ETH_1H_RELATIVE_FAILURE_GAUNTLET",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "recent_days": RECENT_DAYS,
        "holdout_days": HOLDOUT_DAYS,
        "results": results,
        "summary": {
            item["name"]: {
                "decision": item["best_decision"],
                "delay": item["best"]["delay_bars"],
                "exit": item["best"]["exit_bars"],
                "recent_return_pct": item["best"]["recent_180d"]["return_pct_noncomp"],
                "recent_pf": item["best"]["recent_180d"]["profit_factor"],
                "recent_trades": item["best"]["recent_180d"]["trades"],
                "holdout_return_pct": item["best"]["recent_120d"]["return_pct_noncomp"],
                "controls": item["best"]["controls"]["status"],
                "failed": item["best"]["failed"],
            }
            for item in results
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/relative_failure_gauntlet_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | recent_days={RECENT_DAYS}")
    for name, row in report["summary"].items():
        print(
            f"{name}: {row['decision']} delay={row['delay']} exit={row['exit']} "
            f"trades={row['recent_trades']} ret={row['recent_return_pct']:.2f}% "
            f"PF={row['recent_pf']} holdout={row['holdout_return_pct']:.2f}% "
            f"controls={row['controls']} failed={','.join(row['failed'])}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
