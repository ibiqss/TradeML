# -*- coding: utf-8 -*-
"""Timing repair study for relative failure motifs.

Research-only. Attempts to repair:

- SOL relative weakness failure LONG: current trigger is late, so define causal
  precursor variants that can fire before the existing event without lookahead.
- ETH relative strength failure SHORT: current trigger is early, so define later
  confirmation variants after the base event.

No live configs, approved strategies, or strategy candidates are written.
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
from analysis.strategy_factory.new_mine_edge_search import build_frames  # noqa: E402


RECENT_DAYS = 180
HOLDOUT_DAYS = 120
RANDOM_RUNS = 300


@dataclass(frozen=True)
class RepairVariant:
    symbol: str
    name: str
    side: str
    exit_bars: int
    description: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _prep(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["ema21"] = _ema(out["close"], 21)
    out["ema55"] = _ema(out["close"], 55)
    out["rel_z_slope_3"] = out["relative_z96"] - out["relative_z96"].shift(3)
    out["ret4"] = np.log(out["close"]).diff(4)
    out["range_expansion"] = out["range"] / out["range"].rolling(20, min_periods=5).mean()
    out["lower_high_4"] = out["high"] < out["high"].rolling(4, min_periods=4).max().shift(1)
    out["higher_low_4"] = out["low"] > out["low"].rolling(4, min_periods=4).min().shift(1)
    return out


def _sol_base(frame: pd.DataFrame) -> pd.Series:
    return (frame.relative_z96 < -1.75) & (frame.close_location >= 0.55) & (frame.taker_buy_ratio > 0.47)


def _eth_base(frame: pd.DataFrame) -> pd.Series:
    return (frame.relative_z96 > 1.75) & (frame.close_location <= 0.45) & (frame.taker_buy_ratio < 0.53)


def variants() -> list[RepairVariant]:
    return [
        RepairVariant(
            "SOL",
            "sol_precursor_relweak_recovery_close_16h",
            "LONG",
            16,
            "SOL is already relatively weak, but close location and flow start recovering before the old event.",
            lambda f: (f.relative_z96 < -1.55)
            & (f.close_location >= 0.45)
            & (f.taker_buy_ratio > 0.46)
            & (f.delta_ratio > -0.08)
            & (f.rel_z_slope_3 > -0.35),
        ),
        RepairVariant(
            "SOL",
            "sol_precursor_relweak_higher_low_16h",
            "LONG",
            16,
            "SOL underperforms but forms a local higher low with neutralizing sell flow.",
            lambda f: (f.relative_z96 < -1.50)
            & f.higher_low_4
            & (f.close_location >= 0.40)
            & (f.taker_buy_ratio > 0.45)
            & (f.delta_ratio > -0.10),
        ),
        RepairVariant(
            "SOL",
            "sol_precursor_relweak_ema21_reclaim_16h",
            "LONG",
            16,
            "SOL underperforms and reclaims EMA21 before the old relative-weakness failure event.",
            lambda f: (f.relative_z96 < -1.45)
            & (f.close > f.ema21)
            & (f.close.shift(1) <= f.ema21.shift(1))
            & (f.close_location >= 0.45)
            & (f.taker_buy_ratio > 0.45),
        ),
        RepairVariant(
            "SOL",
            "sol_precursor_relweak_recovery_close_20h",
            "LONG",
            20,
            "Same as recovery close precursor, longer harvest window.",
            lambda f: (f.relative_z96 < -1.55)
            & (f.close_location >= 0.45)
            & (f.taker_buy_ratio > 0.46)
            & (f.delta_ratio > -0.08)
            & (f.rel_z_slope_3 > -0.35),
        ),
        RepairVariant(
            "ETH",
            "eth_late_confirm_base_plus_4h_24h",
            "SHORT",
            24,
            "ETH base relative-strength failure, wait 4h and require weak close confirmation.",
            lambda f: _eth_base(f).shift(4).fillna(False)
            & (f.relative_z96 > 1.25)
            & (f.close_location <= 0.50)
            & (f.taker_buy_ratio < 0.53)
            & (f.ret4 <= 0.02),
        ),
        RepairVariant(
            "ETH",
            "eth_late_confirm_base_plus_8h_24h",
            "SHORT",
            24,
            "ETH base relative-strength failure, wait 8h and require exhaustion not renewed strength.",
            lambda f: _eth_base(f).shift(8).fillna(False)
            & (f.relative_z96 > 1.00)
            & (f.close_location <= 0.55)
            & (f.taker_buy_ratio < 0.54)
            & (f.ret4 <= 0.025),
        ),
        RepairVariant(
            "ETH",
            "eth_late_confirm_lower_high_24h",
            "SHORT",
            24,
            "ETH relative-strength failure followed by a lower-high structure.",
            lambda f: _eth_base(f).shift(4).fillna(False)
            & f.lower_high_4
            & (f.close_location <= 0.55)
            & (f.relative_z96 > 1.00),
        ),
        RepairVariant(
            "ETH",
            "eth_late_confirm_base_plus_8h_32h",
            "SHORT",
            32,
            "ETH later confirmation with longer decay harvest window.",
            lambda f: _eth_base(f).shift(8).fillna(False)
            & (f.relative_z96 > 1.00)
            & (f.close_location <= 0.55)
            & (f.taker_buy_ratio < 0.54)
            & (f.ret4 <= 0.025),
        ),
    ]


def _pnl(frame: pd.DataFrame, signal: pd.Series, side: str, exit_bars: int) -> pd.Series:
    cfg = EventStudyConfig(horizon=exit_bars, side=side, cost_model="dynamic", random_runs=RANDOM_RUNS)
    events = event_index(frame, signal, cfg.horizon)
    vals = pnl_for_events(frame, events, cfg)
    return pd.Series(vals, index=events[: len(vals)]).sort_index()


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
    eligible = frame.index[(frame.index >= recent_start) & (frame.index < frame.index.max() - pd.Timedelta(hours=exit_bars + 1))]
    rng = np.random.default_rng(20260527)
    totals = []
    if real_n > 0 and len(eligible) > real_n:
        cfg = EventStudyConfig(horizon=exit_bars, side=side, cost_model="dynamic")
        for _ in range(RANDOM_RUNS):
            sampled = pd.Index(rng.choice(eligible.to_numpy(), size=real_n, replace=False)).sort_values()
            vals = pnl_for_events(frame, sampled, cfg)
            totals.append(float(np.sum(vals)) if len(vals) else np.nan)
    randoms = pd.Series(totals).dropna()
    p90 = float(randoms.quantile(0.90)) if len(randoms) else None
    return {
        "status": "PASS" if not better_shifted and p90 is not None and real_total is not None and real_total > p90 else "FAIL",
        "better_shifted": better_shifted,
        "random_total_p90_bps": p90,
        "shifted": shifted,
    }


def _monthly(pnl: pd.Series, start: pd.Timestamp) -> dict[str, Any]:
    sub = pnl[pnl.index >= start]
    if sub.empty:
        return {}
    return {str(period): _stats(group) for period, group in sub.groupby(sub.index.to_period("M"))}


def _classify(row: dict[str, Any]) -> tuple[str, list[str]]:
    failed: list[str] = []
    recent = row["recent_180d"]
    holdout = row["recent_120d"]
    if (recent.get("trades") or 0) < 30:
        failed.append("recent_trades")
    if recent.get("profit_factor") is None or recent["profit_factor"] < 1.20:
        failed.append("recent_pf")
    if recent.get("total_pnl_bps") is None or recent["total_pnl_bps"] <= 0:
        failed.append("recent_pnl")
    if holdout.get("total_pnl_bps") is None or holdout["total_pnl_bps"] <= 0:
        failed.append("holdout_pnl")
    if row["controls"]["status"] != "PASS":
        failed.append("controls")
    if row["walk_forward_recent"]["status"] != "PASS":
        failed.append("walk_forward")
    if row["monte_carlo_recent"]["status"] != "PASS":
        failed.append("monte_carlo")
    if row["scenario_stress_recent"]["status"] != "PASS":
        failed.append("scenario_stress")
    return ("TIMING_REPAIRED_RESEARCH_ONLY", []) if not failed else ("RESEARCH_MORE", failed)


def evaluate_variant(frames: dict[str, pd.DataFrame], variant: RepairVariant) -> dict[str, Any]:
    frame = _prep(frames[variant.symbol])
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = frame.index.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    signal = variant.fn(frame).fillna(False).astype(bool)
    pnl = _pnl(frame, signal, variant.side, variant.exit_bars)
    recent = _stats(pnl, recent_start)
    row = {
        "symbol": variant.symbol,
        "name": variant.name,
        "side": variant.side,
        "exit_bars": variant.exit_bars,
        "description": variant.description,
        "full": _stats(pnl),
        "recent_180d": recent,
        "recent_120d": _stats(pnl, holdout_start),
        "monthly_recent": _monthly(pnl, recent_start),
        "controls": _controls(frame, signal, variant.side, variant.exit_bars, recent_start, recent.get("total_pnl_bps")),
        "walk_forward_recent": _walk_forward(pnl[pnl.index >= recent_start]),
        "monte_carlo_recent": _monte_carlo(pnl[pnl.index >= recent_start], runs=300),
        "scenario_stress_recent": _scenario_stress(pnl[pnl.index >= recent_start]),
    }
    decision, failed = _classify(row)
    row["decision"] = decision
    row["failed"] = failed
    return row


def build_report() -> dict[str, Any]:
    frames = build_frames()
    rows = [evaluate_variant(frames, variant) for variant in variants()]
    ranked = sorted(
        rows,
        key=lambda row: (
            row["decision"] == "TIMING_REPAIRED_RESEARCH_ONLY",
            row["recent_180d"].get("total_pnl_bps") or -10**12,
        ),
        reverse=True,
    )
    return {
        "schema_version": "relative_failure_timing_repair_v1",
        "report": "SOL_ETH_RELATIVE_FAILURE_TIMING_REPAIR",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "recent_days": RECENT_DAYS,
        "holdout_days": HOLDOUT_DAYS,
        "results": ranked,
        "summary": [
            {
                "name": row["name"],
                "decision": row["decision"],
                "symbol": row["symbol"],
                "side": row["side"],
                "exit": row["exit_bars"],
                "recent_trades": row["recent_180d"]["trades"],
                "recent_return_pct": row["recent_180d"]["return_pct_noncomp"],
                "recent_pf": row["recent_180d"]["profit_factor"],
                "holdout_return_pct": row["recent_120d"]["return_pct_noncomp"],
                "controls": row["controls"]["status"],
                "failed": row["failed"],
            }
            for row in ranked
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/relative_failure_timing_repair_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | rows={len(report['results'])}")
    for row in report["summary"][:8]:
        print(
            f"{row['name']}: {row['decision']} trades={row['recent_trades']} "
            f"ret={row['recent_return_pct']} PF={row['recent_pf']} "
            f"holdout={row['holdout_return_pct']} controls={row['controls']} "
            f"failed={','.join(row['failed'])}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
