# -*- coding: utf-8 -*-
"""New-mine edge search for SOL/BTC/ETH 1h.

This deliberately avoids the validated sell-absorption/reclaim family. The
tested mechanisms are new mines:

- perp premium dislocation
- cross-asset large-flow divergence
- relative strength failure
- session-transition reversal

Research-only. No blueprint, live config, approved strategy, or strategy
candidate is produced.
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
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    event_index,
    pnl_for_events,
    summarize_pnl,
)
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
EXIT_GRID = (4, 8, 12, 16, 24)
DELAY_GRID = (0, 1, 2, 4)
RECENT_DAYS = 180
HOLDOUT_DAYS = 120
RANDOM_RUNS = 150


@dataclass(frozen=True)
class Mine:
    name: str
    side: str
    mechanism: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _load(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _join_premium(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    path = Path("data/futures_context") / f"{symbol}USDT_premium_index_1h.parquet"
    out = frame.copy()
    if not path.exists():
        out["premium_bps"] = np.nan
        out["premium_z96"] = np.nan
        out["premium_delta4"] = np.nan
        return out
    prem = _load(path)
    out = out.join(prem[["premium_index_close"]], how="left")
    out["premium_bps"] = out["premium_index_close"] * 10000.0
    mean = out["premium_bps"].rolling(96, min_periods=48).mean()
    std = out["premium_bps"].rolling(96, min_periods=48).std().replace(0.0, np.nan)
    out["premium_z96"] = ((out["premium_bps"] - mean) / std).replace([np.inf, -np.inf], np.nan)
    out["premium_delta4"] = out["premium_bps"].diff(4)
    return out


def build_frames() -> dict[str, pd.DataFrame]:
    frames = {symbol: _join_premium(build_asset_frame(symbol), symbol) for symbol in SYMBOLS}
    common = frames[SYMBOLS[0]].index
    for frame in frames.values():
        common = common.intersection(frame.index)
    for symbol in SYMBOLS:
        frame = frames[symbol].reindex(common).copy()
        frame["ret1"] = np.log(frame["close"]).diff()
        frame["ret4"] = np.log(frame["close"]).diff(4)
        frame["ret16"] = np.log(frame["close"]).diff(16)
        frame["range_expansion"] = _safe_div(frame["range"], frame["range"].rolling(20, min_periods=5).mean())
        frame["rvol20"] = _safe_div(frame["volume"], frame["volume"].rolling(20, min_periods=5).mean())
        frame["hour"] = frame.index.hour
        frame["session_transition"] = frame["hour"].isin([0, 8, 16])
        frame["prior_session_ret"] = frame["ret1"].rolling(8, min_periods=8).sum().shift(1)
        frames[symbol] = frame

    for symbol in SYMBOLS:
        others = [item for item in SYMBOLS if item != symbol]
        frame = frames[symbol]
        frame["basket_ret4"] = sum(frames[item]["ret4"] for item in others) / len(others)
        frame["basket_ret16"] = sum(frames[item]["ret16"] for item in others) / len(others)
        frame["basket_large_delta_50k"] = sum(frames[item]["large_delta_ratio_50k"] for item in others) / len(others)
        frame["basket_premium_z96"] = sum(frames[item]["premium_z96"] for item in others) / len(others)
        frame["relative_ret16"] = frame["ret16"] - frame["basket_ret16"]
        rel_mean = frame["relative_ret16"].rolling(96, min_periods=48).mean()
        rel_std = frame["relative_ret16"].rolling(96, min_periods=48).std().replace(0.0, np.nan)
        frame["relative_z96"] = ((frame["relative_ret16"] - rel_mean) / rel_std).replace([np.inf, -np.inf], np.nan)
        frames[symbol] = frame
    return frames


def mines() -> list[Mine]:
    return [
        Mine(
            "premium_dislocation_fade_long",
            "LONG",
            "Perp trades at an extreme discount while spot/flow no longer confirms panic; discount can normalize.",
            lambda f: (f.premium_z96 < -2.0) & (f.premium_delta4 > 0) & (f.close_location >= 0.55) & (f.delta_ratio > -0.05),
        ),
        Mine(
            "premium_dislocation_fade_short",
            "SHORT",
            "Perp trades at an extreme premium while spot/flow no longer confirms chase; premium can normalize.",
            lambda f: (f.premium_z96 > 2.0) & (f.premium_delta4 < 0) & (f.close_location <= 0.45) & (f.delta_ratio < 0.05),
        ),
        Mine(
            "cross_asset_flow_divergence_long",
            "LONG",
            "Other majors are hit by large sell flow, but this asset refuses downside acceptance and can catch bid.",
            lambda f: (f.basket_large_delta_50k < -0.025) & (f.large_delta_ratio_50k > -0.005) & (f.close_location >= 0.60) & (f.relative_z96 < -0.50),
        ),
        Mine(
            "cross_asset_flow_divergence_short",
            "SHORT",
            "Other majors are lifted by large buy flow, but this asset refuses upside acceptance and can roll over.",
            lambda f: (f.basket_large_delta_50k > 0.025) & (f.large_delta_ratio_50k < 0.005) & (f.close_location <= 0.40) & (f.relative_z96 > 0.50),
        ),
        Mine(
            "relative_strength_failure_short",
            "SHORT",
            "Asset strongly outperforms the basket but fails to hold a strong close, suggesting local exhaustion.",
            lambda f: (f.relative_z96 > 1.75) & (f.close_location <= 0.45) & (f.taker_buy_ratio < 0.53),
        ),
        Mine(
            "relative_weakness_failure_long",
            "LONG",
            "Asset strongly underperforms the basket but fails to hold a weak close, suggesting local seller exhaustion.",
            lambda f: (f.relative_z96 < -1.75) & (f.close_location >= 0.55) & (f.taker_buy_ratio > 0.47),
        ),
        Mine(
            "session_transition_reversal_long",
            "LONG",
            "A prior-session selloff hits the session boundary but the first transition bar closes strong.",
            lambda f: (f.session_transition) & (f.prior_session_ret < -0.025) & (f.close_location >= 0.65) & (f.delta_ratio > -0.05),
        ),
        Mine(
            "session_transition_reversal_short",
            "SHORT",
            "A prior-session rally hits the session boundary but the first transition bar closes weak.",
            lambda f: (f.session_transition) & (f.prior_session_ret > 0.025) & (f.close_location <= 0.35) & (f.delta_ratio < 0.05),
        ),
    ]


def _pnl(frame: pd.DataFrame, signal: pd.Series, side: str, exit_bars: int) -> pd.Series:
    cfg = EventStudyConfig(horizon=exit_bars, side=side, cost_model="dynamic", random_runs=RANDOM_RUNS)
    events = event_index(frame, signal, cfg.horizon)
    vals = pnl_for_events(frame, events, cfg)
    return pd.Series(vals, index=events[: len(vals)]).sort_index()


def _stats(pnl: pd.Series, start: pd.Timestamp) -> dict[str, Any]:
    sub = pnl[pnl.index >= start]
    out = summarize_pnl(sub.to_numpy(dtype=float))
    if sub.empty:
        out.update({"return_pct_noncomp": None, "max_dd_pct_noncomp": None, "events_per_30d": 0.0})
        return out
    ret = sub / 10000.0
    equity = 1.0 + ret.cumsum()
    dd = (equity.cummax() - equity) / equity.cummax()
    out["return_pct_noncomp"] = float(ret.sum() * 100.0)
    out["max_dd_pct_noncomp"] = float(dd.max() * 100.0)
    out["events_per_30d"] = float(len(sub) / max(1.0, (pnl.index.max() - start) / pd.Timedelta(days=30))) if len(pnl) else 0.0
    return out


def _score(row: dict[str, Any]) -> float:
    recent = row["recent_180d"]
    holdout = row["recent_120d"]
    trades = recent.get("trades") or 0
    pf = recent.get("profit_factor") or 0.0
    ret = recent.get("return_pct_noncomp") or -999.0
    holdout_ret = holdout.get("return_pct_noncomp") or -999.0
    dd = recent.get("max_dd_pct_noncomp") or 0.0
    if trades < 12 or pf < 1.18 or ret <= 0 or holdout_ret <= 0:
        return -10**9
    return float(ret * 100.0 + 25.0 * (pf - 1.0) + 20.0 * holdout_ret - 8.0 * dd)


def _controls(frame: pd.DataFrame, mine: Mine, delay: int, exit_bars: int, recent_start: pd.Timestamp, real_total: float | None) -> dict[str, Any]:
    signal = mine.fn(frame).shift(delay).fillna(False).astype(bool)
    shifted = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        shifted_signal = signal.shift(shift).fillna(False).astype(bool)
        shifted[str(shift)] = _stats(_pnl(frame, shifted_signal, mine.side, exit_bars), recent_start)
    better = [
        key for key, value in shifted.items()
        if value.get("total_pnl_bps") is not None
        and real_total is not None
        and value["total_pnl_bps"] >= real_total
    ]

    eligible = frame.index[(frame.index >= recent_start) & (frame.index < frame.index.max() - pd.Timedelta(hours=exit_bars + 1))]
    real_n = int((_pnl(frame, signal, mine.side, exit_bars).index >= recent_start).sum())
    rng = np.random.default_rng(20260527)
    totals = []
    if real_n > 0 and len(eligible) > real_n:
        cfg = EventStudyConfig(horizon=exit_bars, side=mine.side, cost_model="dynamic")
        for _ in range(RANDOM_RUNS):
            sampled = pd.Index(rng.choice(eligible.to_numpy(), size=real_n, replace=False)).sort_values()
            vals = pnl_for_events(frame, sampled, cfg)
            totals.append(float(np.sum(vals)) if len(vals) else np.nan)
    randoms = pd.Series(totals).dropna()
    p90 = float(randoms.quantile(0.90)) if len(randoms) else None
    return {
        "status": "PASS" if not better and p90 is not None and real_total is not None and real_total > p90 else "FAIL",
        "better_shifted": better,
        "random_total_p90_bps": p90,
        "shifted": shifted,
    }


def evaluate_symbol(
    symbol: str,
    frame: pd.DataFrame,
    top_n: int = 10,
    sides: tuple[str, ...] = ("LONG", "SHORT"),
) -> dict[str, Any]:
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = frame.index.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    rows = []
    allowed_sides = {str(side).upper() for side in sides}
    for mine in mines():
        if mine.side not in allowed_sides:
            continue
        base = mine.fn(frame)
        for delay in DELAY_GRID:
            signal = base.shift(delay).fillna(False).astype(bool)
            for exit_bars in EXIT_GRID:
                pnl = _pnl(frame, signal, mine.side, exit_bars)
                if pnl.empty:
                    continue
                row = {
                    "symbol": symbol,
                    "mine": mine.name,
                    "side": mine.side,
                    "mechanism": mine.mechanism,
                    "delay_bars": delay,
                    "exit_bars": exit_bars,
                    "full": _stats(pnl, pnl.index.min()),
                    "recent_180d": _stats(pnl, recent_start),
                    "recent_120d": _stats(pnl, holdout_start),
                }
                row["score"] = _score(row)
                rows.append(row)
    ranked = sorted(rows, key=lambda row: row["score"], reverse=True)
    controlled = []
    for row in ranked[:top_n]:
        mine = next(item for item in mines() if item.name == row["mine"])
        row = dict(row)
        row["controls"] = _controls(frame, mine, int(row["delay_bars"]), int(row["exit_bars"]), recent_start, row["recent_180d"].get("total_pnl_bps"))
        row["decision"] = "NEW_MINE_RECENT_EDGE" if row["score"] > -10**8 and row["controls"]["status"] == "PASS" else "RESEARCH_MORE"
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
        "top_candidates": controlled,
    }


def build_report(sides: tuple[str, ...] = ("LONG", "SHORT")) -> dict[str, Any]:
    frames = build_frames()
    results = [evaluate_symbol(symbol, frames[symbol], sides=sides) for symbol in SYMBOLS]
    return {
        "schema_version": "new_mine_edge_search_v1",
        "report": "SOL_BTC_ETH_1H_NEW_MINE_EDGE_SEARCH",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "sides": [str(side).upper() for side in sides],
        "recent_days": RECENT_DAYS,
        "holdout_days": HOLDOUT_DAYS,
        "mines": [mine.name for mine in mines()],
        "symbols": results,
        "summary": {
            result["symbol"]: [
                {
                    "mine": row["mine"],
                    "decision": row["decision"],
                    "side": row["side"],
                    "delay": row["delay_bars"],
                    "exit": row["exit_bars"],
                    "recent_trades": row["recent_180d"]["trades"],
                    "recent_return_pct": row["recent_180d"]["return_pct_noncomp"],
                    "recent_pf": row["recent_180d"]["profit_factor"],
                    "holdout_return_pct": row["recent_120d"]["return_pct_noncomp"],
                    "controls": row["controls"]["status"],
                }
                for row in result["top_candidates"][:5]
            ]
            for result in results
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sides", nargs="+", choices=["LONG", "SHORT"], default=["LONG", "SHORT"])
    parser.add_argument("--save", default="analysis/reports/new_mine_edge_search_report.json")
    args = parser.parse_args()
    report = build_report(tuple(args.sides))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | recent_days={RECENT_DAYS}")
    for symbol, rows in report["summary"].items():
        print(symbol)
        for row in rows[:3]:
            recent_return = row["recent_return_pct"]
            holdout_return = row["holdout_return_pct"]
            recent_text = f"{recent_return:.2f}%" if recent_return is not None else "NA"
            holdout_text = f"{holdout_return:.2f}%" if holdout_return is not None else "NA"
            print(
                f"  {row['mine']} {row['side']} delay={row['delay']} exit={row['exit']} "
                f"{row['decision']} trades={row['recent_trades']} ret={recent_text} "
                f"PF={row['recent_pf']} holdout={holdout_text} controls={row['controls']}"
            )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
