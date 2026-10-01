# -*- coding: utf-8 -*-
"""Research-only high-volatility LONG pullback limit execution lab.

This is the shift-informed arm of the high-vol LONG research.  A 1H zone is
known only at ``t + 1h``; at that point a buy limit is placed using the prior
closed 15M EMA20 minus 0.20 ATR.  It rests for four hours and uses fixed ATR
stop/target accounting.  Nothing here promotes a strategy to live trading.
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

from analysis.strategy_factory.absorption_portfolio_validation import (  # noqa: E402
    _monte_carlo,
    _scenario_stress,
    _walk_forward,
)
from analysis.strategy_factory.event_study_core import dynamic_cost_bps, summarize_pnl  # noqa: E402
from analysis.strategy_factory.high_vol_continuation_short_lab import _features  # noqa: E402
from analysis.strategy_factory.high_vol_limit_continuation_lab import _execution_frame  # noqa: E402
from analysis.strategy_factory.sideways_absorption_long_short_lab import SYMBOLS  # noqa: E402


LOOKBACK_DAYS = 270
HORIZON_BARS = 32
ORDER_WINDOW_BARS = 16
LIMIT_BUFFER_ATR = 0.20
STOP_ATR = 1.50
TARGET_ATR = 2.50
COOLDOWN_BARS = 32
VALID_OFFSETS = (0, 1, 4, 8, 16)
RANDOM_RUNS = 100


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        item = float(value)
        return item if np.isfinite(item) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _zone_masks(hourly: pd.DataFrame, btc: pd.DataFrame) -> dict[str, pd.Series]:
    local = (
        hourly["atr_rank_240"].between(0.65, 0.94, inclusive="left")
        & ((hourly["efficiency96"] >= 0.20) | (hourly["close"].pct_change(96).abs() >= 0.08))
        & (hourly["ema55"] > hourly["ema200"])
        & (hourly["close"] > hourly["ema55"])
        & (hourly["range_expansion20"] <= 2.0)
        & (hourly["close_location"] >= 0.35)
    )
    btc_context = (
        (btc["ema55"] > btc["ema200"])
        & (btc["close"] > btc["ema55"])
        & (btc["close"].pct_change(96) > 0.05)
    ).reindex(hourly.index).fillna(False)
    trend = (local & btc_context).fillna(False)
    position20 = (hourly["close"] - hourly["low20_prev"]) / (
        hourly["high20_prev"] - hourly["low20_prev"]
    ).replace(0.0, np.nan)
    held_support = hourly["close"] > hourly["low20_prev"]
    near_high = (
        (hourly["close"] < hourly["high20_prev"])
        & (((hourly["high20_prev"] - hourly["close"]) / hourly["close"]) <= 0.01)
    )
    return {
        "trend_upper_mid_pullback_long": (trend & held_support & position20.between(0.55, 0.85)).fillna(False),
        "trend_mid_pullback_long": (trend & held_support & position20.between(0.25, 0.75)).fillna(False),
        "state_near_high_long": (
            (hourly["atr_rank_240"] >= 0.70)
            & (hourly["atr_rank_240"] < 0.95)
            & (hourly["ema55"] > hourly["ema200"])
            & (hourly["close"] > hourly["ema55"])
            & near_high
            & (hourly["close_location"] >= 0.45)
            & (hourly["range_expansion20"] <= 2.0)
            & btc_context
        ).fillna(False),
    }


def _trade_table(hourly: pd.DataFrame, frame: pd.DataFrame, zone: pd.Series, offset_bars: int = 0) -> pd.DataFrame:
    costs = dynamic_cost_bps(frame, HORIZON_BARS)
    previous_ema = frame["ema20"].shift(1)
    previous_atr = frame["atr16"].shift(1)
    rows: list[dict[str, Any]] = []
    last_cooldown = -10**9
    source_index = hourly.index[zone.reindex(hourly.index).fillna(False).to_numpy()]
    for signal_time in source_index:
        actionable = signal_time + pd.Timedelta(hours=1) + pd.Timedelta(minutes=15 * offset_bars)
        start_pos = frame.index.searchsorted(actionable, side="left")
        if start_pos >= len(frame) or start_pos <= last_cooldown:
            continue
        atr = float(previous_atr.iloc[start_pos])
        level = float(previous_ema.iloc[start_pos]) - LIMIT_BUFFER_ATR * atr
        if not np.isfinite(level + atr) or atr <= 0:
            continue
        fill_pos = None
        for position in range(start_pos, min(start_pos + ORDER_WINDOW_BARS, len(frame))):
            if float(frame["low"].iloc[position]) <= level:
                fill_pos = position
                break
        if fill_pos is None or fill_pos + HORIZON_BARS >= len(frame):
            continue
        stop = level - STOP_ATR * atr
        target = level + TARGET_ATR * atr
        exit_pos = fill_pos + HORIZON_BARS
        reason = "TIME"
        for position in range(fill_pos + 1, min(fill_pos + HORIZON_BARS + 1, len(frame))):
            if float(frame["low"].iloc[position]) <= stop:
                exit_pos = position
                reason = "STOP"
                break
            if float(frame["high"].iloc[position]) >= target:
                exit_pos = position
                reason = "TARGET"
                break
        pnl_bps = (
            (float(frame["close"].iloc[exit_pos]) - level) / level * 10000.0
            - float(costs.iloc[fill_pos])
        )
        rows.append(
            {
                "time": frame.index[fill_pos],
                "source_time": signal_time,
                "entry_time": frame.index[fill_pos],
                "exit_time": frame.index[exit_pos],
                "entry_price": level,
                "pnl_bps": pnl_bps,
                "exit_reason": reason,
                "offset_bars": offset_bars,
            }
        )
        last_cooldown = fill_pos + COOLDOWN_BARS
    return pd.DataFrame(rows)


def _pool(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = [table for table in tables.values() if not table.empty]
    return pd.concat(rows, ignore_index=True).sort_values("time") if rows else pd.DataFrame(columns=["time", "pnl_bps"])


def _periods(pnl: pd.Series) -> dict[str, Any]:
    if pnl.empty:
        empty = summarize_pnl(np.array([], dtype=float))
        return {"last_270d": empty, "last_120d": empty, "holdout_last_30pct": empty}
    end = pnl.index.max()
    holdout_start = pnl.index.min() + (end - pnl.index.min()) * 0.70
    return {
        "last_270d": summarize_pnl(pnl.to_numpy(dtype=float)),
        "last_120d": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=120)].to_numpy(dtype=float)),
        "holdout_last_30pct": summarize_pnl(pnl[pnl.index >= holdout_start].to_numpy(dtype=float)),
    }


def _random_controls(frames: dict[str, pd.DataFrame], real_counts: dict[str, int], runs: int) -> dict[str, Any]:
    rng = np.random.default_rng(20260810)
    possible: dict[str, dict[int, float]] = {}
    for symbol, frame in frames.items():
        costs = dynamic_cost_bps(frame, HORIZON_BARS)
        previous_ema = frame["ema20"].shift(1)
        previous_atr = frame["atr16"].shift(1)
        rows: dict[int, float] = {}
        for start_pos in range(len(frame) - HORIZON_BARS - 1):
            atr = float(previous_atr.iloc[start_pos])
            level = float(previous_ema.iloc[start_pos]) - LIMIT_BUFFER_ATR * atr
            if not np.isfinite(level + atr) or atr <= 0:
                continue
            fill_pos = next(
                (p for p in range(start_pos, min(start_pos + ORDER_WINDOW_BARS, len(frame))) if float(frame["low"].iloc[p]) <= level),
                None,
            )
            if fill_pos is None or fill_pos + HORIZON_BARS >= len(frame):
                continue
            stop = level - STOP_ATR * atr
            target = level + TARGET_ATR * atr
            exit_pos = fill_pos + HORIZON_BARS
            for p in range(fill_pos + 1, min(fill_pos + HORIZON_BARS + 1, len(frame))):
                if float(frame["low"].iloc[p]) <= stop:
                    exit_pos = p
                    break
                if float(frame["high"].iloc[p]) >= target:
                    exit_pos = p
                    break
            rows[start_pos] = (float(frame["close"].iloc[exit_pos]) - level) / level * 10000.0 - float(costs.iloc[fill_pos])
        possible[symbol] = rows
    totals: list[float] = []
    for _ in range(runs):
        total = 0.0
        for symbol, rows in possible.items():
            positions = np.array(list(rows), dtype=int)
            chosen: list[int] = []
            last = -10**9
            for position in rng.permutation(positions):
                if position <= last:
                    continue
                chosen.append(int(position))
                last = int(position) + COOLDOWN_BARS
                if len(chosen) >= real_counts[symbol]:
                    break
            total += sum(rows[position] for position in chosen)
        totals.append(float(total))
    q = pd.Series(totals).quantile([0.05, 0.50, 0.90, 0.95])
    return {"runs": runs, "same_trade_count": real_counts, "total_pnl_bps": {f"p{int(k * 100):02d}": float(v) for k, v in q.items()}}


def _evaluate(
    hourly: dict[str, pd.DataFrame],
    frames: dict[str, pd.DataFrame],
    zones: dict[str, pd.Series],
    zone_name: str,
    random_runs: int,
) -> dict[str, Any]:
    tables = {symbol: _trade_table(hourly[symbol], frames[symbol], zones[symbol]) for symbol in SYMBOLS}
    pooled_table = _pool(tables)
    pnl = pd.Series(pooled_table["pnl_bps"].to_numpy(dtype=float), index=pd.DatetimeIndex(pooled_table["time"])).sort_index()
    periods = _periods(pnl)
    timing: dict[str, Any] = {}
    for offset in VALID_OFFSETS:
        table = _pool({symbol: _trade_table(hourly[symbol], frames[symbol], zones[symbol], offset_bars=offset) for symbol in SYMBOLS})
        timing[str(offset)] = summarize_pnl(table["pnl_bps"].to_numpy(dtype=float))
    real_total = periods["last_270d"]["total_pnl_bps"]
    better = [key for key, value in timing.items() if key != "0" and value["total_pnl_bps"] is not None and real_total is not None and value["total_pnl_bps"] >= real_total]
    randoms = _random_controls(frames, {symbol: len(tables[symbol]) for symbol in SYMBOLS}, random_runs)
    wf = _walk_forward(pnl, windows=6)
    mc = _monte_carlo(pnl, runs=random_runs, seed=20260810)
    stress = _scenario_stress(pnl)
    full = periods["last_270d"]
    failed: list[str] = []
    if full["trades"] < 80: failed.append("trades_below_80")
    if full["profit_factor"] is None or full["profit_factor"] < 1.20: failed.append("profit_factor_below_1p20")
    for name in ("last_270d", "last_120d", "holdout_last_30pct"):
        if periods[name]["total_pnl_bps"] is None or periods[name]["total_pnl_bps"] <= 0: failed.append(f"{name}_not_positive")
    if better: failed.append("valid_delay_competitive")
    if real_total is None or real_total <= randoms["total_pnl_bps"]["p90"]: failed.append("random_p90_not_beaten")
    if wf["status"] != "PASS": failed.append("walk_forward")
    if mc["status"] != "PASS": failed.append("monte_carlo")
    if stress["status"] != "PASS": failed.append("cost_stress")
    return {
        "zone": zone_name,
        "side": "LONG",
        "execution_contract": "closed 1H zone -> actionable +1h -> prior-closed EMA20 - 0.20 ATR limit -> 4h rest -> 1.5 ATR stop / 2.5 ATR target / 8h horizon",
        "source_1h_signals": {symbol: int(zones[symbol].sum()) for symbol in SYMBOLS},
        "per_symbol": {symbol: summarize_pnl(tables[symbol]["pnl_bps"].to_numpy(dtype=float)) for symbol in SYMBOLS},
        "full": full,
        "periods": periods,
        "valid_delay_controls": timing,
        "valid_better_or_equal_delays": better,
        "random_controls": randoms,
        "walk_forward": wf,
        "monte_carlo": mc,
        "scenario_stress": stress,
        "exit_reasons": pooled_table["exit_reason"].value_counts().to_dict() if not pooled_table.empty else {},
        "failed": failed,
        "decision": "PASSING_RESEARCH_GATES" if not failed else "RESEARCH_MORE",
    }


def build_report(*, random_runs: int = RANDOM_RUNS, zone_names: tuple[str, ...] | None = None) -> dict[str, Any]:
    hourly: dict[str, pd.DataFrame] = {}
    frames: dict[str, pd.DataFrame] = {}
    for symbol in SYMBOLS:
        feature = _features(symbol)
        start = feature.index.max() - pd.Timedelta(days=LOOKBACK_DAYS)
        hourly[symbol] = feature.loc[feature.index >= start].copy()
        frames[symbol] = _execution_frame(symbol, start)
    all_zones = {symbol: _zone_masks(hourly[symbol], hourly["BTC"]) for symbol in SYMBOLS}
    rows = []
    selected_zones = zone_names or ("trend_upper_mid_pullback_long", "trend_mid_pullback_long", "state_near_high_long")
    for zone_name in selected_zones:
        zones = {symbol: all_zones[symbol][zone_name] for symbol in SYMBOLS}
        rows.append(_evaluate(hourly, frames, zones, zone_name, random_runs))
    return {
        "schema_version": "high_vol_long_limit_lab_v1",
        "report": "CAUSAL_HIGH_VOL_LONG_PULLBACK_LIMIT_RESEARCH",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "scope": {"symbols": list(SYMBOLS), "lookback_days": LOOKBACK_DAYS, "execution_timeframe": "15m resampled from closed 5m", "valid_delay_offsets": list(VALID_OFFSETS)},
        "results": rows,
        "summary": {"passing_rows": [{"zone": row["zone"]} for row in rows if row["decision"] == "PASSING_RESEARCH_GATES"], "warning": "Research-only; no live promotion."},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/high_vol_long_limit_lab_report.json")
    parser.add_argument("--random-runs", type=int, default=RANDOM_RUNS)
    parser.add_argument("--zones", nargs="*", default=None)
    args = parser.parse_args()
    report = build_report(random_runs=args.random_runs, zone_names=tuple(args.zones) if args.zones else None)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(report["report"])
    for row in report["results"]:
        print(f"{row['zone']}: {row['decision']} n={row['full']['trades']} full={row['full']['total_pnl_bps']} last120={row['periods']['last_120d']['total_pnl_bps']} holdout={row['periods']['holdout_last_30pct']['total_pnl_bps']}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
