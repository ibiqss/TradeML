# -*- coding: utf-8 -*-
"""Research-only causal high-volatility LONG pullback continuation lab.

The 1H source candle is open-timestamped and becomes actionable only after
``t + 1h``.  A closed 15M confirmation is then entered at the following 15M
open.  This is a research screen for the frozen LONG blueprint; it does not
write live configs, approved strategies, or strategy candidates.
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
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    eligible_mask,
    pnl_for_events,
    summarize_pnl,
)
from analysis.strategy_factory.high_vol_continuation_short_lab import _features  # noqa: E402
from analysis.strategy_factory.sideways_absorption_long_short_lab import SYMBOLS  # noqa: E402
from analysis.strategy_factory.sideways_recommendation_lab import _load  # noqa: E402


SCOPE_DAYS = 270
HORIZON_BARS = 32  # 8 hours on 15M execution frame
WINDOW_BARS = 4  # first hour after the 1H close
SHIFT_BARS = (-16, -8, -4, -1, 1, 4, 8, 16)
RANDOM_RUNS = 250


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


def _resample_15m(symbol: str, scope_start: pd.Timestamp) -> pd.DataFrame:
    raw = _load(symbol, "5m")
    raw = raw.loc[raw.index >= scope_start - pd.Timedelta(hours=2)].copy()
    out = raw.resample("15min", label="left", closed="left").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "quote_volume": "sum",
            "delta_volume": "sum",
        }
    ).dropna(subset=["open", "high", "low", "close"])
    out["delta_ratio"] = (
        out["delta_volume"] / out["volume"].replace(0.0, np.nan)
    ).clip(-1.0, 1.0)
    out["range"] = out["high"] - out["low"]
    out["rvol20"] = out["volume"] / out["volume"].rolling(20, min_periods=5).mean()
    typical = ((out["high"] + out["low"] + out["close"]) / 3.0) * out["volume"]
    out["vwap4"] = typical.rolling(4, min_periods=4).sum() / out["volume"].rolling(4, min_periods=4).sum()
    out["mss3_long"] = out["close"] > out["high"].rolling(3, min_periods=3).max().shift(1)
    out["delta_flip_long"] = (out["delta_ratio"] >= 0.05) & (out["delta_ratio"].shift(1) < 0.0)
    out["vwap_cross_long"] = (
        (out["close"] > out["vwap4"])
        & (out["close"].shift(1) <= out["vwap4"].shift(1))
        & (out["delta_ratio"] >= 0.05)
    )
    out["vwap_delta_long"] = (out["close"] > out["vwap4"]) & (out["delta_ratio"] >= 0.05)
    return out


def _source_masks(hourly: pd.DataFrame, btc_hourly: pd.DataFrame, context: str = "strict") -> dict[str, pd.Series]:
    high_vol_up = (
        hourly["atr_rank_240"].between(0.65, 0.94, inclusive="left")
        & (
            (hourly["efficiency96"] >= 0.20)
            | (hourly["close"].pct_change(96).abs() >= 0.08)
        )
        & (hourly["ema55"] > hourly["ema200"])
        & (hourly["close"] > hourly["ema55"])
        & (hourly["range_expansion20"] <= 2.0)
        & (hourly["close_location"] >= 0.35)
    )
    if context == "strict":
        btc_context = (
            (btc_hourly["ema55"] > btc_hourly["ema200"])
            & (btc_hourly["close"] > btc_hourly["ema55"])
            & (btc_hourly["close"].pct_change(96) > 0.05)
        )
    elif context == "loose":
        btc_context = (btc_hourly["ema55"] > btc_hourly["ema200"]) & (btc_hourly["close"] > btc_hourly["ema55"])
    elif context == "local":
        btc_context = pd.Series(True, index=btc_hourly.index)
    else:
        raise ValueError(f"unknown context: {context}")
    trend = (high_vol_up & btc_context.reindex(hourly.index).fillna(False)).fillna(False)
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
            & btc_context.reindex(hourly.index).fillna(False)
        ).fillna(False),
    }


def _trigger_events(
    hourly: pd.DataFrame,
    execution: pd.DataFrame,
    source: pd.Series,
    trigger_col: str,
) -> pd.DatetimeIndex:
    condition = execution[trigger_col].fillna(False).astype(bool)
    events: list[pd.Timestamp] = []
    for signal_time in hourly.index[source.reindex(hourly.index).fillna(False).astype(bool)]:
        start = signal_time + pd.Timedelta(hours=1)
        start_pos = execution.index.searchsorted(start, side="left")
        end_pos = min(start_pos + WINDOW_BARS, len(execution))
        candidates = execution.index[start_pos:end_pos][condition.iloc[start_pos:end_pos].to_numpy()]
        if len(candidates):
            events.append(pd.Timestamp(candidates[0]))
    return pd.DatetimeIndex(events).drop_duplicates()


def _greedy_events(frame: pd.DataFrame, events: pd.DatetimeIndex) -> pd.DatetimeIndex:
    positions = {timestamp: idx for idx, timestamp in enumerate(frame.index)}
    chosen: list[pd.Timestamp] = []
    last_exit = -10**9
    for timestamp in events:
        if timestamp not in positions:
            continue
        position = positions[timestamp]
        if position > last_exit:
            chosen.append(timestamp)
            last_exit = position + HORIZON_BARS
    return pd.DatetimeIndex(chosen)


def _pnl_series(frame: pd.DataFrame, events: pd.DatetimeIndex) -> pd.Series:
    config = EventStudyConfig(horizon=HORIZON_BARS, side="LONG", cost_model="dynamic", random_runs=0)
    chosen = _greedy_events(frame, events)
    values = pnl_for_events(frame, chosen, config)
    return pd.Series(values, index=chosen[: len(values)], dtype=float)


def _pool(series_map: dict[str, pd.Series]) -> pd.Series:
    rows = [value for value in series_map.values() if not value.empty]
    return pd.concat(rows).sort_index() if rows else pd.Series(dtype=float)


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


def _shifted_controls(frames: dict[str, pd.DataFrame], events: dict[str, pd.DatetimeIndex]) -> dict[str, Any]:
    totals: dict[str, Any] = {}
    for shift in SHIFT_BARS:
        pooled = _pool(
            {
                symbol: _pnl_series(frames[symbol], events[symbol] + pd.Timedelta(minutes=15 * shift))
                for symbol in SYMBOLS
            }
        )
        stats = summarize_pnl(pooled.to_numpy(dtype=float))
        totals[str(shift)] = {
            "trades": stats["trades"],
            "total_pnl_bps": stats["total_pnl_bps"],
            "profit_factor": stats["profit_factor"],
        }
    return totals


def _random_controls(frames: dict[str, pd.DataFrame], real: dict[str, pd.Series], runs: int) -> dict[str, Any]:
    rng = np.random.default_rng(20260810)
    eligible_values: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for symbol in SYMBOLS:
        frame = frames[symbol]
        config = EventStudyConfig(horizon=HORIZON_BARS, side="LONG", cost_model="dynamic", random_runs=0)
        eligible = frame.index[eligible_mask(frame, HORIZON_BARS)]
        eligible_values[symbol] = pnl_for_events(frame, eligible, config)
        counts[symbol] = len(real[symbol])
    totals: list[float] = []
    for _ in range(runs):
        total = 0.0
        for symbol in SYMBOLS:
            values = eligible_values[symbol]
            n = min(counts[symbol], len(values))
            if n:
                total += float(values[rng.choice(len(values), size=n, replace=False)].sum())
        totals.append(total)
    quantiles = pd.Series(totals).quantile([0.05, 0.50, 0.90, 0.95])
    return {
        "runs": runs,
        "same_trade_count": counts,
        "total_pnl_bps": {f"p{int(key * 100):02d}": float(value) for key, value in quantiles.items()},
    }


def _evaluate(
    frames: dict[str, pd.DataFrame],
    events: dict[str, pd.DatetimeIndex],
    source_counts: dict[str, int],
    zone: str,
    trigger: str,
    random_runs: int,
) -> dict[str, Any]:
    real = {symbol: _pnl_series(frames[symbol], events[symbol]) for symbol in SYMBOLS}
    pooled = _pool(real)
    full = summarize_pnl(pooled.to_numpy(dtype=float))
    periods = _periods(pooled)
    shifted = _shifted_controls(frames, events)
    real_total = full["total_pnl_bps"]
    better = [key for key, row in shifted.items() if real_total is not None and row["total_pnl_bps"] is not None and row["total_pnl_bps"] >= real_total]
    randoms = _random_controls(frames, real, random_runs)
    wf = _walk_forward(pooled, windows=6)
    mc = _monte_carlo(pooled, runs=random_runs, seed=20260810)
    stress = _scenario_stress(pooled)
    failed: list[str] = []
    if full["trades"] < 80:
        failed.append("trades_below_80")
    if full["profit_factor"] is None or full["profit_factor"] < 1.20:
        failed.append("profit_factor_below_1p20")
    for name in ("last_270d", "last_120d", "holdout_last_30pct"):
        if periods[name]["total_pnl_bps"] is None or periods[name]["total_pnl_bps"] <= 0:
            failed.append(f"{name}_not_positive")
    if better:
        failed.append("shifted_control_competitive")
    if real_total is None or real_total <= randoms["total_pnl_bps"]["p90"]:
        failed.append("random_p90_not_beaten")
    if wf["status"] != "PASS":
        failed.append("walk_forward")
    if mc["status"] != "PASS":
        failed.append("monte_carlo")
    if stress["status"] != "PASS":
        failed.append("cost_stress")
    return {
        "zone": zone,
        "trigger": trigger,
        "side": "LONG",
        "execution_contract": "closed 1H zone at t -> actionable at t+1h -> first closed 15M confirmation in next hour -> next 15M open -> 8h fixed horizon",
        "source_1h_signals": source_counts,
        "per_symbol": {symbol: summarize_pnl(real[symbol].to_numpy(dtype=float)) for symbol in SYMBOLS},
        "full": full,
        "periods": periods,
        "shifted_controls": shifted,
        "better_shifted": better,
        "random_controls": randoms,
        "walk_forward": wf,
        "monte_carlo": mc,
        "scenario_stress": stress,
        "failed": failed,
        "decision": "PASSING_RESEARCH_GATES" if not failed else "RESEARCH_MORE",
    }


def build_report(*, random_runs: int = RANDOM_RUNS, context: str = "strict") -> dict[str, Any]:
    hourly: dict[str, pd.DataFrame] = {}
    frames: dict[str, pd.DataFrame] = {}
    for symbol in SYMBOLS:
        feature = _features(symbol)
        scope_start = feature.index.max() - pd.Timedelta(days=SCOPE_DAYS)
        hourly[symbol] = feature.loc[feature.index >= scope_start].copy()
        frames[symbol] = _resample_15m(symbol, scope_start)
    masks = {symbol: _source_masks(hourly[symbol], hourly["BTC"], context=context) for symbol in SYMBOLS}
    trigger_names = {
        "vwap_delta_15m": "vwap_delta_long",
        "delta_flip_15m": "delta_flip_long",
        "mss3_delta_15m": "mss3_long",
        "vwap_cross_15m": "vwap_cross_long",
    }
    rows: list[dict[str, Any]] = []
    for zone in ("trend_upper_mid_pullback_long", "trend_mid_pullback_long", "state_near_high_long"):
        for trigger, column in trigger_names.items():
            events: dict[str, pd.DatetimeIndex] = {}
            counts: dict[str, int] = {}
            for symbol in SYMBOLS:
                counts[symbol] = int(masks[symbol][zone].sum())
                events[symbol] = _trigger_events(hourly[symbol], frames[symbol], masks[symbol][zone], column)
            rows.append(_evaluate(frames, events, counts, zone, trigger, random_runs))
    return {
        "schema_version": "high_vol_long_pullback_lab_v1",
        "report": "CAUSAL_HIGH_VOL_LONG_PULLBACK_RESEARCH",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "scope": {
            "symbols": list(SYMBOLS),
            "lookback_days": SCOPE_DAYS,
            "source": "1H closed candle; open timestamp becomes actionable at +1h",
            "execution": "15M resampled from closed 5M klines; next 15M open",
            "horizon_bars": HORIZON_BARS,
            "window_bars": WINDOW_BARS,
            "btc_context": context,
            "cost_model": "dynamic liquidity-aware round-trip estimate",
        },
        "results": rows,
        "summary": {
            "passing_rows": [{"zone": row["zone"], "trigger": row["trigger"]} for row in rows if row["decision"] == "PASSING_RESEARCH_GATES"],
            "warning": "Research-only. No row is live-eligible without blueprint/workbench and deployment preflight.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/high_vol_long_pullback_lab_report.json")
    parser.add_argument("--random-runs", type=int, default=RANDOM_RUNS)
    parser.add_argument("--context", choices=("strict", "loose", "local"), default="strict")
    args = parser.parse_args()
    report = build_report(random_runs=args.random_runs, context=args.context)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(report["report"])
    for row in report["results"]:
        print(
            f"{row['zone']} / {row['trigger']}: {row['decision']} "
            f"n={row['full']['trades']} full={row['full']['total_pnl_bps']} "
            f"last120={row['periods']['last_120d']['total_pnl_bps']} "
            f"holdout={row['periods']['holdout_last_30pct']['total_pnl_bps']}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
