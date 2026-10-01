# -*- coding: utf-8 -*-
"""5m execution research for transition and clean high-volatility sleeves.

The 1h candle defines a causal zone.  A position is allowed only after a
separate 5m MSS + delta confirmation in the following hour.  This is a
research-only module and never writes live strategy configuration.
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

from analysis.strategy_factory.high_vol_continuation_short_lab import _features  # noqa: E402
from analysis.strategy_factory.sideways_recommendation_lab import _load, _metrics  # noqa: E402
from analysis.strategy_factory.sideways_absorption_long_short_lab import SYMBOLS  # noqa: E402


SCOPE_DAYS = 270
EXECUTION_HORIZON_5M = 192  # 16 hours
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


def _zone_signals(hourly: pd.DataFrame) -> dict[str, tuple[pd.Series, str, str]]:
    transition = (
        (hourly["atr_rank_240"] > 0.85)
        & ~hourly["high_vol_directional"]
    ).fillna(False)
    trend = hourly["high_vol_directional"].fillna(False)
    buy_p90_10k = hourly["agg_large_buy_quote_10k"].rolling(240, min_periods=120).quantile(0.90).shift(1)
    upper_sweep = (
        ((hourly["high"] > hourly["high20_prev"]) & (hourly["close"] < hourly["high20_prev"]))
        | ((hourly["high"] > hourly["prev_high"]) & (hourly["close"] < hourly["prev_high"]))
    )
    lower_sweep = (
        ((hourly["low"] < hourly["low20_prev"]) & (hourly["close"] > hourly["low20_prev"]))
        | ((hourly["low"] < hourly["prev_low"]) & (hourly["close"] > hourly["prev_low"]))
    )
    transition_long = (
        transition
        & lower_sweep
        & (hourly["agg_large_sell_quote_10k"] > hourly["sell_p90_10k_240"])
        & (hourly["large_delta_ratio_10k"] < -0.03)
        & (hourly["close_location"] >= 0.50)
    ).fillna(False)
    transition_short = (
        transition
        & upper_sweep
        & (hourly["agg_large_buy_quote_10k"] > buy_p90_10k)
        & (hourly["large_delta_ratio_10k"] > 0.03)
        & (hourly["close_location"] <= 0.50)
    ).fillna(False)
    trend_long = (
        trend
        & (hourly["ema55"] > hourly["ema200"])
        & (hourly["close"] > hourly["ema55"])
        & hourly["accepted_up"]
        & (hourly["agg_large_buy_quote_50k"] > hourly["large_buy_p90_240"])
        & (hourly["large_delta_ratio_50k"] > 0.01)
    ).fillna(False)
    trend_short = (
        trend
        & (hourly["ema55"] < hourly["ema200"])
        & (hourly["close"] < hourly["ema55"])
        & hourly["accepted_down"]
        & (hourly["agg_large_sell_quote_50k"] > hourly["large_sell_p90_240"])
        & (hourly["large_delta_ratio_50k"] < -0.01)
    ).fillna(False)
    return {
        "TRANSITION_LONG_SWEEP": (transition_long, "LONG", "transition lower sweep + sell absorption"),
        "TRANSITION_SHORT_SWEEP": (transition_short, "SHORT", "transition upper sweep + buy rejection"),
        "TREND_LONG_ACCEPTANCE": (trend_long, "LONG", "clean high-vol accepted breakout"),
        "TREND_SHORT_ACCEPTANCE": (trend_short, "SHORT", "clean high-vol accepted breakdown"),
    }


def _triggers(hourly: pd.DataFrame, five: pd.DataFrame, source: pd.Series, side: str) -> tuple[pd.Series, int]:
    out = five.copy()
    out["vwap12"] = (
        (out["close"] * out["volume"]).rolling(12, min_periods=4).sum()
        / out["volume"].rolling(12, min_periods=4).sum().replace(0.0, np.nan)
    )
    out["mss_long"] = out["close"] > out["high"].rolling(3, min_periods=3).max().shift(1)
    out["mss_short"] = out["close"] < out["low"].rolling(3, min_periods=3).min().shift(1)
    out["delta_long"] = out["delta_ratio"] >= 0.10
    out["delta_short"] = out["delta_ratio"] <= -0.10
    triggers = pd.Series(False, index=out.index)
    source_count = int(source.fillna(False).sum())
    last_exit: pd.Timestamp | None = None
    for signal_time in hourly.index[source.reindex(hourly.index).fillna(False).astype(bool)]:
        start = signal_time + pd.Timedelta(hours=1)
        end = start + pd.Timedelta(hours=1)
        window = out.loc[(out.index >= start) & (out.index < end)]
        condition = window["mss_long"] & window["delta_long"] if side == "LONG" else window["mss_short"] & window["delta_short"]
        candidates = window.index[condition.fillna(False)]
        if len(candidates) == 0:
            continue
        trigger_time = candidates[0]
        entry_time = trigger_time + pd.Timedelta(minutes=5)
        exit_time = entry_time + pd.Timedelta(hours=16)
        if last_exit is not None and entry_time <= last_exit:
            continue
        if exit_time > out.index.max():
            continue
        triggers.loc[trigger_time] = True
        last_exit = exit_time
    return triggers, source_count


def build_report() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        hourly = _features(symbol)
        scope_start = hourly.index.max() - pd.Timedelta(days=SCOPE_DAYS)
        hourly = hourly.loc[hourly.index >= scope_start]
        five = _load(symbol, "5m")
        five = five.loc[five.index >= scope_start - pd.Timedelta(hours=2)]
        for name, (source, side, mechanism) in _zone_signals(hourly).items():
            trigger, source_count = _triggers(hourly, five, source, side)
            metrics = _metrics(
                five,
                trigger,
                name=f"{symbol}_{name}_5m_execution",
                side=side,
                horizon=EXECUTION_HORIZON_5M,
                random_runs=RANDOM_RUNS,
            )
            rows.append(
                {
                    "symbol": symbol,
                    "sleeve": name,
                    "side": side,
                    "mechanism": mechanism,
                    "scope_start": scope_start,
                    "scope_end": hourly.index.max(),
                    "source_1h_signals": source_count,
                    "trigger_5m_events": int(trigger.sum()),
                    "execution_contract": "1h closed zone -> first 5m MSS+delta trigger in next hour -> next 5m open -> 16h exit",
                    **metrics,
                }
            )
    return {
        "schema_version": "regime_execution_sleeve_lab_v1",
        "report": "TRANSITION_AND_TREND_5M_EXECUTION_RESEARCH",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "scope_days": SCOPE_DAYS,
        "results": rows,
        "summary": {
            "passing_rows": [
                {"symbol": row["symbol"], "sleeve": row["sleeve"]}
                for row in rows
                if row["decision"] == "PASSING_LAB_GATES"
            ],
            "note": "5m execution is tested as a causal confirmation layer; no 15m/live promotion is implied.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/regime_execution_sleeve_lab_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(report["report"])
    for row in report["results"]:
        print(
            f"{row['symbol']} {row['sleeve']}: {row['decision']} "
            f"src={row['source_1h_signals']} trig={row['trigger_5m_events']} "
            f"full={row['full']['total_pnl_bps']} recent120={row['recent_180d']['total_pnl_bps']}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
