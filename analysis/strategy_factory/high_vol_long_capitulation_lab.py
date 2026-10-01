# -*- coding: utf-8 -*-
"""Research-only high-volatility LONG capitulation-snapback lab.

Frozen question: after a high-volatility four-hour sell shock, does a closed
one-hour candle that closes in its upper half indicate failed downside
acceptance, and can a causal 15M VWAP/positive-delta confirmation capture the
short snapback?  This module is deliberately not a strategy generator: it
does not create blueprints, candidates, live configs, or approved strategies.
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
    pnl_for_events,
    summarize_pnl,
)
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.high_vol_continuation_short_lab import _features  # noqa: E402
from analysis.strategy_factory.sideways_absorption_long_short_lab import SYMBOLS  # noqa: E402
from analysis.strategy_factory.sideways_recommendation_lab import _load  # noqa: E402


SCOPE_DAYS = 270
HORIZON_15M = 16  # four hours; fixed before reading results
TRIGGER_WINDOW_15M = 8  # first two hours after the 1H candle becomes actionable
SHIFT_BARS = (-16, -8, -4, -1, 1, 4, 8, 16)
RANDOM_RUNS = 500


def _resample_15m(symbol: str, start: pd.Timestamp) -> pd.DataFrame:
    raw = _load(symbol, "5m")
    raw = raw.loc[raw.index >= start - pd.Timedelta(hours=2)].copy()
    out = raw.resample("15min", label="left", closed="left").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "delta_volume": "sum",
        }
    ).dropna(subset=["open", "high", "low", "close"])
    out["delta_ratio"] = (
        out["delta_volume"] / out["volume"].replace(0.0, np.nan)
    ).clip(-1.0, 1.0)
    typical = ((out["high"] + out["low"] + out["close"]) / 3.0) * out["volume"]
    out["vwap4"] = typical.rolling(4, min_periods=4).sum() / out["volume"].rolling(4, min_periods=4).sum()
    out["vwap_delta_long"] = (out["close"] > out["vwap4"]) & (out["delta_ratio"] >= 0.05)
    return out


def _source_mask(hourly: pd.DataFrame) -> pd.Series:
    four_hour_return = hourly["close"].pct_change(4)
    # Frozen ex ante: high volatility, a >=2% four-hour sell impulse, and
    # an upper-half close showing that the sell impulse was not accepted.
    return (
        (hourly["atr_rank_240"] >= 0.85)
        & (four_hour_return <= -0.02)
        & (hourly["close_location"] >= 0.55)
    ).fillna(False)


def _events(hourly: pd.DataFrame, execution: pd.DataFrame, source: pd.Series) -> pd.DatetimeIndex:
    condition = execution["vwap_delta_long"].fillna(False).astype(bool)
    events: list[pd.Timestamp] = []
    for signal_time in hourly.index[source]:
        start = signal_time + pd.Timedelta(hours=1)
        left = execution.index.searchsorted(start, side="left")
        right = min(left + TRIGGER_WINDOW_15M, len(execution))
        candidates = execution.index[left:right][condition.iloc[left:right].to_numpy()]
        if len(candidates):
            events.append(pd.Timestamp(candidates[0]))
    return pd.DatetimeIndex(events).drop_duplicates()


def _greedy_events(frame: pd.DataFrame, events: pd.DatetimeIndex) -> pd.DatetimeIndex:
    positions = {timestamp: idx for idx, timestamp in enumerate(frame.index)}
    selected: list[pd.Timestamp] = []
    last_exit = -10**9
    for timestamp in events:
        if timestamp not in positions:
            continue
        position = positions[timestamp]
        if position > last_exit:
            selected.append(timestamp)
            last_exit = position + HORIZON_15M
    return pd.DatetimeIndex(selected)


def _pnl(frame: pd.DataFrame, events: pd.DatetimeIndex) -> pd.Series:
    chosen = _greedy_events(frame, events)
    config = EventStudyConfig(horizon=HORIZON_15M, side="LONG", cost_model="dynamic", random_runs=0)
    values = pnl_for_events(frame, chosen, config)
    return pd.Series(values, index=chosen[: len(values)], dtype=float)


def _pool(parts: dict[str, pd.Series]) -> pd.Series:
    rows = [value for value in parts.values() if not value.empty]
    return pd.concat(rows).sort_index() if rows else pd.Series(dtype=float)


def _periods(pnl: pd.Series) -> dict[str, Any]:
    empty = summarize_pnl(np.array([], dtype=float))
    if pnl.empty:
        return {"last_270d": empty, "last_120d": empty, "holdout_last_30pct": empty}
    end = pnl.index.max()
    holdout_start = pnl.index.min() + (end - pnl.index.min()) * 0.70
    return {
        "last_270d": summarize_pnl(pnl.to_numpy(dtype=float)),
        "last_120d": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=120)].to_numpy(dtype=float)),
        "holdout_last_30pct": summarize_pnl(pnl[pnl.index >= holdout_start].to_numpy(dtype=float)),
    }


def _shifted_controls(frames: dict[str, pd.DataFrame], events: dict[str, pd.DatetimeIndex]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for shift in SHIFT_BARS:
        shifted = {
            symbol: _pnl(frame, event_index + pd.Timedelta(minutes=15 * shift))
            for symbol, (frame, event_index) in ((s, (frames[s], events[s])) for s in SYMBOLS)
        }
        stats = summarize_pnl(_pool(shifted).to_numpy(dtype=float))
        out[str(shift)] = {"trades": stats["trades"], "total_pnl_bps": stats["total_pnl_bps"], "profit_factor": stats["profit_factor"]}
    return out


def _random_controls(frames: dict[str, pd.DataFrame], real: dict[str, pd.Series]) -> dict[str, Any]:
    rng = np.random.default_rng(20260811)
    values: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    config = EventStudyConfig(horizon=HORIZON_15M, side="LONG", cost_model="dynamic", random_runs=0)
    for symbol in SYMBOLS:
        frame = frames[symbol]
        index = frame.index[:-HORIZON_15M - 1]
        values[symbol] = np.asarray(pnl_for_events(frame, index, config), dtype=float)
        counts[symbol] = len(real[symbol])
    totals: list[float] = []
    # Equal-count random timing control.  Vectorized sampling keeps this
    # diagnostic cheap enough to run alongside the other gates.
    for _ in range(RANDOM_RUNS):
        total = 0.0
        for symbol in SYMBOLS:
            target = min(counts[symbol], len(values[symbol]))
            if target:
                uniforms = rng.random(len(values[symbol]))
                positions = np.argpartition(uniforms, target - 1)[:target]
                total += float(values[symbol][positions].sum())
        totals.append(total)
    quantiles = pd.Series(totals)
    return {
        "runs": RANDOM_RUNS,
        "same_trade_count": counts,
        "total_pnl_bps": {f"p{int(q * 100):02d}": float(quantiles.quantile(q)) for q in (0.05, 0.50, 0.90, 0.95)},
    }


def _evaluate(frames: dict[str, pd.DataFrame], events: dict[str, pd.DatetimeIndex], source_counts: dict[str, int]) -> dict[str, Any]:
    real = {symbol: _pnl(frames[symbol], events[symbol]) for symbol in SYMBOLS}
    pooled = _pool(real)
    full = summarize_pnl(pooled.to_numpy(dtype=float))
    periods = _periods(pooled)
    shifted = _shifted_controls(frames, events)
    better = [key for key, row in shifted.items() if full["total_pnl_bps"] is not None and row["total_pnl_bps"] is not None and row["total_pnl_bps"] >= full["total_pnl_bps"]]
    randoms = _random_controls(frames, real)
    wf = _walk_forward(pooled, windows=6)
    mc = _monte_carlo(pooled, runs=RANDOM_RUNS, seed=20260811)
    stress = _scenario_stress(pooled)
    failed: list[str] = []
    if full["trades"] < 80:
        failed.append("trades_below_80")
    if full["profit_factor"] is None or full["profit_factor"] < 1.20:
        failed.append("profit_factor_below_1p20")
    for name in ("last_120d", "holdout_last_30pct"):
        if periods[name]["total_pnl_bps"] is None or periods[name]["total_pnl_bps"] <= 0:
            failed.append(f"{name}_not_positive")
    if better:
        failed.append("shifted_control_competitive")
    if full["total_pnl_bps"] is None or full["total_pnl_bps"] <= randoms["total_pnl_bps"]["p90"]:
        failed.append("random_p90_not_beaten")
    if wf["status"] != "PASS":
        failed.append("walk_forward")
    if mc["status"] != "PASS":
        failed.append("monte_carlo")
    if stress["status"] != "PASS":
        failed.append("cost_stress")
    return {
        "side": "LONG",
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


def build_report() -> dict[str, Any]:
    hourly: dict[str, pd.DataFrame] = {}
    frames: dict[str, pd.DataFrame] = {}
    events: dict[str, pd.DatetimeIndex] = {}
    counts: dict[str, int] = {}
    for symbol in SYMBOLS:
        feature = _features(symbol)
        start = feature.index.max() - pd.Timedelta(days=SCOPE_DAYS)
        hourly[symbol] = feature.loc[feature.index >= start].copy()
        frames[symbol] = _resample_15m(symbol, start)
        source = _source_mask(hourly[symbol])
        counts[symbol] = int(source.sum())
        events[symbol] = _events(hourly[symbol], frames[symbol], source)
    result = _evaluate(frames, events, counts)
    data_end = min(frame.index.max() for frame in hourly.values())
    return {
        "schema_version": "high_vol_long_capitulation_lab_v1",
        "report": "CAUSAL_HIGH_VOL_LONG_CAPITULATION_SNAPBACK_RESEARCH",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "scope": {
            "symbols": list(SYMBOLS),
            "lookback_days": SCOPE_DAYS,
            "data_end": data_end,
            "source": "closed 1H: ATR rank >= 0.85, four-hour return <= -2%, close_location >= 0.55",
            "execution": "first closed 15M VWAP-above + delta >= 5% confirmation in the next 2h; next 15M open",
            "exit": "fixed 4h (16 x 15M) horizon",
            "cost_model": "dynamic fee/slippage model",
        },
        "mechanism": {
            "why_long": "Aggressive selling created a high-volatility impulse but the candle closed in its upper half; downside acceptance failed, creating a short snapback window.",
            "invalidation": "No positive 15M acceptance within two hours; this is not a blind dip-buy or an OI/short-covering claim.",
        },
        "result": result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Research-only high-volatility LONG capitulation lab")
    parser.add_argument("--save", default="analysis/reports/high_vol_long_capitulation_lab_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    result = report["result"]
    print(f"{report['report']} | trades={result['full']['trades']} pnl={result['full']['total_pnl_bps']} pf={result['full']['profit_factor']} decision={result['decision']}")
    print(f"failed={','.join(result['failed'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
