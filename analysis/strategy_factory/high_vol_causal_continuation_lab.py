# -*- coding: utf-8 -*-
"""Research-only causal 1H-zone -> 15M-execution continuation lab.

The 1H candle is treated as an *open-time* candle.  A zone observed at
timestamp ``t`` is therefore not actionable until ``t + 1h``.  Execution
signals are searched only in the following 15M window and entries are made at
the next 15M open.  This module intentionally never writes a blueprint, live
config, or strategy candidate.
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
from analysis.strategy_factory.cross_asset_sniper_validation import build_asset_frame  # noqa: E402
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    event_index,
    pnl_for_events,
    summarize_pnl,
)
from analysis.strategy_factory.high_vol_continuation_short_lab import _features  # noqa: E402
from analysis.strategy_factory.sideways_absorption_long_short_lab import SYMBOLS  # noqa: E402
from analysis.strategy_factory.sideways_recommendation_lab import _load  # noqa: E402


SCOPE_DAYS = 270
EXECUTION_HORIZON_15M = 64  # 16 hours
EXECUTION_WINDOW_15M = 4  # one hour after the 1H candle has closed
SHIFT_BARS = (-32, -16, -8, -4, -1, 1, 4, 8, 16, 32)
RANDOM_RUNS = 500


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
    )
    out = out.dropna(subset=["open", "high", "low", "close"])
    out["delta_ratio"] = (out["delta_volume"] / out["volume"].replace(0.0, np.nan)).clip(-1.0, 1.0)
    out["range"] = out["high"] - out["low"]
    out["rvol20"] = out["volume"] / out["volume"].rolling(20, min_periods=5).mean()
    typical_value = ((out["high"] + out["low"] + out["close"]) / 3.0) * out["volume"]
    out["vwap4"] = typical_value.rolling(4, min_periods=4).sum() / out["volume"].rolling(4, min_periods=4).sum()
    out["vwap8"] = typical_value.rolling(8, min_periods=8).sum() / out["volume"].rolling(8, min_periods=8).sum()
    out["mss3_short"] = out["close"] < out["low"].rolling(3, min_periods=3).min().shift(1)
    out["delta_flip_short"] = (out["delta_ratio"] <= -0.05) & (out["delta_ratio"].shift(1) > 0.0)
    out["vwap_cross_short"] = (
        (out["close"] < out["vwap4"])
        & (out["close"].shift(1) >= out["vwap4"].shift(1))
        & (out["delta_ratio"] <= -0.05)
    )
    out["vwap_delta_short"] = (out["close"] < out["vwap4"]) & (out["delta_ratio"] <= -0.05)
    return out


def _source_masks(hourly: pd.DataFrame) -> dict[str, pd.Series]:
    trend_short = (
        hourly["high_vol_directional"]
        & (hourly["ema55"] < hourly["ema200"])
        & (hourly["close"] < hourly["ema55"])
    ).fillna(False)
    position20 = (hourly["close"] - hourly["low20_prev"]) / (
        hourly["high20_prev"] - hourly["low20_prev"]
    ).replace(0.0, np.nan)
    not_broken = hourly["close"] > hourly["low20_prev"]
    near_low = not_broken & (((hourly["close"] - hourly["low20_prev"]) / hourly["close"]) <= 0.01)
    # These are structural, pre-registered zones rather than a parameter sweep.
    return {
        "state_near_low_short": (
            (hourly["atr_rank_240"] >= 0.70)
            & (hourly["atr_rank_240"] < 0.95)
            & (hourly["ema55"] < hourly["ema200"])
            & (hourly["close"] < hourly["ema55"])
            & near_low
            & (hourly["close_location"] <= 0.55)
        ).fillna(False),
        "trend_lower_mid_pullback_short": (
            trend_short & not_broken & position20.between(0.15, 0.45)
        ).fillna(False),
        "trend_mid_pullback_short": (
            trend_short & not_broken & position20.between(0.25, 0.75)
        ).fillna(False),
    }


def _trigger_events(
    hourly: pd.DataFrame,
    execution: pd.DataFrame,
    source: pd.Series,
    trigger_col: str,
    window_bars: int = EXECUTION_WINDOW_15M,
) -> pd.DatetimeIndex:
    condition = execution[trigger_col].fillna(False).astype(bool)
    events: list[pd.Timestamp] = []
    for signal_time in hourly.index[source.reindex(hourly.index).fillna(False).astype(bool)]:
        # Hourly timestamps are candle OPEN times; close becomes known one hour later.
        start = signal_time + pd.Timedelta(hours=1)
        start_pos = execution.index.searchsorted(start, side="left")
        end_pos = min(start_pos + window_bars, len(execution))
        candidates = execution.index[start_pos:end_pos][condition.iloc[start_pos:end_pos].to_numpy()]
        if len(candidates):
            events.append(pd.Timestamp(candidates[0]))
    return pd.DatetimeIndex(events).drop_duplicates()


def _greedy_events(frame: pd.DataFrame, signal: pd.Series, horizon: int) -> pd.DatetimeIndex:
    """One position per symbol, with horizon expressed in native 15M bars."""

    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    positions = {timestamp: idx for idx, timestamp in enumerate(frame.index)}
    chosen: list[pd.Timestamp] = []
    last_exit_position = -10**9
    for timestamp in frame.index[mask.to_numpy()]:
        position = positions[timestamp]
        if position > last_exit_position:
            chosen.append(timestamp)
            last_exit_position = position + horizon
    return pd.DatetimeIndex(chosen)


def _pnl_series(frame: pd.DataFrame, signal: pd.Series) -> pd.Series:
    config = EventStudyConfig(
        horizon=EXECUTION_HORIZON_15M,
        side="SHORT",
        cost_model="dynamic",
        random_runs=0,
    )
    events = _greedy_events(frame, signal, EXECUTION_HORIZON_15M)
    values = pnl_for_events(frame, events, config)
    return pd.Series(values, index=events[: len(values)], dtype=float)


def _pool(series_map: dict[str, pd.Series]) -> pd.Series:
    return pd.concat([value for value in series_map.values() if not value.empty]).sort_index()


def _periods(pnl: pd.Series) -> dict[str, Any]:
    if pnl.empty:
        empty = summarize_pnl(np.array([], dtype=float))
        return {"last_270d": empty, "last_120d": empty, "holdout_last_30pct": empty}
    end = pnl.index.max()
    holdout_start = pnl.index.min() + (end - pnl.index.min()) * 0.70
    return {
        "last_270d": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=SCOPE_DAYS)].to_numpy(dtype=float)),
        "last_120d": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=120)].to_numpy(dtype=float)),
        "holdout_last_30pct": summarize_pnl(pnl[pnl.index >= holdout_start].to_numpy(dtype=float)),
    }


def _shifted_controls(frames: dict[str, pd.DataFrame], signals: dict[str, pd.Series]) -> dict[str, Any]:
    totals: dict[str, Any] = {}
    for shift in SHIFT_BARS:
        pooled = _pool({symbol: _pnl_series(frames[symbol], signals[symbol].shift(shift)) for symbol in SYMBOLS})
        stats = summarize_pnl(pooled.to_numpy(dtype=float))
        totals[str(shift)] = {"trades": stats["trades"], "total_pnl_bps": stats["total_pnl_bps"], "profit_factor": stats["profit_factor"]}
    return totals


def _random_controls(
    frames: dict[str, pd.DataFrame],
    real_series: dict[str, pd.Series],
    runs: int = RANDOM_RUNS,
) -> dict[str, Any]:
    """Spacing-preserving random controls with equal per-symbol trade counts."""

    rng = np.random.default_rng(20260810)
    totals: list[float] = []
    eligible_by_symbol: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for symbol in SYMBOLS:
        frame = frames[symbol]
        config = EventStudyConfig(horizon=EXECUTION_HORIZON_15M, side="SHORT", cost_model="dynamic", random_runs=0)
        eligible = frame.index[:-EXECUTION_HORIZON_15M - 1]
        values = pnl_for_events(frame, eligible, config)
        eligible_by_symbol[symbol] = (eligible.to_numpy(), np.asarray(values, dtype=float))

    for _ in range(runs):
        sampled_series: dict[str, pd.Series] = {}
        for symbol in SYMBOLS:
            frame = frames[symbol]
            eligible, values = eligible_by_symbol[symbol]
            target = len(real_series[symbol])
            positions = {timestamp: idx for idx, timestamp in enumerate(frame.index)}
            chosen: list[int] = []
            last_exit = -10**9
            for raw_position in rng.permutation(len(eligible)):
                position = positions[eligible[raw_position]]
                if position > last_exit:
                    chosen.append(raw_position)
                    last_exit = position + EXECUTION_HORIZON_15M
                    if len(chosen) >= target:
                        break
            sampled_series[symbol] = pd.Series(values[chosen], index=eligible[chosen], dtype=float)
        totals.append(float(_pool(sampled_series).sum()))
    quantiles = pd.Series(totals)
    return {
        "runs": runs,
        "same_trade_count": {symbol: len(real_series[symbol]) for symbol in SYMBOLS},
        "total_pnl_bps": {
            "p05": float(quantiles.quantile(0.05)),
            "p50": float(quantiles.quantile(0.50)),
            "p90": float(quantiles.quantile(0.90)),
            "p95": float(quantiles.quantile(0.95)),
        },
    }


def _evaluate_candidate(
    frames: dict[str, pd.DataFrame],
    signals: dict[str, pd.Series],
    source_counts: dict[str, int],
    trigger_name: str,
    zone_name: str,
    random_runs: int = RANDOM_RUNS,
) -> dict[str, Any]:
    real_by_symbol = {symbol: _pnl_series(frames[symbol], signals[symbol]) for symbol in SYMBOLS}
    pooled = _pool(real_by_symbol)
    full = summarize_pnl(pooled.to_numpy(dtype=float))
    periods = _periods(pooled)
    shifted = _shifted_controls(frames, signals)
    real_total = full["total_pnl_bps"]
    better_shifted = [key for key, row in shifted.items() if real_total is not None and row["total_pnl_bps"] is not None and row["total_pnl_bps"] >= real_total]
    randoms = _random_controls(frames, real_by_symbol, runs=random_runs)
    random_p90 = randoms["total_pnl_bps"]["p90"]
    wf = _walk_forward(pooled, windows=6)
    mc = _monte_carlo(pooled, runs=random_runs, seed=20260810)
    stress = _scenario_stress(pooled)
    failed: list[str] = []
    if full["trades"] < 80:
        failed.append("trades_below_80")
    if full["profit_factor"] is None or full["profit_factor"] < 1.20:
        failed.append("profit_factor_below_1p20")
    if periods["last_270d"]["total_pnl_bps"] is None or periods["last_270d"]["total_pnl_bps"] <= 0:
        failed.append("last270_not_positive")
    if periods["last_120d"]["total_pnl_bps"] is None or periods["last_120d"]["total_pnl_bps"] <= 0:
        failed.append("last120_not_positive")
    if periods["holdout_last_30pct"]["total_pnl_bps"] is None or periods["holdout_last_30pct"]["total_pnl_bps"] <= 0:
        failed.append("holdout_not_positive")
    if better_shifted:
        failed.append("shifted_control_competitive")
    if real_total is None or random_p90 is None or real_total <= random_p90:
        failed.append("random_p90_not_beaten")
    if wf["status"] != "PASS":
        failed.append("walk_forward")
    if mc["status"] != "PASS":
        failed.append("monte_carlo")
    if stress["status"] != "PASS":
        failed.append("cost_stress")
    return {
        "zone": zone_name,
        "trigger": trigger_name,
        "side": "SHORT",
        "execution_contract": "closed 1H zone at t -> wait until t+1h -> first 15M trigger in next 1h -> next 15M open -> 16h exit",
        "source_1h_signals": source_counts,
        "per_symbol": {symbol: summarize_pnl(series.to_numpy(dtype=float)) for symbol, series in real_by_symbol.items()},
        "full": full,
        "periods": periods,
        "shifted_controls": shifted,
        "better_shifted": better_shifted,
        "random_controls": randoms,
        "walk_forward": wf,
        "monte_carlo": mc,
        "scenario_stress": stress,
        "failed": failed,
        "decision": "PASSING_RESEARCH_GATES" if not failed else "RESEARCH_MORE",
    }


def build_report(
    *,
    zones: tuple[str, ...] | None = None,
    triggers: tuple[str, ...] | None = None,
    random_runs: int = RANDOM_RUNS,
) -> dict[str, Any]:
    frames: dict[str, pd.DataFrame] = {}
    hourly: dict[str, pd.DataFrame] = {}
    masks: dict[str, dict[str, pd.Series]] = {}
    for symbol in SYMBOLS:
        frame = _features(symbol)
        scope_start = frame.index.max() - pd.Timedelta(days=SCOPE_DAYS)
        hourly[symbol] = frame.loc[frame.index >= scope_start].copy()
        frames[symbol] = _resample_15m(symbol, scope_start)
        masks[symbol] = _source_masks(hourly[symbol])

    trigger_names = {
        "vwap_delta_15m": "vwap_delta_short",
        "delta_flip_15m": "delta_flip_short",
        "mss3_delta_15m": "mss3_short",
        "vwap_cross_15m": "vwap_cross_short",
    }
    rows: list[dict[str, Any]] = []
    zone_names = zones or (
        "state_near_low_short",
        "trend_lower_mid_pullback_short",
        "trend_mid_pullback_short",
    )
    trigger_selection = triggers or tuple(trigger_names)
    for zone_name in zone_names:
        for trigger_name in trigger_selection:
            trigger_col = trigger_names[trigger_name]
            signals: dict[str, pd.Series] = {}
            counts: dict[str, int] = {}
            for symbol in SYMBOLS:
                events = _trigger_events(hourly[symbol], frames[symbol], masks[symbol][zone_name], trigger_col)
                signal = pd.Series(False, index=frames[symbol].index)
                signal.loc[events] = True
                signals[symbol] = signal
                counts[symbol] = int(masks[symbol][zone_name].sum())
            rows.append(_evaluate_candidate(frames, signals, counts, trigger_name, zone_name, random_runs=random_runs))
    return {
        "schema_version": "high_vol_causal_continuation_lab_v1",
        "report": "CAUSAL_HIGH_VOL_CONTINUATION_15M_RESEARCH",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "scope": {
            "symbols": list(SYMBOLS),
            "lookback_days": SCOPE_DAYS,
            "execution_timeframe": "15m resampled from closed 5m klines",
            "horizon_bars": EXECUTION_HORIZON_15M,
            "window_bars": EXECUTION_WINDOW_15M,
            "hourly_timestamp_contract": "timestamp is candle open; zone is actionable only after +1h",
            "cost_model": "dynamic liquidity-aware round-trip estimate",
        },
        "results": rows,
        "summary": {
            "passing_rows": [
                {"zone": row["zone"], "trigger": row["trigger"]}
                for row in rows
                if row["decision"] == "PASSING_RESEARCH_GATES"
            ],
            "warning": "No result is live-eligible; a positive raw row with failed shifted/WF controls remains RESEARCH_MORE.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/high_vol_causal_continuation_lab_report.json")
    parser.add_argument("--zones", nargs="*", default=None)
    parser.add_argument("--triggers", nargs="*", default=None)
    parser.add_argument("--random-runs", type=int, default=RANDOM_RUNS)
    args = parser.parse_args()
    report = build_report(
        zones=tuple(args.zones) if args.zones else None,
        triggers=tuple(args.triggers) if args.triggers else None,
        random_runs=args.random_runs,
    )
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
