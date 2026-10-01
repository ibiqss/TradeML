# -*- coding: utf-8 -*-
"""Liquidity/microstructure sniper motif lab for 1h research.

Tests three mechanism-first motifs:

1. Fake breakout via taker starvation.
2. Overextension VWAP snap.
3. Double sweep exhaustion.

Research-only. No blueprint, strategy candidate, approved strategy, or live
configuration is produced.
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

from analysis.feature_layer import build_feature_frame  # noqa: E402
from analysis.liquidity_context import add_liquidity_context  # noqa: E402
from analysis.microstructure_features import add_microstructure_context  # noqa: E402
from analysis.strategy_factory.absorption_portfolio_validation import (  # noqa: E402
    _monte_carlo,
    _scenario_stress,
    _walk_forward,
)
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.motif_backtest import MotifBacktestConfig, run_motif_backtest, summarize_motif_trades  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
RECENT_DAYS = 180
HOLDOUT_DAYS = 120
RANDOM_RUNS = 100
SHIFT_BARS = (-8, -4, -2, -1, 1, 2, 4, 8)
INITIAL_CAPITAL = 10_000.0


@dataclass(frozen=True)
class SniperSpec:
    name: str
    symbol: str
    side: str
    exit_bars: int
    trapped_actor: str
    observable_pressure: str
    release_trigger: str
    trade: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def build_sniper_frame(symbol: str, data_dir: str | Path = "data/historical") -> pd.DataFrame:
    raw = load_historical_ohlcv(symbol, Path(data_dir), timeframe="1h", index=True)
    frame = build_feature_frame(raw)
    frame = add_microstructure_context(frame, symbol=symbol)
    frame = add_liquidity_context(frame)
    frame["range_expansion_ratio"] = frame["range_expansion_ratio"].replace([np.inf, -np.inf], np.nan)
    frame["micro_large_share_50k_median_96"] = frame["micro_large_trade_share_50k"].rolling(96, min_periods=48).median().shift(1)
    frame["micro_trade_count_p90_96"] = frame["micro_agg_trade_count"].rolling(96, min_periods=48).quantile(0.90).shift(1)
    frame["micro_delta_abs_rolling_median_96"] = frame["micro_agg_delta_ratio"].abs().rolling(96, min_periods=48).median().shift(1)
    frame["prev_upper_liquidity"] = frame[["prev_day_high", "prior_session_high", "session_high_so_far", "last_swing_high"]].min(axis=1)
    frame["prev_lower_liquidity"] = frame[["prev_day_low", "prior_session_low", "session_low_so_far", "last_swing_low"]].max(axis=1)
    frame["upper_liquidity_break"] = frame["high"] > frame["prev_upper_liquidity"]
    frame["lower_liquidity_break"] = frame["low"] < frame["prev_lower_liquidity"]
    frame["same_bar_double_sweep"] = frame["upper_liquidity_break"] & frame["lower_liquidity_break"]
    frame["two_bar_double_sweep"] = (
        (frame["upper_liquidity_break"] & frame["lower_liquidity_break"].shift(1).fillna(False))
        | (frame["lower_liquidity_break"] & frame["upper_liquidity_break"].shift(1).fillna(False))
    )
    frame["double_sweep_state"] = frame["same_bar_double_sweep"] | frame["two_bar_double_sweep"]
    return frame


def _quiet_break_after_double_sweep(frame: pd.DataFrame, side: str) -> pd.Series:
    state = frame["double_sweep_state"].shift(1).fillna(False)
    quiet = frame["volume"].lt(frame["volume_sma_20"]) & frame["range_expansion_ratio"].lt(1.10)
    if side == "LONG":
        return state & quiet & (frame["close"] > frame["high"].shift(1)) & (frame["micro_agg_delta_ratio"] >= -0.05)
    return state & quiet & (frame["close"] < frame["low"].shift(1)) & (frame["micro_agg_delta_ratio"] <= 0.05)


def sniper_specs() -> list[SniperSpec]:
    specs: list[SniperSpec] = []
    for symbol in SYMBOLS:
        specs.extend(
            [
                SniperSpec(
                    name="fake_breakout_taker_starvation_short",
                    symbol=symbol,
                    side="SHORT",
                    exit_bars=16,
                    trapped_actor="breakout long chasers above visible highs",
                    observable_pressure="price breaks upper liquidity while aggTrade delta is non-bullish",
                    release_trigger="breakout candle closes weak with upper rejection",
                    trade="SHORT because the breakout lacks aggressive taker buy confirmation",
                    fn=lambda f: f["microstructure_available"]
                    & f["upper_liquidity_break"]
                    & (f["close_location_pct"] <= 0.40)
                    & (f["upper_wick_to_range"] >= 0.35)
                    & (f["micro_agg_delta_ratio"] <= 0.0)
                    & (f["taker_buy_ratio"] <= 0.52),
                ),
                SniperSpec(
                    name="fake_breakdown_taker_starvation_long",
                    symbol=symbol,
                    side="LONG",
                    exit_bars=16,
                    trapped_actor="breakdown short chasers below visible lows",
                    observable_pressure="price breaks lower liquidity while aggTrade delta is non-bearish",
                    release_trigger="breakdown candle closes strong with lower rejection",
                    trade="LONG because the breakdown lacks aggressive taker sell confirmation",
                    fn=lambda f: f["microstructure_available"]
                    & f["lower_liquidity_break"]
                    & (f["close_location_pct"] >= 0.60)
                    & (f["lower_wick_to_range"] >= 0.35)
                    & (f["micro_agg_delta_ratio"] >= 0.0)
                    & (f["taker_buy_ratio"] >= 0.48),
                ),
                SniperSpec(
                    name="overextension_vwap_snap_short",
                    symbol=symbol,
                    side="SHORT",
                    exit_bars=16,
                    trapped_actor="retail momentum chasers after upside overextension",
                    observable_pressure="previous bar was far above VWAP with high ATR but low 50k large-trade share",
                    release_trigger="current bar loses VWAP/acceptance after the overextension",
                    trade="SHORT because large traders did not sponsor the upside extension",
                    fn=lambda f: (f["vwap_z_96"].shift(1) >= 2.0)
                    & (f["atr_pct_rank_200"].shift(1) >= 0.70)
                    & (f["range_expansion_ratio"].shift(1) >= 1.20)
                    & (f["micro_large_trade_share_50k"].shift(1) <= f["micro_large_share_50k_median_96"].shift(1))
                    & (f["close"] < f["vwap_96"])
                    & (f["close_location_pct"] <= 0.45),
                ),
                SniperSpec(
                    name="overextension_vwap_snap_long",
                    symbol=symbol,
                    side="LONG",
                    exit_bars=16,
                    trapped_actor="retail downside chasers after downside overextension",
                    observable_pressure="previous bar was far below VWAP with high ATR but low 50k large-trade share",
                    release_trigger="current bar reclaims VWAP/acceptance after the overextension",
                    trade="LONG because large traders did not sponsor the downside extension",
                    fn=lambda f: (f["vwap_z_96"].shift(1) <= -2.0)
                    & (f["atr_pct_rank_200"].shift(1) >= 0.70)
                    & (f["range_expansion_ratio"].shift(1) >= 1.20)
                    & (f["micro_large_trade_share_50k"].shift(1) <= f["micro_large_share_50k_median_96"].shift(1))
                    & (f["close"] > f["vwap_96"])
                    & (f["close_location_pct"] >= 0.55),
                ),
                SniperSpec(
                    name="double_sweep_exhaustion_quiet_break_long",
                    symbol=symbol,
                    side="LONG",
                    exit_bars=16,
                    trapped_actor="both-side liquidity participants after chaotic sweep",
                    observable_pressure="same/adjacent bars sweep both upper and lower liquidity with high trade count but neutral delta",
                    release_trigger="after one quiet bar, price breaks upward",
                    trade="LONG in the first quiet directional break after double-sided exhaustion",
                    fn=lambda f: _quiet_break_after_double_sweep(f, "LONG")
                    & (f["micro_agg_trade_count"].shift(1) > f["micro_trade_count_p90_96"].shift(1))
                    & (f["micro_agg_delta_ratio"].shift(1).abs() <= f["micro_delta_abs_rolling_median_96"].shift(1)),
                ),
                SniperSpec(
                    name="double_sweep_exhaustion_quiet_break_short",
                    symbol=symbol,
                    side="SHORT",
                    exit_bars=16,
                    trapped_actor="both-side liquidity participants after chaotic sweep",
                    observable_pressure="same/adjacent bars sweep both upper and lower liquidity with high trade count but neutral delta",
                    release_trigger="after one quiet bar, price breaks downward",
                    trade="SHORT in the first quiet directional break after double-sided exhaustion",
                    fn=lambda f: _quiet_break_after_double_sweep(f, "SHORT")
                    & (f["micro_agg_trade_count"].shift(1) > f["micro_trade_count_p90_96"].shift(1))
                    & (f["micro_agg_delta_ratio"].shift(1).abs() <= f["micro_delta_abs_rolling_median_96"].shift(1)),
                ),
            ]
        )
    return specs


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


def _recent_trades(trades: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    if trades.empty:
        return trades
    return trades[pd.to_datetime(trades["signal_time"]) >= start].copy()


def _summary(trades: pd.DataFrame, start: pd.Timestamp | None = None) -> dict[str, Any]:
    sub = trades if start is None else _recent_trades(trades, start)
    return summarize_motif_trades(sub, INITIAL_CAPITAL)


def _pnl_series(trades: pd.DataFrame) -> pd.Series:
    if trades.empty:
        return pd.Series(index=pd.DatetimeIndex([], name="signal_time"), dtype=float)
    out = trades.copy()
    out["signal_time"] = pd.to_datetime(out["signal_time"])
    return pd.Series(out["pnl"].to_numpy(dtype=float), index=out["signal_time"]).sort_index()


def _shifted_controls(frame: pd.DataFrame, signal: pd.Series, spec: SniperSpec, recent_start: pd.Timestamp, real_pnl: float | None) -> dict[str, Any]:
    shifted = {}
    for shift in SHIFT_BARS:
        shifted_signal = signal.shift(shift).fillna(False).astype(bool)
        _, trades = run_motif_backtest(frame, shifted_signal, default_side=spec.side, config=_motif_config(spec.exit_bars))
        shifted[str(shift)] = _summary(trades, recent_start)
    better = [
        key
        for key, value in shifted.items()
        if real_pnl is not None and value.get("total_pnl") is not None and value["total_pnl"] >= real_pnl
    ]
    return {"better_shifted": better, "shifted": shifted}


def _random_controls(frame: pd.DataFrame, signal: pd.Series, spec: SniperSpec, recent_start: pd.Timestamp, real_pnl: float | None) -> dict[str, Any]:
    real_n = int((signal.fillna(False).astype(bool) & (signal.index >= recent_start)).sum())
    eligible = frame.index[(frame.index >= recent_start) & (frame.index < frame.index.max() - pd.Timedelta(hours=spec.exit_bars + 1))]
    if real_n <= 0 or len(eligible) <= real_n:
        return {"runs": 0, "status": "FAIL", "total_pnl": {"p90": None}}
    rng = np.random.default_rng(20260527)
    totals = []
    for _ in range(RANDOM_RUNS):
        sampled = pd.Index(rng.choice(eligible.to_numpy(), size=real_n, replace=False))
        random_signal = pd.Series(False, index=frame.index)
        random_signal.loc[sampled] = True
        _, trades = run_motif_backtest(frame, random_signal, default_side=spec.side, config=_motif_config(spec.exit_bars))
        totals.append(_summary(trades, recent_start)["total_pnl"])
    vals = pd.Series(totals).dropna()
    p90 = float(vals.quantile(0.90)) if len(vals) else None
    return {
        "runs": RANDOM_RUNS,
        "same_recent_signal_count": real_n,
        "status": "PASS" if p90 is not None and real_pnl is not None and real_pnl > p90 else "FAIL",
        "total_pnl": {
            "p10": float(vals.quantile(0.10)) if len(vals) else None,
            "p50": float(vals.quantile(0.50)) if len(vals) else None,
            "p90": p90,
            "p95": float(vals.quantile(0.95)) if len(vals) else None,
        },
    }


def _monthly(trades: pd.DataFrame, start: pd.Timestamp) -> dict[str, Any]:
    sub = _recent_trades(trades, start)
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
        return "SNIPER_MOTIF_PASS_RESEARCH_ONLY", []
    if recent["total_pnl"] > 0:
        return "SNIPER_MOTIF_RESEARCH_MORE", failed
    return "SNIPER_MOTIF_KILL", failed


def evaluate_spec(frame: pd.DataFrame, spec: SniperSpec) -> dict[str, Any]:
    signal = spec.fn(frame).fillna(False).astype(bool)
    summary, trades = run_motif_backtest(frame, signal, default_side=spec.side, config=_motif_config(spec.exit_bars))
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = frame.index.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    recent = _summary(trades, recent_start)
    pnl = _pnl_series(trades)
    recent_pnl = pnl[pnl.index >= recent_start] if not pnl.empty else pnl
    row: dict[str, Any] = {
        "symbol": spec.symbol,
        "name": spec.name,
        "side": spec.side,
        "exit_bars": spec.exit_bars,
        "definition": {
            "trapped_actor": spec.trapped_actor,
            "observable_pressure": spec.observable_pressure,
            "release_trigger": spec.release_trigger,
            "trade": spec.trade,
        },
        "signal_count_full": int(signal.sum()),
        "full": summary,
        "recent_180d": recent,
        "recent_120d": _summary(trades, holdout_start),
        "monthly_recent": _monthly(trades, recent_start),
        "shifted_controls": _shifted_controls(frame, signal, spec, recent_start, recent["total_pnl"]),
        "random_controls": _random_controls(frame, signal, spec, recent_start, recent["total_pnl"]),
        "walk_forward_recent": _walk_forward(recent_pnl, windows=6),
        "monte_carlo_recent": _monte_carlo(recent_pnl, runs=500),
        "scenario_stress_recent": _scenario_stress(recent_pnl),
    }
    decision, failed = _classify(row)
    row["decision"] = decision
    row["failed_checks"] = failed
    return row


def build_report(symbols: tuple[str, ...] = SYMBOLS) -> dict[str, Any]:
    frames = {symbol: build_sniper_frame(symbol) for symbol in symbols}
    specs = [spec for spec in sniper_specs() if spec.symbol in symbols]
    results = [evaluate_spec(frames[spec.symbol], spec) for spec in specs]
    results.sort(
        key=lambda row: (
            row["decision"] != "SNIPER_MOTIF_PASS_RESEARCH_ONLY",
            -(row["recent_180d"].get("total_pnl") or -10**9),
        )
    )
    return {
        "schema_version": "sniper_motif_mine_lab_v1",
        "report": "SOL_BTC_ETH_1H_LIQUIDITY_MICRO_SNIPER_MOTIFS",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "recent_days": RECENT_DAYS,
        "holdout_days": HOLDOUT_DAYS,
        "contract": "motif-native: N signal -> N+1 open, fixed-time exit, no trailing, non-overlap",
        "results": results,
        "summary": {
            "passed": [row["symbol"] + "::" + row["name"] for row in results if row["decision"] == "SNIPER_MOTIF_PASS_RESEARCH_ONLY"],
            "research_more": [row["symbol"] + "::" + row["name"] for row in results if row["decision"] == "SNIPER_MOTIF_RESEARCH_MORE"],
            "killed": [row["symbol"] + "::" + row["name"] for row in results if row["decision"] == "SNIPER_MOTIF_KILL"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Liquidity/microstructure sniper motif lab")
    parser.add_argument("--save", default="analysis/reports/sniper_motif_mine_lab_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    print(f"{report['report']} | rows={len(report['results'])}")
    for row in report["results"]:
        recent = row["recent_180d"]
        print(
            f"{row['symbol']} {row['name']}: {row['decision']} "
            f"trades={recent['trades']} pnl={recent['total_pnl_pct']} "
            f"PF={recent['profit_factor']} failed={','.join(row['failed_checks'])}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
