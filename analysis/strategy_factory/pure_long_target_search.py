# -*- coding: utf-8 -*-
"""Pure coin-based long target search for SOL/BTC/ETH 1h.

Goal: search from a clean long-only library for regime-focused, unlevered,
per-coin long strategies that can approach or exceed +200% in the recent
180-day regime.

This is deliberately separate from the successful short portfolio. It does not
invert short signals, write live configs, create approved strategies, or create
strategy candidates.
"""

from __future__ import annotations

import argparse
import itertools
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

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.cross_asset_sniper_validation import build_asset_frame  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
RECENT_DAYS = 180
HOLDOUT_DAYS = 120
TARGET_RETURN_PCT = 200.0
INITIAL_CAPITAL = 10_000.0
FEE_BPS_ROUND_TRIP = 10.0
SLIPPAGE_BPS_PER_SIDE = 5.0
EXTRA_STRESS_BPS = 20.0
DELAY_GRID = (0, 1, 2, 3, 4, 5, 6, 8)
EXIT_GRID = (8, 12, 16, 20, 24, 32, 48, 72)
EXIT_MODELS = ("fixed", "mid20_or_fixed", "ema21_or_fixed", "mid20_stop_low20_or_fixed")
TOP_SCREEN_PER_SYMBOL = 24
TOP_BACKTEST_PER_SYMBOL = 4
RANDOM_RUNS = 30
SHIFT_BARS = (-4, -2, -1, 1, 2, 4)

_FRAME_CACHE: dict[str, pd.DataFrame] = {}


@dataclass(frozen=True)
class LongMotif:
    name: str
    mechanism: str
    fn: Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True)
class RegimeFilter:
    name: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return num / den.replace(0.0, np.nan)


def frame_for(symbol: str) -> pd.DataFrame:
    if symbol in _FRAME_CACHE:
        return _FRAME_CACHE[symbol]
    out = build_asset_frame(symbol).sort_index().copy()
    out["ema21"] = out["close"].ewm(span=21, adjust=False, min_periods=21).mean()
    out["range_expansion"] = out["range"] / out["range"].rolling(20, min_periods=5).mean()
    rng20 = (out["high20_prev"] - out["low20_prev"]).replace(0.0, np.nan)
    out["position20"] = (out["close"] - out["low20_prev"]) / rng20
    out["mid20"] = (out["high20_prev"] + out["low20_prev"]) / 2.0
    out["dist_mid_atr"] = (out["close"] - out["mid20"]) / out["atr14"].replace(0.0, np.nan)
    out["trend_up"] = (out["ema55"] > out["ema200"]) & (out["close"] > out["ema55"])
    out["close_above_ema55"] = out["close"] > out["ema55"]
    out["delta3_prev"] = out["delta_ratio"].rolling(3, min_periods=3).sum().shift(1)
    out["large_delta3_10k_prev"] = out["large_delta_ratio_10k"].rolling(3, min_periods=3).sum().shift(1)
    out["higher_low_4"] = out["low"] > out["low"].rolling(4, min_periods=4).min().shift(1)
    out["prior6_low"] = out["low"].rolling(6, min_periods=4).min().shift(1)
    out["prior6_high"] = out["high"].rolling(6, min_periods=4).max().shift(1)
    out["ema21_touch"] = (out["low"] <= out["ema21"] * 1.006) & (out["high"] >= out["ema21"] * 0.994)
    _FRAME_CACHE[symbol] = out
    return out


def long_motifs() -> tuple[LongMotif, ...]:
    return (
        LongMotif(
            "asia_high_close_calm_acceptance",
            "Asia high close with participation, but without chaotic range expansion.",
            lambda f: (f["session"] == "Asia")
            & (f["close_location"] >= 0.65)
            & (f["rvol20"] >= 0.80)
            & (f["rvol20"] <= 1.80)
            & (f["range_expansion"] <= 1.40),
        ),
        LongMotif(
            "asia_high_close_rvol_continuation",
            "Asia high close plus volume participation continues rather than instantly mean-reverts.",
            lambda f: (f["session"] == "Asia") & (f["close_location"] >= 0.622539) & (f["rvol20"] >= 1.0),
        ),
        LongMotif(
            "asia_calm_higher_low_acceptance",
            "Asia session forms a higher low and closes strong in a non-chaotic bar.",
            lambda f: (f["session"] == "Asia")
            & f["higher_low_4"]
            & (f["close_location"] >= 0.60)
            & (f["rvol20"] >= 0.70)
            & (f["range_expansion"] <= 1.35),
        ),
        LongMotif(
            "trend_pullback_buyer_reclaim",
            "Uptrend pullback touches EMA21 and reclaims with buyer participation.",
            lambda f: f["trend_up"]
            & f["ema21_touch"]
            & (f["close"] > f["ema21"])
            & (f["close_location"] >= 0.55)
            & (f["taker_buy_ratio"] >= 0.50),
        ),
        LongMotif(
            "trend_pullback_calm_continuation",
            "Uptrend middle-range pullback continues when the bar closes strong without expansion panic.",
            lambda f: f["trend_up"]
            & (f["position20"].between(0.35, 0.80))
            & (f["range_expansion"] <= 1.10)
            & (f["close_location"] >= 0.55),
        ),
        LongMotif(
            "lower_sweep_reclaim_rvol",
            "Lower-range sweep/reclaim traps sellers with enough participation.",
            lambda f: (f["low"] < f["low20_prev"])
            & (f["close"] > f["low20_prev"])
            & (f["close_location"] >= 0.60)
            & (f["rvol20"] >= 0.70),
        ),
        LongMotif(
            "non_asia_deep_reclaim",
            "Non-Asia downside liquidity sweep reclaims with strong close.",
            lambda f: (f["session"] != "Asia")
            & (f["low"] < f["low20_prev"])
            & (f["close"] > f["low20_prev"])
            & (f["close_location"] >= 0.70)
            & (f["rvol20"] >= 0.85),
        ),
        LongMotif(
            "large_sell_absorption_reclaim_10k",
            "Large 10k sellers hit lows, but price reclaims the swept level.",
            lambda f: (f["agg_large_sell_quote_10k"] > f["sell_p90_10k_240"])
            & (f["large_delta_ratio_10k"] < -0.03)
            & (
                ((f["low"] < f["low20_prev"]) & (f["close"] > f["low20_prev"]))
                | ((f["low"] < f["low50_prev"]) & (f["close"] > f["low50_prev"]))
                | ((f["low"] < f["prev_low"]) & (f["close"] > f["prev_low"]))
            )
            & (f["close_location"] >= 0.55),
        ),
        LongMotif(
            "large_sell_absorption_reclaim_50k",
            "Large 50k sellers fail to hold a lower-range breakdown.",
            lambda f: (f["agg_large_sell_quote_50k"] > f["large_sell_p95_240"])
            & (f["large_delta_ratio_50k"] < -0.02)
            & (f["low"] < f["low20_prev"])
            & (f["close"] > f["low20_prev"])
            & (f["close_location"] >= 0.55),
        ),
        LongMotif(
            "delta_flip_after_sell_pressure",
            "Three-bar sell pressure flips positive on a green recovery candle.",
            lambda f: (f["delta3_prev"] <= -0.25)
            & (f["delta_ratio"] > 0.0)
            & (f["close"] > f["open"])
            & (f["close_location"] >= 0.50),
        ),
        LongMotif(
            "lower_flush_exhaustion_reclaim",
            "Lower-range flush with range expansion closes back off the lows.",
            lambda f: (f["position20"] <= 0.20)
            & (f["range_expansion"] >= 1.0)
            & (f["close_location"] >= 0.55)
            & (f["delta_ratio"] > -0.08),
        ),
        LongMotif(
            "buy_acceptance_breakout",
            "Large buy flow is accepted above local highs instead of rejected.",
            lambda f: (f["agg_large_buy_quote_50k"] > f["large_buy_p95_240"])
            & (f["close"] > f["high20_prev"])
            & (f["range_expansion"] >= 1.05)
            & (f["close_location"] >= 0.60)
            & (f["taker_buy_ratio"] >= 0.52),
        ),
        LongMotif(
            "high_breakout_acceptance",
            "Clean local-high acceptance with volume and buyer participation.",
            lambda f: (f["close"] > f["high20_prev"])
            & (f["rvol20"] >= 1.0)
            & (f["close_location"] >= 0.65)
            & (f["taker_buy_ratio"] >= 0.51),
        ),
        LongMotif(
            "quiet_lower_reversion",
            "Quiet lower-range stretch snaps back without panic expansion.",
            lambda f: (f["position20"] <= 0.30)
            & (f["range_expansion"] <= 0.85)
            & (f["close_location"] >= 0.45),
        ),
        LongMotif(
            "europe_open_reclaim",
            "Europe session lower sweep reclaims with positive taker flow.",
            lambda f: (f["session"] == "Europe")
            & (f["low"] < f["low20_prev"])
            & (f["close"] > f["open"])
            & (f["close_location"] >= 0.60)
            & (f["taker_buy_ratio"] >= 0.50),
        ),
    )


def regime_filters() -> tuple[RegimeFilter, ...]:
    return (
        RegimeFilter("all", lambda f: pd.Series(True, index=f.index)),
        RegimeFilter("atr_le_080", lambda f: f["atr_rank_240"] <= 0.80),
        RegimeFilter("atr_mid_020_080", lambda f: f["atr_rank_240"].between(0.20, 0.80)),
        RegimeFilter("calm_range_le_140", lambda f: f["range_expansion"] <= 1.40),
        RegimeFilter("rvol_le_180", lambda f: f["rvol20"] <= 1.80),
        RegimeFilter("trend_up", lambda f: f["trend_up"]),
        RegimeFilter("close_above_ema55", lambda f: f["close_above_ema55"]),
        RegimeFilter("session_asia", lambda f: f["session"] == "Asia"),
        RegimeFilter("session_not_europe", lambda f: f["session"] != "Europe"),
    )


def _apply_delay(signal: pd.Series, delay: int) -> pd.Series:
    return signal.shift(delay).fillna(False).astype(bool)


def _forward_net_bps(frame: pd.DataFrame, exit_bars: int) -> pd.Series:
    entry_raw = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    exit_raw = pd.to_numeric(frame["close"], errors="coerce").shift(-exit_bars)
    entry = entry_raw * (1.0 + SLIPPAGE_BPS_PER_SIDE / 10000.0)
    exit_price = exit_raw * (1.0 - SLIPPAGE_BPS_PER_SIDE / 10000.0)
    return (exit_price - entry) / entry * 10000.0 - FEE_BPS_ROUND_TRIP


def _profit_factor(values: pd.Series) -> float | None:
    wins = float(values[values > 0].sum())
    losses = abs(float(values[values < 0].sum()))
    if losses <= 0.0:
        return None
    return wins / losses


def _drawdown_pct_from_bps(values: pd.Series) -> float:
    if values.empty:
        return 0.0
    equity = 1.0 + (values / 10000.0).cumsum()
    dd = (equity.cummax() - equity) / equity.cummax().replace(0.0, np.nan)
    return float(dd.max() * 100.0) if dd.notna().any() else 0.0


def _series_stats(values: pd.Series) -> dict[str, Any]:
    vals = pd.to_numeric(values, errors="coerce").dropna()
    if vals.empty:
        return {
            "trades": 0,
            "total_bps": 0.0,
            "return_pct": 0.0,
            "avg_bps": None,
            "profit_factor": None,
            "win_rate": None,
            "max_drawdown_pct": 0.0,
        }
    return {
        "trades": int(len(vals)),
        "total_bps": float(vals.sum()),
        "return_pct": float(vals.sum() / 100.0),
        "avg_bps": float(vals.mean()),
        "profit_factor": _profit_factor(vals),
        "win_rate": float((vals > 0).mean()),
        "max_drawdown_pct": _drawdown_pct_from_bps(vals),
    }


def _window_values(values: pd.Series, start: pd.Timestamp) -> pd.Series:
    return values[values.index >= start].sort_index()


def screen_symbol(symbol: str) -> list[dict[str, Any]]:
    frame = frame_for(symbol)
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = frame.index.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    rows: list[dict[str, Any]] = []
    filters = regime_filters()
    motifs = long_motifs()
    forward_cache = {exit_bars: _forward_net_bps(frame, exit_bars) for exit_bars in EXIT_GRID}
    for motif in motifs:
        base = motif.fn(frame).fillna(False).astype(bool)
        for flt in filters:
            filtered_base = base & flt.fn(frame).fillna(False).astype(bool)
            if int((filtered_base & (frame.index >= recent_start)).sum()) < 8:
                continue
            for delay in DELAY_GRID:
                signal = _apply_delay(filtered_base, delay)
                for exit_bars in EXIT_GRID:
                    pnl = forward_cache[exit_bars].reindex(frame.index[signal]).dropna()
                    if pnl.empty:
                        continue
                    recent = _series_stats(_window_values(pnl, recent_start))
                    holdout = _series_stats(_window_values(pnl, holdout_start))
                    if recent["trades"] < 12 or recent["return_pct"] <= 0 or (recent["profit_factor"] or 0.0) < 1.05:
                        continue
                    score = (
                        recent["return_pct"] * 100.0
                        + holdout["return_pct"] * 35.0
                        + ((recent["profit_factor"] or 0.0) - 1.0) * 100.0
                        - recent["max_drawdown_pct"] * 15.0
                    )
                    rows.append(
                        {
                            "symbol": symbol,
                            "motif": motif.name,
                            "filter": flt.name,
                            "delay_bars": int(delay),
                            "exit_bars": int(exit_bars),
                            "mechanism": motif.mechanism,
                            "event_screen": {
                                "full": _series_stats(pnl),
                                "recent_180d": recent,
                                "recent_120d": holdout,
                            },
                            "score": float(score),
                        }
                    )
    rows.sort(key=lambda row: row["score"], reverse=True)
    return rows


def _fill_prices(frame: pd.DataFrame, signal_idx: int, exit_bars: int, exit_model: str = "fixed") -> dict[str, Any] | None:
    entry_i = signal_idx + 1
    exit_i = min(entry_i + exit_bars, len(frame) - 1)
    if entry_i >= len(frame) or exit_i >= len(frame):
        return None
    entry = float(frame["open"].iloc[entry_i]) * (1.0 + SLIPPAGE_BPS_PER_SIDE / 10000.0)
    raw_exit = float(frame["close"].iloc[exit_i])
    exit_reason = "MAX_TIME"

    target = None
    stop = None
    if exit_model in {"mid20_or_fixed", "mid20_stop_low20_or_fixed"}:
        target_raw = float(frame["mid20"].iloc[signal_idx]) if pd.notna(frame["mid20"].iloc[signal_idx]) else np.nan
        if np.isfinite(target_raw) and target_raw > entry:
            target = target_raw
    if exit_model == "ema21_or_fixed":
        target_raw = float(frame["ema21"].iloc[signal_idx]) if pd.notna(frame["ema21"].iloc[signal_idx]) else np.nan
        if np.isfinite(target_raw) and target_raw > entry:
            target = target_raw
    if exit_model == "mid20_stop_low20_or_fixed":
        stop_raw = float(frame["low20_prev"].iloc[signal_idx]) if pd.notna(frame["low20_prev"].iloc[signal_idx]) else np.nan
        if np.isfinite(stop_raw) and stop_raw < entry:
            stop = stop_raw

    if target is not None or stop is not None:
        path = frame.iloc[entry_i : exit_i + 1]
        for offset, (_, bar) in enumerate(path.iterrows(), start=entry_i):
            hit_stop = stop is not None and float(bar["low"]) <= stop
            hit_target = target is not None and float(bar["high"]) >= target
            if hit_stop and hit_target:
                exit_i = offset
                raw_exit = float(stop)
                exit_reason = "SL"
                break
            if hit_stop:
                exit_i = offset
                raw_exit = float(stop)
                exit_reason = "SL"
                break
            if hit_target:
                exit_i = offset
                raw_exit = float(target)
                exit_reason = "TP"
                break

    exit_price = raw_exit * (1.0 - SLIPPAGE_BPS_PER_SIDE / 10000.0)
    gross_bps = (exit_price - entry) / entry * 10000.0
    net_bps = gross_bps - FEE_BPS_ROUND_TRIP
    path = frame.iloc[entry_i : exit_i + 1]
    mfe = (float(path["high"].max()) - entry) / entry * 10000.0
    mae = (entry - float(path["low"].min())) / entry * 10000.0
    return {
        "signal_time": frame.index[signal_idx],
        "entry_time": frame.index[entry_i],
        "exit_time": frame.index[exit_i],
        "entry_price": entry,
        "exit_price": exit_price,
        "net_return_bps": float(net_bps),
        "pnl": float(INITIAL_CAPITAL * net_bps / 10000.0),
        "mfe_bps": float(max(0.0, mfe)),
        "mae_bps": float(max(0.0, mae)),
        "holding_bars": int(exit_i - entry_i + 1),
        "exit_reason": exit_reason,
    }


def run_non_overlap_backtest(frame: pd.DataFrame, signal: pd.Series, exit_bars: int, exit_model: str = "fixed") -> pd.DataFrame:
    sig = signal.reindex(frame.index).fillna(False).astype(bool).to_numpy()
    rows: list[dict[str, Any]] = []
    i = 0
    while i < len(frame) - exit_bars - 1:
        if not sig[i]:
            i += 1
            continue
        fill = _fill_prices(frame, i, exit_bars, exit_model=exit_model)
        if fill is None:
            break
        rows.append(fill)
        exit_pos = int(frame.index.get_loc(fill["exit_time"]))
        i = exit_pos + 1
    return pd.DataFrame(rows)


def _summarize_trades(trades: pd.DataFrame) -> dict[str, Any]:
    if trades.empty:
        return {
            "trades": 0,
            "total_pnl": 0.0,
            "return_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "max_drawdown_pct": 0.0,
            "avg_mfe_bps": None,
            "avg_mae_bps": None,
            "mfe_mae_ratio": None,
        }
    pnl = pd.to_numeric(trades["pnl"], errors="coerce")
    equity = INITIAL_CAPITAL + pnl.cumsum()
    dd = (equity.cummax() - equity) / equity.cummax().replace(0.0, np.nan)
    avg_mfe = float(pd.to_numeric(trades["mfe_bps"], errors="coerce").mean())
    avg_mae = float(pd.to_numeric(trades["mae_bps"], errors="coerce").mean())
    return {
        "trades": int(len(trades)),
        "total_pnl": float(pnl.sum()),
        "return_pct": float(pnl.sum() / INITIAL_CAPITAL * 100.0),
        "profit_factor": _profit_factor(pd.to_numeric(trades["net_return_bps"], errors="coerce")),
        "win_rate": float((pnl > 0).mean()),
        "max_drawdown_pct": float(dd.max() * 100.0) if dd.notna().any() else 0.0,
        "avg_mfe_bps": avg_mfe,
        "avg_mae_bps": avg_mae,
        "mfe_mae_ratio": float(avg_mfe / avg_mae) if avg_mae > 0 else None,
    }


def _period_trades(trades: pd.DataFrame, days: int) -> pd.DataFrame:
    if trades.empty:
        return trades
    entry = pd.to_datetime(trades["entry_time"])
    return trades[entry >= entry.max() - pd.Timedelta(days=days)].copy()


def _walk_forward(trades: pd.DataFrame, windows: int = 6) -> dict[str, Any]:
    if trades.empty:
        return {"status": "FAIL", "positive_windows": 0, "window_count": windows, "windows": []}
    ordered = trades.sort_values("entry_time").reset_index(drop=True)
    chunks = np.array_split(np.arange(len(ordered)), windows)
    rows = []
    positive = 0
    for idx, chunk in enumerate(chunks, start=1):
        sub = ordered.iloc[chunk].copy()
        stats = _summarize_trades(sub)
        if stats["total_pnl"] > 0:
            positive += 1
        rows.append(
            {
                "window": idx,
                "start": pd.to_datetime(sub["entry_time"]).min().isoformat(),
                "end": pd.to_datetime(sub["entry_time"]).max().isoformat(),
                **stats,
            }
        )
    return {
        "status": "PASS" if positive >= 4 else "FAIL",
        "positive_windows": int(positive),
        "window_count": int(windows),
        "windows": rows,
    }


def _monte_carlo(trades: pd.DataFrame, runs: int = 100, seed: int = 20260615) -> dict[str, Any]:
    vals = pd.to_numeric(trades.get("pnl", pd.Series(dtype=float)), errors="coerce").dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return {"status": "FAIL", "runs": 0}
    rng = np.random.default_rng(seed)
    totals = []
    max_dds = []
    for _ in range(runs):
        sample = rng.choice(vals, size=len(vals), replace=True)
        equity = INITIAL_CAPITAL + np.cumsum(sample)
        peak = np.maximum.accumulate(equity)
        dd = (peak - equity) / np.where(peak == 0, np.nan, peak)
        totals.append(float(sample.sum()))
        max_dds.append(float(np.nanmax(dd) * 100.0) if len(dd) else 0.0)
    total_s = pd.Series(totals)
    dd_s = pd.Series(max_dds)
    return {
        "status": "PASS" if total_s.quantile(0.05) > 0.0 and dd_s.quantile(0.95) <= 30.0 else "FAIL",
        "runs": int(runs),
        "bootstrap_total_pnl": {
            "p05": float(total_s.quantile(0.05)),
            "p50": float(total_s.quantile(0.50)),
            "p95": float(total_s.quantile(0.95)),
        },
        "bootstrap_max_drawdown_pct": {
            "p50": float(dd_s.quantile(0.50)),
            "p95": float(dd_s.quantile(0.95)),
        },
    }


def _stress_trades(trades: pd.DataFrame, extra_bps: float = EXTRA_STRESS_BPS) -> pd.DataFrame:
    out = trades.copy()
    if out.empty:
        return out
    out["net_return_bps"] = pd.to_numeric(out["net_return_bps"], errors="coerce") - float(extra_bps)
    out["pnl"] = INITIAL_CAPITAL * out["net_return_bps"] / 10000.0
    return out


def signal_for_candidate(frame: pd.DataFrame, candidate: dict[str, Any]) -> pd.Series:
    motif = {item.name: item for item in long_motifs()}[candidate["motif"]]
    flt = {item.name: item for item in regime_filters()}[candidate["filter"]]
    base = motif.fn(frame).fillna(False).astype(bool) & flt.fn(frame).fillna(False).astype(bool)
    return _apply_delay(base, int(candidate["delay_bars"]))


def evaluate_candidate(frame: pd.DataFrame, candidate: dict[str, Any], *, run_controls: bool, exit_model: str = "fixed") -> dict[str, Any]:
    signal = signal_for_candidate(frame, candidate)
    trades = run_non_overlap_backtest(frame, signal, int(candidate["exit_bars"]), exit_model=exit_model)
    recent_trades = _period_trades(trades, RECENT_DAYS)
    holdout_trades = _period_trades(trades, HOLDOUT_DAYS)
    stress_recent = _period_trades(_stress_trades(trades), RECENT_DAYS)
    out = {
        **candidate,
        "candidate_type": "single",
        "exit_model": exit_model,
        "non_overlap": {
            "full": _summarize_trades(trades),
            "recent_180d": _summarize_trades(recent_trades),
            "recent_120d": _summarize_trades(holdout_trades),
            "stress_180d_extra_20bps": _summarize_trades(stress_recent),
            "walk_forward_recent": _walk_forward(recent_trades),
            "monte_carlo_recent": _monte_carlo(recent_trades),
        },
    }
    if run_controls:
        out["controls"] = controls_for_signal(frame, signal, int(candidate["exit_bars"]), recent_trades, exit_model=exit_model)
    else:
        out["controls"] = {"status": "NOT_RUN"}
    out["decision"] = classify_candidate(out)
    return out


def controls_for_signal(
    frame: pd.DataFrame,
    signal: pd.Series,
    exit_bars: int,
    real_recent_trades: pd.DataFrame,
    exit_model: str = "fixed",
) -> dict[str, Any]:
    real_return = _summarize_trades(real_recent_trades)["return_pct"]
    shifted: dict[str, Any] = {}
    better = []
    for shift in SHIFT_BARS:
        shifted_trades = run_non_overlap_backtest(
            frame,
            signal.shift(shift).fillna(False).astype(bool),
            exit_bars,
            exit_model=exit_model,
        )
        recent = _summarize_trades(_period_trades(shifted_trades, RECENT_DAYS))
        shifted[str(shift)] = recent
        if recent["return_pct"] >= real_return:
            better.append(str(shift))
    recent_count = int(len(real_recent_trades))
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    eligible = frame.index[
        (frame.index >= recent_start)
        & (frame.index < frame.index.max() - pd.Timedelta(hours=exit_bars + 1))
    ]
    random_returns = []
    if recent_count > 0 and len(eligible) > recent_count:
        rng = np.random.default_rng(20260615)
        for _ in range(RANDOM_RUNS):
            random_signal = pd.Series(False, index=frame.index)
            sampled = rng.choice(eligible.to_numpy(), size=recent_count, replace=False)
            random_signal.loc[pd.to_datetime(sampled)] = True
            random_trades = run_non_overlap_backtest(frame, random_signal, exit_bars, exit_model=exit_model)
            random_returns.append(_summarize_trades(_period_trades(random_trades, RECENT_DAYS))["return_pct"])
    random_s = pd.Series(random_returns, dtype=float)
    random_p90 = float(random_s.quantile(0.90)) if len(random_s) else None
    return {
        "status": "PASS" if not better and random_p90 is not None and real_return > random_p90 else "FAIL",
        "better_or_equal_shifted": better,
        "random_return_pct": {
            "p50": float(random_s.quantile(0.50)) if len(random_s) else None,
            "p90": random_p90,
            "p95": float(random_s.quantile(0.95)) if len(random_s) else None,
        },
        "shifted": shifted,
    }


def classify_candidate(row: dict[str, Any]) -> str:
    recent = row["non_overlap"]["recent_180d"]
    holdout = row["non_overlap"]["recent_120d"]
    stress = row["non_overlap"]["stress_180d_extra_20bps"]
    wf = row["non_overlap"]["walk_forward_recent"]
    mc = row["non_overlap"]["monte_carlo_recent"]
    controls = row.get("controls", {})
    if recent["trades"] < 50:
        return "KILL_SAMPLE_LT_50"
    if recent["return_pct"] >= TARGET_RETURN_PCT:
        if (
            (recent["profit_factor"] or 0.0) >= 1.20
            and holdout["return_pct"] > 0.0
            and stress["return_pct"] > 0.0
            and wf["status"] == "PASS"
            and mc["status"] == "PASS"
            and controls.get("status") == "PASS"
        ):
            return "TARGET_200_VALIDATION_READY_RESEARCH_ONLY"
        return "TARGET_200_RESEARCH_MORE_GATES_FAIL"
    if recent["return_pct"] > 0 and (recent["profit_factor"] or 0.0) >= 1.20:
        return "WATCHLIST_BELOW_200"
    return "KILL_NO_LONG_EDGE"


def _dedupe_screen(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    out = []
    for row in rows:
        key = (row["motif"], row["filter"], row["delay_bars"], row["exit_bars"])
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def evaluate_symbol(symbol: str) -> dict[str, Any]:
    frame = frame_for(symbol)
    screened = _dedupe_screen(screen_symbol(symbol))[:TOP_SCREEN_PER_SYMBOL]
    backtest_pool = screened[:TOP_BACKTEST_PER_SYMBOL]
    singles_fast = [
        evaluate_candidate(frame, row, run_controls=False, exit_model=exit_model)
        for row in backtest_pool
        for exit_model in EXIT_MODELS
    ]
    singles_fast.sort(
        key=lambda row: (
            row["non_overlap"]["recent_180d"]["return_pct"],
            row["non_overlap"]["recent_180d"]["profit_factor"] or 0.0,
        ),
        reverse=True,
    )
    control_ids = {id(row) for row in singles_fast[:2]}
    singles = [
        evaluate_candidate(frame, row, run_controls=True, exit_model=row.get("exit_model", "fixed")) if id(row) in control_ids else row
        for row in singles_fast
    ]

    combo_rows = evaluate_mixed_single_position_strategies(frame, singles_fast[:12])
    all_rows = singles + combo_rows
    all_rows.sort(
        key=lambda row: (
            row["decision"] == "TARGET_200_VALIDATION_READY_RESEARCH_ONLY",
            row["decision"] == "TARGET_200_RESEARCH_MORE_GATES_FAIL",
            row["non_overlap"]["recent_180d"]["return_pct"],
            row["non_overlap"]["recent_180d"]["profit_factor"] or 0.0,
        ),
        reverse=True,
    )
    return {
        "symbol": symbol,
        "data": {
            "rows": int(len(frame)),
            "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(),
            "recent_start": (frame.index.max() - pd.Timedelta(days=RECENT_DAYS)).isoformat(),
            "holdout_start": (frame.index.max() - pd.Timedelta(days=HOLDOUT_DAYS)).isoformat(),
        },
        "screened_top": screened[:20],
        "evaluated": all_rows[:40],
        "best": all_rows[0] if all_rows else None,
        "target_200_status": "HIT" if any(row["decision"] == "TARGET_200_VALIDATION_READY_RESEARCH_ONLY" for row in all_rows) else "NOT_HIT",
    }


def run_mixed_non_overlap_backtest(frame: pd.DataFrame, sleeves: list[dict[str, Any]]) -> pd.DataFrame:
    prepared = []
    for sleeve in sleeves:
        prepared.append(
            {
                "name": f"{sleeve['motif']}::{sleeve['filter']}::d{sleeve['delay_bars']}::x{sleeve['exit_bars']}::{sleeve.get('exit_model', 'fixed')}",
                "signal": signal_for_candidate(frame, sleeve).reindex(frame.index).fillna(False).astype(bool).to_numpy(),
                "exit_bars": int(sleeve["exit_bars"]),
                "exit_model": str(sleeve.get("exit_model", "fixed")),
            }
        )
    rows: list[dict[str, Any]] = []
    i = 0
    max_exit = max((item["exit_bars"] for item in prepared), default=1)
    while i < len(frame) - max_exit - 1:
        chosen = None
        for item in prepared:
            if item["signal"][i]:
                chosen = item
                break
        if chosen is None:
            i += 1
            continue
        fill = _fill_prices(frame, i, chosen["exit_bars"], exit_model=chosen["exit_model"])
        if fill is None:
            break
        fill["component"] = chosen["name"]
        rows.append(fill)
        i = int(frame.index.get_loc(fill["exit_time"])) + 1
    return pd.DataFrame(rows)


def _combo_row_from_trades(frame: pd.DataFrame, name: str, components: list[dict[str, Any]], trades: pd.DataFrame) -> dict[str, Any]:
    recent = _period_trades(trades, RECENT_DAYS)
    holdout = _period_trades(trades, HOLDOUT_DAYS)
    stress = _period_trades(_stress_trades(trades), RECENT_DAYS)
    row = {
        "symbol": components[0]["symbol"] if components else "UNKNOWN",
        "candidate_type": f"mixed_single_position_{len(components)}",
        "motif": name,
        "filter": "priority_union",
        "delay_bars": "mixed",
        "exit_bars": "mixed",
        "exit_model": "mixed",
        "mechanism": "Priority union of multiple independent long sleeves with one active position maximum.",
        "components": [
            {
                "motif": item["motif"],
                "filter": item["filter"],
                "delay_bars": item["delay_bars"],
                "exit_bars": item["exit_bars"],
                "exit_model": item.get("exit_model", "fixed"),
            }
            for item in components
        ],
        "event_screen": {"source": "mixed_from_top_single_long_candidates"},
        "non_overlap": {
            "full": _summarize_trades(trades),
            "recent_180d": _summarize_trades(recent),
            "recent_120d": _summarize_trades(holdout),
            "stress_180d_extra_20bps": _summarize_trades(stress),
            "walk_forward_recent": _walk_forward(recent),
            "monte_carlo_recent": _monte_carlo(recent),
        },
        "controls": {"status": "NOT_RUN_MIXED_FAST_SCAN"},
        "component_counts_recent_180d": recent["component"].value_counts().to_dict() if "component" in recent else {},
    }
    row["decision"] = classify_candidate(row)
    return row


def evaluate_mixed_single_position_strategies(frame: pd.DataFrame, singles_fast: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pool = [
        row
        for row in singles_fast
        if row["non_overlap"]["recent_180d"]["return_pct"] > 0
        and (row["non_overlap"]["recent_180d"]["profit_factor"] or 0.0) >= 1.05
    ]
    # Avoid filling the union with the same motif/filter repeated under tiny exit variations.
    diverse = []
    seen: set[tuple[str, str]] = set()
    for row in pool:
        key = (str(row["motif"]), str(row["filter"]))
        if key in seen:
            continue
        seen.add(key)
        diverse.append(row)
    rows = []
    for n in range(2, min(8, len(pool)) + 1):
        selected = pool[:n]
        trades = run_mixed_non_overlap_backtest(frame, selected)
        rows.append(_combo_row_from_trades(frame, f"top_{n}_priority_union", selected, trades))
    for n in range(2, min(8, len(diverse)) + 1):
        selected = diverse[:n]
        trades = run_mixed_non_overlap_backtest(frame, selected)
        rows.append(_combo_row_from_trades(frame, f"diverse_top_{n}_priority_union", selected, trades))
    rows.sort(
        key=lambda row: (
            row["non_overlap"]["recent_180d"]["return_pct"],
            row["non_overlap"]["recent_180d"]["profit_factor"] or 0.0,
        ),
        reverse=True,
    )
    return rows[:20]


def evaluate_combos(frame: pd.DataFrame, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_exit: dict[int, list[dict[str, Any]]] = {}
    for row in candidates:
        if row["non_overlap"]["recent_180d"]["return_pct"] <= 0:
            continue
        by_exit.setdefault(int(row["exit_bars"]), []).append(row)
    combos: list[dict[str, Any]] = []
    for exit_bars, rows in by_exit.items():
        rows = rows[:4]
        for size in (2,):
            for items in itertools.combinations(rows, size):
                combo_id = " + ".join(f"{item['motif']}::{item['filter']}::d{item['delay_bars']}" for item in items)
                signal = pd.Series(False, index=frame.index)
                for item in items:
                    signal |= signal_for_candidate(frame, item)
                trades = run_non_overlap_backtest(frame, signal, exit_bars, exit_model="fixed")
                recent = _period_trades(trades, RECENT_DAYS)
                holdout = _period_trades(trades, HOLDOUT_DAYS)
                stress = _period_trades(_stress_trades(trades), RECENT_DAYS)
                row = {
                    "symbol": items[0]["symbol"],
                    "candidate_type": f"combo_{size}",
                    "motif": combo_id,
                    "filter": "union_signal",
                    "delay_bars": "mixed",
                    "exit_bars": exit_bars,
                    "exit_model": "fixed",
                    "mechanism": "Union of independent long motifs with shared fixed-time exit.",
                    "components": [
                        {
                            "motif": item["motif"],
                            "filter": item["filter"],
                            "delay_bars": item["delay_bars"],
                            "exit_bars": item["exit_bars"],
                        }
                        for item in items
                    ],
                    "event_screen": {"source": "combo_from_non_overlap_candidates"},
                    "non_overlap": {
                        "full": _summarize_trades(trades),
                        "recent_180d": _summarize_trades(recent),
                        "recent_120d": _summarize_trades(holdout),
                        "stress_180d_extra_20bps": _summarize_trades(stress),
                        "walk_forward_recent": _walk_forward(recent),
                        "monte_carlo_recent": {"status": "NOT_RUN_FAST_COMBO_SCAN", "runs": 0},
                    },
                    "controls": {"status": "NOT_RUN_COMBO_FAST_PASS"},
                }
                row["decision"] = classify_candidate(row)
                combos.append(row)
    combos.sort(
        key=lambda row: (
            row["non_overlap"]["recent_180d"]["return_pct"],
            row["non_overlap"]["recent_180d"]["profit_factor"] or 0.0,
        ),
        reverse=True,
    )
    return combos[:20]


def build_report(symbols: tuple[str, ...] = SYMBOLS) -> dict[str, Any]:
    symbol_rows = [evaluate_symbol(symbol) for symbol in symbols]
    return {
        "schema_version": "pure_long_target_search_v1",
        "report": "PURE_COIN_BASED_LONG_TARGET_SEARCH_1H",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "target": {
            "side": "LONG_ONLY",
            "recent_days": RECENT_DAYS,
            "holdout_days": HOLDOUT_DAYS,
            "target_return_pct_unlevered_non_overlap": TARGET_RETURN_PCT,
            "symbols": list(symbols),
            "accounting": "single coin, no leverage, no compounding, one non-overlap position per evaluated strategy",
        },
        "symbols": symbol_rows,
        "summary": {
            item["symbol"]: {
                "target_200_status": item["target_200_status"],
                "best_decision": item["best"]["decision"] if item["best"] else "NO_CANDIDATE",
                "best_candidate": item["best"]["motif"] if item["best"] else None,
                "best_type": item["best"]["candidate_type"] if item["best"] else None,
                "best_recent_180d_return_pct": item["best"]["non_overlap"]["recent_180d"]["return_pct"] if item["best"] else 0.0,
                "best_recent_180d_trades": item["best"]["non_overlap"]["recent_180d"]["trades"] if item["best"] else 0,
                "best_recent_180d_pf": item["best"]["non_overlap"]["recent_180d"]["profit_factor"] if item["best"] else None,
                "best_stress_180d_return_pct": item["best"]["non_overlap"]["stress_180d_extra_20bps"]["return_pct"] if item["best"] else 0.0,
            }
            for item in symbol_rows
        },
        "direction_check": {
            "verdict": "CONTINUE_WITH_CONSTRAINTS",
            "is_this_still_the_right_direction": "Partly",
            "reason": (
                "Long-only coin-based edge is the correct missing sleeve, but +200% unlevered must be proven on non-overlap backtests; "
                "event-screen results alone are not enough."
            ),
            "stop_condition": "Kill a long family if its best non-overlap recent 180d return is below 50% or shifted/random controls dominate after timing repair.",
            "next_step": "If no symbol hits +200, inspect best below-target candidates and run timing/exit repair rather than lowering gates.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure long-only target search")
    parser.add_argument("--save", default="analysis/reports/pure_long_target_search_report.json")
    parser.add_argument("--symbols", default=",".join(SYMBOLS), help="Comma-separated symbols, e.g. SOL,BTC,ETH")
    args = parser.parse_args()
    symbols = tuple(item.strip().upper() for item in args.symbols.split(",") if item.strip())
    report = build_report(symbols=symbols)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(report["report"])
    for symbol, row in report["summary"].items():
        print(
            f"{symbol}: {row['target_200_status']} {row['best_decision']} "
            f"ret180={row['best_recent_180d_return_pct']:.2f}% "
            f"trades={row['best_recent_180d_trades']} pf={row['best_recent_180d_pf']} "
            f"stress={row['best_stress_180d_return_pct']:.2f}%"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
