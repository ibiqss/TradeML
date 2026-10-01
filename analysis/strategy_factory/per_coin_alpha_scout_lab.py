# -*- coding: utf-8 -*-
"""Per-coin 1h alpha scout for SOL/BTC/ETH.

Research-only broad scout. It searches a fixed library of mechanism-shaped
motifs per coin, then applies shifted/random controls only to the best recent
candidates. This is not a blueprint generator and not a live strategy writer.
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

from analysis.strategy_factory.event_study_core import EventStudyConfig, event_index, pnl_for_events, summarize_pnl  # noqa: E402
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.pure_long_context_target_search import context_frame  # noqa: E402
from analysis.strategy_factory.sniper_timing_diagnostics import build_asset_frame  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
RECENT_DAYS = 180
HOLDOUT_DAYS = 120
DELAY_GRID = (0, 1, 2, 3, 4, 5, 6)
EXIT_GRID = (8, 12, 16, 20, 24, 32)
RANDOM_RUNS = 80
LONG_DISCOVERY_START = pd.Timestamp("2025-07-01 00:00:00")
LONG_VALIDATION_START = pd.Timestamp("2026-04-01 00:00:00")
LONG_VALIDATION_END = pd.Timestamp("2026-07-01 00:00:00")
LONG_DELAY_GRID = tuple(range(0, 9))
LONG_EXIT_GRID = (8, 12, 16, 24, 32, 48, 72)
LONG_RANDOM_RUNS = 500


@dataclass(frozen=True)
class ScoutMotif:
    name: str
    side: str
    mechanism: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _position20(frame: pd.DataFrame) -> pd.Series:
    rng = (frame["high20_prev"] - frame["low20_prev"]).replace(0.0, np.nan)
    return ((frame["close"] - frame["low20_prev"]) / rng).astype(float)


def _range_expansion(frame: pd.DataFrame) -> pd.Series:
    return frame["range"] / frame["range"].rolling(20, min_periods=5).mean()


def _prep(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["ema21"] = out["close"].ewm(span=21, adjust=False, min_periods=21).mean()
    out["position20"] = _position20(out)
    out["range_expansion"] = _range_expansion(out)
    out["mid20"] = (out["high20_prev"] + out["low20_prev"]) / 2.0
    out["dist_mid_atr"] = (out["close"] - out["mid20"]) / out["atr14"].replace(0.0, np.nan)
    out["prior6_low"] = out["low"].rolling(6, min_periods=4).min().shift(1)
    out["prior6_high"] = out["high"].rolling(6, min_periods=4).max().shift(1)
    out["large_delta_6"] = out["large_delta_ratio_50k"].rolling(6, min_periods=3).sum()
    out["trend_down"] = (out["ema55"] < out["ema200"]) & (out["close"] < out["ema55"])
    out["break_down"] = (
        (out["close"] < out["low20_prev"])
        & (out["close_location"] <= 0.45)
        & (out["range_expansion"] >= 1.0)
    )
    out["delta_reversal_short"] = (
        (out["delta_ratio"].rolling(3, min_periods=3).sum().shift(1) > 0.25)
        & (out["delta_ratio"] < 0)
        & (out["close"] < out["open"])
    )
    out["small_green"] = out["close"] > out["open"]
    out["small_red"] = out["close"] < out["open"]
    return out


def motifs() -> list[ScoutMotif]:
    return [
        ScoutMotif(
            "upper_range_weak_close_short",
            "SHORT",
            "Upper-range price acceptance fails with weak close.",
            lambda f: (f.dist_mid_atr >= 1.0) & (f.close_location <= 0.35),
        ),
        ScoutMotif(
            "upper_range_hidden_distribution_short",
            "SHORT",
            "Green-looking rally while large 50k flow is net selling.",
            lambda f: (f.close > f.open)
            & (f.close_location >= 0.50)
            & (f.large_delta_ratio_50k <= -0.10)
            & (f.taker_buy_ratio <= 0.48)
            & ((f.session == "Asia") | (f.position20 > 0.60)),
        ),
        ScoutMotif(
            "upper_reject_large_buy_exhaustion_short",
            "SHORT",
            "Large buyers sweep the top but fail to hold the breakout.",
            lambda f: (f.agg_large_buy_quote_50k > f.large_buy_p95_240)
            & (f.high > f.high20_prev)
            & (f.close < f.high20_prev)
            & (f.close_location <= 0.45),
        ),
        ScoutMotif(
            "quiet_upper_reversion_short",
            "SHORT",
            "Quiet upper-range stretch without expansion fades.",
            lambda f: (f.position20 >= 0.70)
            & (f.range_expansion <= 0.75)
            & (f.close_location <= 0.55),
        ),
        ScoutMotif(
            "delta_reversal_short",
            "SHORT",
            "Buy-pressure burst exhausts and flips into a red sell bar.",
            lambda f: f.delta_reversal_short,
        ),
        ScoutMotif(
            "trend_break_down_short",
            "SHORT",
            "Downtrend local-low acceptance continues after delayed confirmation.",
            lambda f: f.trend_down & f.break_down,
        ),
        ScoutMotif(
            "sell_acceptance_breakdown_short",
            "SHORT",
            "Large sell flow accepted below local low.",
            lambda f: (f.agg_large_sell_quote_50k > f.large_sell_p95_240)
            & (f.close < f.low20_prev)
            & (f.range_expansion >= 1.05)
            & (f.close_location <= 0.40)
            & (f.taker_buy_ratio <= 0.48),
        ),
        ScoutMotif(
            "early6_sell_pressure_short",
            "SHORT",
            "Multi-hour large-flow deterioration before accepted breakdown.",
            lambda f: (f.close <= f.prior6_low)
            & (f.close_location <= 0.50)
            & (f.large_delta_6 <= -0.06),
        ),
        ScoutMotif(
            "lower_range_reclaim_long",
            "LONG",
            "Lower-range sweep/reclaim traps sellers.",
            lambda f: (f.low < f.low20_prev)
            & (f.close > f.low20_prev)
            & (f.close_location >= 0.60)
            & (f.rvol20 >= 0.70),
        ),
        ScoutMotif(
            "large_sell_absorption_long",
            "LONG",
            "Large sellers hit lows but price reclaims them.",
            lambda f: (f.agg_large_sell_quote_10k > f.sell_p90_10k_240)
            & (f.large_delta_ratio_10k < -0.03)
            & (f.low < f.low20_prev)
            & (f.close > f.low20_prev)
            & (f.close_location >= 0.55),
        ),
        ScoutMotif(
            "lower_flush_expansion_long",
            "LONG",
            "Downside flush at lower range exhausts.",
            lambda f: (f.range_expansion >= 1.0)
            & (f.position20 <= 0.20)
            & (f.large_delta_6 <= -0.06),
        ),
        ScoutMotif(
            "buy_acceptance_breakout_long",
            "LONG",
            "Large buy flow accepted above local high.",
            lambda f: (f.agg_large_buy_quote_50k > f.large_buy_p95_240)
            & (f.close > f.high20_prev)
            & (f.range_expansion >= 1.05)
            & (f.close_location >= 0.60)
            & (f.taker_buy_ratio >= 0.52),
        ),
    ]


def long_motifs() -> list[ScoutMotif]:
    """Independent LONG mechanisms searched with a frozen train/validation split."""

    return [
        ScoutMotif(
            "lower_range_reclaim_long",
            "LONG",
            "Lower-range sweep fails and sellers are trapped by a strong reclaim.",
            lambda f: (f.low < f.low20_prev)
            & (f.close > f.low20_prev)
            & (f.close_location >= 0.60)
            & (f.rvol20 >= 0.70),
        ),
        ScoutMotif(
            "large_sell_absorption_long",
            "LONG",
            "Abnormal aggressive sell notional fails to hold below the local low.",
            lambda f: (f.agg_large_sell_quote_10k > f.sell_p90_10k_240)
            & (f.large_delta_ratio_10k < -0.03)
            & (f.low < f.low20_prev)
            & (f.close > f.low20_prev)
            & (f.close_location >= 0.55),
        ),
        ScoutMotif(
            "lower_flush_expansion_long",
            "LONG",
            "Expanded downside flush reaches the lower range after sustained large selling.",
            lambda f: (f.range_expansion >= 1.0)
            & (f.position20 <= 0.20)
            & (f.large_delta_6 <= -0.06),
        ),
        ScoutMotif(
            "quiet_lower_reversion_long",
            "LONG",
            "Quiet lower-range stretch mean-reverts without expansion.",
            lambda f: (f.position20 <= 0.30)
            & (f.range_expansion <= 0.75)
            & (f.close_location >= 0.45),
        ),
        ScoutMotif(
            "lower_range_strong_close_long",
            "LONG",
            "Price is at least one ATR below range midpoint but closes strongly.",
            lambda f: (f.dist_mid_atr <= -1.0)
            & (f.close_location >= 0.65),
        ),
        ScoutMotif(
            "sell_pressure_failure_long",
            "LONG",
            "Multi-hour large selling fails to make a fresh six-hour closing low.",
            lambda f: (f.large_delta_6 <= -0.06)
            & (f.close > f.prior6_low)
            & (f.close_location >= 0.60),
        ),
        ScoutMotif(
            "delta_reversal_long",
            "LONG",
            "A three-hour sell burst flips to positive delta on a green close.",
            lambda f: (
                f.delta_ratio.rolling(3, min_periods=3).sum().shift(1) < -0.25
            )
            & (f.delta_ratio > 0.0)
            & (f.close > f.open),
        ),
        ScoutMotif(
            "buy_acceptance_breakout_long",
            "LONG",
            "Abnormal large buying is accepted above the prior local high.",
            lambda f: (f.agg_large_buy_quote_50k > f.large_buy_p95_240)
            & (f.close > f.high20_prev)
            & (f.range_expansion >= 1.05)
            & (f.close_location >= 0.60)
            & (f.taker_buy_ratio >= 0.52),
        ),
        ScoutMotif(
            "trend_break_up_long",
            "LONG",
            "Uptrend local-high acceptance continues after delayed confirmation.",
            lambda f: (f.ema55 > f.ema200)
            & (f.close > f.high20_prev)
            & (f.range_expansion >= 1.0)
            & (f.close_location >= 0.55),
        ),
        ScoutMotif(
            "premium_discount_reclaim_long",
            "LONG",
            "Perpetual discount begins normalizing while price holds above EMA21.",
            lambda f: (f.premium_z96 <= -1.5)
            & (f.premium_delta4 > 0.0)
            & (f.close > f.ema21),
        ),
        ScoutMotif(
            "relative_weakness_recovery_long",
            "LONG",
            "Coin-specific underperformance begins recovering with a strong close.",
            lambda f: (f.relative_z96 <= -1.5)
            & (f.relative_ret4_bps > 0.0)
            & (f.close_location >= 0.55),
        ),
    ]


def _non_overlap_events(
    signal: pd.Series,
    horizon: int,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DatetimeIndex:
    mask = (
        signal.fillna(False).astype(bool)
        & signal.index.to_series().ge(start)
        & signal.index.to_series().lt(end)
    )
    positions = np.flatnonzero(mask.to_numpy())
    kept: list[int] = []
    last = -(int(horizon) + 1)
    for position in positions:
        # Signal N enters at N+1 open and exits at N+horizon close. The next
        # decision signal can only be accepted after that exit candle.
        if int(position) - last >= int(horizon) + 1:
            kept.append(int(position))
            last = int(position)
    return pd.DatetimeIndex(signal.index[kept])


def _long_return_series(
    frame: pd.DataFrame,
    horizon: int,
    *,
    total_cost_bps: float,
) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    exit_price = pd.to_numeric(frame["close"], errors="coerce").shift(
        -int(horizon)
    )
    return (exit_price / entry - 1.0) * 10000.0 - float(total_cost_bps)


def _long_stats(values: pd.Series) -> dict[str, Any]:
    clean = values.dropna()
    base = summarize_pnl(clean.to_numpy(dtype=float))
    return {
        **base,
        "return_pct_noncomp": float(clean.sum() / 100.0) if len(clean) else 0.0,
        "expectancy_bps": float(clean.mean()) if len(clean) else None,
    }


def _train_score(stats: dict[str, Any]) -> float:
    trades = int(stats.get("trades", 0) or 0)
    if trades < 15:
        return -np.inf
    pf = float(stats.get("profit_factor", 0.0) or 0.0)
    expectancy = float(stats.get("expectancy_bps", -999.0) or -999.0)
    return expectancy * np.sqrt(trades) + (pf - 1.0) * 50.0


def _long_mfe_mae(
    frame: pd.DataFrame,
    events: pd.DatetimeIndex,
    horizon: int,
) -> dict[str, Any]:
    mfe = []
    mae = []
    for event in events:
        position = frame.index.get_loc(event)
        entry_position = position + 1
        end_position = position + int(horizon)
        if end_position >= len(frame):
            continue
        entry = float(frame["open"].iloc[entry_position])
        path = frame.iloc[entry_position : end_position + 1]
        mfe.append((float(path["high"].max()) / entry - 1.0) * 10000.0)
        mae.append((1.0 - float(path["low"].min()) / entry) * 10000.0)
    avg_mfe = float(np.mean(mfe)) if mfe else None
    avg_mae = float(np.mean(mae)) if mae else None
    return {
        "avg_mfe_bps": avg_mfe,
        "avg_mae_bps": avg_mae,
        "ratio": (
            float(avg_mfe / avg_mae)
            if avg_mfe is not None and avg_mae is not None and avg_mae > 0.0
            else None
        ),
    }


def _validation_controls(
    frame: pd.DataFrame,
    motif: ScoutMotif,
    delay: int,
    horizon: int,
    real_events: pd.DatetimeIndex,
    *,
    seed: int,
) -> dict[str, Any]:
    returns = _long_return_series(frame, horizon, total_cost_bps=20.0)
    real = returns.reindex(real_events).dropna()
    signal = motif.fn(frame).shift(delay).fillna(False).astype(bool)
    shifts = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        shifted_events = _non_overlap_events(
            signal.shift(shift).fillna(False).astype(bool),
            horizon,
            start=LONG_VALIDATION_START,
            end=LONG_VALIDATION_END,
        )
        shifts[str(shift)] = _long_stats(returns.reindex(shifted_events))
    shifted_expectancies = [
        row["expectancy_bps"]
        for row in shifts.values()
        if row["expectancy_bps"] is not None
    ]

    eligible_mask = (
        frame.index.to_series().ge(LONG_VALIDATION_START)
        & frame.index.to_series().lt(
            LONG_VALIDATION_END - pd.Timedelta(hours=horizon + 1)
        )
        & returns.notna()
    )
    eligible_positions = np.flatnonzero(eligible_mask.to_numpy())
    real_positions = set(frame.index.get_indexer(real_events).tolist())
    eligible_positions = np.array(
        [position for position in eligible_positions if position not in real_positions],
        dtype=int,
    )
    rng = np.random.default_rng(seed)
    means = []
    if len(real) and len(eligible_positions) >= len(real):
        return_values = returns.to_numpy(dtype=float)
        for _ in range(LONG_RANDOM_RUNS):
            sampled = rng.choice(
                eligible_positions,
                size=len(real),
                replace=False,
            )
            means.append(float(np.mean(return_values[sampled])))
    null = pd.Series(means, dtype=float)
    empirical_p = (
        float((null.ge(float(real.mean())).sum() + 1) / (len(null) + 1))
        if len(null) and len(real)
        else None
    )
    return {
        "shifted": shifts,
        "beats_all_shifts": (
            bool(shifted_expectancies)
            and len(real)
            and float(real.mean()) > max(shifted_expectancies)
        ),
        "random_runs": int(len(null)),
        "random_mean_bps": {
            "p50": float(null.quantile(0.50)) if len(null) else None,
            "p90": float(null.quantile(0.90)) if len(null) else None,
            "p95": float(null.quantile(0.95)) if len(null) else None,
        },
        "empirical_p_value": empirical_p,
        "beats_random_p90": (
            len(null) > 0
            and len(real) > 0
            and float(real.mean()) > float(null.quantile(0.90))
        ),
    }


def _bh_passes(p_values: list[float | None], alpha: float = 0.10) -> list[bool]:
    valid = [(index, value) for index, value in enumerate(p_values) if value is not None]
    passed = [False] * len(p_values)
    if not valid:
        return passed
    ordered = sorted(valid, key=lambda item: item[1])
    cutoff_rank = 0
    for rank, (_, value) in enumerate(ordered, start=1):
        if value <= alpha * rank / len(valid):
            cutoff_rank = rank
    for index, _ in ordered[:cutoff_rank]:
        passed[index] = True
    return passed


def _walk_forward_long(
    values: pd.Series,
    *,
    windows: int = 6,
) -> dict[str, Any]:
    clean = values.dropna().sort_index()
    if clean.empty:
        return {"status": "FAIL", "positive_windows": 0, "windows": []}
    boundaries = pd.date_range(
        LONG_DISCOVERY_START,
        LONG_VALIDATION_END,
        periods=windows + 1,
    )
    rows = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        sub = clean[(clean.index >= start) & (clean.index < end)]
        rows.append(
            {
                "start": start.isoformat(),
                "end": end.isoformat(),
                **_long_stats(sub),
            }
        )
    positive = sum(row["return_pct_noncomp"] > 0.0 for row in rows)
    return {
        "status": "PASS" if positive >= 4 else "FAIL",
        "positive_windows": int(positive),
        "windows": rows,
    }


def _monte_carlo_long(
    values: pd.Series,
    *,
    runs: int = 1000,
    seed: int = 20260702,
) -> dict[str, Any]:
    clean = values.dropna().to_numpy(dtype=float)
    if len(clean) < 20:
        return {"status": "FAIL", "runs": 0, "p05_total_bps": None}
    rng = np.random.default_rng(seed)
    totals = []
    max_drawdowns = []
    for _ in range(runs):
        sample = rng.choice(clean, size=len(clean), replace=True)
        totals.append(float(sample.sum()))
        equity = np.cumsum(sample)
        max_drawdowns.append(float((np.maximum.accumulate(equity) - equity).max()))
    return {
        "status": "PASS" if np.quantile(totals, 0.05) > 0.0 else "FAIL",
        "runs": int(runs),
        "p05_total_bps": float(np.quantile(totals, 0.05)),
        "p95_max_drawdown_bps": float(np.quantile(max_drawdowns, 0.95)),
    }


def evaluate_long_regime_symbol(symbol: str) -> dict[str, Any]:
    frame = _prep(context_frame(symbol))
    selected = []
    for motif in long_motifs():
        best = None
        for delay in LONG_DELAY_GRID:
            signal = motif.fn(frame).shift(delay).fillna(False).astype(bool)
            for horizon in LONG_EXIT_GRID:
                events = _non_overlap_events(
                    signal,
                    horizon,
                    start=LONG_DISCOVERY_START,
                    end=LONG_VALIDATION_START,
                )
                returns = _long_return_series(
                    frame,
                    horizon,
                    total_cost_bps=20.0,
                ).reindex(events)
                stats = _long_stats(returns)
                score = _train_score(stats)
                if best is None or score > best["train_score"]:
                    best = {
                        "motif": motif,
                        "delay": delay,
                        "horizon": horizon,
                        "train_events": events,
                        "train": stats,
                        "train_score": float(score),
                    }
        if best is None or not np.isfinite(best["train_score"]):
            continue
        signal = (
            best["motif"]
            .fn(frame)
            .shift(best["delay"])
            .fillna(False)
            .astype(bool)
        )
        validation_events = _non_overlap_events(
            signal,
            best["horizon"],
            start=LONG_VALIDATION_START,
            end=LONG_VALIDATION_END,
        )
        base_returns = _long_return_series(
            frame,
            best["horizon"],
            total_cost_bps=20.0,
        )
        stress_returns = _long_return_series(
            frame,
            best["horizon"],
            total_cost_bps=40.0,
        )
        validation = _long_stats(base_returns.reindex(validation_events))
        stress = _long_stats(stress_returns.reindex(validation_events))
        controls = _validation_controls(
            frame,
            best["motif"],
            best["delay"],
            best["horizon"],
            validation_events,
            seed=20260702 + len(selected),
        )
        full_events = _non_overlap_events(
            signal,
            best["horizon"],
            start=LONG_DISCOVERY_START,
            end=LONG_VALIDATION_END,
        )
        full_returns = base_returns.reindex(full_events).dropna()
        selected.append(
            {
                "symbol": symbol,
                "motif": best["motif"].name,
                "mechanism": best["motif"].mechanism,
                "side": "LONG",
                "delay_bars": int(best["delay"]),
                "exit_bars": int(best["horizon"]),
                "train": best["train"],
                "validation_q2_2026": validation,
                "validation_stress_extra_20bps": stress,
                "controls": controls,
                "mfe_mae_q2": _long_mfe_mae(
                    frame,
                    validation_events,
                    best["horizon"],
                ),
                "walk_forward_h1": _walk_forward_long(full_returns),
                "monte_carlo_h1": _monte_carlo_long(
                    full_returns,
                    seed=20260702 + len(selected),
                ),
                "_full_returns": full_returns,
            }
        )

    fdr = _bh_passes(
        [row["controls"]["empirical_p_value"] for row in selected],
        alpha=0.10,
    )
    for row, fdr_pass in zip(selected, fdr):
        validation = row["validation_q2_2026"]
        stress = row["validation_stress_extra_20bps"]
        gates = {
            "validation_trades_20": validation["trades"] >= 20,
            "validation_pf_1_20": (validation["profit_factor"] or 0.0) >= 1.20,
            "validation_positive": validation["return_pct_noncomp"] > 0.0,
            "stress_positive": stress["return_pct_noncomp"] > 0.0,
            "beats_all_shifts": row["controls"]["beats_all_shifts"],
            "beats_random_p90": row["controls"]["beats_random_p90"],
            "fdr_10pct": bool(fdr_pass),
            "mfe_mae_1_20": (row["mfe_mae_q2"]["ratio"] or 0.0) >= 1.20,
            "walk_forward_pass": row["walk_forward_h1"]["status"] == "PASS",
            "monte_carlo_pass": row["monte_carlo_h1"]["status"] == "PASS",
        }
        row["gates"] = gates
        row["decision"] = (
            "LONG_EDGE_CANDIDATE" if all(gates.values()) else "KILL_OR_RESEARCH_MORE"
        )
        row["full_h1"] = _long_stats(row.pop("_full_returns"))
    return {
        "symbol": symbol,
        "data": {
            "rows": int(len(frame)),
            "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(),
            "discovery_start": LONG_DISCOVERY_START.isoformat(),
            "validation_start": LONG_VALIDATION_START.isoformat(),
            "validation_end": LONG_VALIDATION_END.isoformat(),
        },
        "tested_motifs": len(long_motifs()),
        "frozen_winners": selected,
        "passing": [
            row["motif"]
            for row in selected
            if row["decision"] == "LONG_EDGE_CANDIDATE"
        ],
    }


def build_long_regime_report() -> dict[str, Any]:
    symbols = [evaluate_long_regime_symbol(symbol) for symbol in SYMBOLS]
    passing = {
        row["symbol"]: row["passing"]
        for row in symbols
        if row["passing"]
    }
    return {
        "schema_version": "per_coin_long_regime_alpha_search_v1",
        "report": "SOL_BTC_ETH_INDEPENDENT_LONG_REGIME_ALPHA_SEARCH",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "independent_from_short": True,
        "discovery_contract": {
            "discovery_start": LONG_DISCOVERY_START.isoformat(),
            "discovery_end_exclusive": LONG_VALIDATION_START.isoformat(),
            "validation_start": LONG_VALIDATION_START.isoformat(),
            "validation_end_exclusive": LONG_VALIDATION_END.isoformat(),
            "selection": "one train-only delay/exit winner per frozen LONG motif",
            "entry": "closed_signal_t_then_t_plus_1_open",
            "non_overlap": True,
            "round_trip_cost_bps": 20.0,
            "stress_total_cost_bps": 40.0,
            "fdr": "Benjamini-Hochberg 10 percent per coin",
            "leverage": 1.0,
        },
        "symbols": symbols,
        "passing": passing,
        "decision": "LONG_EDGE_FOUND" if passing else "NO_VALIDATED_LONG_EDGE",
    }


def _signal(frame: pd.DataFrame, motif: ScoutMotif, delay: int) -> pd.Series:
    return motif.fn(frame).shift(delay).fillna(False).astype(bool)


def _pnl(frame: pd.DataFrame, signal: pd.Series, side: str, exit_bars: int) -> pd.Series:
    cfg = EventStudyConfig(horizon=exit_bars, side=side, cost_model="dynamic", random_runs=RANDOM_RUNS)
    events = event_index(frame, signal, cfg.horizon)
    vals = pnl_for_events(frame, events, cfg)
    return pd.Series(vals, index=events[: len(vals)]).sort_index()


def _stats(pnl: pd.Series, start: pd.Timestamp | None = None) -> dict[str, Any]:
    sub = pnl if start is None else pnl[pnl.index >= start]
    out = summarize_pnl(sub.to_numpy(dtype=float))
    out["return_pct_noncomp"] = float(sub.sum() / 100.0) if len(sub) else 0.0
    return out


def _controls(frame: pd.DataFrame, motif: ScoutMotif, delay: int, exit_bars: int, recent_start: pd.Timestamp, real_total: float | None) -> dict[str, Any]:
    signal = _signal(frame, motif, delay)
    shifted = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        shifted[str(shift)] = _stats(_pnl(frame, signal.shift(shift).fillna(False).astype(bool), motif.side, exit_bars), recent_start)
    better = [
        key
        for key, value in shifted.items()
        if real_total is not None and value.get("total_pnl_bps") is not None and value["total_pnl_bps"] >= real_total
    ]
    recent_n = int((_pnl(frame, signal, motif.side, exit_bars).index >= recent_start).sum())
    eligible = frame.index[(frame.index >= recent_start) & (frame.index < frame.index.max() - pd.Timedelta(hours=exit_bars + 1))]
    rng = np.random.default_rng(20260601)
    totals = []
    if recent_n > 0 and len(eligible) > recent_n:
        cfg = EventStudyConfig(horizon=exit_bars, side=motif.side, cost_model="dynamic")
        for _ in range(RANDOM_RUNS):
            sampled = pd.Index(rng.choice(eligible.to_numpy(), size=recent_n, replace=False)).sort_values()
            vals = pnl_for_events(frame, sampled, cfg)
            totals.append(float(np.sum(vals)) if len(vals) else np.nan)
    randoms = pd.Series(totals).dropna()
    p90 = float(randoms.quantile(0.90)) if len(randoms) else None
    return {
        "status": "PASS" if not better and p90 is not None and real_total is not None and real_total > p90 else "FAIL",
        "better_shifted": better,
        "random_p90_bps": p90,
        "shifted": shifted,
    }


def evaluate_symbol(symbol: str, top_n: int = 12, side_filter: str | None = None) -> dict[str, Any]:
    frame = _prep(build_asset_frame(symbol))
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = frame.index.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    rows = []
    motif_pool = motifs()
    if side_filter:
        motif_pool = [motif for motif in motif_pool if motif.side == side_filter]
    for motif in motif_pool:
        for delay in DELAY_GRID:
            signal = _signal(frame, motif, delay)
            for exit_bars in EXIT_GRID:
                pnl = _pnl(frame, signal, motif.side, exit_bars)
                recent = _stats(pnl, recent_start)
                holdout = _stats(pnl, holdout_start)
                if (recent["trades"] or 0) < 8:
                    continue
                score = (
                    (recent["return_pct_noncomp"] or -999.0) * 100.0
                    + (holdout["return_pct_noncomp"] or -999.0) * 30.0
                    + ((recent["profit_factor"] or 0.0) - 1.0) * 100.0
                )
                rows.append(
                    {
                        "symbol": symbol,
                        "motif": motif.name,
                        "side": motif.side,
                        "mechanism": motif.mechanism,
                        "delay_bars": delay,
                        "exit_bars": exit_bars,
                        "full": _stats(pnl),
                        "recent_180d": recent,
                        "recent_120d": holdout,
                        "score": float(score),
                    }
                )
    ranked = sorted(rows, key=lambda row: row["score"], reverse=True)[:top_n]
    controlled = []
    motif_map = {motif.name: motif for motif in motif_pool}
    for row in ranked:
        row = dict(row)
        controls = _controls(
            frame,
            motif_map[row["motif"]],
            int(row["delay_bars"]),
            int(row["exit_bars"]),
            recent_start,
            row["recent_180d"].get("total_pnl_bps"),
        )
        row["controls"] = controls
        row["decision"] = "SCOUT_EDGE_CONTROLS_PASS" if controls["status"] == "PASS" and row["recent_120d"]["total_pnl_bps"] > 0 else "RESEARCH_MORE"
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
        "top": controlled,
    }


def build_report(side_filter: str | None = None) -> dict[str, Any]:
    normalized_side = side_filter.upper() if side_filter else None
    if normalized_side not in {None, "LONG", "SHORT"}:
        raise ValueError(f"unsupported side filter: {side_filter}")
    results = [evaluate_symbol(symbol, side_filter=normalized_side) for symbol in SYMBOLS]
    return {
        "schema_version": "per_coin_alpha_scout_lab_v1",
        "report": "SOL_BTC_ETH_PER_COIN_1H_ALPHA_SCOUT",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "side_scope": normalized_side or "LONG_AND_SHORT",
        "recent_days": RECENT_DAYS,
        "holdout_days": HOLDOUT_DAYS,
        "symbols": results,
        "summary": {
            item["symbol"]: [
                {
                    "motif": row["motif"],
                    "decision": row["decision"],
                    "side": row["side"],
                    "delay": row["delay_bars"],
                    "exit": row["exit_bars"],
                    "recent_return_pct": row["recent_180d"]["return_pct_noncomp"],
                    "holdout_return_pct": row["recent_120d"]["return_pct_noncomp"],
                    "trades": row["recent_180d"]["trades"],
                    "pf": row["recent_180d"]["profit_factor"],
                    "controls": row["controls"]["status"],
                    "better_shifted": row["controls"]["better_shifted"],
                }
                for row in item["top"][:6]
            ]
            for item in results
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/per_coin_alpha_scout_report.json")
    parser.add_argument("--long-regime", action="store_true")
    parser.add_argument("--side", choices=("LONG", "SHORT"), help="restrict the scout to one side")
    args = parser.parse_args()
    report = build_long_regime_report() if args.long_regime else build_report(args.side)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(report["report"])
    if args.long_regime:
        print(f"decision={report['decision']} passing={report['passing']}")
        for item in report["symbols"]:
            print(item["symbol"])
            for row in item["frozen_winners"]:
                validation = row["validation_q2_2026"]
                print(
                    f"  {row['motif']} d={row['delay_bars']} "
                    f"x={row['exit_bars']} {row['decision']} "
                    f"q2={validation['return_pct_noncomp']:.2f}% "
                    f"trades={validation['trades']} "
                    f"pf={validation['profit_factor']}"
                )
    else:
        for symbol, rows in report["summary"].items():
            print(symbol)
            for row in rows:
                print(
                    f"  {row['motif']} {row['side']} d={row['delay']} x={row['exit']} "
                    f"{row['decision']} ret={row['recent_return_pct']:.2f}% "
                    f"hold={row['holdout_return_pct']:.2f}% trades={row['trades']} "
                    f"pf={row['pf']} ctrl={row['controls']} better={row['better_shifted']}"
                )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
