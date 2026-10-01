# -*- coding: utf-8 -*-
"""Pre-registered 1h liquidity-reversal and absorption research lab.

The purpose of this lab is to test whether a price-action failure is a real
mechanism or merely a visually attractive event.  Every signal is evaluated at
the close of the current candle and, where applicable, enters at the next
candle open.  Rolling thresholds are shifted one candle so the study cannot
peek at the future distribution.

This module is research-only.  It does not create strategy candidates,
approved files, active registry entries, shadow bundles, or orders.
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

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.alpha_features import build_cross_asset_frames
from analysis.strategy_factory.alpha_research_runner import (
    _large_move_recall,
    _monte_carlo,
    _path_metrics,
    _scenario_stress,
    _walk_forward,
)
from analysis.strategy_factory.blueprint import evaluate_validation_gates
from analysis.strategy_factory.event_study_core import (
    EventStudyConfig,
    cost_series,
    event_index,
    non_overlapping_event_index,
    pnl_for_events,
    random_controls,
    shifted_controls,
    summarize_pnl,
)
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (4, 8, 12, 16, 24)
COST_BANDS_BPS = (0.0, 10.0, 20.0, 30.0)
DEFAULT_RANDOM_RUNS = 100
DEFAULT_MONTE_CARLO_RUNS = 200


def _s(frame: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column in frame.columns:
        return pd.to_numeric(frame[column], errors="coerce")
    return pd.Series(default, index=frame.index, dtype=float)


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return (numerator / denominator.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _rolling_quantile(series: pd.Series, q: float, window: int = 240) -> pd.Series:
    """Prior-observation quantile; the current candle never sets its gate."""

    return series.rolling(window, min_periods=max(40, window // 2)).quantile(q).shift(1)


def _rolling_percentile(series: pd.Series, window: int = 240) -> pd.Series:
    """Current value's percentile against the prior rolling distribution."""

    prior = series.shift(1)
    return series.rolling(window, min_periods=max(40, window // 2)).rank(pct=True).shift(1)


def prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Add causal mechanism measurements used by all pre-registered variants."""

    out = frame.copy()
    close = _s(out, "close")
    high = _s(out, "high")
    low = _s(out, "low")
    atr = _s(out, "atr_14").replace(0.0, np.nan)
    total_delta = _s(out, "agg_delta_ratio", _s(out, "delta_ratio"))
    large_delta = _s(out, "agg_large_delta_quote_50k")
    large_buy = _s(out, "agg_large_buy_quote_50k")
    large_sell = _s(out, "agg_large_sell_quote_50k")
    notional = _s(out, "agg_trade_quote_volume")
    large_delta_ratio = _s(out, "large_delta_ratio_50k", _safe_div(large_delta, notional))
    prior_high = _s(out, "prior_high_20")
    prior_low = _s(out, "prior_low_20")
    range_size = (high - low).replace(0.0, np.nan)
    close_location = _s(out, "close_location_pct")

    out["total_delta_ratio"] = total_delta
    out["large_delta_ratio_50k"] = large_delta_ratio
    out["large_sell_share_50k"] = _safe_div(large_sell, notional).clip(0.0, 1.0)
    out["large_buy_share_50k"] = _safe_div(large_buy, notional).clip(0.0, 1.0)
    out["large_sell_p90_240"] = _rolling_quantile(large_sell, 0.90)
    out["large_sell_p95_240"] = _rolling_quantile(large_sell, 0.95)
    out["large_buy_p90_240"] = _rolling_quantile(large_buy, 0.90)
    out["large_buy_p95_240"] = _rolling_quantile(large_buy, 0.95)
    out["large_sell_share_p75_240"] = _rolling_quantile(out["large_sell_share_50k"], 0.75)
    out["large_buy_share_p75_240"] = _rolling_quantile(out["large_buy_share_50k"], 0.75)

    # A flow imbalance between large trades and all taker flow is a context
    # measurement, not a hardcoded coin-specific price threshold.
    out["large_vs_total_sell_divergence"] = large_delta_ratio - total_delta
    out["large_vs_total_buy_divergence"] = total_delta - large_delta_ratio
    out["large_delta_3"] = large_delta_ratio.rolling(3, min_periods=3).sum()
    out["large_delta_6"] = large_delta_ratio.rolling(6, min_periods=6).sum()
    out["large_delta_flip_up"] = (out["large_delta_3"].shift(1) < 0.0) & (large_delta_ratio > 0.0)
    out["large_delta_flip_down"] = (out["large_delta_3"].shift(1) > 0.0) & (large_delta_ratio < 0.0)

    out["low_sweep_depth_atr"] = _safe_div(prior_low - low, atr)
    out["high_sweep_depth_atr"] = _safe_div(high - prior_high, atr)
    out["lower_wick_share"] = _safe_div(close - low, range_size)
    out["upper_wick_share"] = _safe_div(high - close, range_size)
    out["low_sweep"] = low < prior_low
    out["high_sweep"] = high > prior_high
    out["low_reclaim"] = close > prior_low
    out["high_reject"] = close < prior_high
    out["low_sweep_reclaim"] = out["low_sweep"] & out["low_reclaim"]
    out["high_sweep_reject"] = out["high_sweep"] & out["high_reject"]

    # These are rolling, causal interpretations of the common feature-layer
    # absorption scores.  They are kept separate from the large-aggTrade
    # context because the former is derived from taker/OHLCV bars.
    buy_absorption = _s(out, "buy_absorption_score")
    sell_absorption = _s(out, "sell_absorption_score")
    out["buy_absorption_p75_240"] = _rolling_quantile(buy_absorption, 0.75)
    out["sell_absorption_p75_240"] = _rolling_quantile(sell_absorption, 0.75)
    out["buy_absorption_extreme"] = buy_absorption > out["buy_absorption_p75_240"]
    out["sell_absorption_extreme"] = sell_absorption > out["sell_absorption_p75_240"]

    # Price/flow divergence and relative-strength context are only used as
    # secondary evidence.  Their columns are already causal in feature_layer.
    out["bullish_flow_divergence"] = out.get("bullish_cvd_divergence", pd.Series(False, index=out.index)).fillna(False).astype(bool)
    out["bearish_flow_divergence"] = out.get("bearish_cvd_divergence", pd.Series(False, index=out.index)).fillna(False).astype(bool)
    out["relative_strength_recovery"] = _s(out, "relative_strength_24").diff().gt(0.0)
    out["relative_strength_fade"] = _s(out, "relative_strength_24").diff().lt(0.0)
    out["peer_tailwind"] = _s(out, "peer_basket_return_24").gt(0.0)
    out["peer_headwind"] = _s(out, "peer_basket_return_24").lt(0.0)

    # Balance-state context is a causal state descriptor, not a hardcoded
    # coin or price regime.  It is deliberately kept as an explicit context
    # block so the same failed-auction mechanism can be compared in balance,
    # transition, and directional conditions.
    direction_96 = (close - close.shift(96)).abs()
    travel_96 = close.diff().abs().rolling(96, min_periods=96).sum()
    out["efficiency_96"] = _safe_div(direction_96, travel_96).clip(0.0, 1.0)
    out["atr_rank_240"] = atr.rolling(240, min_periods=60).rank(pct=True)
    out["balance_state"] = (out["efficiency_96"] <= 0.35) & (out["atr_rank_240"] <= 0.65)
    out["high_vol_trend_state"] = (out["efficiency_96"] >= 0.35) & (out["atr_rank_240"] >= 0.85)
    out["high_vol_shock_state"] = (out["efficiency_96"] <= 0.35) & (out["atr_rank_240"] >= 0.85)
    out["high48_prev"] = high.shift(1).rolling(48, min_periods=48).max()
    out["high96_prev"] = high.shift(1).rolling(96, min_periods=96).max()
    out["low20_prev"] = low.shift(1).rolling(20, min_periods=20).min()
    delta_mean_48 = total_delta.rolling(48, min_periods=24).mean()
    delta_std_48 = total_delta.rolling(48, min_periods=24).std().replace(0.0, np.nan)
    out["flow_z_48"] = (total_delta - delta_mean_48) / delta_std_48
    large_delta_10k = _s(out, "agg_large_delta_quote_10k")
    large_sell_10k = _s(out, "agg_large_sell_quote_10k")
    large_buy_10k = _s(out, "agg_large_buy_quote_10k")
    out["large_delta_ratio_10k"] = _safe_div(large_delta_10k, notional).clip(-1.0, 1.0)
    out["large_sell_p90_10k_240"] = _rolling_quantile(large_sell_10k, 0.90)
    out["large_buy_p90_10k_240"] = _rolling_quantile(large_buy_10k, 0.90)

    # Explicit readiness is part of the report.  A feature with no context is
    # never silently interpreted as neutral evidence.
    out["large_flow_ready"] = out[[
        "agg_large_buy_quote_50k",
        "agg_large_sell_quote_50k",
        "agg_large_delta_quote_50k",
        "agg_trade_quote_volume",
    ]].notna().all(axis=1)
    out["bar_flow_ready"] = out[["delta_ratio", "taker_buy_ratio"]].notna().all(axis=1)
    return out.replace([np.inf, -np.inf], np.nan)


@dataclass(frozen=True)
class ReversalVariant:
    id: str
    mechanism: str
    evidence: str
    builder: Callable[[pd.DataFrame], tuple[pd.Series, pd.Series]]


def _base_sweep(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    long = (
        frame["low_sweep_reclaim"]
        & frame["lower_wick_share"].ge(0.55)
        & frame["low_sweep_depth_atr"].between(0.05, 1.50)
    )
    short = (
        frame["high_sweep_reject"]
        & frame["upper_wick_share"].ge(0.55)
        & frame["high_sweep_depth_atr"].between(0.05, 1.50)
    )
    return long, short


def _large_flow_absorption(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    base_long, base_short = _base_sweep(frame)
    long = (
        base_long
        & frame["large_flow_ready"]
        & frame["agg_large_sell_quote_50k"].gt(frame["large_sell_p90_240"])
        & frame["large_delta_ratio_50k"].lt(0.0)
        & frame["total_delta_ratio"].gt(frame["large_delta_ratio_50k"])
        & frame["close_location_pct"].ge(0.55)
    )
    short = (
        base_short
        & frame["large_flow_ready"]
        & frame["agg_large_buy_quote_50k"].gt(frame["large_buy_p90_240"])
        & frame["large_delta_ratio_50k"].gt(0.0)
        & frame["total_delta_ratio"].lt(frame["large_delta_ratio_50k"])
        & frame["close_location_pct"].le(0.45)
    )
    return long, short


def _large_flow_flip(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    base_long, base_short = _base_sweep(frame)
    return (
        base_long & frame["large_flow_ready"] & frame["large_delta_flip_up"] & frame["close_location_pct"].ge(0.55),
        base_short & frame["large_flow_ready"] & frame["large_delta_flip_down"] & frame["close_location_pct"].le(0.45),
    )


def _bar_absorption(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    base_long, base_short = _base_sweep(frame)
    return (
        base_long & frame["bar_flow_ready"] & frame["sell_absorption_extreme"] & frame["close_location_pct"].ge(0.55),
        base_short & frame["bar_flow_ready"] & frame["buy_absorption_extreme"] & frame["close_location_pct"].le(0.45),
    )


def _flow_divergence(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    base_long, base_short = _base_sweep(frame)
    return (
        base_long & frame["bar_flow_ready"] & frame["bullish_flow_divergence"] & frame["close_location_pct"].ge(0.50),
        base_short & frame["bar_flow_ready"] & frame["bearish_flow_divergence"] & frame["close_location_pct"].le(0.50),
    )


def _failed_breakout(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    # The price-action forecast marks the failed breakout on the confirmation
    # candle.  No future bar is used: entry is still the next open.
    return (
        _s(frame, "pa_failed_breakout_down", 0.0).astype(bool)
        & frame["close_location_pct"].ge(0.55)
        & frame["relative_strength_recovery"],
        _s(frame, "pa_failed_breakout_up", 0.0).astype(bool)
        & frame["close_location_pct"].le(0.45)
        & frame["relative_strength_fade"],
    )


def _cross_asset_reclaim(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    base_long, base_short = _base_sweep(frame)
    peers = _s(frame, "peer_count", 0.0).ge(2.0)
    return (
        base_long & peers & frame["relative_strength_recovery"] & frame["peer_tailwind"],
        base_short & peers & frame["relative_strength_fade"] & frame["peer_headwind"],
    )


def _two_evidence_reclaim(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """A fixed composite: structure plus two independent evidence blocks."""

    base_long, base_short = _base_sweep(frame)
    long_evidence = pd.DataFrame(
        {
            "large": _large_flow_absorption(frame)[0],
            "bar": _bar_absorption(frame)[0],
            "divergence": _flow_divergence(frame)[0],
            "cross": _cross_asset_reclaim(frame)[0],
        },
        index=frame.index,
    ).sum(axis=1)
    short_evidence = pd.DataFrame(
        {
            "large": _large_flow_absorption(frame)[1],
            "bar": _bar_absorption(frame)[1],
            "divergence": _flow_divergence(frame)[1],
            "cross": _cross_asset_reclaim(frame)[1],
        },
        index=frame.index,
    ).sum(axis=1)
    return base_long & long_evidence.ge(2), base_short & short_evidence.ge(2)


def _balance_lower_sell_absorption(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Balance-state lower failed auction with 10k sell exhaustion."""

    long = (
        frame["balance_state"]
        & frame["large_flow_ready"]
        & frame["low"].lt(frame["low20_prev"])
        & frame["close"].gt(frame["low20_prev"])
        & frame["close_location_pct"].ge(0.55)
        & frame["agg_large_sell_quote_10k"].gt(frame["large_sell_p90_10k_240"])
        & frame["large_delta_ratio_10k"].lt(0.0)
    )
    return long, pd.Series(False, index=frame.index)


def _balance_upper_buy_trap(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Balance-state upper failed auction with positive flow absorption."""

    short = (
        frame["balance_state"]
        & frame["large_flow_ready"]
        & frame["high"].gt(frame["high48_prev"])
        & frame["close"].lt(frame["high48_prev"])
        & frame["close_location_pct"].le(0.40)
        & frame["flow_z_48"].ge(0.50)
        & frame["total_delta_ratio"].ge(0.0)
    )
    return pd.Series(False, index=frame.index), short


def _balance_upper_buy_trap_96(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    short = (
        frame["balance_state"]
        & frame["large_flow_ready"]
        & frame["high"].gt(frame["high96_prev"])
        & frame["close"].lt(frame["high96_prev"])
        & frame["close_location_pct"].le(0.45)
        & frame["flow_z_48"].ge(1.0)
        & frame["total_delta_ratio"].ge(0.0)
    )
    return pd.Series(False, index=frame.index), short


def _balance_upper_buy_trap_confirm(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    setup = _balance_upper_buy_trap(frame)[1]
    # The setup candle is not itself the entry.  Current positive flow is the
    # only confirmation, so the timing rule remains causal and explicit.
    short = setup.shift(1).fillna(False) & frame["total_delta_ratio"].ge(0.0)
    return pd.Series(False, index=frame.index), short


def _balance_upper_buy_trap_confirm_delay1(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    setup = _balance_upper_buy_trap(frame)[1]
    short = setup.shift(2).fillna(False) & frame["total_delta_ratio"].ge(0.0)
    return pd.Series(False, index=frame.index), short


def _balance_upper_buy_trap_confirm_delay2(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    setup = _balance_upper_buy_trap(frame)[1]
    short = setup.shift(3).fillna(False) & frame["total_delta_ratio"].ge(0.0)
    return pd.Series(False, index=frame.index), short


def _balance_lower_sell_absorption_delayed(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    setup = _balance_lower_sell_absorption(frame)[0]
    return setup.shift(2).fillna(False), pd.Series(False, index=frame.index)


def _balance_upper_buy_trap_delay2_state(frame: pd.DataFrame, efficiency_max: float, atr_rank_max: float) -> tuple[pd.Series, pd.Series]:
    state = (frame["efficiency_96"] <= float(efficiency_max)) & (frame["atr_rank_240"] <= float(atr_rank_max))
    setup = (
        state
        & frame["high"].gt(frame["high48_prev"])
        & frame["close"].lt(frame["high48_prev"])
        & frame["close_location_pct"].le(0.40)
        & frame["flow_z_48"].ge(0.50)
        & frame["total_delta_ratio"].ge(0.0)
    )
    short = setup.shift(3).fillna(False) & frame["total_delta_ratio"].ge(0.0)
    return pd.Series(False, index=frame.index), short


def _balance_state_strict(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    return _balance_upper_buy_trap_delay2_state(frame, 0.35, 0.65)


def _balance_state_medium(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    return _balance_upper_buy_trap_delay2_state(frame, 0.45, 0.75)


def _balance_state_broad(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    return _balance_upper_buy_trap_delay2_state(frame, 0.55, 0.85)


VARIANTS: tuple[ReversalVariant, ...] = (
    ReversalVariant(
        "liquidity_reversal_sweep_reclaim_v1",
        "failed auction at prior 20h liquidity",
        "sweep depth and close reclaim only",
        _base_sweep,
    ),
    ReversalVariant(
        "liquidity_reversal_large_flow_absorption_v1",
        "aggressive large flow fails to move price through the sweep",
        "50k sell/buy p90, large-vs-total flow divergence, reclaim close",
        _large_flow_absorption,
    ),
    ReversalVariant(
        "liquidity_reversal_large_flow_flip_v1",
        "late aggressive flow loses control and flips",
        "three-hour large-flow sign flip on reclaim/rejection",
        _large_flow_flip,
    ),
    ReversalVariant(
        "liquidity_reversal_bar_absorption_v1",
        "taker pressure is absorbed inside a failed auction",
        "causal rolling percentile of bar-derived absorption score",
        _bar_absorption,
    ),
    ReversalVariant(
        "liquidity_reversal_cvd_divergence_v1",
        "price makes a liquidity sweep while flow does not confirm",
        "bullish/bearish CVD divergence plus reclaim/rejection",
        _flow_divergence,
    ),
    ReversalVariant(
        "liquidity_reversal_failed_breakout_relative_v1",
        "failed breakout resolves in the direction of improving relative strength",
        "price-action failed-breakout state plus cross-coin relative-strength change",
        _failed_breakout,
    ),
    ReversalVariant(
        "liquidity_reversal_cross_asset_reclaim_v1",
        "local failure aligns with peer basket tailwind/headwind",
        "reclaim, relative-strength recovery/fade and peer basket direction",
        _cross_asset_reclaim,
    ),
    ReversalVariant(
        "liquidity_reversal_two_evidence_v1",
        "liquidity failure confirmed by at least two independent evidence blocks",
        "fixed structure plus two of large-flow, bar-absorption, divergence, cross-asset",
        _two_evidence_reclaim,
    ),
)

BALANCE_VARIANTS: tuple[ReversalVariant, ...] = (
    ReversalVariant(
        "balance_lower_sell_absorption_v1",
        "balance-state lower failed auction with large-sell exhaustion",
        "causal balance state, prior 20h low reclaim, 10k sell p90 and negative large-flow ratio",
        _balance_lower_sell_absorption,
    ),
    ReversalVariant(
        "balance_lower_sell_absorption_delayed_v1",
        "balance-state lower failed auction with deterministic post-setup entry",
        "same lower-auction mechanism, exposed two closed candles after setup",
        _balance_lower_sell_absorption_delayed,
    ),
    ReversalVariant(
        "balance_upper_buy_trap_v1",
        "balance-state upper failed auction with positive-flow absorption",
        "prior 48h high failure, positive flow z-score and close back inside",
        _balance_upper_buy_trap,
    ),
    ReversalVariant(
        "balance_upper_buy_trap_96_v1",
        "balance-state upper statistical extension failure",
        "prior 96h high failure, stronger positive-flow z-score and close back inside",
        _balance_upper_buy_trap_96,
    ),
    ReversalVariant(
        "balance_upper_buy_trap_confirm_v1",
        "balance-state upper failure followed by next-candle flow persistence",
        "prior 48h failed auction plus next closed candle non-negative flow",
        _balance_upper_buy_trap_confirm,
    ),
)

BALANCE_TIMING_VARIANTS: tuple[ReversalVariant, ...] = (
    BALANCE_VARIANTS[4],
    ReversalVariant(
        "balance_upper_buy_trap_confirm_delay1_v1",
        "balance-state upper failure with one additional closed-candle confirmation",
        "failed auction setup plus flow persistence after one extra candle",
        _balance_upper_buy_trap_confirm_delay1,
    ),
    ReversalVariant(
        "balance_upper_buy_trap_confirm_delay2_v1",
        "balance-state upper failure with two additional closed-candle confirmations",
        "failed auction setup plus flow persistence after two extra candles",
        _balance_upper_buy_trap_confirm_delay2,
    ),
)

BALANCE_STATE_VARIANTS: tuple[ReversalVariant, ...] = (
    ReversalVariant(
        "balance_upper_buy_trap_delay2_state_strict_v1",
        "strict low-efficiency below-normal-volatility upper failed auction",
        "efficiency <= 0.35, ATR rank <= 0.65, 48h failed auction, flow persistence after delay",
        _balance_state_strict,
    ),
    ReversalVariant(
        "balance_upper_buy_trap_delay2_state_medium_v1",
        "medium balance-state upper failed auction",
        "efficiency <= 0.45, ATR rank <= 0.75, 48h failed auction, flow persistence after delay",
        _balance_state_medium,
    ),
    ReversalVariant(
        "balance_upper_buy_trap_delay2_state_broad_v1",
        "broad balance-state upper failed auction",
        "efficiency <= 0.55, ATR rank <= 0.85, 48h failed auction, flow persistence after delay",
        _balance_state_broad,
    ),
)


def _split_stats(frame: pd.DataFrame, events: pd.Index, config: EventStudyConfig) -> dict[str, Any]:
    if len(frame.index) == 0:
        return {"train_60": summarize_pnl(np.array([], dtype=float)), "validation_20": summarize_pnl(np.array([], dtype=float)), "holdout_20": summarize_pnl(np.array([], dtype=float))}
    n = len(frame.index)
    bounds = (int(n * 0.60), int(n * 0.80))
    train_start = frame.index[0]
    validation_start = frame.index[bounds[0]]
    holdout_start = frame.index[bounds[1]]
    return {
        "train_60": summarize_pnl(pnl_for_events(frame, events[(events >= train_start) & (events < validation_start)], config)),
        "validation_20": summarize_pnl(pnl_for_events(frame, events[(events >= validation_start) & (events < holdout_start)], config)),
        "holdout_20": summarize_pnl(pnl_for_events(frame, events[events >= holdout_start], config)),
    }


def _fixed_costs(frame: pd.DataFrame, events: pd.Index, side: str, horizon: int) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for cost in COST_BANDS_BPS:
        config = EventStudyConfig(horizon=horizon, side=side, fixed_cost_bps=cost, cost_model="fixed20", random_runs=0)
        rows[str(int(cost))] = summarize_pnl(pnl_for_events(frame, events, config))
    return rows


def score_variant(
    frame: pd.DataFrame,
    signal: pd.Series,
    *,
    side: str,
    horizon: int,
    random_runs: int,
    monte_carlo_runs: int,
) -> dict[str, Any]:
    signal = signal.reindex(frame.index).fillna(False).astype(bool)
    raw_events = event_index(frame, signal, horizon)
    events = non_overlapping_event_index(frame, signal, horizon)
    executable = pd.Series(False, index=frame.index, dtype=bool)
    executable.loc[events] = True
    config = EventStudyConfig(horizon=horizon, side=side, random_runs=random_runs)
    pnl = pnl_for_events(frame, events, config)
    metrics = summarize_pnl(pnl)
    costs = pd.to_numeric(cost_series(frame, config).reindex(events), errors="coerce").dropna()
    split = _split_stats(frame, events, config)
    recent_start = frame.index.max() - pd.Timedelta(days=120)
    recent_events = events[events >= recent_start]
    recent = summarize_pnl(pnl_for_events(frame, recent_events, config))
    shifted = shifted_controls(frame, executable, config)
    random = random_controls(frame, executable, config)
    random_p50 = (random.get("total_pnl_bps") or {}).get("p50") if isinstance(random, dict) else None
    shifted_totals = [
        float(item["total_pnl_bps"])
        for item in shifted.values()
        if isinstance(item, dict) and item.get("total_pnl_bps") is not None
    ]
    stress = _scenario_stress(pnl, costs)
    walk_forward = _walk_forward(frame, executable, config, folds=3)
    monte_carlo = _monte_carlo(pnl, runs=monte_carlo_runs)
    gates = {
        "closed_trades": metrics.get("trades", 0),
        "profit_factor": metrics.get("profit_factor"),
        "recent_120d_pnl_pct": float(recent.get("total_pnl_bps") or -np.inf) / 100.0,
        "holdout_pnl_pct": float(split["holdout_20"].get("total_pnl_bps") or -np.inf) / 100.0,
        "stress_pnl_pct": float(stress.get("net_pnl_bps") or -np.inf) / 100.0,
        "max_drawdown_pct": float(metrics.get("max_drawdown_bps") or np.inf) / 100.0,
        "shifted_random_control_lift": bool(
            random_p50 is not None
            and float(metrics.get("total_pnl_bps") or -np.inf) > float(random_p50)
            and (not shifted_totals or float(metrics.get("total_pnl_bps") or -np.inf) > max(shifted_totals))
        ),
        "backtest_ledger_audit_pass": False,
        "stress_backtest_ledger_audit_pass": False,
        "walk_forward_pass": int(walk_forward.get("positive_fold_count", 0)) >= 2,
        "monte_carlo_pass": float(monte_carlo.get("terminal_positive_rate", 0.0)) >= 0.50,
        "scenario_stress_pass": float(stress.get("net_pnl_bps") or -np.inf) > 0.0,
    }
    return {
        "raw_signal_events": int(len(raw_events)),
        "non_overlapping_events": int(len(events)),
        "metrics": metrics,
        "recent_120d": recent,
        "chronological_splits": split,
        "mfe_mae": _path_metrics(frame, events, side, horizon),
        "fixed_cost_bands_bps": _fixed_costs(frame, events, side, horizon),
        "fee_slippage": {
            "dynamic_cost_median_bps": float(costs.median()) if len(costs) else None,
            "dynamic_cost_p90_bps": float(costs.quantile(0.90)) if len(costs) else None,
        },
        "walk_forward": walk_forward,
        "monte_carlo": monte_carlo,
        "scenario_stress": stress,
        "large_move_recall": _large_move_recall(frame, executable, horizon),
        "shifted_controls": shifted,
        "random_controls": random,
        "validation_gates": {
            "metrics": gates,
            "decision": evaluate_validation_gates(gates, gate_set="standard_1h_v1"),
        },
    }


def run_lab(
    *,
    symbols: tuple[str, ...] = SYMBOLS,
    timeframe: str = "1h",
    data_dir: str | Path = "data/historical",
    micro_dir: str | Path = "data/microstructure",
    futures_dir: str | Path = "data/futures_context",
    random_runs: int = DEFAULT_RANDOM_RUNS,
    monte_carlo_runs: int = DEFAULT_MONTE_CARLO_RUNS,
    horizons: tuple[int, ...] = HORIZONS,
    start: str | None = None,
    end: str | None = None,
    lookback_days: int | None = PRIMARY_LOOKBACK_DAYS,
    variants: tuple[ReversalVariant, ...] = VARIANTS,
) -> dict[str, Any]:
    raw = build_cross_asset_frames(
        symbols,
        timeframe=timeframe,
        data_dir=data_dir,
        micro_dir=micro_dir,
        futures_dir=futures_dir,
    )
    frames, date_window = resolve_research_window(raw, start=start, end=end, lookback_days=lookback_days)
    reports: list[dict[str, Any]] = []
    for variant in variants:
        for symbol, source in frames.items():
            frame = prepare_frame(source)
            long_signal, short_signal = variant.builder(frame)
            for side, signal in (("LONG", long_signal), ("SHORT", short_signal)):
                for horizon in horizons:
                    result = score_variant(
                        frame,
                        signal,
                        side=side,
                        horizon=horizon,
                        random_runs=random_runs,
                        monte_carlo_runs=monte_carlo_runs,
                    )
                    result.update({
                        "variant": variant.id,
                        "mechanism": variant.mechanism,
                        "evidence": variant.evidence,
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "side": side,
                        "horizon_bars": horizon,
                    })
                    reports.append(result)

    rankings: list[dict[str, Any]] = []
    for variant in variants:
        for side in ("LONG", "SHORT"):
            part = [row for row in reports if row["variant"] == variant.id and row["side"] == side]
            for horizon in horizons:
                rows = [row for row in part if row["horizon_bars"] == horizon]
                holdout_positive = sum((row["chronological_splits"]["holdout_20"].get("total_pnl_bps") or 0.0) > 0.0 for row in rows)
                recent_positive = sum((row["recent_120d"].get("total_pnl_bps") or 0.0) > 0.0 for row in rows)
                control_pass = sum(bool(row["validation_gates"]["metrics"].get("shifted_random_control_lift")) for row in rows)
                pf_values = [row["metrics"].get("profit_factor") for row in rows if row["metrics"].get("profit_factor") is not None]
                rankings.append({
                    "variant": variant.id,
                    "side": side,
                    "horizon_bars": horizon,
                    "symbol_count": len(rows),
                    "holdout_positive_symbols": holdout_positive,
                    "recent_positive_symbols": recent_positive,
                    "control_pass_symbols": control_pass,
                    "mean_profit_factor": float(np.mean(pf_values)) if pf_values else None,
                    "portfolio_research_candidate": bool(
                        len(rows) == len(symbols)
                        and holdout_positive >= 2
                        and recent_positive >= 2
                        and control_pass >= 2
                    ),
                })

    return {
        "schema_version": "liquidity_reversal_edge_lab_v1",
        "report": "enhanced_trader_liquidity_reversal_absorption_research",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "symbols": list(symbols),
        "timeframe": timeframe,
        "date_window": date_window,
        "primary_window_policy": "latest_common_window_default_730_days",
        "search_policy": "fixed_pre_registered_mechanisms_no_ga_no_combo_optimizer",
        "causal_policy": "signal_at_closed_candle_entry_at_next_open_rolling_context_shifted_one_bar",
        "context_quality": {
            symbol: {
                "rows": int(len(frame)),
                "large_flow_ready_ratio": float(prepare_frame(frame)["large_flow_ready"].mean()),
                "bar_flow_ready_ratio": float(prepare_frame(frame)["bar_flow_ready"].mean()),
                "peer_count_ge_2_ratio": float(_s(frame, "peer_count", 0.0).ge(2.0).mean()),
            }
            for symbol, frame in frames.items()
        },
        "variants": [
            {"id": variant.id, "mechanism": variant.mechanism, "evidence": variant.evidence}
            for variant in variants
        ],
        "reports": reports,
        "rankings": rankings,
        "promotion_status": "NO_PROMOTION_RESEARCH_ONLY",
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/liquidity_reversal_edge_lab_1h_730d_v1.json")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--random-runs", type=int, default=DEFAULT_RANDOM_RUNS)
    parser.add_argument("--monte-carlo-runs", type=int, default=DEFAULT_MONTE_CARLO_RUNS)
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--lookback-days", type=int, default=PRIMARY_LOOKBACK_DAYS)
    parser.add_argument("--full-history", action="store_true")
    parser.add_argument("--balance-only", action="store_true")
    parser.add_argument("--balance-timing-only", action="store_true")
    parser.add_argument("--balance-state-only", action="store_true")
    args = parser.parse_args()
    report = run_lab(
        timeframe=args.timeframe,
        random_runs=args.random_runs,
        monte_carlo_runs=args.monte_carlo_runs,
        start=args.start,
        end=args.end,
        lookback_days=None if args.full_history else args.lookback_days,
        variants=BALANCE_STATE_VARIANTS if args.balance_state_only else BALANCE_TIMING_VARIANTS if args.balance_timing_only else BALANCE_VARIANTS if args.balance_only else VARIANTS,
    )
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {path} | reports={len(report['reports'])}")
    for row in sorted(
        report["rankings"],
        key=lambda item: (
            item["portfolio_research_candidate"],
            item["control_pass_symbols"],
            item["holdout_positive_symbols"],
            item["mean_profit_factor"] or -np.inf,
        ),
        reverse=True,
    )[:12]:
        print(
            f"{row['variant']} {row['side']} h={row['horizon_bars']} | "
            f"holdout={row['holdout_positive_symbols']}/{row['symbol_count']} "
            f"recent={row['recent_positive_symbols']}/{row['symbol_count']} "
            f"controls={row['control_pass_symbols']}/{row['symbol_count']} "
            f"pf={row['mean_profit_factor']} candidate={row['portfolio_research_candidate']}"
        )


if __name__ == "__main__":
    main()
