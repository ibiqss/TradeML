# -*- coding: utf-8 -*-
"""Search alternative causal mechanisms for every declared market regime.

This is a research-only lab.  It deliberately does not promote a strategy or
write a live/shadow pointer.  The existing contextual matrix tests a small set
of absorption/breakout motifs; this lab broadens the *mechanism* search when a
motif fails instead of merely relaxing its gates.

The coarse pass ranks mechanisms and exit families on the same candle contract.
Only the best few per mechanism are sent through the full contract evaluator
(latency, random timing, walk-forward, Monte Carlo and cost stress).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.contextual_regime_research import _fast_asset_frame
from analysis.strategy_factory.research_experiment import (
    ENGINE_ID,
    ExperimentSpec,
    ExitSpec,
    _signal_indices,
    _non_overlapping_signal_indices,
    classify_regimes,
    evaluate_experiment,
    replay_events,
    save_report,
    summarize_rows,
)


DEFAULT_SYMBOLS = ("SOL", "BTC", "ETH")
# v4 records the historical 5m Binance metrics archive as the OI lineage;
# v3 only saw the sparse compact 1h tail when it was present.
MECHANISM_VERSION = "regime_mechanism_search_v4"
OI_DEPENDENT_FAMILIES = frozenset({
    "flush_oi_reversal_long",
    "shock_failed_reclaim_short",
    "trend_pullback_continuation_long",
    "trend_pullback_continuation_short",
    "transition_oi_capitulation_reclaim_long",
})


@dataclass(frozen=True)
class Hypothesis:
    family: str
    side: str
    regime: str
    mechanism: str
    params: dict[str, float]
    signal_fn: Callable[[pd.DataFrame], pd.Series]

    @property
    def hypothesis_id(self) -> str:
        suffix = canonical_hash(self.params)[:10]
        return f"{self.family}_{self.regime}_{suffix}"


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _state_entry(condition: pd.Series, cooldown_bars: int = 24) -> pd.Series:
    """Emit one signal at the start of a state, with an explicit cooldown."""

    value = condition.fillna(False).astype(bool)
    recent = value.shift(1).rolling(int(cooldown_bars), min_periods=1).max().fillna(False)
    return value & ~recent.astype(bool)


def _join_context_from_tables(
    frame: pd.DataFrame,
    symbol: str,
    *,
    metrics_5m: pd.DataFrame | None = None,
    open_interest_1h: pd.DataFrame | None = None,
    funding: pd.DataFrame | None = None,
    allow_derived_oi: bool = True,
) -> pd.DataFrame:
    """Attach context from already-loaded tables without accessing paths."""

    value = frame.copy()
    # Binance's historical metrics archive is 5-minute data even when the
    # alpha frame is 1h.  Resampling its last observation per hour preserves
    # the causal as-of boundary.  A native 1h series is authoritative where
    # it overlaps the derived history.
    oi_source = "unavailable"
    value.attrs["oi_source"] = oi_source
    oi_series: pd.Series | None = None
    if allow_derived_oi and metrics_5m is not None:
        metrics = metrics_5m.copy()
        timestamp_column = "create_time" if "create_time" in metrics.columns else "timestamp"
        metrics[timestamp_column] = pd.to_datetime(metrics[timestamp_column], utc=True)
        metrics = metrics.set_index(timestamp_column).sort_index()
        oi_column = "sum_open_interest" if "sum_open_interest" in metrics.columns else "open_interest"
        if oi_column in metrics.columns:
            oi_series = pd.to_numeric(metrics[oi_column], errors="coerce").resample("1h").last()
            oi_source = "historical_metrics_5m_resampled"
    if open_interest_1h is not None:
        direct = open_interest_1h.copy()
        timestamp_column = "timestamp" if "timestamp" in direct.columns else "create_time"
        direct[timestamp_column] = pd.to_datetime(direct[timestamp_column], utc=True)
        direct = direct.set_index(timestamp_column).sort_index()
        oi_column = "sum_open_interest" if "sum_open_interest" in direct.columns else "open_interest"
        if oi_column in direct.columns:
            direct_series = pd.to_numeric(direct[oi_column], errors="coerce")
            oi_series = direct_series if oi_series is None else direct_series.combine_first(oi_series)
            oi_source = (
                "historical_metrics_5m_resampled+direct_1h"
                if metrics_5m is not None and allow_derived_oi
                else "direct_1h"
            )
    if oi_series is not None:
        value = value.join(oi_series.rename("open_interest"), how="left")
    # DataFrame.join can drop attrs; restore lineage after all joins.
    value.attrs["oi_source"] = oi_source
    if "open_interest" not in value.columns:
        value["open_interest"] = np.nan

    if funding is not None:
        funding_table = funding.copy()
        funding_table["timestamp"] = pd.to_datetime(funding_table["timestamp"], utc=True)
        funding_series = funding_table.set_index("timestamp").sort_index()["funding_rate"]
        value["funding_rate"] = funding_series.reindex(value.index, method="ffill")
    else:
        value["funding_rate"] = np.nan

    # Missing source rows remain missing. The default pct_change fill would
    # forward-fill an OI outage and make the resulting features look observed.
    value["oi_pct_6"] = value["open_interest"].pct_change(6, fill_method=None)
    value["oi_pct_24"] = value["open_interest"].pct_change(24, fill_method=None)
    value["funding_mean_48"] = value["funding_rate"].rolling(48, min_periods=12).mean()
    value["funding_std_48"] = value["funding_rate"].rolling(48, min_periods=12).std()
    value["funding_z_48"] = _safe_div(value["funding_rate"] - value["funding_mean_48"], value["funding_std_48"])
    value["ema24"] = value["close"].ewm(span=24, adjust=False, min_periods=24).mean()
    value["ema96"] = value["close"].ewm(span=96, adjust=False, min_periods=96).mean()
    mean48 = value["close"].rolling(48, min_periods=48).mean()
    std48 = value["close"].rolling(48, min_periods=48).std()
    value["z48"] = _safe_div(value["close"] - mean48, std48)
    value["low48_prev"] = value["low"].rolling(48, min_periods=48).min().shift(1)
    value["high48_prev"] = value["high"].rolling(48, min_periods=48).max().shift(1)
    value["low96_prev"] = value["low"].rolling(96, min_periods=96).min().shift(1)
    value["high96_prev"] = value["high"].rolling(96, min_periods=96).max().shift(1)
    value["range20_mean"] = value["range"].rolling(20, min_periods=5).mean()
    value["shock_ratio"] = _safe_div(value["range"], value["atr14"].shift(1))
    value["delta_ratio_1h"] = value["delta_ratio"].astype(float)
    # _fast_asset_frame intentionally joins only the large-flow columns.  Use
    # their quote-volume ratio as the microstructure flow feature and fall back
    # to the canonical OHLCV taker delta when the aggregate feed is sparse.
    value["agg_delta_ratio_1h"] = _safe_div(value["agg_large_delta_quote_10k"], value["agg_trade_quote_volume"])
    value["flow_delta"] = value["agg_delta_ratio_1h"].fillna(value["delta_ratio_1h"])
    # Additional causal context for the first canonical regime research pass.
    # These are measured on the closed signal candle and never use a future
    # candle to define the setup.
    value["mid48_prev"] = (value["high48_prev"] + value["low48_prev"]) / 2.0
    value["mid24_prev"] = (
        value["high"].shift(1).rolling(24, min_periods=24).max()
        + value["low"].shift(1).rolling(24, min_periods=24).min()
    ) / 2.0
    value["atr_pct"] = _safe_div(value["atr14"], value["close"])
    atr_pct_prior = value["atr_pct"].shift(1)
    value["atr_pct_median96_prev"] = atr_pct_prior.rolling(96, min_periods=48).median()
    value["compression_ratio96"] = _safe_div(value["atr_pct"], value["atr_pct_median96_prev"])
    flow_mean48 = value["flow_delta"].rolling(48, min_periods=24).mean()
    flow_std48 = value["flow_delta"].rolling(48, min_periods=24).std().replace(0.0, np.nan)
    value["flow_z48"] = _safe_div(value["flow_delta"] - flow_mean48, flow_std48)
    value["return24"] = value["close"].pct_change(24)
    value["ema12"] = value["close"].ewm(span=12, adjust=False, min_periods=12).mean()
    value["range_position48"] = _safe_div(
        value["close"] - value["low48_prev"],
        value["high48_prev"] - value["low48_prev"],
    ).clip(0.0, 1.0)
    return value


def _join_context(
    frame: pd.DataFrame,
    symbol: str,
    context_dir: str | Path,
    *,
    allow_derived_oi: bool = True,
) -> pd.DataFrame:
    """Load causal OI/funding context and delegate to the in-memory join.

    A 1h research run must not silently turn 5m OI into an apparent 1h-native
    feature.  The legacy completion adapter keeps ``allow_derived_oi=True``
    for compatibility; the broad 1h discovery run passes ``False``.
    """

    context_root = Path(context_dir)
    metrics_path = context_root / f"{symbol.upper()}USDT_metrics_5m.parquet"
    direct_path = context_root / f"{symbol.upper()}USDT_open_interest_1h.parquet"
    funding_path = context_root / f"{symbol.upper()}USDT_funding.parquet"
    metrics = pd.read_parquet(metrics_path) if allow_derived_oi and metrics_path.exists() else None
    direct = pd.read_parquet(direct_path) if direct_path.exists() else None
    funding_table = pd.read_parquet(funding_path) if funding_path.exists() else None
    return _join_context_from_tables(
        frame,
        symbol,
        metrics_5m=metrics,
        open_interest_1h=direct,
        funding=funding_table,
        allow_derived_oi=allow_derived_oi,
    )


def _params_id(params: dict[str, float]) -> str:
    return canonical_hash(params)[:10]


def _hypotheses() -> list[Hypothesis]:
    """Return mechanism families; each family changes the causal setup."""

    out: list[Hypothesis] = []

    # Range reversion: not an absorption motif; it requires statistical
    # extension plus a close back inside the range.
    for z in (-1.0, -1.35):
        for loc in (0.58, 0.70):
            params = {"z_floor": z, "close_location": loc, "flow_max": -0.02}
            out.append(Hypothesis(
                "range_lower_reversion_long", "LONG", "SIDEWAYS_LOWVOL",
                "Statistical lower-range extension, then close back above the prior 48h range floor.",
                params,
                lambda f, p=params: (f.low < f.low48_prev)
                & (f.close > f.low48_prev)
                & (f.z48 <= p["z_floor"])
                & (f.close_location >= p["close_location"])
                & (f.flow_delta <= p["flow_max"])
                & (f.rvol20 >= 0.80),
            ))

    for z in (1.0, 1.35):
        for loc in (0.42, 0.30):
            params = {"z_ceiling": z, "close_location": loc, "flow_min": 0.02}
            out.append(Hypothesis(
                "range_upper_reversion_short", "SHORT", "SIDEWAYS_LOWVOL",
                "Statistical upper-range extension, then close back below the prior 48h range ceiling.",
                params,
                lambda f, p=params: (f.high > f.high48_prev)
                & (f.close < f.high48_prev)
                & (f.z48 >= p["z_ceiling"])
                & (f.close_location <= p["close_location"])
                & (f.flow_delta >= p["flow_min"])
                & (f.rvol20 >= 0.80),
            ))

    # Flush reversal: a different mechanism from ordinary range reversion;
    # OI decline and negative funding are only proxies for forced deleveraging.
    for oi_drop in (-0.01, -0.03):
        for loc in (0.60, 0.72):
            params = {"oi_drop_6": oi_drop, "close_location": loc, "shock": 1.35}
            out.append(Hypothesis(
                "flush_oi_reversal_long", "LONG", "SIDEWAYS_SHOCK",
                "Volatility flush below the 20h floor, OI capitulation proxy, then reclaim; no true liquidation label available.",
                params,
                lambda f, p=params: (f.shock_ratio >= p["shock"])
                & (f.low < f.low20_prev)
                & (f.close > f.low20_prev)
                & (f.close_location >= p["close_location"])
                & (f.oi_pct_6 <= p["oi_drop_6"])
                & (f.funding_z_48 <= 0.0)
                & (f.flow_delta <= 0.0),
            ))

    for oi_rise in (0.01, 0.03):
        for loc in (0.40, 0.28):
            params = {"oi_rise_6": oi_rise, "close_location": loc, "shock": 1.35}
            out.append(Hypothesis(
                "shock_failed_reclaim_short", "SHORT", "SIDEWAYS_SHOCK",
                "Volatility shock above the 20h ceiling, leveraged short-covering proxy, then failed reclaim.",
                params,
                lambda f, p=params: (f.shock_ratio >= p["shock"])
                & (f.high > f.high20_prev)
                & (f.close < f.high20_prev)
                & (f.close_location <= p["close_location"])
                & (f.oi_pct_6 >= p["oi_rise_6"])
                & (f.funding_z_48 >= 0.0)
                & (f.flow_delta >= 0.0),
            ))

    # Trend pullback: continuation after a pullback, rather than breakout at
    # the already-expanded candle.  This is the main new high-vol mechanism.
    for oi_floor in (0.0, 0.01):
        for loc in (0.52, 0.64):
            params = {"oi_floor_6": oi_floor, "close_location": loc, "flow_min": 0.0}
            out.append(Hypothesis(
                "trend_pullback_continuation_long", "LONG", "HIGH_VOL_TREND",
                "High-vol uptrend pullback into EMA24, with positive flow and non-declining OI, then close back above EMA24.",
                params,
                lambda f, p=params: (f.ema24 > f.ema96)
                & (f.low <= f.ema24)
                & (f.close > f.ema24)
                & (f.close_location >= p["close_location"])
                & (f.oi_pct_6 >= p["oi_floor_6"])
                & (f.flow_delta >= p["flow_min"]),
            ))

    for oi_ceiling in (0.0, 0.01):
        for loc in (0.48, 0.36):
            params = {"oi_ceiling_6": oi_ceiling, "close_location": loc, "flow_max": 0.0}
            out.append(Hypothesis(
                "trend_pullback_continuation_short", "SHORT", "HIGH_VOL_TREND",
                "High-vol downtrend pullback into EMA24, with negative flow and non-rising OI, then close back below EMA24.",
                params,
                lambda f, p=params: (f.ema24 < f.ema96)
                & (f.high >= f.ema24)
                & (f.close < f.ema24)
                & (f.close_location <= p["close_location"])
                & (f.oi_pct_6 <= p["oi_ceiling_6"])
                & (f.flow_delta <= p["flow_max"]),
            ))

    # TRANSITION LONG families.  TRANSITION is deliberately treated as its
    # own research partition: it is the hand-off state between balance and a
    # clean directional/volatility regime.  These are mechanism variants (not
    # threshold mining) and use only features available on the closed signal
    # candle.  No family writes a candidate or live configuration.
    for loc in (0.55, 0.65):
        params = {"close_location": loc, "flow_floor": 0.0, "peer_floor": 0.0}
        out.append(Hypothesis(
            "transition_pullback_reclaim_long", "LONG", "TRANSITION",
            "Transition pullback into EMA24 reclaims with constructive flow and peer support before expansion.",
            params,
            lambda f, p=params: (
                (f.low <= f.ema24)
                & (f.close > f.ema24)
                & (f.ema24 > f.ema96)
                & (f.close_location >= p["close_location"])
                & (f.flow_delta >= p["flow_floor"])
                & (f.peer_basket_return_24 >= p["peer_floor"])
                & (f.relative_strength_24 >= 0.0)
            ),
        ))

    for loc in (0.55, 0.70):
        params = {"close_location": loc, "flow_floor": 0.0, "rvol_floor": 0.85}
        out.append(Hypothesis(
            "transition_sweep_reclaim_long", "LONG", "TRANSITION",
            "Downside liquidity sweep below the prior balance floor is rejected and reclaimed with positive participation.",
            params,
            lambda f, p=params: (
                (f.low < f.low48_prev)
                & (f.close > f.low48_prev)
                & (f.close_location >= p["close_location"])
                & (f.flow_delta >= p["flow_floor"])
                & (f.rvol20 >= p["rvol_floor"])
                & (f.close > f.close.shift(1))
            ),
        ))

    for expansion in (1.05, 1.20):
        params = {"range_expansion": expansion, "close_location": 0.60, "flow_floor": 0.0}
        out.append(Hypothesis(
            "transition_acceptance_breakout_long", "LONG", "TRANSITION",
            "A transition state accepts an upside break with measured range expansion, strong close and aligned flow.",
            params,
            lambda f, p=params: (
                (f.close > f.high48_prev)
                & ((f.range / f.range20_mean) >= p["range_expansion"])
                & (f.close_location >= p["close_location"])
                & (f.flow_delta >= p["flow_floor"])
                & (f.taker_buy_ratio >= 0.50)
                & (f.peer_basket_return_24 >= 0.0)
            ),
        ))

    for rs in (0.002, 0.005):
        params = {"relative_strength_floor": rs, "flow_floor": 0.0, "close_location": 0.55}
        out.append(Hypothesis(
            "transition_relative_strength_leader_long", "LONG", "TRANSITION",
            "A coin leads its BTC/ETH/SOL peer basket while price reclaims EMA12 and flow remains constructive.",
            params,
            lambda f, p=params: (
                (f.relative_strength_24 >= p["relative_strength_floor"])
                & (f.relative_strength_24 > f.relative_strength_24.shift(1))
                & (f.peer_basket_return_24 >= 0.0)
                & (f.close > f.ema12)
                & (f.close_location >= p["close_location"])
                & (f.flow_delta >= p["flow_floor"])
            ),
        ))

    for gap in (0.0, 0.002):
        params = {"ema_gap_floor": gap, "flow_floor": 0.0, "position_floor": 0.55}
        out.append(Hypothesis(
            "transition_trend_reacceleration_long", "LONG", "TRANSITION",
            "Early directional re-acceleration: EMA24/EMA96 slope alignment, upper-half location and positive flow.",
            params,
            lambda f, p=params: (
                (f.ema24 / f.ema96 - 1.0 >= p["ema_gap_floor"])
                & (f.ema24 > f.ema24.shift(3))
                & (f.close > f.ema24)
                & (f.range_position48 >= p["position_floor"])
                & (f.return24 > 0.0)
                & (f.flow_delta >= p["flow_floor"])
                & (f.peer_basket_return_24 >= 0.0)
            ),
        ))

    # Transition-specific microstructure alternatives.  These test the
    # mechanism suggested by the regime mix diagnostic (forced deleveraging,
    # seller absorption and volatility recovery) instead of reusing the
    # Sideways LONG family.  They remain exploratory until independent controls
    # pass; missing context yields no signal rather than a permissive fallback.
    for oi_drop in (-0.01, -0.03):
        params = {"oi_drop_6": oi_drop, "close_location": 0.60, "funding_max": 0.0}
        out.append(Hypothesis(
            "transition_oi_capitulation_reclaim_long", "LONG", "TRANSITION",
            "Leveraged LONG flush proxy: OI contracts as price sweeps the prior floor, then the candle reclaims it.",
            params,
            lambda f, p=params: (
                (f.low < f.low48_prev)
                & (f.close > f.low48_prev)
                & (f.close_location >= p["close_location"])
                & (f.oi_pct_6 <= p["oi_drop_6"])
                & (f.funding_z_48 <= p["funding_max"])
                & (f.flow_delta <= 0.0)
            ),
        ))

    for loc in (0.60, 0.72):
        params = {"close_location": loc, "sell_quantile": 0.90, "large_delta_max": -0.03}
        out.append(Hypothesis(
            "transition_sell_absorption_reclaim_long", "LONG", "TRANSITION",
            "Aggressive large-seller pressure is absorbed at a prior floor and closes back inside the balance.",
            params,
            lambda f, p=params: (
                (f.agg_large_sell_quote_10k > f.sell_p90_10k_240)
                & (f.large_delta_ratio_10k <= p["large_delta_max"])
                & (f.low < f.low48_prev)
                & (f.close > f.low48_prev)
                & (f.close_location >= p["close_location"])
            ),
        ))

    for peer in (0.0, 0.003):
        params = {"peer_floor": peer, "relative_floor": 0.0, "close_location": 0.60}
        out.append(Hypothesis(
            "transition_breadth_acceptance_long", "LONG", "TRANSITION",
            "Cross-asset breadth confirms a transition upside acceptance; the coin also leads peers and holds the upper range.",
            params,
            lambda f, p=params: (
                (f.close > f.high48_prev)
                & (f.close_location >= p["close_location"])
                & (f.peer_basket_return_24 >= p["peer_floor"])
                & (f.relative_strength_24 >= p["relative_floor"])
                & (f.relative_strength_24 > f.relative_strength_24.shift(1))
                & (f.flow_delta >= 0.0)
            ),
        ))

    for rank in (0.70, 0.85):
        params = {"atr_rank_floor": rank, "close_location": 0.60, "peer_floor": 0.0}
        out.append(Hypothesis(
            "transition_volatility_recovery_long", "LONG", "TRANSITION",
            "Volatility recedes from a high percentile while price reclaims EMA24 with breadth support.",
            params,
            lambda f, p=params: (
                (f.atr_rank_240.shift(6) >= p["atr_rank_floor"])
                & (f.atr_rank_240 < f.atr_rank_240.shift(6))
                & (f.close > f.ema24)
                & (f.close_location >= p["close_location"])
                & (f.peer_basket_return_24 >= p["peer_floor"])
                & (f.flow_delta >= 0.0)
            ),
        ))

    # Existing 1h microstructure mechanisms are part of the discovery space,
    # not a separate rescue search.  These definitions are copied from the
    # pre-registered recent-regime motifs without threshold variation.  The
    # regime is a context partition; it does not change the event definition.
    for regime in ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK"):
        params = {"large_sell_quantile": 0.90, "flow_max_10k": -0.03, "close_location": 0.55}
        out.append(Hypothesis(
            "sell_absorption_reclaim_long", "LONG", regime,
            "Large sell pressure sweeps prior downside liquidity and closes back above it outside Asia.",
            params,
            lambda f: (
                (f.session != "Asia")
                & (f.agg_large_sell_quote_10k > f.sell_p90_10k_240)
                & (f.large_delta_ratio_10k < -0.03)
                & (
                    ((f.low < f.low20_prev) & (f.close > f.low20_prev))
                    | ((f.low < f.low50_prev) & (f.close > f.low50_prev))
                    | ((f.low < f.prev_low) & (f.close > f.prev_low))
                )
                & (f.close_location >= 0.55)
            ),
        ))

    # New SIDEWAYS_LOWVOL mechanism families.  These intentionally describe
    # different causal stories rather than threshold variants of the old
    # sweep/absorption idea.
    for compression in (0.70, 0.85):
        for flow_min in (0.00, 0.02):
            params = {
                "compression_ratio96_max": compression,
                "flow_min": flow_min,
                "range_expansion": 1.05,
                "close_location": 0.60,
            }
            out.append(Hypothesis(
                "compression_breakout_acceptance_long", "LONG", "SIDEWAYS_LOWVOL",
                "Compressed low-volatility balance accepts an upside range break with aligned flow.",
                params,
                lambda f, p=params: (
                    (f.compression_ratio96 <= p["compression_ratio96_max"])
                    & (f.close > f.high48_prev)
                    & (f.close_location >= p["close_location"])
                    & ((f.range / f.range20_mean) >= p["range_expansion"])
                    & (f.flow_delta >= p["flow_min"])
                    & (f.rvol20 >= 0.90)
                ),
            ))
            out.append(Hypothesis(
                "compression_breakout_acceptance_short", "SHORT", "SIDEWAYS_LOWVOL",
                "Compressed low-volatility balance accepts a downside range break with aligned flow.",
                params,
                lambda f, p=params: (
                    (f.compression_ratio96 <= p["compression_ratio96_max"])
                    & (f.close < f.low48_prev)
                    & (f.close_location <= (1.0 - p["close_location"]))
                    & ((f.range / f.range20_mean) >= p["range_expansion"])
                    & (f.flow_delta <= -p["flow_min"])
                    & (f.rvol20 >= 0.90)
                ),
            ))

    for delay in (1, 2, 3):
        params = {"confirm_delay": float(delay), "flow_floor": 0.00, "close_location": 0.50}
        out.append(Hypothesis(
            "sweep_flow_confirm_long", "LONG", "SIDEWAYS_LOWVOL",
            "Lower failed auction is only acted on after a later closed-candle positive-flow confirmation.",
            params,
            lambda f, p=params: (
                (
                    (f.low < f.low48_prev) & (f.close > f.low48_prev)
                ).shift(int(p["confirm_delay"])).fillna(False)
                & (f.close > f.close.shift(1))
                & (f.flow_delta >= p["flow_floor"])
                & (f.close_location >= p["close_location"])
            ),
        ))
        out.append(Hypothesis(
            "sweep_flow_confirm_short", "SHORT", "SIDEWAYS_LOWVOL",
            "Upper failed auction is only acted on after a later closed-candle negative-flow confirmation.",
            params,
            lambda f, p=params: (
                (
                    (f.high > f.high48_prev) & (f.close < f.high48_prev)
                ).shift(int(p["confirm_delay"])).fillna(False)
                & (f.close < f.close.shift(1))
                & (f.flow_delta <= -p["flow_floor"])
                & (f.close_location <= (1.0 - p["close_location"]))
            ),
        ))

    for strength in (0.003, 0.006):
        params = {"relative_strength_threshold": strength, "flow_floor": 0.00}
        out.append(Hypothesis(
            "relative_strength_recovery_long", "LONG", "SIDEWAYS_LOWVOL",
            "A temporarily lagging coin recovers relative strength while balance remains intact.",
            params,
            lambda f, p=params: (
                (f.relative_strength_24 <= -p["relative_strength_threshold"])
                & (f.relative_strength_24 > f.relative_strength_24.shift(1))
                & (f.peer_basket_return_24 > 0.0)
                & (f.close > f.ema12)
                & (f.flow_delta >= p["flow_floor"])
            ),
        ))
        out.append(Hypothesis(
            "relative_strength_fade_short", "SHORT", "SIDEWAYS_LOWVOL",
            "A temporarily leading coin fades relative strength while balance remains intact.",
            params,
            lambda f, p=params: (
                (f.relative_strength_24 >= p["relative_strength_threshold"])
                & (f.relative_strength_24 < f.relative_strength_24.shift(1))
                & (f.peer_basket_return_24 < 0.0)
                & (f.close < f.ema12)
                & (f.flow_delta <= -p["flow_floor"])
            ),
        ))

    for z in (0.75, 1.00):
        params = {"z_extreme": z, "flow_floor": 0.00, "midline_reclaim": 0.50}
        out.append(Hypothesis(
            "midrange_reversion_long", "LONG", "SIDEWAYS_LOWVOL",
            "Statistical lower-half extension reverts through the prior balance midpoint with positive flow.",
            params,
            lambda f, p=params: (
                (f.z48 <= -p["z_extreme"])
                & (f.close.shift(1) <= f.mid48_prev.shift(1))
                & (f.close > f.mid48_prev)
                & (f.flow_delta >= p["flow_floor"])
                & (f.close_location >= p["midline_reclaim"])
            ),
        ))
        out.append(Hypothesis(
            "midrange_reversion_short", "SHORT", "SIDEWAYS_LOWVOL",
            "Statistical upper-half extension reverts through the prior balance midpoint with negative flow.",
            params,
            lambda f, p=params: (
                (f.z48 >= p["z_extreme"])
                & (f.close.shift(1) >= f.mid48_prev.shift(1))
                & (f.close < f.mid48_prev)
                & (f.flow_delta <= -p["flow_floor"])
                & (f.close_location <= (1.0 - p["midline_reclaim"]))
            ),
        ))

    # The canonical low-vol regime is not synonymous with mean reversion.
    # A separate, state-entry-only continuation family tests the observed
    # lower-half/down and upper-half/up conditional drift without allowing
    # every bar inside a persistent state to create a new trade.
    for position in (0.60, 0.70):
        params = {"range_position_floor": position, "flow_floor": 0.00, "rvol_floor": 0.80}
        out.append(Hypothesis(
            "range_position_momentum_long", "LONG", "SIDEWAYS_LOWVOL",
            "Upper-half range position plus positive 24h drift continues while low volatility persists.",
            params,
            lambda f, p=params: (
                _state_entry(
                    (f.range_position48 >= p["range_position_floor"])
                    & (f.return24 > 0.0)
                    & (f.close > f.ema24)
                    & (f.flow_delta >= p["flow_floor"])
                    & (f.rvol20 >= p["rvol_floor"]),
                    cooldown_bars=24,
                )
            ),
        ))
        out.append(Hypothesis(
            "range_position_momentum_short", "SHORT", "SIDEWAYS_LOWVOL",
            "Lower-half range position plus negative 24h drift continues while low volatility persists.",
            params,
            lambda f, p=params: (
                _state_entry(
                    (f.range_position48 <= (1.0 - p["range_position_floor"]))
                    & (f.return24 < 0.0)
                    & (f.close < f.ema24)
                    & (f.flow_delta <= -p["flow_floor"])
                    & (f.rvol20 >= p["rvol_floor"]),
                    cooldown_bars=24,
                )
            ),
        ))
    for regime in ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK"):
        params = {"large_buy_quantile": 0.95, "flow_min_50k": 0.02, "close_location": 0.45}
        out.append(Hypothesis(
            "buy_absorption_reject_short", "SHORT", regime,
            "Large buy pressure sweeps prior upside liquidity and closes back below it outside Asia.",
            params,
            lambda f: (
                (f.session != "Asia")
                & (f.agg_large_buy_quote_50k > f.large_buy_p95_240)
                & (f.large_delta_ratio_50k > 0.02)
                & (f.high > f.high20_prev)
                & (f.close < f.high20_prev)
                & (f.close_location <= 0.45)
            ),
        ))

    for regime in ("HIGH_VOL_TREND", "SIDEWAYS_SHOCK"):
        params = {"large_sell_quantile": 0.95, "range_expansion": 1.05, "taker_buy_ratio_max": 0.48, "close_location": 0.40}
        out.append(Hypothesis(
            "sell_acceptance_breakdown_short", "SHORT", regime,
            "Large sell pressure is accepted below local lows with range expansion and weak close.",
            params,
            lambda f: (
                (f.agg_large_sell_quote_50k > f.large_sell_p95_240)
                & (f.close < f.low20_prev)
                & ((f.range / f.range20_mean) >= 1.05)
                & (f.taker_buy_ratio <= 0.48)
                & (f.close_location <= 0.40)
            ),
        ))

    for regime in ("HIGH_VOL_TREND", "SIDEWAYS_SHOCK"):
        params = {"large_buy_quantile": 0.95, "range_expansion": 1.05, "taker_buy_ratio_min": 0.52, "close_location": 0.60}
        out.append(Hypothesis(
            "buy_acceptance_breakout_long", "LONG", regime,
            "Large buy pressure is accepted above local highs with range expansion and strong close.",
            params,
            lambda f: (
                (f.agg_large_buy_quote_50k > f.large_buy_p95_240)
                & (f.close > f.high20_prev)
                & ((f.range / f.range20_mean) >= 1.05)
                & (f.taker_buy_ratio >= 0.52)
                & (f.close_location >= 0.60)
            ),
        ))

    # Geometry-only reclaim/reject mechanisms remain separate from their
    # flow-confirmed counterparts so the report can falsify both explanations.
    for regime in ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK"):
        params = {"close_location": 0.70, "rvol_floor": 0.85}
        out.append(Hypothesis(
            "deep_reclaim_no_asia_long", "LONG", regime,
            "Outside-Asia lower liquidity sweep/reclaim with a strong close, without large-flow gating.",
            params,
            lambda f: (
                (f.session != "Asia")
                & (f.low < f.low20_prev)
                & (f.close > f.low20_prev)
                & (f.close_location >= 0.70)
                & (f.rvol20 >= 0.85)
            ),
        ))

    for regime in ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK"):
        params = {"close_location": 0.30, "rvol_floor": 0.85}
        out.append(Hypothesis(
            "upper_reject_no_asia_short", "SHORT", regime,
            "Outside-Asia upper liquidity sweep/reject with a weak close, without large-flow gating.",
            params,
            lambda f: (
                (f.session != "Asia")
                & (f.high > f.high20_prev)
                & (f.close < f.high20_prev)
                & (f.close_location <= 0.30)
                & (f.rvol20 >= 0.85)
            ),
        ))

    return out


def _exit_grid() -> tuple[ExitSpec, ...]:
    return (
        ExitSpec("fixed_4", 4),
        ExitSpec("fixed_8", 8),
        ExitSpec("fixed_12", 12),
        ExitSpec("fixed_16", 16),
        ExitSpec("fixed_24", 24),
        ExitSpec("fixed_48", 48),
        ExitSpec("protected_2atr_1r_24", 24, stop_atr_mult=2.0, target_rr=1.0),
        ExitSpec("protected_1p5atr_1r_16", 16, stop_atr_mult=1.5, target_rr=1.0),
        ExitSpec("retrace_50pct_24", 24, retrace_fraction=0.50),
    )


def _window(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=days)
    return [row for row in rows if pd.Timestamp(row["signal_time"]) >= start]


def _load_frames(
    symbols: Iterable[str],
    data_dir: str | Path,
    micro_dir: str | Path,
    context_dir: str | Path,
    *,
    allow_derived_oi: bool = True,
) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        base = _fast_asset_frame(symbol, data_dir, micro_dir)
        value = _join_context(base, symbol, context_dir, allow_derived_oi=allow_derived_oi)
        regime_table = classify_regimes(value, timeframe="1h")
        for column in ("efficiency_96", "atr_14", "atr_rank_240", "shock_ratio"):
            value[column] = regime_table[column]
        value.attrs["_contract_regime_table"] = regime_table
        value.attrs["symbol"] = symbol
        value.attrs["timeframe"] = "1h"
        frames[symbol] = value
    # Cross-asset context is built after all symbols are loaded so a signal
    # can use the contemporaneous peer basket without any future information.
    returns = pd.DataFrame({symbol: frame["close"].pct_change(24) for symbol, frame in frames.items()})
    if not returns.empty:
        basket = returns.median(axis=1, skipna=True)
        for symbol, frame in frames.items():
            peer = basket.reindex(frame.index)
            own = returns[symbol].reindex(frame.index)
            frame["peer_basket_return_24"] = peer
            frame["relative_strength_24"] = own - peer
            frame["peer_count"] = returns.notna().sum(axis=1).reindex(frame.index)
    return frames


def _profile(exit_spec: ExitSpec) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_fixed_horizon_v1",
        timeframe="1h",
        horizon_bars=exit_spec.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        required_context=("ohlcv",),
    )


def _coarse_one(
    hypothesis: Hypothesis,
    exit_spec: ExitSpec,
    frames: dict[str, pd.DataFrame],
    scope_start: pd.Timestamp,
    *,
    holdout_days: int,
) -> dict[str, Any]:
    profile = _profile(exit_spec)
    rows: list[dict[str, Any]] = []
    by_symbol: dict[str, Any] = {}
    for symbol, frame in frames.items():
        signal = hypothesis.signal_fn(frame).fillna(False).astype(bool)
        signal &= frame.index >= scope_start
        regime_table = frame.attrs["_contract_regime_table"]
        raw_eligible = _signal_indices(frame, signal, regime_table["regime_id"] == hypothesis.regime, timeframe="1h")
        # Discovery must obey the same one-position-per-symbol contract as
        # full validation.  Otherwise coverage/PnL shortlisting can prefer a
        # mechanism whose apparent edge is created by overlapping entries.
        eligible = _non_overlapping_signal_indices(
            frame,
            raw_eligible,
            horizon_bars=int(exit_spec.horizon_bars),
        )
        trades = replay_events(frame, eligible, side=hypothesis.side, profile=profile, exit_spec=exit_spec, timeframe="1h")
        for row in trades:
            row.update({"symbol": symbol, "hypothesis_id": hypothesis.hypothesis_id, "family": hypothesis.family, "regime_id": hypothesis.regime})
        rows.extend(trades)
        by_symbol[symbol] = {
            "raw_signal_count": len(raw_eligible),
            "eligible": len(eligible),
            "overlap_removed": max(0, len(raw_eligible) - len(eligible)),
            "summary": summarize_rows(trades),
        }
    rows.sort(key=lambda row: row["signal_time"])
    if not rows:
        return {
            "hypothesis_id": hypothesis.hypothesis_id,
            "family": hypothesis.family,
            "regime": hypothesis.regime,
            "side": hypothesis.side,
            "mechanism": hypothesis.mechanism,
            "params": hypothesis.params,
            "exit": exit_spec.to_dict(),
            "full": summarize_rows([]),
            "recent_120d": summarize_rows([]),
            "holdout": summarize_rows([]),
            "holdout_54d": summarize_rows([]),
            "holdout_window_days": int(holdout_days),
            "stress_30bps": summarize_rows([]),
            "by_symbol": by_symbol,
            "coverage": {
                "eligible_events": 0,
                "symbols_with_events": 0,
                "max_symbol_share": None,
            },
            "trades": [],
        }
    end = pd.Timestamp(max(row["signal_time"] for row in rows))
    recent = _window(rows, end, 120)
    holdout = _window(rows, end, holdout_days)
    stress_rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        signal = hypothesis.signal_fn(frame).fillna(False).astype(bool)
        signal &= frame.index >= scope_start
        regime_table = frame.attrs["_contract_regime_table"]
        raw_eligible = _signal_indices(frame, signal, regime_table["regime_id"] == hypothesis.regime, timeframe="1h")
        eligible = _non_overlapping_signal_indices(
            frame,
            raw_eligible,
            horizon_bars=int(exit_spec.horizon_bars),
        )
        stress_rows.extend(replay_events(frame, eligible, side=hypothesis.side, profile=profile, exit_spec=exit_spec, scenario="stress", stress_bps_override=30.0, timeframe="1h"))
    full_s, recent_s, holdout_s, stress_s = map(summarize_rows, (rows, recent, holdout, stress_rows))
    # Coarse score favours recent/holdout/stress repeatability; it is not a
    # promotion score and remains subject to full controls.
    n = int(full_s.get("trade_count") or 0)
    pf = float(full_s.get("pf") or 0.0)
    score = float(recent_s.get("net_return_bps") or -100000.0) + float(holdout_s.get("net_return_bps") or -100000.0) + float(stress_s.get("net_return_bps") or -100000.0)
    score += max(0.0, pf - 1.0) * 500.0 + min(n, 100) * 0.25
    eligible_counts = [int(item.get("eligible", 0) or 0) for item in by_symbol.values()]
    eligible_total = int(sum(eligible_counts))
    max_share = float(max(eligible_counts) / eligible_total) if eligible_total else None
    return {
        "hypothesis_id": hypothesis.hypothesis_id,
        "family": hypothesis.family,
        "regime": hypothesis.regime,
        "side": hypothesis.side,
        "mechanism": hypothesis.mechanism,
        "params": hypothesis.params,
        "exit": exit_spec.to_dict(),
        "score": score,
        "full": full_s,
        "recent_120d": recent_s,
        "holdout": holdout_s,
        # Compatibility alias for older report readers.  The actual window
        # is recorded explicitly because this run is not always 54 days.
        "holdout_54d": holdout_s,
        "holdout_window_days": int(holdout_days),
        "stress_30bps": stress_s,
        "by_symbol": by_symbol,
        "coverage": {
            "eligible_events": eligible_total,
            "symbols_with_events": int(sum(count > 0 for count in eligible_counts)),
            "max_symbol_share": max_share,
        },
        "trades": rows,
    }


def _full_spec(
    hypothesis: Hypothesis,
    exit_spec: ExitSpec,
    symbols: tuple[str, ...],
    frames: dict[str, pd.DataFrame],
    *,
    holdout_days: int = 54,
) -> ExperimentSpec:
    snapshots = {}
    for symbol, frame in frames.items():
        digest = hashlib.sha256(pd.util.hash_pandas_object(frame[["open", "high", "low", "close"]], index=True).to_numpy().tobytes()).hexdigest()
        snapshots[symbol] = digest
    return ExperimentSpec(
        experiment_id=f"mechanism_{hypothesis.hypothesis_id}_{exit_spec.name}",
        candidate_id=f"MECHANISM_{hypothesis.family.upper()}",
        candidate_version=MECHANISM_VERSION,
        sleeve="regime_mechanism_research",
        side=hypothesis.side,
        timeframe="1h",
        regime_id=hypothesis.regime,
        symbols=symbols,
        execution_profile=_profile(exit_spec),
        exit_spec=exit_spec,
        data_snapshot_id=canonical_hash(snapshots),
        context_snapshot_id=canonical_hash({symbol: "oi_funding_aggtrade" for symbol in symbols}),
        holdout_days=max(1, int(holdout_days)),
        random_runs=250,
    )


def run_search(
    *,
    symbols: tuple[str, ...],
    data_dir: str | Path,
    micro_dir: str | Path,
    context_dir: str | Path,
    top_per_family: int = 3,
    scope_days: int = 730,
    discovery_only: bool = True,
    include_oi_families: bool = False,
    allow_derived_oi: bool = False,
    regimes: tuple[str, ...] | None = None,
    families: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    frames = _load_frames(
        symbols,
        data_dir,
        micro_dir,
        context_dir,
        allow_derived_oi=allow_derived_oi,
    )
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    # Keep warm-up candles for causal indicators, but exclude them from both
    # signals and the timing-null universe used by full validation.
    for frame in frames.values():
        regime_table = frame.attrs["_contract_regime_table"].copy()
        regime_table.loc[regime_table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = regime_table
    all_hypotheses = _hypotheses()
    requested_regimes = {str(value).upper() for value in (regimes or ()) if str(value).strip()}
    if requested_regimes:
        all_hypotheses = [item for item in all_hypotheses if item.regime in requested_regimes]
    requested_families = {str(value).strip() for value in (families or ()) if str(value).strip()}
    if requested_families:
        all_hypotheses = [item for item in all_hypotheses if item.family in requested_families]
    hypotheses = [
        hypothesis
        for hypothesis in all_hypotheses
        if include_oi_families or hypothesis.family not in OI_DEPENDENT_FAMILIES
    ]
    excluded_families = sorted({
        hypothesis.family
        for hypothesis in all_hypotheses
        if hypothesis not in hypotheses
    })
    coarse: list[dict[str, Any]] = []
    for hypothesis in hypotheses:
        for exit_spec in _exit_grid():
            coarse.append(
                _coarse_one(
                    hypothesis,
                    exit_spec,
                    frames,
                    scope_start,
                    holdout_days=max(1, int(round(scope_days * 0.30))),
                )
            )
    # Discovery shortlisting is coverage-first and deliberately does not use
    # PnL, PF, holdout or stress.  Those are reported for inspection only;
    # selecting on them here would turn this broad pass into hidden tuning.
    selected: list[dict[str, Any]] = []
    for family in sorted({item["family"] for item in coarse}):
        family_rows = sorted(
            (item for item in coarse if item["family"] == family),
            key=lambda item: (
                int(item.get("coverage", {}).get("symbols_with_events", 0) or 0),
                int(item.get("coverage", {}).get("eligible_events", 0) or 0),
                -float(item.get("coverage", {}).get("max_symbol_share") or 1.0),
                str(item.get("exit", {}).get("name", "")),
            ),
            reverse=True,
        )
        selected.extend(family_rows[:top_per_family])

    full_results: list[dict[str, Any]] = []
    if not discovery_only:
        by_id = {hypothesis.hypothesis_id: hypothesis for hypothesis in hypotheses}
        for item in selected:
            hypothesis = by_id[item["hypothesis_id"]]
            exit_spec = ExitSpec(**item["exit"])
            signal_by_symbol = {}
            for symbol in symbols:
                signal = hypothesis.signal_fn(frames[symbol]).fillna(False).astype(bool)
                signal &= frames[symbol].index >= scope_start
                signal_by_symbol[symbol] = signal
            full_results.append(
                evaluate_experiment(
                    frames,
                    signal_by_symbol,
                    _full_spec(
                        hypothesis,
                        exit_spec,
                        symbols,
                        frames,
                        holdout_days=max(1, int(round(scope_days * 0.30))),
                    ),
                )
            )

    return {
        "schema_version": MECHANISM_VERSION,
        "report": "REGIME_MECHANISM_SEARCH",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "symbols": list(symbols),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "recent_days": 120, "holdout_days": max(1, int(round(scope_days * 0.30))), "regimes": sorted(requested_regimes) if requested_regimes else ["ALL_DECLARED_REGIMES"], "families": sorted(requested_families) if requested_families else ["ALL_DECLARED_FAMILIES"], "context": "1h OHLCV + 1h aggtrade; OI-dependent families excluded unless explicitly enabled; liquidation labels are not available for the target window"},
        "mechanism_families": sorted({item.family for item in hypotheses}),
        "excluded_families": excluded_families,
        "lineage": {symbol: {"oi_source": frames[symbol].attrs.get("oi_source", "unknown")} for symbol in symbols},
        "search_policy": {"mode": "discovery_only" if discovery_only else "full_validation", "shortlist_basis": "coverage_only", "top_per_family": int(top_per_family), "include_oi_families": bool(include_oi_families), "allow_derived_oi": bool(allow_derived_oi), "no_promotion": True},
        "coarse_count": len(coarse),
        "selected_count": len(selected),
        "coarse_all": [{k: v for k, v in item.items() if k != "trades"} for item in coarse],
        "coarse_top": [{k: v for k, v in item.items() if k != "trades"} for item in selected],
        "full_validation": full_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--context-dir", default="data/futures_context")
    parser.add_argument("--top-per-family", type=int, default=3)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--full-validation", action="store_true", help="run the existing full contract only after discovery review")
    parser.add_argument("--include-oi-families", action="store_true", help="include OI-dependent families; direct 1h lineage must be reviewed separately")
    parser.add_argument("--allow-derived-oi", action="store_true", help="compatibility mode; marks OI as 5m-derived and is not 1h-native evidence")
    parser.add_argument("--regime", action="append", default=[], help="restrict discovery to one or more canonical regime labels")
    parser.add_argument("--family", action="append", default=[], help="restrict discovery to one or more pre-registered mechanism families")
    parser.add_argument("--save", default="analysis/reports/regime_mechanism_search_1h_730d_discovery_v1.json")
    args = parser.parse_args()
    report = run_search(
        symbols=tuple(str(item).upper() for item in args.symbols),
        data_dir=args.data_dir,
        micro_dir=args.micro_dir,
        context_dir=args.context_dir,
        top_per_family=max(1, int(args.top_per_family)),
        scope_days=max(60, int(args.scope_days)),
        discovery_only=not args.full_validation,
        include_oi_families=bool(args.include_oi_families),
        allow_derived_oi=bool(args.allow_derived_oi),
        regimes=tuple(str(item).upper() for item in args.regime),
        families=tuple(str(item) for item in args.family),
    )
    path = save_report(report, args.save)
    print(f"{report['report']} | coarse={report['coarse_count']} selected={report['selected_count']} full={len(report['full_validation'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
