# -*- coding: utf-8 -*-
"""Shared event-study utilities for 1h strategy research.

This module centralizes the repeated research mechanics used by candidate
libraries: event indexing, fixed-horizon exits, dynamic costs, shifted controls,
random controls, and period summaries. Candidate scripts should define signals;
this module should do the accounting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_TOTAL_COST_BPS = 20.0
DEFAULT_TAKER_FEE_ROUND_TRIP_BPS = 10.0
DEFAULT_SHIFT_BARS = (-8, -4, -2, -1, 1, 2, 4, 8)
DEFAULT_INITIAL_EQUITY_BPS = 10_000.0


@dataclass(frozen=True)
class EventStudyConfig:
    horizon: int = 16
    side: str = "LONG"
    entry_col: str = "open"
    exit_col: str = "close"
    fixed_cost_bps: float = DEFAULT_TOTAL_COST_BPS
    taker_fee_round_trip_bps: float = DEFAULT_TAKER_FEE_ROUND_TRIP_BPS
    cost_model: str = "dynamic"
    random_runs: int = 500
    random_seed: int = 20260526
    shift_bars: tuple[int, ...] = DEFAULT_SHIFT_BARS


def eligible_mask(frame: pd.DataFrame, horizon: int) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    if len(mask):
        # The event enters on the next bar and exits ``horizon`` bars after
        # the event.  Therefore the event at position ``len(frame) -
        # horizon - 1`` is valid when its exit is the final bar.  Excluding
        # ``horizon + 1`` rows unnecessarily discarded that event.
        tail = max(int(horizon), 1)
        mask.iloc[-tail:] = False
    return mask


def event_index(frame: pd.DataFrame, signal: pd.Series, horizon: int) -> pd.Index:
    mask = signal.reindex(frame.index).fillna(False).astype(bool) & eligible_mask(frame, horizon)
    return frame.index[mask]


def non_overlapping_event_index(frame: pd.DataFrame, signal: pd.Series, horizon: int) -> pd.Index:
    """Select causal events that do not overlap their fixed-horizon trade.

    ``event_index`` is intentionally an event-study primitive and keeps every
    eligible signal.  A strategy replay, however, cannot open a second
    position while the first fixed-horizon position is still open.  This
    helper applies a deterministic first-signal-wins policy using row
    positions, so it works for both 1h and 5m data without assuming a clock
    interval.  An event at the first row after the scheduled exit is allowed.
    """

    candidates = event_index(frame, signal, horizon)
    if len(candidates) == 0:
        return candidates
    candidate_positions = np.flatnonzero(frame.index.isin(candidates))
    kept_positions: list[int] = []
    last_exit_position = -1
    for position in candidate_positions:
        if int(position) <= last_exit_position:
            continue
        kept_positions.append(int(position))
        last_exit_position = int(position) + int(horizon)
    return frame.index[kept_positions]


def dynamic_cost_components(
    frame: pd.DataFrame,
    horizon: int,
    *,
    taker_fee_round_trip_bps: float = DEFAULT_TAKER_FEE_ROUND_TRIP_BPS,
) -> pd.DataFrame:
    """Return auditable cost components and the bounded round-trip cost.

    Every component is causal at the event candle.  The exit-side component is
    shifted to the scheduled exit candle only for realized PnL accounting; it
    is never used to generate or filter an entry signal.
    """

    components = pd.DataFrame(index=frame.index, dtype=float)
    components["taker_fee_bps"] = float(taker_fee_round_trip_bps)
    components["base_spread_bps"] = 8.0
    components["rvol_bps"] = 0.0
    components["range_expansion_bps"] = 0.0
    components["large_trade_share_bps"] = 0.0
    components["large_delta_bps"] = 0.0
    if "rvol20" in frame.columns:
        rvol = pd.to_numeric(frame["rvol20"], errors="coerce").fillna(1.0).clip(0.0, 5.0)
        components["rvol_bps"] = (rvol - 1.0).clip(lower=0.0) * 2.5
    if "range" in frame.columns:
        range_mean = frame["range"].rolling(20, min_periods=5).mean()
        expansion = (frame["range"] / range_mean.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0.0, 5.0)
        components["range_expansion_bps"] = (expansion - 1.0).clip(lower=0.0) * 3.0
    if {"agg_trade_quote_volume", "agg_large_buy_quote_50k", "agg_large_sell_quote_50k"}.issubset(frame.columns):
        notional = pd.to_numeric(frame["agg_trade_quote_volume"], errors="coerce").replace(0.0, np.nan)
        large_share = (
            pd.to_numeric(frame["agg_large_buy_quote_50k"], errors="coerce")
            + pd.to_numeric(frame["agg_large_sell_quote_50k"], errors="coerce")
        ) / notional
        components["large_trade_share_bps"] = large_share.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 1.0) * 8.0
    if "large_delta_ratio_10k" in frame.columns:
        components["large_delta_bps"] = pd.to_numeric(frame["large_delta_ratio_10k"], errors="coerce").abs().fillna(0.0).clip(0.0, 1.0) * 8.0
    elif "large_delta_ratio_50k" in frame.columns:
        components["large_delta_bps"] = pd.to_numeric(frame["large_delta_ratio_50k"], errors="coerce").abs().fillna(0.0).clip(0.0, 1.0) * 8.0

    components["one_side_bps"] = components.sum(axis=1)
    components["exit_side_bps"] = components["one_side_bps"].shift(-horizon)
    components["round_trip_bps"] = pd.concat(
        [components["one_side_bps"], components["exit_side_bps"]], axis=1
    ).max(axis=1).fillna(components["one_side_bps"])
    components["bounded_round_trip_bps"] = components["round_trip_bps"].clip(lower=18.0, upper=80.0)
    return components


def dynamic_cost_bps(
    frame: pd.DataFrame,
    horizon: int,
    *,
    taker_fee_round_trip_bps: float = DEFAULT_TAKER_FEE_ROUND_TRIP_BPS,
) -> pd.Series:
    """Deterministic liquidity-aware round-trip cost estimate in bps."""

    return dynamic_cost_components(
        frame,
        horizon,
        taker_fee_round_trip_bps=taker_fee_round_trip_bps,
    )["bounded_round_trip_bps"]


def cost_series(frame: pd.DataFrame, config: EventStudyConfig) -> pd.Series:
    if config.cost_model == "fixed20":
        return pd.Series(float(config.fixed_cost_bps), index=frame.index, dtype=float)
    return dynamic_cost_bps(frame, config.horizon, taker_fee_round_trip_bps=config.taker_fee_round_trip_bps)


def pnl_for_events(frame: pd.DataFrame, events: pd.Index, config: EventStudyConfig) -> np.ndarray:
    direction = 1.0 if config.side.upper() == "LONG" else -1.0
    entry = frame[config.entry_col].shift(-1)
    exit_price = frame[config.exit_col].shift(-config.horizon)
    pnl = (((exit_price - entry) / entry) * 10000.0 * direction - cost_series(frame, config)).reindex(events).dropna()
    return pnl.to_numpy(dtype=float)


def summarize_pnl(
    pnl: np.ndarray,
    *,
    initial_equity: float = DEFAULT_INITIAL_EQUITY_BPS,
) -> dict[str, Any]:
    if len(pnl) == 0:
        return {
            "trades": 0,
            "total_pnl_bps": None,
            "avg_pnl_bps": None,
            "profit_factor": None,
            "win_rate": None,
            "max_drawdown_bps": None,
        }
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(abs(losses.sum())) if len(losses) else 0.0
    # Include the starting point so a loss on the first trade is measured
    # against starting equity instead of becoming the initial peak itself.
    starting_equity = float(initial_equity)
    equity = np.concatenate((
        np.asarray([starting_equity], dtype=float),
        starting_equity + np.cumsum(pnl),
    ))
    dd = np.maximum.accumulate(equity) - equity
    return {
        "trades": int(len(pnl)),
        "total_pnl_bps": float(pnl.sum()),
        "avg_pnl_bps": float(pnl.mean()),
        "profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else None,
        "win_rate": float((pnl > 0).mean()),
        "max_drawdown_bps": float(dd.max()) if len(dd) else 0.0,
    }


def shifted_controls(frame: pd.DataFrame, signal: pd.Series, config: EventStudyConfig) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for shift in config.shift_bars:
        shifted = signal.shift(shift).fillna(False).astype(bool)
        events = event_index(frame, shifted, config.horizon)
        out[str(shift)] = summarize_pnl(pnl_for_events(frame, events, config))
    return out


def quantiles(series: pd.Series) -> dict[str, Any]:
    clean = series.dropna()
    if clean.empty:
        return {"p10": None, "p50": None, "p90": None, "p95": None}
    return {
        "p10": float(clean.quantile(0.10)),
        "p50": float(clean.quantile(0.50)),
        "p90": float(clean.quantile(0.90)),
        "p95": float(clean.quantile(0.95)),
    }


def random_controls(frame: pd.DataFrame, signal: pd.Series, config: EventStudyConfig) -> dict[str, Any]:
    real_n = int((signal.fillna(False).astype(bool) & eligible_mask(frame, config.horizon)).sum())
    eligible = frame.index[eligible_mask(frame, config.horizon)]
    if real_n <= 0 or len(eligible) <= real_n:
        return {"runs": 0}

    # Random controls are a research gate and are often run hundreds of times
    # per candidate.  The old implementation called ``choice`` and rebuilt a
    # pandas event frame once per run.  Keep the same without-replacement
    # semantics, but sample row positions in NumPy batches and calculate all
    # summary statistics in bulk.  This removes the hot Python loop without
    # changing the strategy/execution accounting.
    rng = np.random.default_rng(config.random_seed)
    # ``pnl_for_events`` is the single source of truth for entry/exit/cost
    # accounting.  The eligible mask guarantees that every selected row has a
    # complete forward horizon, so the returned vector is position-aligned.
    eligible_pnl = pnl_for_events(frame, eligible, config)
    if len(eligible_pnl) != len(eligible):
        # Preserve the safe historical behavior if malformed rows introduce
        # NaNs: fall back to the canonical per-run path rather than silently
        # misaligning event positions.
        totals, avgs, pfs, wins = [], [], [], []
        for _ in range(config.random_runs):
            sampled = pd.Index(rng.choice(eligible.to_numpy(), size=real_n, replace=False)).sort_values()
            stats = summarize_pnl(pnl_for_events(frame, sampled, config))
            totals.append(stats["total_pnl_bps"])
            avgs.append(stats["avg_pnl_bps"])
            wins.append(stats["win_rate"])
            pfs.append(stats["profit_factor"] if stats["profit_factor"] is not None else np.nan)
    else:
        totals, avgs, pfs, wins = [], [], [], []
        eligible_values = np.asarray(eligible_pnl, dtype=float)
        n_eligible = len(eligible_values)
        batch_size = 256
        remaining = int(config.random_runs)
        while remaining > 0:
            batch = min(batch_size, remaining)
            # Ranking independent uniforms gives one unique sample of
            # ``real_n`` positions per row and is substantially faster than
            # constructing pandas indices for every Monte Carlo run.
            uniforms = rng.random((batch, n_eligible))
            positions = np.argpartition(uniforms, real_n - 1, axis=1)[:, :real_n]
            sampled_pnl = eligible_values[positions]
            total = sampled_pnl.sum(axis=1)
            avg = sampled_pnl.mean(axis=1)
            win = (sampled_pnl > 0).mean(axis=1)
            gross_win = np.where(sampled_pnl > 0, sampled_pnl, 0.0).sum(axis=1)
            gross_loss = np.where(sampled_pnl < 0, -sampled_pnl, 0.0).sum(axis=1)
            pf = np.full(batch, np.nan, dtype=float)
            positive_loss = gross_loss > 0
            pf[positive_loss] = gross_win[positive_loss] / gross_loss[positive_loss]
            totals.extend(total.tolist())
            avgs.extend(avg.tolist())
            wins.extend(win.tolist())
            pfs.extend(pf.tolist())
            remaining -= batch

    return {
        "runs": int(config.random_runs),
        "same_trade_count": real_n,
        "total_pnl_bps": quantiles(pd.Series(totals)),
        "avg_pnl_bps": quantiles(pd.Series(avgs)),
        "profit_factor": quantiles(pd.Series(pfs)),
        "win_rate": quantiles(pd.Series(wins)),
    }


def year_stats(frame: pd.DataFrame, events: pd.Index, config: EventStudyConfig) -> dict[str, Any]:
    pnl = pnl_for_events(frame, events, config)
    rows = pd.DataFrame({"pnl": pnl}, index=events[: len(pnl)])
    rows["year"] = rows.index.year
    return {str(year): summarize_pnl(group["pnl"].to_numpy(dtype=float)) for year, group in rows.groupby("year")}


def recent_stats(frame: pd.DataFrame, events: pd.Index, config: EventStudyConfig, days: tuple[int, ...] = (60, 90, 120, 180, 365)) -> dict[str, Any]:
    end = frame.index.max()
    out: dict[str, Any] = {}
    for day_count in days:
        recent = events[events >= end - pd.Timedelta(days=day_count)]
        out[f"{day_count}d"] = summarize_pnl(pnl_for_events(frame, recent, config))
    return out


def cost_summary(frame: pd.DataFrame, events: pd.Index, config: EventStudyConfig) -> dict[str, Any]:
    costs = cost_series(frame, config).reindex(events).dropna()
    summary = {
        "name": config.cost_model,
        "median_cost_bps": float(costs.median()) if len(costs) else None,
        "p90_cost_bps": float(costs.quantile(0.90)) if len(costs) else None,
        "max_cost_bps": float(costs.max()) if len(costs) else None,
    }
    if config.cost_model != "fixed20" and len(costs):
        components = dynamic_cost_components(
            frame,
            config.horizon,
            taker_fee_round_trip_bps=config.taker_fee_round_trip_bps,
        ).reindex(events)
        component_summary = {}
        for column in (
            "taker_fee_bps",
            "base_spread_bps",
            "rvol_bps",
            "range_expansion_bps",
            "large_trade_share_bps",
            "large_delta_bps",
            "bounded_round_trip_bps",
        ):
            values = pd.to_numeric(components[column], errors="coerce").dropna()
            component_summary[column] = {
                "median": float(values.median()) if len(values) else None,
                "p90": float(values.quantile(0.90)) if len(values) else None,
            }
        summary["components"] = component_summary
    return summary
