# -*- coding: utf-8 -*-
"""Frozen target-excluded breadth-thrust LONG diagnostics.

The signal is built entirely from peer assets. SOL, BTC, and ETH are evaluated
as separate LONG sleeves, but simultaneous observations count as one macro
event cluster in the pooled evidence.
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

from analysis.strategy_factory.breadth_universe_audit import (  # noqa: E402
    ALL_SYMBOLS,
    COHORT,
    TARGETS,
)
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402


HORIZONS = (8, 16, 24, 48, 72)
PRIMARY_HORIZON = 48
ROUND_TRIP_COST_BPS = 20.0
STRESS_EXTRA_COST_BPS = 20.0
DECLUSTER_BARS = 48
SHIFT_BARS = (-24, -12, -6, 6, 12, 24)
RANDOM_RUNS = 500
RANDOM_SEED = 20260702


def load_market_frames(
    data_dir: str | Path = "data/historical",
) -> dict[str, pd.DataFrame]:
    """Load and align the fixed cohort to its strict common hourly index."""

    root = Path(data_dir)
    frames = {
        symbol: load_historical_ohlcv(symbol, root, "1h", index=True).sort_index()
        for symbol in ALL_SYMBOLS
    }
    common = frames[ALL_SYMBOLS[0]].index
    for frame in frames.values():
        common = common.intersection(frame.index)
    common = common.sort_values()
    if common.empty:
        raise ValueError("fixed breadth cohort has no common timestamps")
    return {symbol: frame.reindex(common).copy() for symbol, frame in frames.items()}


def _peer_feature_matrices(
    frames: dict[str, pd.DataFrame],
    peers: tuple[str, ...],
) -> dict[str, pd.DataFrame]:
    returns: dict[str, pd.Series] = {}
    volume_expansion: dict[str, pd.Series] = {}
    available: dict[str, pd.Series] = {}
    for symbol in peers:
        frame = frames[symbol]
        close = pd.to_numeric(frame["close"], errors="coerce")
        quote = pd.to_numeric(frame["quote_volume"], errors="coerce")
        ret24 = close.pct_change(24, fill_method=None)
        volume24 = quote.rolling(24, min_periods=24).sum()
        volume_baseline = (
            volume24.rolling(720, min_periods=360).median().shift(1)
        )
        returns[symbol] = ret24
        volume_expansion[symbol] = volume24.gt(volume_baseline)
        available[symbol] = ret24.notna() & volume_baseline.notna()
    return {
        "returns": pd.DataFrame(returns),
        "volume_expansion": pd.DataFrame(volume_expansion),
        "available": pd.DataFrame(available),
    }


def build_breadth_frame(
    frames: dict[str, pd.DataFrame],
    target: str,
    *,
    peers: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Build peer-only breadth features alongside target execution prices."""

    target = target.upper()
    peer_symbols = peers or tuple(symbol for symbol in COHORT if symbol != target)
    if target in peer_symbols:
        raise ValueError(f"target leakage: {target} appears in peer cohort")
    matrices = _peer_feature_matrices(frames, peer_symbols)
    peer_returns = matrices["returns"].where(matrices["available"])
    availability = matrices["available"].mean(axis=1)
    positive_breadth = peer_returns.gt(0.0).sum(axis=1).div(
        matrices["available"].sum(axis=1).replace(0, np.nan)
    )
    volume_participation = matrices["volume_expansion"].where(
        matrices["available"]
    ).sum(axis=1).div(matrices["available"].sum(axis=1).replace(0, np.nan))

    frame = frames[target].copy()
    frame["peer_positive_return_breadth_24h"] = positive_breadth
    frame["peer_breadth_prior24h_min"] = (
        positive_breadth.shift(1).rolling(24, min_periods=24).min()
    )
    frame["peer_breadth_change_6h"] = positive_breadth - positive_breadth.shift(6)
    frame["peer_median_return_24h"] = peer_returns.median(axis=1, skipna=True)
    frame["peer_volume_participation_24h"] = volume_participation
    frame["peer_contributor_count"] = matrices["available"].sum(axis=1).astype(int)
    frame["peer_availability"] = availability
    frame.attrs["target"] = target
    frame.attrs["peers"] = peer_symbols
    return frame


def build_raw_event(frame: pd.DataFrame) -> pd.Series:
    """Apply the single frozen breadth-thrust definition."""

    return (
        frame["peer_breadth_prior24h_min"].le(0.40)
        & frame["peer_positive_return_breadth_24h"].ge(0.80)
        & frame["peer_breadth_change_6h"].ge(0.40)
        & frame["peer_median_return_24h"].ge(0.02)
        & frame["peer_volume_participation_24h"].ge(0.70)
        & frame["peer_availability"].eq(1.0)
    ).fillna(False)


def decluster_signal(
    signal: pd.Series,
    bars: int = DECLUSTER_BARS,
) -> pd.Series:
    """Keep the first event and suppress the following `bars` observations."""

    raw = signal.fillna(False).astype(bool).to_numpy()
    kept = np.zeros(len(raw), dtype=bool)
    last = -bars - 1
    for position, is_event in enumerate(raw):
        if is_event and position - last > bars:
            kept[position] = True
            last = position
    return pd.Series(kept, index=signal.index, dtype=bool)


def _eligible_signal(
    signal: pd.Series,
    horizon: int,
) -> pd.Series:
    mask = signal.fillna(False).astype(bool).copy()
    if len(mask):
        mask.iloc[-(horizon + 1) :] = False
    return mask


def _forward_return_bps(
    frame: pd.DataFrame,
    horizon: int,
    *,
    total_cost_bps: float = ROUND_TRIP_COST_BPS,
) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    exit_price = pd.to_numeric(frame["open"], errors="coerce").shift(
        -(horizon + 1)
    )
    return (exit_price / entry - 1.0) * 10000.0 - total_cost_bps


def _gross_forward_return_bps(
    frame: pd.DataFrame,
    horizon: int,
) -> pd.Series:
    return _forward_return_bps(frame, horizon, total_cost_bps=0.0)


def _trade_rule_returns_bps(
    frame: pd.DataFrame,
    horizon: int = PRIMARY_HORIZON,
    *,
    total_cost_bps: float = ROUND_TRIP_COST_BPS,
) -> pd.Series:
    """Return for next-open entry and next-open exit after breadth decay/48h."""

    output = pd.Series(np.nan, index=frame.index, dtype=float)
    opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
    breadth = pd.to_numeric(
        frame["peer_positive_return_breadth_24h"],
        errors="coerce",
    ).to_numpy(dtype=float)
    for position in range(len(frame)):
        entry_position = position + 1
        final_exit_position = position + horizon + 1
        if final_exit_position >= len(frame):
            continue
        exit_position = final_exit_position
        for decision_position in range(position + 1, position + horizon + 1):
            if np.isfinite(breadth[decision_position]) and breadth[
                decision_position
            ] < 0.50:
                exit_position = decision_position + 1
                break
        entry = opens[entry_position]
        exit_price = opens[exit_position]
        if entry > 0.0 and np.isfinite(entry) and np.isfinite(exit_price):
            output.iloc[position] = (
                (exit_price / entry - 1.0) * 10000.0 - total_cost_bps
            )
    return output


def _profit_factor(values: pd.Series) -> float | None:
    wins = float(values[values > 0.0].sum())
    losses = abs(float(values[values < 0.0].sum()))
    return wins / losses if losses > 0.0 else None


def _max_drawdown_bps(values: pd.Series) -> float | None:
    if values.empty:
        return None
    equity = values.cumsum()
    drawdown = equity.cummax() - equity
    return float(drawdown.max())


def _mfe_mae(
    frame: pd.DataFrame,
    events: pd.Index,
    horizon: int,
) -> tuple[pd.Series, pd.Series]:
    mfe: dict[pd.Timestamp, float] = {}
    mae: dict[pd.Timestamp, float] = {}
    for event in events:
        position = frame.index.get_loc(event)
        entry_position = position + 1
        end_position = position + horizon
        if entry_position >= len(frame) or end_position >= len(frame):
            continue
        entry = float(frame["open"].iloc[entry_position])
        path = frame.iloc[entry_position : end_position + 1]
        mfe[event] = (float(path["high"].max()) / entry - 1.0) * 10000.0
        mae[event] = (1.0 - float(path["low"].min()) / entry) * 10000.0
    return pd.Series(mfe, dtype=float), pd.Series(mae, dtype=float)


def summarize_events(
    frame: pd.DataFrame,
    signal: pd.Series,
    horizon: int = PRIMARY_HORIZON,
    *,
    total_cost_bps: float = ROUND_TRIP_COST_BPS,
    start: pd.Timestamp | None = None,
) -> dict[str, Any]:
    mask = _eligible_signal(signal.reindex(frame.index), horizon)
    if start is not None:
        mask &= frame.index >= start
    events = frame.index[mask]
    returns = _forward_return_bps(
        frame,
        horizon,
        total_cost_bps=total_cost_bps,
    ).reindex(events).dropna()
    mfe, mae = _mfe_mae(frame, returns.index, horizon)
    avg_mfe = float(mfe.mean()) if len(mfe) else None
    avg_mae = float(mae.mean()) if len(mae) else None
    return {
        "events": int(len(returns)),
        "total_return_pct_fixed_notional": (
            float(returns.sum() / 100.0) if len(returns) else None
        ),
        "mean_bps": float(returns.mean()) if len(returns) else None,
        "median_bps": float(returns.median()) if len(returns) else None,
        "hit_rate": float(returns.gt(0.0).mean()) if len(returns) else None,
        "profit_factor": _profit_factor(returns) if len(returns) else None,
        "max_drawdown_bps": _max_drawdown_bps(returns),
        "avg_mfe_bps": avg_mfe,
        "avg_mae_bps": avg_mae,
        "mfe_mae_ratio": (
            float(avg_mfe / avg_mae)
            if avg_mfe is not None and avg_mae is not None and avg_mae > 0.0
            else None
        ),
    }


def summarize_trade_rule(
    frame: pd.DataFrame,
    signal: pd.Series,
    *,
    horizon: int = PRIMARY_HORIZON,
    total_cost_bps: float = ROUND_TRIP_COST_BPS,
    start: pd.Timestamp | None = None,
) -> dict[str, Any]:
    mask = _eligible_signal(signal.reindex(frame.index), horizon)
    if start is not None:
        mask &= frame.index >= start
    returns = _trade_rule_returns_bps(
        frame,
        horizon,
        total_cost_bps=total_cost_bps,
    )[mask].dropna()
    return {
        "events": int(len(returns)),
        "total_return_pct_fixed_notional": (
            float(returns.sum() / 100.0) if len(returns) else None
        ),
        "mean_bps": float(returns.mean()) if len(returns) else None,
        "median_bps": float(returns.median()) if len(returns) else None,
        "hit_rate": float(returns.gt(0.0).mean()) if len(returns) else None,
        "profit_factor": _profit_factor(returns) if len(returns) else None,
        "max_drawdown_bps": _max_drawdown_bps(returns),
    }


def _realized_volatility_quartile(frame: pd.DataFrame) -> pd.Series:
    returns = pd.to_numeric(frame["close"], errors="coerce").pct_change(
        fill_method=None
    )
    vol = returns.rolling(24, min_periods=24).std().shift(1)
    percentile = vol.rolling(2160, min_periods=720).rank(pct=True)
    quartile = np.ceil(percentile.clip(lower=0.000001, upper=1.0) * 4.0)
    return quartile.astype("Int64")


def _causal_quartile(series: pd.Series) -> pd.Series:
    percentile = (
        pd.to_numeric(series, errors="coerce")
        .shift(1)
        .rolling(2160, min_periods=720)
        .rank(pct=True)
    )
    quartile = np.ceil(percentile.clip(lower=0.000001, upper=1.0) * 4.0)
    return quartile.astype("Int64")


def _spacing_ok(
    candidate_position: int,
    selected_positions: list[int],
    bars: int,
) -> bool:
    return all(abs(candidate_position - current) > bars for current in selected_positions)


def matched_random_controls(
    frame: pd.DataFrame,
    signal: pd.Series,
    *,
    horizon: int = PRIMARY_HORIZON,
    runs: int = RANDOM_RUNS,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Match by calendar year and causal target-volatility quartile."""

    real_mask = _eligible_signal(signal.reindex(frame.index), horizon)
    real_events = frame.index[real_mask]
    if len(real_events) == 0:
        return {"status": "INSUFFICIENT_SAMPLE", "runs": 0, "real_events": 0}

    returns = _trade_rule_returns_bps(frame, horizon)
    volatility_quartile = _realized_volatility_quartile(frame)
    target_momentum_quartile = _causal_quartile(
        pd.to_numeric(frame["close"], errors="coerce").pct_change(
            24,
            fill_method=None,
        )
    )
    btc_momentum_quartile = frame.get(
        "_btc_momentum_quartile",
        target_momentum_quartile,
    )
    eligible = returns.notna() & ~real_mask
    event_positions = np.flatnonzero(real_mask.to_numpy())
    exclusion = np.zeros(len(frame), dtype=bool)
    for position in event_positions:
        left = max(0, position - DECLUSTER_BARS)
        right = min(len(frame), position + DECLUSTER_BARS + 1)
        exclusion[left:right] = True
    eligible &= ~pd.Series(exclusion, index=frame.index)
    rng = np.random.default_rng(seed)
    means: list[float] = []
    pfs: list[float] = []
    completed = 0
    fallback_counts = {"exact": 0, "year": 0, "global": 0}

    event_rows = [
        (
            event,
            int(event.year),
            (
                int(volatility_quartile.loc[event])
                if pd.notna(volatility_quartile.loc[event])
                else None
            ),
            (
                int(target_momentum_quartile.loc[event])
                if pd.notna(target_momentum_quartile.loc[event])
                else None
            ),
            (
                int(btc_momentum_quartile.loc[event])
                if pd.notna(btc_momentum_quartile.loc[event])
                else None
            ),
        )
        for event in real_events
    ]
    eligible_positions = np.flatnonzero(eligible.to_numpy())
    years = frame.index.year.to_numpy()
    vol_values = volatility_quartile.to_numpy(dtype=float, na_value=np.nan)
    target_values = target_momentum_quartile.to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    btc_values = btc_momentum_quartile.to_numpy(dtype=float, na_value=np.nan)
    return_values = returns.to_numpy(dtype=float)
    year_pools = {
        year: eligible_positions[years[eligible_positions] == year]
        for year in sorted(set(years[eligible_positions]))
    }
    exact_pools: dict[tuple[int, int | None, int | None, int | None], np.ndarray] = {}
    for _, year, vol_quartile, target_quartile, btc_quartile in event_rows:
        key = (year, vol_quartile, target_quartile, btc_quartile)
        if key in exact_pools:
            continue
        pool = year_pools.get(year, np.array([], dtype=int))
        mask = np.ones(len(pool), dtype=bool)
        if vol_quartile is not None:
            mask &= vol_values[pool] == vol_quartile
        if target_quartile is not None:
            mask &= target_values[pool] == target_quartile
        if btc_quartile is not None:
            mask &= btc_values[pool] == btc_quartile
        exact_pools[key] = pool[mask]

    def choose_position(
        pool: np.ndarray,
        selected_positions: list[int],
        selected_set: set[int],
    ) -> int | None:
        if not len(pool):
            return None
        attempts = min(max(len(pool), 32), 256)
        candidates = pool[rng.integers(0, len(pool), size=attempts)]
        for candidate in candidates:
            position = int(candidate)
            if position in selected_set:
                continue
            if _spacing_ok(position, selected_positions, DECLUSTER_BARS):
                return position
        start = int(rng.integers(0, len(pool)))
        for offset in range(len(pool)):
            position = int(pool[(start + offset) % len(pool)])
            if position in selected_set:
                continue
            if _spacing_ok(position, selected_positions, DECLUSTER_BARS):
                return position
        return None

    for _ in range(runs):
        selected_positions: list[int] = []
        selected_set: set[int] = set()
        run_fallback = {"exact": 0, "year": 0, "global": 0}
        order = rng.permutation(len(event_rows))
        success = True
        for event_number in order:
            _, year, vol_quartile, target_quartile, btc_quartile = event_rows[
                int(event_number)
            ]
            key = (year, vol_quartile, target_quartile, btc_quartile)
            tiers = (
                ("exact", exact_pools[key]),
                ("year", year_pools.get(year, np.array([], dtype=int))),
                ("global", eligible_positions),
            )
            chosen: int | None = None
            tier_used = ""
            for tier_name, pool in tiers:
                chosen = choose_position(pool, selected_positions, selected_set)
                if chosen is not None:
                    tier_used = tier_name
                    break
            if chosen is None:
                success = False
                break
            selected_positions.append(chosen)
            selected_set.add(chosen)
            run_fallback[tier_used] += 1
        if not success:
            continue
        sampled = pd.Series(return_values[selected_positions]).dropna()
        if len(sampled) != len(real_events):
            continue
        means.append(float(sampled.mean()))
        pf = _profit_factor(sampled)
        pfs.append(float(pf) if pf is not None else np.nan)
        for key, value in run_fallback.items():
            fallback_counts[key] += value
        completed += 1

    if not completed:
        return {
            "status": "INSUFFICIENT_MATCHED_RANDOM_RUNS",
            "runs": 0,
            "requested_runs": int(runs),
            "real_events": int(len(real_events)),
        }
    null_means = pd.Series(means)
    null_pfs = pd.Series(pfs).dropna()
    real_returns = returns.reindex(real_events).dropna()
    return {
        "status": (
            "PASS"
            if float(real_returns.mean()) > float(null_means.quantile(0.90))
            else "FAIL"
        ),
        "runs": int(completed),
        "requested_runs": int(runs),
        "same_event_count": int(len(real_events)),
        "matching": (
            "calendar_year_plus_causal_target_volatility_target_momentum_"
            "and_btc_momentum_quartiles"
        ),
        "real_event_plus_minus_48h_excluded": True,
        "fallback_counts": fallback_counts,
        "real_mean_bps": float(real_returns.mean()),
        "null_mean_bps": {
            "p50": float(null_means.quantile(0.50)),
            "p90": float(null_means.quantile(0.90)),
            "p95": float(null_means.quantile(0.95)),
        },
        "null_profit_factor": {
            "p50": float(null_pfs.quantile(0.50)) if len(null_pfs) else None,
            "p90": float(null_pfs.quantile(0.90)) if len(null_pfs) else None,
        },
    }


def shifted_controls(
    frame: pd.DataFrame,
    signal: pd.Series,
    *,
    horizon: int = PRIMARY_HORIZON,
) -> dict[str, Any]:
    controls: dict[str, Any] = {}
    for shift in SHIFT_BARS:
        shifted = signal.shift(shift).fillna(False).astype(bool)
        controls[str(shift)] = summarize_trade_rule(
            frame,
            shifted,
            horizon=horizon,
        )
    return controls


def _target_momentum_control(frame: pd.DataFrame) -> pd.Series:
    close = pd.to_numeric(frame["close"], errors="coerce")
    quote = pd.to_numeric(frame["quote_volume"], errors="coerce")
    ret24 = close.pct_change(24, fill_method=None)
    volume24 = quote.rolling(24, min_periods=24).sum()
    baseline = volume24.rolling(720, min_periods=360).median().shift(1)
    raw = ret24.ge(0.02) & volume24.gt(baseline)
    return decluster_signal(raw)


def _factor_control_signal(
    frames: dict[str, pd.DataFrame],
    target: str,
) -> pd.Series:
    if target != "BTC":
        driver = frames["BTC"]
        close = pd.to_numeric(driver["close"], errors="coerce")
        quote = pd.to_numeric(driver["quote_volume"], errors="coerce")
        ret24 = close.pct_change(24, fill_method=None)
        volume24 = quote.rolling(24, min_periods=24).sum()
        volume_ok = volume24.gt(
            volume24.rolling(720, min_periods=360).median().shift(1)
        )
    else:
        peers = tuple(symbol for symbol in COHORT if symbol != "BTC")
        matrices = _peer_feature_matrices(frames, peers)
        returns = matrices["returns"].where(matrices["available"])
        ret24 = returns.mean(axis=1)
        volume_ok = (
            matrices["volume_expansion"].where(matrices["available"]).mean(axis=1)
            >= 0.70
        )
    prior_min = ret24.shift(1).rolling(24, min_periods=24).min()
    raw = (
        ret24.ge(0.02)
        & prior_min.le(0.0)
        & ret24.sub(ret24.shift(6)).ge(0.02)
        & volume_ok
    )
    return decluster_signal(raw)


def _shared_beta_residual(
    frames: dict[str, pd.DataFrame],
    target: str,
    signal: pd.Series,
    horizon: int = PRIMARY_HORIZON,
) -> dict[str, Any]:
    peers = tuple(symbol for symbol in COHORT if symbol != target)
    target_hourly = pd.to_numeric(
        frames[target]["close"],
        errors="coerce",
    ).pct_change(fill_method=None)
    peer_hourly = pd.DataFrame(
        {
            symbol: pd.to_numeric(
                frames[symbol]["close"],
                errors="coerce",
            ).pct_change(fill_method=None)
            for symbol in peers
        }
    ).mean(axis=1)
    rolling_covariance = target_hourly.rolling(720, min_periods=576).cov(
        peer_hourly
    )
    rolling_variance = peer_hourly.rolling(720, min_periods=576).var()
    beta = (rolling_covariance / rolling_variance.replace(0.0, np.nan)).shift(1)
    target_return = _gross_forward_return_bps(frames[target], horizon)
    peer_returns = pd.DataFrame(
        {
            symbol: _gross_forward_return_bps(frames[symbol], horizon)
            for symbol in peers
        }
    )
    peer_factor = peer_returns.mean(axis=1)
    frame_events = frames[target].index[
        _eligible_signal(signal.reindex(frames[target].index), horizon)
    ]
    residual = (target_return - beta * peer_factor).reindex(frame_events).dropna()
    return {
        "events": int(len(residual)),
        "definition": (
            "target_gross_forward_bps_minus_causal_720h_beta_times_"
            "equal_weight_target_excluded_peer_forward_bps"
        ),
        "mean_residual_bps": float(residual.mean()) if len(residual) else None,
        "median_residual_bps": float(residual.median()) if len(residual) else None,
        "positive_residual_rate": (
            float(residual.gt(0.0).mean()) if len(residual) else None
        ),
    }


def leave_one_peer_out(
    frames: dict[str, pd.DataFrame],
    target: str,
    base_events: int,
) -> dict[str, Any]:
    peers = tuple(symbol for symbol in COHORT if symbol != target)
    variants: dict[str, Any] = {}
    for omitted in peers:
        reduced = tuple(symbol for symbol in peers if symbol != omitted)
        reduced_frame = build_breadth_frame(frames, target, peers=reduced)
        signal = decluster_signal(build_raw_event(reduced_frame))
        holdout_start = _holdout_start(reduced_frame)
        recent_start = reduced_frame.index.max() - pd.Timedelta(days=120)
        primary = summarize_trade_rule(reduced_frame, signal)
        holdout = summarize_trade_rule(
            reduced_frame,
            signal,
            start=holdout_start,
        )
        recent = summarize_trade_rule(
            reduced_frame,
            signal,
            start=recent_start,
        )
        stress = summarize_trade_rule(
            reduced_frame,
            signal,
            total_cost_bps=ROUND_TRIP_COST_BPS + STRESS_EXTRA_COST_BPS,
        )
        residual = _shared_beta_residual(frames, target, signal)
        mandatory = {
            "sample_80": primary["events"] >= 80,
            "positive_mean": (
                primary["mean_bps"] is not None and primary["mean_bps"] > 0.0
            ),
            "pf_1_20": (primary["profit_factor"] or 0.0) >= 1.20,
            "holdout_positive": (
                holdout["total_return_pct_fixed_notional"] is not None
                and holdout["total_return_pct_fixed_notional"] > 0.0
            ),
            "last_120d_positive": (
                recent["total_return_pct_fixed_notional"] is not None
                and recent["total_return_pct_fixed_notional"] > 0.0
            ),
            "stress_positive": (
                stress["total_return_pct_fixed_notional"] is not None
                and stress["total_return_pct_fixed_notional"] > 0.0
            ),
            "residual_positive": (
                residual["mean_residual_bps"] is not None
                and residual["mean_residual_bps"] > 0.0
            ),
        }
        variants[omitted] = {
            "primary": primary,
            "holdout_final_30pct": holdout,
            "last_120d": recent,
            "stress_extra_20bps": stress,
            "shared_beta_residual": residual,
            "mandatory_gates": mandatory,
            "collapse": not all(mandatory.values()),
        }
    counts = [row["primary"]["events"] for row in variants.values()]
    means = [row["primary"]["mean_bps"] for row in variants.values()]
    min_retention = (
        min(counts) / base_events if counts and base_events > 0 else 0.0
    )
    positive_fraction = (
        sum(value is not None and value > 0.0 for value in means) / len(means)
        if means
        else 0.0
    )
    collapsed = [name for name, row in variants.items() if row["collapse"]]
    stable = (
        min_retention >= 0.70
        and positive_fraction == 1.0
        and not collapsed
    )
    return {
        "status": "PASS" if stable else "FAIL",
        "minimum_event_retention": float(min_retention),
        "positive_mean_fraction": float(positive_fraction),
        "collapsed_variants": collapsed,
        "variants": variants,
    }


def _holdout_start(frame: pd.DataFrame) -> pd.Timestamp:
    position = min(max(int(len(frame) * 0.70), 0), len(frame) - 1)
    return frame.index[position]


def evaluate_target(
    frames: dict[str, pd.DataFrame],
    target: str,
    *,
    random_runs: int = RANDOM_RUNS,
) -> dict[str, Any]:
    frame = build_breadth_frame(frames, target)
    btc_momentum = pd.to_numeric(
        frames["BTC"]["close"],
        errors="coerce",
    ).pct_change(24, fill_method=None)
    frame["_btc_momentum_quartile"] = _causal_quartile(btc_momentum)
    raw_signal = build_raw_event(frame)
    signal = decluster_signal(raw_signal)
    holdout_start = _holdout_start(frame)
    recent_start = frame.index.max() - pd.Timedelta(days=120)
    horizons = {
        str(horizon): summarize_events(frame, signal, horizon)
        for horizon in HORIZONS
    }
    forward_primary = horizons[str(PRIMARY_HORIZON)]
    primary = summarize_trade_rule(frame, signal)
    holdout = summarize_trade_rule(
        frame,
        signal,
        start=holdout_start,
    )
    recent = summarize_trade_rule(
        frame,
        signal,
        start=recent_start,
    )
    stress = summarize_trade_rule(
        frame,
        signal,
        total_cost_bps=ROUND_TRIP_COST_BPS + STRESS_EXTRA_COST_BPS,
    )
    shifts = shifted_controls(frame, signal)
    random_control = matched_random_controls(
        frame,
        signal,
        runs=random_runs,
        seed=RANDOM_SEED + TARGETS.index(target),
    )
    target_momentum = summarize_trade_rule(
        frame,
        _target_momentum_control(frame),
    )
    factor = summarize_trade_rule(
        frame,
        _factor_control_signal(frames, target),
    )
    residual = _shared_beta_residual(frames, target, signal)
    leave_one_out = leave_one_peer_out(frames, target, primary["events"])

    shifted_means = [
        row["mean_bps"]
        for row in shifts.values()
        if row["mean_bps"] is not None
    ]
    primary_mean = primary["mean_bps"]
    gates = {
        "sample_80": primary["events"] >= 80,
        "profit_factor_1_20": (primary["profit_factor"] or 0.0) >= 1.20,
        "positive_primary_mean": primary_mean is not None and primary_mean > 0.0,
        "mfe_mae_1_20": (forward_primary["mfe_mae_ratio"] or 0.0) >= 1.20,
        "holdout_positive": (
            holdout["events"] > 0
            and holdout["total_return_pct_fixed_notional"] is not None
            and holdout["total_return_pct_fixed_notional"] > 0.0
        ),
        "last_120d_positive": (
            recent["events"] > 0
            and recent["total_return_pct_fixed_notional"] is not None
            and recent["total_return_pct_fixed_notional"] > 0.0
        ),
        "stress_positive": (
            stress["total_return_pct_fixed_notional"] is not None
            and stress["total_return_pct_fixed_notional"] > 0.0
        ),
        "positive_shared_beta_residual": (
            residual["mean_residual_bps"] is not None
            and residual["mean_residual_bps"] > 0.0
        ),
        "beats_target_momentum": (
            primary_mean is not None
            and target_momentum["mean_bps"] is not None
            and primary_mean > target_momentum["mean_bps"]
        ),
        "beats_single_factor_control": (
            primary_mean is not None
            and factor["mean_bps"] is not None
            and primary_mean > factor["mean_bps"]
        ),
        "beats_all_shifted_controls": (
            primary_mean is not None
            and bool(shifted_means)
            and primary_mean > max(shifted_means)
        ),
        "beats_matched_random_p90": random_control.get("status") == "PASS",
        "leave_one_peer_out_stable": leave_one_out["status"] == "PASS",
    }
    if not gates["sample_80"]:
        decision = "INSUFFICIENT_SAMPLE_NO_BLUEPRINT"
    elif all(gates.values()):
        decision = "BLUEPRINT_READY"
    else:
        decision = "MECHANISM_RANDOM_LIKE_OR_BETA_ONLY"
    return {
        "symbol": target,
        "side": "LONG_ONLY",
        "independent_from_short": True,
        "target_excluded_from_signal": target not in frame.attrs["peers"],
        "peers": list(frame.attrs["peers"]),
        "data": {
            "rows": int(len(frame)),
            "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(),
            "holdout_start": holdout_start.isoformat(),
            "last_120d_start": recent_start.isoformat(),
        },
        "raw_event_count": int(raw_signal.sum()),
        "declustered_event_count": int(signal.sum()),
        "horizons": horizons,
        "primary_trade_rule": primary,
        "holdout_final_30pct": holdout,
        "last_120d": recent,
        "stress_extra_20bps": stress,
        "controls": {
            "target_momentum": target_momentum,
            "single_factor": factor,
            "shared_beta_residual": residual,
            "shifted": shifts,
            "matched_random": random_control,
            "leave_one_peer_out": leave_one_out,
        },
        "gates": gates,
        "decision": decision,
        "_signal": signal,
    }


def pooled_macro_cluster_signal(
    signals: dict[str, pd.Series],
    *,
    bars: int = DECLUSTER_BARS,
) -> pd.Series:
    if not signals:
        return pd.Series(dtype=bool)
    index = next(iter(signals.values())).index
    pooled = pd.Series(False, index=index)
    for signal in signals.values():
        pooled |= signal.reindex(index).fillna(False).astype(bool)
    return decluster_signal(pooled, bars)


def build_report(
    data_dir: str | Path = "data/historical",
    *,
    random_runs: int = RANDOM_RUNS,
) -> dict[str, Any]:
    frames = load_market_frames(data_dir)
    evaluated = [
        evaluate_target(frames, target, random_runs=random_runs)
        for target in TARGETS
    ]
    signals = {
        row["symbol"]: row.pop("_signal")
        for row in evaluated
    }
    pooled_signal = pooled_macro_cluster_signal(signals)
    pooled_clusters = int(pooled_signal.sum())
    for row in evaluated:
        row["gates"]["pooled_macro_clusters_80"] = pooled_clusters >= 80
        if (
            row["decision"] == "BLUEPRINT_READY"
            and not row["gates"]["pooled_macro_clusters_80"]
        ):
            row["decision"] = "INSUFFICIENT_SAMPLE_NO_BLUEPRINT"

    passing = [
        row["symbol"] for row in evaluated if row["decision"] == "BLUEPRINT_READY"
    ]
    if pooled_clusters < 80:
        family_decision = "INSUFFICIENT_SAMPLE_NO_BLUEPRINT"
    elif passing:
        family_decision = "BLUEPRINT_READY"
    else:
        family_decision = "MECHANISM_RANDOM_LIKE_OR_BETA_ONLY"
    return {
        "schema_version": "cross_sectional_breadth_thrust_diagnostics_v1",
        "report": "TARGET_EXCLUDED_CROSS_SECTIONAL_BREADTH_THRUST_LONG",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "mechanism_id": "cross_sectional_breadth_thrust_long",
        "mechanism_contract": {
            "side": "LONG_ONLY",
            "independent_from_short": True,
            "signal_source": "target_excluded_fixed_peer_cohort",
            "entry": "closed_event_bar_t_then_target_t_plus_1_open",
            "exit": f"next_open_after_{PRIMARY_HORIZON}_complete_hours",
            "breadth_decay_exit": (
                "first_closed_bar_with_peer_positive_breadth_below_0_50_"
                "then_next_open"
            ),
            "round_trip_cost_bps": ROUND_TRIP_COST_BPS,
            "stress_extra_cost_bps": STRESS_EXTRA_COST_BPS,
            "decluster_rule": (
                f"keep_first_then_suppress_next_{DECLUSTER_BARS}_hourly_bars"
            ),
            "threshold_optimization": False,
        },
        "universe": {
            "cohort": list(COHORT),
            "targets": list(TARGETS),
            "fixed_established_liquidity_proof_of_concept": True,
            "point_in_time_universe": False,
            "survivorship_bias_eliminated": False,
        },
        "pooled_macro_event_clusters": pooled_clusters,
        "symbols": evaluated,
        "passing_symbols": passing,
        "family_decision": family_decision,
        "direction_check": {
            "verdict": "CONTINUE_WITH_CONSTRAINTS" if passing else "KILL",
            "is_this_still_the_right_direction": "Yes" if passing else "No",
            "evidence_against_continuing": (
                "No target may advance if peer breadth fails to add value over "
                "target momentum, shared beta, timing shifts, matched random "
                "events, or leave-one-peer-out variants."
            ),
            "materially_different_path_considered": (
                "Independent target-internal forced-flow LONG mechanisms were "
                "tested first and killed; this event is cross-sectional and "
                "target-excluded."
            ),
            "stop_condition": (
                "If no target is BLUEPRINT_READY, freeze this cohort and event "
                "definition; do not tune thresholds, horizon, or membership."
            ),
        },
    }


def record_negative_evidence(
    report: dict[str, Any],
    path: str | Path = "analysis/strategy_factory/negative_evidence.json",
) -> bool:
    if report["family_decision"] == "BLUEPRINT_READY":
        return False
    item = Path(path)
    payload = json.loads(item.read_text(encoding="utf-8"))
    evidence = payload.setdefault("negative_evidence", [])
    mechanism_id = report["mechanism_id"]
    if any(row.get("mechanism_id") == mechanism_id for row in evidence):
        return False
    primary = {
        row["symbol"]: {
            "events": row["primary_trade_rule"]["events"],
            "mean_bps": row["primary_trade_rule"]["mean_bps"],
            "profit_factor": row["primary_trade_rule"]["profit_factor"],
            "fixed_48h_mean_bps": row["horizons"][str(PRIMARY_HORIZON)][
                "mean_bps"
            ],
            "fixed_48h_mfe_mae_ratio": row["horizons"][
                str(PRIMARY_HORIZON)
            ]["mfe_mae_ratio"],
            "holdout_pct": row["holdout_final_30pct"][
                "total_return_pct_fixed_notional"
            ],
            "last_120d_pct": row["last_120d"][
                "total_return_pct_fixed_notional"
            ],
            "decision": row["decision"],
        }
        for row in report["symbols"]
    }
    evidence.append(
        {
            "mechanism_id": mechanism_id,
            "tested_event": (
                "frozen target-excluded fixed-cohort breadth transition from "
                "defensive to synchronized risk-on participation"
            ),
            "sample_size": {
                "pooled_macro_event_clusters": report[
                    "pooled_macro_event_clusters"
                ],
                "per_target": {
                    symbol: values["events"] for symbol, values in primary.items()
                },
            },
            "regimes": ["900_day_common_1h_history"],
            "forward_metrics": primary,
            "control_comparison": {
                row["symbol"]: row["gates"] for row in report["symbols"]
            },
            "fail_reason": report["family_decision"],
            "next_forbidden_retry_condition": (
                "Do not tune breadth thresholds, holding horizon, or cohort "
                "membership on the same sample. Revisit only with a "
                "point-in-time universe or a materially different capital-flow "
                "mechanism."
            ),
        }
    )
    item.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--random-runs", type=int, default=RANDOM_RUNS)
    parser.add_argument(
        "--save",
        default=(
            "analysis/reports/"
            "cross_sectional_breadth_thrust_diagnostics_report.json"
        ),
    )
    parser.add_argument("--no-negative-evidence", action="store_true")
    args = parser.parse_args()
    report = build_report(args.data_dir, random_runs=args.random_runs)
    output = Path(args.save)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_json_safe(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    recorded = (
        False
        if args.no_negative_evidence
        else record_negative_evidence(report)
    )
    print(report["report"])
    print(
        f"family={report['family_decision']} "
        f"pooled_clusters={report['pooled_macro_event_clusters']}"
    )
    for row in report["symbols"]:
        primary = row["primary_trade_rule"]
        print(
            f"{row['symbol']}: {row['decision']} events={primary['events']} "
            f"trade_mean={primary['mean_bps']} pf={primary['profit_factor']} "
            f"last120={row['last_120d']['total_return_pct_fixed_notional']}"
        )
    print(f"negative_evidence_recorded={recorded}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
