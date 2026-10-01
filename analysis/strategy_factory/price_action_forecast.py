# -*- coding: utf-8 -*-
"""Causal price-action state and path-forecast primitives.

This module is a research-only lane.  It deliberately does not create live
configuration, shadow bundles, or approved candidates.  The purpose is to
replace a regime-first decision with a structural sequence:

    range/compression -> breakout -> acceptance or failure -> continuation
    pullback/reclaim -> invalidation

Regime, flow, and open-interest context may improve the score when present,
but a missing context column does not erase an observable price structure.
All features use the current closed candle and data available before it; no
future rows are used to form a forecast.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PriceActionForecastConfig:
    """Causal thresholds for the first price-action research pass."""

    range_lookback: int = 20
    atr_window: int = 14
    baseline_window: int = 48
    pullback_window: int = 6
    min_breakout_score: int = 5
    min_pullback_score: int = 4
    min_close_location: float = 0.55
    min_body_to_range: float = 0.45
    min_range_expansion: float = 1.15
    min_relative_volume: float = 1.05
    max_entry_extension_atr: float = 2.5
    pullback_tolerance_atr: float = 0.60


def _as_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.dropna(subset=["timestamp"]).set_index("timestamp")
    out.index = pd.to_datetime(out.index, errors="coerce")
    out = out[~out.index.isna()].sort_index()
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    required = {"open", "high", "low", "close", "volume"}
    missing = sorted(required - set(out.columns))
    if missing:
        raise ValueError(f"price-action frame missing OHLCV columns: {missing}")
    for column in required:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.where(denominator != 0)


def _bars_since(mask: pd.Series) -> pd.Series:
    """Return bars since the latest true value without looking forward."""

    values = np.arange(len(mask), dtype=float)
    markers = pd.Series(np.where(mask.fillna(False).to_numpy(), values, np.nan), index=mask.index)
    last = markers.ffill()
    return pd.Series(values, index=mask.index) - last


def _optional_nonnegative(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(0.0, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce").fillna(0.0)


def build_price_action_frame(
    frame: pd.DataFrame,
    config: PriceActionForecastConfig | None = None,
) -> pd.DataFrame:
    """Build causal structure, impulse, and scenario columns.

    The returned ``action``/``signal`` columns are research observations, not
    executable runtime orders.  ``signal`` is deliberately sparse and is only
    populated for a fresh breakout or a confirmed pullback reclaim.
    """

    cfg = config or PriceActionForecastConfig()
    if cfg.range_lookback < 2 or cfg.atr_window < 2 or cfg.baseline_window < 2:
        raise ValueError("price-action windows must be >= 2")
    out = _as_frame(frame)

    previous_close = out["close"].shift(1)
    true_range = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - previous_close).abs(),
            (out["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    candle_range = (out["high"] - out["low"]).replace(0.0, np.nan)
    body = (out["close"] - out["open"]).abs()

    out["pa_atr"] = true_range.rolling(cfg.atr_window, min_periods=cfg.atr_window).mean()
    out["pa_close_location"] = _safe_div(out["close"] - out["low"], candle_range).clip(0.0, 1.0)
    out["pa_body_to_range"] = _safe_div(body, candle_range)
    out["pa_range_expansion"] = _safe_div(
        candle_range,
        candle_range.shift(1).rolling(cfg.baseline_window, min_periods=cfg.baseline_window).median(),
    )
    out["pa_relative_volume"] = _safe_div(
        out["volume"],
        out["volume"].shift(1).rolling(cfg.baseline_window, min_periods=cfg.baseline_window).median(),
    )

    out["pa_prior_high"] = out["high"].shift(1).rolling(
        cfg.range_lookback, min_periods=cfg.range_lookback
    ).max()
    out["pa_prior_low"] = out["low"].shift(1).rolling(
        cfg.range_lookback, min_periods=cfg.range_lookback
    ).min()
    out["pa_prior_range_width_atr"] = _safe_div(
        out["pa_prior_high"] - out["pa_prior_low"], out["pa_atr"]
    )

    out["pa_ema50"] = out["close"].ewm(span=50, adjust=False, min_periods=50).mean()
    out["pa_ema50_slope"] = out["pa_ema50"].pct_change(12)
    out["pa_breakout_up"] = out["close"] > out["pa_prior_high"]
    out["pa_breakout_down"] = out["close"] < out["pa_prior_low"]
    out["pa_breakout_distance_atr"] = _safe_div(
        (out["close"] - out["pa_prior_high"]).where(out["pa_breakout_up"]), out["pa_atr"]
    ).fillna(
        _safe_div(
            (out["pa_prior_low"] - out["close"]).where(out["pa_breakout_down"]), out["pa_atr"]
        )
    )

    flow = _optional_nonnegative(out, "delta_ratio")
    taker_ratio = _optional_nonnegative(out, "taker_buy_ratio")
    flow_available = "delta_ratio" in out.columns or "taker_buy_ratio" in out.columns
    flow_up = (flow >= 0.0) if flow_available else pd.Series(True, index=out.index)
    flow_down = (flow <= 0.0) if flow_available else pd.Series(True, index=out.index)
    if "open_interest_ready" in out.columns:
        context_ready = out["open_interest_ready"].fillna(False).astype(bool)
    else:
        context_ready = pd.Series(False, index=out.index)

    close_up = out["pa_close_location"] >= cfg.min_close_location
    close_down = out["pa_close_location"] <= 1.0 - cfg.min_close_location
    body_ok = out["pa_body_to_range"] >= cfg.min_body_to_range
    range_ok = out["pa_range_expansion"] >= cfg.min_range_expansion
    volume_ok = out["pa_relative_volume"] >= cfg.min_relative_volume
    above_ema = out["close"] > out["pa_ema50"]
    below_ema = out["close"] < out["pa_ema50"]
    slope_up = out["pa_ema50_slope"] >= 0.0
    slope_down = out["pa_ema50_slope"] <= 0.0

    # Scores are additive evidence, not hard regime gates.  OI readiness is
    # reported separately so a live context can increase confidence without
    # hiding a price-only structural move.
    out["pa_up_score"] = (
        out["pa_breakout_up"].astype(int) * 2
        + close_up.astype(int)
        + body_ok.astype(int)
        + range_ok.astype(int)
        + volume_ok.astype(int)
        + flow_up.astype(int)
        + above_ema.astype(int)
        + slope_up.astype(int)
    )
    out["pa_down_score"] = (
        out["pa_breakout_down"].astype(int) * 2
        + close_down.astype(int)
        + body_ok.astype(int)
        + range_ok.astype(int)
        + volume_ok.astype(int)
        + flow_down.astype(int)
        + below_ema.astype(int)
        + slope_down.astype(int)
    )
    out["pa_context_ready"] = context_ready
    out["pa_flow_up"] = flow_up
    out["pa_flow_down"] = flow_down
    out["pa_taker_buy_ratio"] = taker_ratio

    out["pa_breakout_level_up"] = out["pa_prior_high"].where(out["pa_breakout_up"]).ffill()
    out["pa_breakout_level_down"] = out["pa_prior_low"].where(out["pa_breakout_down"]).ffill()
    bars_since_up = _bars_since(out["pa_breakout_up"])
    bars_since_down = _bars_since(out["pa_breakout_down"])
    recent_up = bars_since_up.between(1, cfg.pullback_window)
    recent_down = bars_since_down.between(1, cfg.pullback_window)

    up_level = out["pa_breakout_level_up"]
    down_level = out["pa_breakout_level_down"]
    out["pa_pullback_reclaim_up"] = (
        recent_up
        & (out["low"] <= up_level + cfg.pullback_tolerance_atr * out["pa_atr"])
        & (out["close"] > up_level)
        & close_up
        & flow_up
    )
    out["pa_pullback_reclaim_down"] = (
        recent_down
        & (out["high"] >= down_level - cfg.pullback_tolerance_atr * out["pa_atr"])
        & (out["close"] < down_level)
        & close_down
        & flow_down
    )
    out["pa_failed_breakout_up"] = (
        recent_up
        & (out["high"] > up_level)
        & (out["close"] < up_level)
        & (out["pa_close_location"] <= 0.40)
    )
    out["pa_failed_breakout_down"] = (
        recent_down
        & (out["low"] < down_level)
        & (out["close"] > down_level)
        & (out["pa_close_location"] >= 0.60)
    )

    breakout_long = (
        out["pa_breakout_up"]
        & (out["pa_up_score"] >= cfg.min_breakout_score)
        & (out["pa_breakout_distance_atr"] <= cfg.max_entry_extension_atr)
    )
    breakout_short = (
        out["pa_breakout_down"]
        & (out["pa_down_score"] >= cfg.min_breakout_score)
        & (out["pa_breakout_distance_atr"] <= cfg.max_entry_extension_atr)
    )
    pullback_long = (
        out["pa_pullback_reclaim_up"]
        & (out["pa_up_score"] >= cfg.min_pullback_score)
    )
    pullback_short = (
        out["pa_pullback_reclaim_down"]
        & (out["pa_down_score"] >= cfg.min_pullback_score)
    )

    out["action"] = np.select(
        [
            pullback_long,
            pullback_short,
            breakout_long,
            breakout_short,
            out["pa_failed_breakout_up"],
            out["pa_failed_breakout_down"],
        ],
        [
            "ENTER_LONG_PULLBACK",
            "ENTER_SHORT_PULLBACK",
            "ENTER_LONG_BREAKOUT",
            "ENTER_SHORT_BREAKOUT",
            "FAILED_UP_BREAKOUT",
            "FAILED_DOWN_BREAKOUT",
        ],
        default="NEUTRAL",
    )
    out["signal"] = np.select(
        [
            out["action"].isin({"ENTER_LONG_PULLBACK", "ENTER_LONG_BREAKOUT"}),
            out["action"].isin({"ENTER_SHORT_PULLBACK", "ENTER_SHORT_BREAKOUT"}),
        ],
        ["LONG", "SHORT"],
        default=None,
    )
    out["forecast_side"] = np.select(
        [out["pa_up_score"] > out["pa_down_score"], out["pa_down_score"] > out["pa_up_score"]],
        ["LONG", "SHORT"],
        default="NEUTRAL",
    )
    out["forecast_confidence"] = (
        (out[["pa_up_score", "pa_down_score"]].max(axis=1) / 8.0)
        * (1.0 + (out["pa_up_score"] - out["pa_down_score"]).abs() / 8.0)
    ).clip(0.0, 1.0)
    out["forecast_reason"] = out["action"].map(
        {
            "ENTER_LONG_BREAKOUT": "breakout_up_score_acceptance",
            "ENTER_SHORT_BREAKOUT": "breakout_down_score_acceptance",
            "ENTER_LONG_PULLBACK": "breakout_up_pullback_reclaim",
            "ENTER_SHORT_PULLBACK": "breakout_down_pullback_reclaim",
            "FAILED_UP_BREAKOUT": "failed_up_breakout",
            "FAILED_DOWN_BREAKOUT": "failed_down_breakout",
            "NEUTRAL": "no_actionable_structure",
        }
    )
    return out.replace([np.inf, -np.inf], np.nan)


def add_forward_path_labels(
    frame: pd.DataFrame,
    horizons: Iterable[int] = (8, 24, 48),
) -> pd.DataFrame:
    """Add future path labels for research evaluation only.

    This function is for scoring a forecast after the fact.  Its output must
    never be passed back into ``build_price_action_frame`` or live runtime
    features because the labels intentionally use future candles.
    """

    out = _as_frame(frame)
    for raw_horizon in horizons:
        horizon = int(raw_horizon)
        if horizon < 1:
            raise ValueError("forecast horizons must be >= 1")
        future_high = pd.concat(
            [out["high"].shift(-offset) for offset in range(1, horizon + 1)], axis=1
        ).max(axis=1)
        future_low = pd.concat(
            [out["low"].shift(-offset) for offset in range(1, horizon + 1)], axis=1
        ).min(axis=1)
        out[f"forward_return_{horizon}"] = out["close"].shift(-horizon) / out["close"] - 1.0
        out[f"forward_mfe_long_{horizon}"] = future_high / out["close"] - 1.0
        out[f"forward_mae_long_{horizon}"] = future_low / out["close"] - 1.0
        out[f"forward_mfe_short_{horizon}"] = 1.0 - future_low / out["close"]
        out[f"forward_mae_short_{horizon}"] = 1.0 - future_high / out["close"]
    return out


def summarize_forecast_events(
    frame: pd.DataFrame,
    *,
    horizon: int = 24,
    actions: Iterable[str] | None = None,
) -> list[dict[str, object]]:
    """Summarize future paths by forecast action without selecting a candidate."""

    if "action" not in frame.columns:
        raise ValueError("frame must be built with build_price_action_frame first")
    labeled = add_forward_path_labels(frame, (horizon,))
    selected = set(actions or labeled["action"].dropna().astype(str).unique())
    rows: list[dict[str, object]] = []
    for action in sorted(selected):
        part = labeled[labeled["action"] == action]
        returns = pd.to_numeric(part[f"forward_return_{horizon}"], errors="coerce").dropna()
        if returns.empty:
            continue
        side = "SHORT" if "SHORT" in action or action == "FAILED_UP_BREAKOUT" else "LONG"
        mae_col = f"forward_mae_{side.lower()}_{horizon}"
        mfe_col = f"forward_mfe_{side.lower()}_{horizon}"
        rows.append(
            {
                "action": action,
                "side": side,
                "horizon_bars": horizon,
                "events": int(len(returns)),
                "mean_forward_return_bps": float(returns.mean() * 10000.0 * (1.0 if side == "LONG" else -1.0)),
                "median_forward_return_bps": float(returns.median() * 10000.0 * (1.0 if side == "LONG" else -1.0)),
                "positive_rate": float(((returns > 0) if side == "LONG" else (returns < 0)).mean()),
                "mean_mfe_bps": float(pd.to_numeric(part[mfe_col], errors="coerce").mean() * 10000.0),
                "mean_mae_bps": float(pd.to_numeric(part[mae_col], errors="coerce").mean() * 10000.0),
            }
        )
    return rows

