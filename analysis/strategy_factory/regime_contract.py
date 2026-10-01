"""Canonical, causal market-state contract shared by research and runtime.

The previous regime implementations used subtly different volatility measures:
the research path ranked absolute ATR while the live path ranked ATR/close.
That made a backtest and its shadow execution eligible on different candles.
This module is deliberately small and dependency-free so both sides can use
the exact same feature and label calculation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


REGIME_CONTRACT_VERSION = "regime_contract_v2"


@dataclass(frozen=True)
class RegimeConfig:
    """Causal regime parameters.  All windows are measured in source bars."""

    efficiency_window: int = 96
    atr_window: int = 14
    atr_rank_window: int = 240
    atr_rank_min_periods: int = 120
    low_efficiency_max: float = 0.35
    low_vol_rank_max: float = 0.65
    shock_vol_rank_min: float = 0.85
    shock_ratio_min: float = 1.50
    trend_efficiency_min: float = 0.35
    trend_vol_rank_min: float = 0.85
    min_dwell_bars: int = 3


DEFAULT_REGIME_CONFIG = RegimeConfig()
REGIME_IDS = ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "TRANSITION")


def _ensure_frame(frame: pd.DataFrame) -> pd.DataFrame:
    value = frame.copy()
    if "timestamp" in value.columns:
        value["timestamp"] = pd.to_datetime(value["timestamp"], utc=True)
        value = value.set_index("timestamp")
    if not isinstance(value.index, pd.DatetimeIndex):
        raise ValueError("regime contract requires a DatetimeIndex or timestamp column")
    value = value.sort_index()
    required = {"close", "high", "low"}
    missing = sorted(required.difference(value.columns))
    if missing:
        raise ValueError(f"regime contract missing columns: {missing}")
    for column in required:
        value[column] = pd.to_numeric(value[column], errors="coerce")
    return value


def _true_range(value: pd.DataFrame) -> pd.Series:
    previous_close = value["close"].shift(1)
    return pd.concat(
        [
            value["high"] - value["low"],
            (value["high"] - previous_close).abs(),
            (value["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def _efficiency(close: pd.Series, window: int) -> pd.Series:
    direction = (close - close.shift(window)).abs()
    travel = close.diff().abs().rolling(window, min_periods=window).sum()
    return (direction / travel.replace(0.0, np.nan)).clip(lower=0.0, upper=1.0)


def _stable_labels(raw: Iterable[str], min_dwell_bars: int) -> list[str]:
    """Debounce raw labels causally; a new state needs consecutive bars."""

    if min_dwell_bars <= 1:
        return list(raw)
    state = {"current":"UNKNOWN", "pending":None, "pending_count":0}
    stable: list[str] = []
    for label in raw:
        state = advance_regime_state(state,label,min_dwell_bars)
        stable.append(state["current"])
    return stable


def advance_regime_state(state, label, min_dwell_bars=3):
    """One causal debounce step, serializable for a bounded runtime window."""
    current=state["current"]
    pending=state["pending"]
    count=state["pending_count"]
    label=str(label)
    if label=="UNKNOWN":
        pending,count=None,0
    elif current=="UNKNOWN" or min_dwell_bars<=1:
        current,pending,count=label,None,0
    elif label==current:
        pending,count=None,0
    elif label==pending:
        count+=1
        if count>=min_dwell_bars:
            current,pending,count=label,None,0
    else:
        pending,count=label,1
    return {"current":current,"pending":pending,"pending_count":count}


def build_regime_table(
    frame: pd.DataFrame,
    *,
    config: RegimeConfig = DEFAULT_REGIME_CONFIG,
    stable: bool = True,
) -> pd.DataFrame:
    """Return canonical causal features and raw/stable state labels.

    Volatility is ranked on ``ATR / close`` so BTC, ETH and SOL use the same
    scale.  The current closed candle is included in the rolling rank; future
    candles are never consulted.  ``raw_regime_id`` is useful for diagnostics,
    while ``regime_id`` is debounced when ``stable=True``.
    """

    value = _ensure_frame(frame)
    tr = _true_range(value)
    atr = tr.rolling(config.atr_window, min_periods=config.atr_window).mean()
    atr_pct = atr / value["close"].replace(0.0, np.nan)
    atr_rank = atr_pct.rolling(
        config.atr_rank_window,
        min_periods=config.atr_rank_min_periods,
    ).rank(pct=True)
    efficiency = _efficiency(value["close"], config.efficiency_window)
    shock_ratio = tr / atr.shift(1).replace(0.0, np.nan)
    prior_high = value["high"].shift(1).rolling(config.efficiency_window, min_periods=config.efficiency_window).max()
    prior_low = value["low"].shift(1).rolling(config.efficiency_window, min_periods=config.efficiency_window).min()
    range_width = (prior_high - prior_low) / value["close"].replace(0.0, np.nan)

    features_ready = pd.concat([efficiency, atr, atr_rank, shock_ratio], axis=1).notna().all(axis=1)
    lowvol = (
        (efficiency <= config.low_efficiency_max)
        & (atr_rank <= config.low_vol_rank_max)
    )
    shock = (
        (efficiency <= config.low_efficiency_max)
        & (atr_rank >= config.shock_vol_rank_min)
        & (shock_ratio >= config.shock_ratio_min)
    )
    trend = (
        (efficiency >= config.trend_efficiency_min)
        & (atr_rank >= config.trend_vol_rank_min)
    )
    raw = np.select(
        [lowvol, shock, trend],
        ["SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND"],
        default="TRANSITION",
    ).astype(object)
    raw[~features_ready.to_numpy()] = "UNKNOWN"
    raw_series = pd.Series(raw, index=value.index, name="raw_regime_id")
    stable_series = pd.Series(
        _stable_labels(raw_series.tolist(), config.min_dwell_bars if stable else 1),
        index=value.index,
        name="regime_id",
    )
    return pd.DataFrame(
        {
            "efficiency_96": efficiency,
            "atr_14": atr,
            "atr_pct_14": atr_pct,
            "atr_rank_240": atr_rank,
            "shock_ratio": shock_ratio,
            "range_width96": range_width,
            "features_ready": features_ready,
            "raw_regime_id": raw_series,
            "regime_id": stable_series,
            "regime_contract_version": REGIME_CONTRACT_VERSION,
        },
        index=value.index,
    )


def regime_counts(table: pd.DataFrame) -> dict[str, int]:
    """Stable-label counts with explicit zeroes for reproducible reports."""

    counts = table["regime_id"].value_counts().to_dict()
    return {label: int(counts.get(label, 0)) for label in (*REGIME_IDS, "UNKNOWN")}


__all__ = [
    "DEFAULT_REGIME_CONFIG",
    "REGIME_CONTRACT_VERSION",
    "REGIME_IDS",
    "RegimeConfig",
    "build_regime_table",
    "regime_counts",
]
