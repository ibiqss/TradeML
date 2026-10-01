"""Independent raw-market preparation for the registered H96 SHORT oracle.

The caller supplies canonical captured tables that have already passed the
registered-input hash, timestamp, and availability checks.  This module
reconstructs only the hourly fields consumed by the independent H96 signal
oracle.  It intentionally has no dependency on production feature builders,
regime classifiers, registered adapters, or signal generators.

Numerical and availability contract
-----------------------------------
* The source clock is a complete, unique, increasing UTC 1-hour candle-open
  index shared by BTC, ETH, and SOL. Flow is exactly candle-aligned.
* 5-minute open interest uses only the minute-55 observation in each
  left-labelled UTC hour. Missing observations remain missing; an earlier
  minute-50 value cannot stand in for the candle-close value. Native 1-hour
  OI, when supplied, fills derived values first (``combine_first`` semantics).
  OI percentage changes use 6 and 24 hourly observations with no forward fill.
  Missing OI timestamps are allowed and make dependent features unavailable.
  The emitted ``context_available`` mask additionally requires a fresh 5-minute
  source event (no older than 5 minutes at candle close), even when native OI
  keeps the numerical features populated.
* Funding is forward-filled from the latest event at or before each candle
  open, and that event covers the next 8 hours.  The upstream verified-input path must establish that each context
  event was available by the hourly close that consumes it.  This module
  enforces event alignment and never performs a future as-of join, but does
  not independently attest captured-byte hashes or availability metadata.
* All rolling windows are trailing and include the current closed candle
  unless explicitly shifted.  Regime volatility is ATR(14)/close ranked over
  240 bars (120 minimum); efficiency uses 96 bars; regime labels debounce
  changes for 3 bars.  Thresholds and priority follow regime_contract_v2.
* The peer basket is the per-hour median of 24-hour close percentage changes
  across exactly BTC/ETH/SOL (NaNs skipped).  Relative strength is own return
  minus that same basket.  No candidate-regime filtering is applied here.

These rules establish feature-level parity evidence only.  They do not prove
independent data acquisition, economic validity, observation permission, or
strategy acceptance.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


SYMBOLS = ("BTC", "ETH", "SOL")
TIMEFRAME = "1h"
REGIME_CONTRACT_VERSION = "regime_contract_v2"

# Restated from the registered H96 reference contract.  Keep this list local:
# importing it from a production generator would weaken the comparison.
BASE_FEATURE_COLUMNS = (
    "return24", "range_position48", "close_location", "rvol20", "shock_ratio",
    "atr_rank_240", "compression_ratio96", "efficiency_96", "flow_delta",
    "flow_z48", "delta_ratio", "oi_pct_6", "oi_pct_24", "funding_z_48",
    "relative_strength_24", "peer_basket_return_24", "large_delta_ratio_50k",
    "large_sell_p95_240", "atr_pct", "z48", "range", "range20_mean",
)
REFERENCE_INPUT_COLUMNS = (
    "open", "high", "low", "close", "volume", "ema24", "ema96",
    *BASE_FEATURE_COLUMNS, "regime_id", "context_available",
)

_FLOW_COLUMNS = (
    "agg_trade_quote_volume",
    "agg_large_buy_quote_10k",
    "agg_large_sell_quote_10k",
    "agg_large_delta_quote_10k",
    "agg_large_buy_quote_50k",
    "agg_large_sell_quote_50k",
    "agg_large_delta_quote_50k",
)
_OHLCV_COLUMNS = ("open", "high", "low", "close", "volume", "delta_ratio")
_HOUR = pd.Timedelta("1h")
_OI_METRICS_MAX_AGE = pd.Timedelta("5min")


@dataclass(frozen=True)
class ShortRawReferenceTables:
    """Already-verified canonical tables for one symbol.

    Hourly tables may use a UTC ``DatetimeIndex`` or carry their timestamp in
    the conventional column described by the source kind.  ``oi_metrics_5m``
    must have ``create_time`` or ``timestamp`` and an OI value column;
    ``native_oi`` is optional and funding is required.
    """

    ohlcv: pd.DataFrame
    flow: pd.DataFrame
    oi_metrics_5m: pd.DataFrame
    funding: pd.DataFrame
    native_oi: pd.DataFrame | None = None


def _source_index(
    table: pd.DataFrame,
    *,
    label: str,
    timestamp_candidates: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    if not isinstance(table, pd.DataFrame) or table.empty:
        raise ValueError(f"{label} must be a non-empty DataFrame")
    if not table.columns.is_unique:
        raise ValueError(f"{label} has duplicate columns")
    value = table.copy()
    timestamp_column = next(
        (column for column in timestamp_candidates if column in value.columns), None
    )
    raw_clock: Any = value.pop(timestamp_column) if timestamp_column else value.index
    try:
        clock = pd.DatetimeIndex(pd.to_datetime(raw_clock))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} has an invalid timestamp clock") from exc
    if clock.tz is None:
        raise ValueError(f"{label} timestamps must already be timezone-aware UTC")
    clock = clock.tz_convert("UTC")
    if clock.hasnans or not clock.is_unique or not clock.is_monotonic_increasing:
        raise ValueError(f"{label} timestamps must be unique and increasing")
    value.index = clock
    value.index.name = "timestamp"
    return value, clock


def _require_regular_clock(
    clock: pd.DatetimeIndex,
    *,
    label: str,
    step: pd.Timedelta,
) -> None:
    if (clock.asi8 % step.value).any():
        raise ValueError(f"{label} timestamps are not aligned to their UTC source grid")
    if len(clock) > 1 and not np.all(np.diff(clock.asi8) == step.value):
        raise ValueError(f"{label} timestamps have a gap or overlap")


def _numeric(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    *,
    label: str,
    allow_missing: bool = False,
) -> None:
    absent = [column for column in columns if column not in frame.columns]
    if absent:
        raise ValueError(f"{label} is missing required columns: {', '.join(absent)}")
    for column in columns:
        original = frame[column]
        converted = pd.to_numeric(original, errors="coerce")
        malformed = original.notna() & converted.isna()
        if malformed.any():
            raise ValueError(f"{label}.{column} contains non-numeric observations")
        values = converted.to_numpy(dtype="float64", na_value=np.nan)
        present = values[~np.isnan(values)]
        if (not allow_missing and len(present) != len(values)) or not np.isfinite(present).all():
            raise ValueError(f"{label}.{column} contains missing or non-finite observations")
        frame[column] = converted


def _oi_column(frame: pd.DataFrame, *, label: str, allow_missing: bool) -> str:
    column = next(
        (name for name in ("sum_open_interest", "open_interest") if name in frame),
        None,
    )
    if column is None:
        raise ValueError(f"{label} is missing open-interest values")
    original = frame[column]
    converted = pd.to_numeric(original, errors="coerce")
    if (original.notna() & converted.isna()).any():
        raise ValueError(f"{label}.{column} contains non-numeric observations")
    values = converted.to_numpy(dtype="float64", na_value=np.nan)
    usable = np.isfinite(values) & (values > 0.0)
    if not allow_missing and not usable.all():
        raise ValueError(f"{label} must contain finite positive open-interest values")
    frame[column] = converted.where(usable)
    return column


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator / denominator.replace(0.0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def _true_range(frame: pd.DataFrame) -> pd.Series:
    previous_close = frame["close"].shift(1)
    return pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - previous_close).abs(),
            (frame["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def _efficiency(close: pd.Series, window: int = 96) -> pd.Series:
    direction = (close - close.shift(window)).abs()
    travel = close.diff().abs().rolling(window, min_periods=window).sum()
    return (direction / travel.replace(0.0, np.nan)).clip(lower=0.0, upper=1.0)


def _stable_regime_labels(raw: list[str], min_dwell_bars: int = 3) -> list[str]:
    current = "UNKNOWN"
    pending: str | None = None
    pending_count = 0
    stable: list[str] = []
    for label in raw:
        if label == "UNKNOWN":
            pending, pending_count = None, 0
        elif current == "UNKNOWN":
            current, pending, pending_count = label, None, 0
        elif label == current:
            pending, pending_count = None, 0
        elif label == pending:
            pending_count += 1
            if pending_count >= min_dwell_bars:
                current, pending, pending_count = label, None, 0
        else:
            pending, pending_count = label, 1
        stable.append(current)
    return stable


def _regime_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """Rebuild regime_contract_v2 features/labels from hourly OHLCV."""
    true_range = _true_range(frame)
    atr = true_range.rolling(14, min_periods=14).mean()
    atr_pct = atr / frame["close"].replace(0.0, np.nan)
    atr_rank = atr_pct.rolling(240, min_periods=120).rank(pct=True)
    efficiency = _efficiency(frame["close"], 96)
    shock_ratio = true_range / atr.shift(1).replace(0.0, np.nan)
    ready = pd.concat([efficiency, atr, atr_rank, shock_ratio], axis=1).notna().all(axis=1)

    lowvol = (efficiency <= 0.35) & (atr_rank <= 0.65)
    shock = (efficiency <= 0.35) & (atr_rank >= 0.85) & (shock_ratio >= 1.50)
    trend = (efficiency >= 0.35) & (atr_rank >= 0.85)
    raw = np.select(
        [lowvol, shock, trend],
        ["SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND"],
        default="TRANSITION",
    ).astype(object)
    raw[~ready.to_numpy(dtype=bool)] = "UNKNOWN"
    raw_series = pd.Series(raw, index=frame.index, name="raw_regime_id")
    regime = pd.DataFrame(
        {
            "efficiency_96": efficiency,
            "atr_14": atr,
            "atr_pct_14": atr_pct,
            "atr_rank_240": atr_rank,
            "shock_ratio": shock_ratio,
            "features_ready": ready,
            "raw_regime_id": raw_series,
            "regime_id": pd.Series(
                _stable_regime_labels(raw_series.tolist()),
                index=frame.index,
                name="regime_id",
            ),
            "regime_contract_version": REGIME_CONTRACT_VERSION,
        },
        index=frame.index,
    )
    return regime


def _prepare_one_symbol(symbol: str, tables: ShortRawReferenceTables) -> pd.DataFrame:
    ohlcv, hourly_index = _source_index(
        tables.ohlcv,
        label=f"{symbol} OHLCV",
        timestamp_candidates=("timestamp",),
    )
    _require_regular_clock(hourly_index, label=f"{symbol} OHLCV", step=_HOUR)
    if (hourly_index != hourly_index.floor("h")).any():
        raise ValueError(f"{symbol} OHLCV clock is not a full-hour UTC clock")
    _numeric(ohlcv, _OHLCV_COLUMNS, label=f"{symbol} OHLCV")
    if (ohlcv[["open", "high", "low", "close"]] <= 0.0).any().any():
        raise ValueError(f"{symbol} OHLCV prices must be positive")
    if (ohlcv["volume"] < 0.0).any():
        raise ValueError(f"{symbol} OHLCV volume must be non-negative")

    flow, flow_index = _source_index(
        tables.flow,
        label=f"{symbol} flow",
        timestamp_candidates=("timestamp",),
    )
    _require_regular_clock(flow_index, label=f"{symbol} flow", step=_HOUR)
    _numeric(flow, _FLOW_COLUMNS, label=f"{symbol} flow", allow_missing=True)
    if not flow_index.equals(hourly_index):
        raise ValueError(f"{symbol} flow must exactly match its OHLCV clock")

    metrics, metrics_index = _source_index(
        tables.oi_metrics_5m,
        label=f"{symbol} 5m OI metrics",
        timestamp_candidates=("create_time", "timestamp"),
    )
    five_minutes = pd.Timedelta("5min")
    if (metrics_index.asi8 % five_minutes.value).any():
        raise ValueError(f"{symbol} 5m OI metrics timestamps are not aligned to their UTC source grid")
    metrics_column = _oi_column(metrics, label=f"{symbol} 5m OI metrics", allow_missing=True)

    funding, funding_index = _source_index(
        tables.funding,
        label=f"{symbol} funding",
        timestamp_candidates=("timestamp",),
    )
    _require_regular_clock(
        funding_index,
        label=f"{symbol} funding",
        step=pd.Timedelta("8h"),
    )
    _numeric(funding, ("funding_rate",), label=f"{symbol} funding")
    funding_valid_until = funding_index[-1] + pd.Timedelta("8h")
    if funding_index[0] > hourly_index[0] or funding_valid_until <= hourly_index[-1]:
        raise ValueError(f"{symbol} funding does not bracket the hourly source clock")

    native_series: pd.Series | None = None
    if tables.native_oi is not None:
        native, native_index = _source_index(
            tables.native_oi,
            label=f"{symbol} native 1h OI",
            timestamp_candidates=("timestamp", "create_time"),
        )
        _require_regular_clock(native_index, label=f"{symbol} native 1h OI", step=_HOUR)
        native_column = _oi_column(native, label=f"{symbol} native 1h OI", allow_missing=True)
        if not native_index.equals(hourly_index):
            raise ValueError(f"{symbol} native 1h OI must exactly match the hourly source clock")
        native_series = native[native_column].rename("open_interest")

    # Raw flow values are attached one-to-one to the candle-open index.
    frame = ohlcv.copy()
    frame = frame.join(flow.loc[:, _FLOW_COLUMNS], how="left", validate="one_to_one")
    close_observation = metrics_index.minute == 55
    oi_series = metrics.loc[close_observation, metrics_column].resample("1h").last().rename(
        "open_interest"
    )
    if native_series is not None:
        oi_series = native_series.combine_first(oi_series)
    frame = frame.join(oi_series, how="left", validate="one_to_one")
    funding_series = funding["funding_rate"].reindex(hourly_index, method="ffill")
    frame["funding_rate"] = funding_series

    # These are the production adapter's candle features, recalculated here
    # from the captured source tables instead of importing its builders.
    frame["atr14"] = _true_range(frame).rolling(14, min_periods=14).mean()
    frame["range"] = (frame["high"] - frame["low"]).replace(0.0, pd.NA)
    frame["close_location"] = (
        (frame["close"] - frame["low"]) / frame["range"]
    ).clip(0.0, 1.0).fillna(0.5)
    frame["rvol20"] = _safe_div(
        frame["volume"], frame["volume"].rolling(20, min_periods=5).mean()
    ).fillna(0.0)
    frame["large_delta_ratio_50k"] = _safe_div(
        frame["agg_large_delta_quote_50k"], frame["agg_trade_quote_volume"]
    ).clip(-1.0, 1.0)
    frame["large_sell_p95_240"] = frame["agg_large_sell_quote_50k"].rolling(
        240, min_periods=120
    ).quantile(0.95).shift(1)

    frame["oi_pct_6"] = frame["open_interest"].pct_change(6, fill_method=None)
    frame["oi_pct_24"] = frame["open_interest"].pct_change(24, fill_method=None)
    decision_times = hourly_index + _HOUR
    latest_metrics_positions = metrics_index.searchsorted(decision_times, side="left") - 1
    has_prior_metric = latest_metrics_positions >= 0
    latest_metrics = metrics_index.take(np.maximum(latest_metrics_positions, 0))
    metrics_age = decision_times - latest_metrics
    metric_values = metrics[metrics_column].to_numpy(dtype="float64", na_value=np.nan)
    latest_metric_values = metric_values[np.maximum(latest_metrics_positions, 0)]
    fresh_oi_metrics = has_prior_metric & (metrics_age >= pd.Timedelta(0)) & (
        metrics_age <= _OI_METRICS_MAX_AGE
    ) & np.isfinite(latest_metric_values) & (latest_metric_values > 0.0)
    oi_features_ready = frame[["open_interest", "oi_pct_6", "oi_pct_24"]].notna().all(axis=1)
    frame["context_available"] = pd.Series(
        fresh_oi_metrics, index=hourly_index, dtype=bool
    ) & oi_features_ready
    funding_mean = frame["funding_rate"].rolling(48, min_periods=12).mean()
    funding_std = frame["funding_rate"].rolling(48, min_periods=12).std()
    frame["funding_z_48"] = _safe_div(frame["funding_rate"] - funding_mean, funding_std)
    frame["ema24"] = frame["close"].ewm(span=24, adjust=False, min_periods=24).mean()
    frame["ema96"] = frame["close"].ewm(span=96, adjust=False, min_periods=96).mean()
    mean48 = frame["close"].rolling(48, min_periods=48).mean()
    std48 = frame["close"].rolling(48, min_periods=48).std()
    frame["z48"] = _safe_div(frame["close"] - mean48, std48)
    frame["range20_mean"] = frame["range"].rolling(20, min_periods=5).mean()
    flow_delta_from_aggregate = _safe_div(
        frame["agg_large_delta_quote_10k"], frame["agg_trade_quote_volume"]
    )
    frame["flow_delta"] = flow_delta_from_aggregate.fillna(
        frame["delta_ratio"].astype(float)
    )
    frame["atr_pct"] = _safe_div(frame["atr14"], frame["close"])
    prior_atr_pct_median = frame["atr_pct"].shift(1).rolling(
        96, min_periods=48
    ).median()
    frame["compression_ratio96"] = _safe_div(frame["atr_pct"], prior_atr_pct_median)
    flow_mean = frame["flow_delta"].rolling(48, min_periods=24).mean()
    flow_std = frame["flow_delta"].rolling(48, min_periods=24).std().replace(0.0, np.nan)
    frame["flow_z48"] = _safe_div(frame["flow_delta"] - flow_mean, flow_std)
    frame["return24"] = frame["close"].pct_change(24)
    low48_prior = frame["low"].rolling(48, min_periods=48).min().shift(1)
    high48_prior = frame["high"].rolling(48, min_periods=48).max().shift(1)
    frame["range_position48"] = _safe_div(
        frame["close"] - low48_prior, high48_prior - low48_prior
    ).clip(0.0, 1.0)

    regime_table = _regime_inputs(frame)
    for column in ("efficiency_96", "atr_14", "atr_rank_240", "shock_ratio"):
        frame[column] = regime_table[column]
    frame["delta_ratio"] = frame["delta_ratio"].astype(float)
    frame["peer_basket_return_24"] = np.nan
    frame["relative_strength_24"] = np.nan
    frame["regime_id"] = regime_table["regime_id"]
    frame.attrs["_contract_regime_table"] = regime_table
    frame.attrs["symbol"] = symbol
    frame.attrs["timeframe"] = TIMEFRAME
    return frame


def prepare_registered_short_raw_reference(
    tables_by_symbol: Mapping[str, ShortRawReferenceTables],
) -> dict[str, pd.DataFrame]:
    """Derive all H96 reference feature and regime inputs from captured tables.

    Exactly BTC, ETH, and SOL are required on one identical, complete UTC
    hourly clock.  Returned frames retain every row and every regime label;
    the caller selects the preregistered candidate regime when generating
    masks.
    """
    if not isinstance(tables_by_symbol, Mapping) or set(tables_by_symbol) != set(SYMBOLS):
        raise ValueError("raw SHORT reference requires exactly BTC, ETH, and SOL tables")
    prepared = {
        symbol: _prepare_one_symbol(symbol, tables_by_symbol[symbol])
        for symbol in SYMBOLS
    }
    common_index = prepared[SYMBOLS[0]].index
    if any(not prepared[symbol].index.equals(common_index) for symbol in SYMBOLS[1:]):
        raise ValueError("BTC/ETH/SOL raw SHORT reference clocks must align exactly")

    returns = pd.DataFrame(
        {symbol: prepared[symbol]["close"].pct_change(24) for symbol in SYMBOLS},
        index=common_index,
    )
    basket = returns.median(axis=1, skipna=True)
    for symbol in SYMBOLS:
        prepared[symbol]["peer_basket_return_24"] = basket
        prepared[symbol]["relative_strength_24"] = returns[symbol] - basket
    return prepared


def assert_short_reference_feature_parity(
    independent_frames: Mapping[str, pd.DataFrame],
    production_frames: Mapping[str, pd.DataFrame],
    *,
    atol: float = 1e-12,
) -> None:
    """Raise on any consumed input mismatch against production-prepared frames."""
    if set(independent_frames) != set(SYMBOLS) or set(production_frames) != set(SYMBOLS):
        raise AssertionError("feature parity requires exactly BTC/ETH/SOL in both frame sets")
    for symbol in SYMBOLS:
        independent = independent_frames[symbol]
        production = production_frames[symbol]
        missing = [column for column in REFERENCE_INPUT_COLUMNS if column not in production]
        if missing:
            raise AssertionError(f"{symbol}: production frame missing consumed inputs {missing}")
        missing = [column for column in REFERENCE_INPUT_COLUMNS if column not in independent]
        if missing:
            raise AssertionError(f"{symbol}: independent frame missing consumed inputs {missing}")
        if not independent.index.equals(production.index):
            raise AssertionError(f"{symbol}: independent and production hourly indexes differ")
        for column in REFERENCE_INPUT_COLUMNS:
            left = independent[column]
            right = production[column]
            if column == "regime_id":
                equal = left.fillna("<NA>").astype(str).equals(
                    right.fillna("<NA>").astype(str)
                )
            else:
                try:
                    equal = np.allclose(
                        pd.to_numeric(left, errors="coerce").to_numpy(dtype=float, na_value=np.nan),
                        pd.to_numeric(right, errors="coerce").to_numpy(dtype=float, na_value=np.nan),
                        rtol=0.0,
                        atol=atol,
                        equal_nan=True,
                    )
                except (TypeError, ValueError):
                    equal = False
            if not equal:
                if column == "regime_id":
                    mismatch = left.fillna("<NA>").astype(str).ne(
                        right.fillna("<NA>").astype(str)
                    )
                else:
                    left_values = pd.to_numeric(left, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                    right_values = pd.to_numeric(right, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                    mismatch = pd.Series(
                        ~(np.isclose(left_values, right_values, rtol=0.0, atol=atol, equal_nan=True)),
                        index=independent.index,
                    )
                first = independent.index[int(np.flatnonzero(mismatch.to_numpy())[0])]
                raise AssertionError(
                    f"{symbol}: consumed input {column!r} differs at {first.isoformat()}"
                )


__all__ = [
    "BASE_FEATURE_COLUMNS",
    "REFERENCE_INPUT_COLUMNS",
    "REGIME_CONTRACT_VERSION",
    "SYMBOLS",
    "ShortRawReferenceTables",
    "assert_short_reference_feature_parity",
    "prepare_registered_short_raw_reference",
]
