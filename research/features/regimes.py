"""Canonical closed-candle regime preparation, without an experiment runner."""
from __future__ import annotations
from datetime import timedelta
import pandas as pd
from analysis.strategy_factory.regime_contract import DEFAULT_REGIME_CONFIG, build_regime_table

TIMEFRAME_DELTAS = {
    "1m": timedelta(minutes=1),
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "30m": timedelta(minutes=30),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
}


def _timeframe_delta(timeframe: str) -> timedelta:
    try:
        return TIMEFRAME_DELTAS[str(timeframe).lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported timeframe: {timeframe}") from exc


def normalize_frame(frame: pd.DataFrame, *, timeframe: str) -> pd.DataFrame:
    """Return a UTC, sorted OHLC frame without silently repairing duplicates."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    value = frame.copy()
    if "timestamp" in value.columns and not isinstance(value.index, pd.DatetimeIndex):
        value = value.set_index("timestamp")
    if not isinstance(value.index, pd.DatetimeIndex):
        raise ValueError("frame requires a DatetimeIndex or timestamp column")
    value.index = pd.to_datetime(value.index, utc=True, errors="raise")
    if value.index.has_duplicates:
        raise ValueError("duplicate candle timestamps")
    value = value.sort_index()
    required = {"open", "high", "low", "close"}
    missing = sorted(required.difference(value.columns))
    if missing:
        raise ValueError(f"missing OHLC columns: {missing}")
    for column in required:
        value[column] = pd.to_numeric(value[column], errors="coerce")
    if value[list(required)].isna().any().any():
        raise ValueError("OHLC contains non-numeric or missing values")
    value.attrs["timeframe"] = str(timeframe)
    value.attrs["expected_delta"] = _timeframe_delta(timeframe)
    return value


def classify_regimes(frame: pd.DataFrame, *, timeframe: str = "1h") -> pd.DataFrame:
    """Create the canonical causal regime table from closed candles only."""

    value = normalize_frame(frame, timeframe=timeframe)
    return build_regime_table(value, config=DEFAULT_REGIME_CONFIG, stable=True)
