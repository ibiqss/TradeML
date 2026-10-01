# -*- coding: utf-8 -*-
"""Causal, symbol-agnostic features for the Enhanced Trader alpha layer."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from analysis.feature_layer import build_feature_frame
from analysis.strategy_factory.price_action_forecast import build_price_action_frame
from data.historical_loader import load_historical_ohlcv


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.replace(0.0, np.nan)


def _timestamp_index(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "timestamp" in out.columns:
        # Parquet readers may preserve the physical timestamp unit (for
        # example ``datetime64[ms]``) while OHLCV frames arrive as
        # ``datetime64[ns]``.  ``merge_asof`` requires identical dtypes, so
        # normalize both the timezone and the resolution at the boundary.
        out["timestamp"] = (
            pd.to_datetime(out["timestamp"], errors="coerce", utc=True)
            .dt.tz_localize(None)
            .astype("datetime64[ns]")
        )
        out = out.dropna(subset=["timestamp"]).set_index("timestamp")
    else:
        out.index = (
            pd.to_datetime(out.index, errors="coerce", utc=True)
            .tz_localize(None)
            .astype("datetime64[ns]")
        )
        out = out[~out.index.isna()]
    return out.sort_index()


def _read_context(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        context = pd.read_parquet(path)
    except (ImportError, OSError, ValueError):
        return pd.DataFrame()
    return _timestamp_index(context)


def _merge_asof_context(frame: pd.DataFrame, context: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    if context.empty:
        return frame
    keep = [column for column in columns if column in context.columns]
    if not keep:
        return frame
    left = frame.reset_index(names="timestamp")
    right = context.reset_index(names="timestamp")[["timestamp", *keep]].copy()
    right = right.drop_duplicates("timestamp").sort_values("timestamp")
    left = left.sort_values("timestamp")
    merged = pd.merge_asof(left, right, on="timestamp", direction="backward")
    return merged.set_index("timestamp").sort_index()


def _add_optional_context(
    frame: pd.DataFrame,
    *,
    symbol: str | None,
    timeframe: str,
    micro_dir: str | Path,
    futures_dir: str | Path,
) -> pd.DataFrame:
    if not symbol:
        return frame
    key = symbol.upper().replace("/USDT", "").replace("USDT", "")
    micro_path = Path(micro_dir) / f"{key}USDT_aggtrades_{timeframe}.parquet"
    micro = _read_context(micro_path)
    frame = _merge_asof_context(
        frame,
        micro,
        [
            "agg_trade_count",
            "agg_trade_quote_volume",
            "agg_delta_ratio",
            "agg_large_buy_quote_10k",
            "agg_large_sell_quote_10k",
            "agg_large_delta_quote_10k",
            "agg_large_buy_quote_50k",
            "agg_large_sell_quote_50k",
            "agg_large_delta_quote_50k",
        ],
    )
    if "delta_ratio" not in frame.columns and "agg_delta_ratio" in frame.columns:
        frame["delta_ratio"] = frame["agg_delta_ratio"]

    future_root = Path(futures_dir)
    funding = _read_context(future_root / f"{key}USDT_funding.parquet")
    frame = _merge_asof_context(frame, funding, ["funding_rate", "mark_price"])

    oi = _read_context(future_root / f"{key}USDT_open_interest_{timeframe}.parquet")
    frame = _merge_asof_context(
        frame,
        oi,
        ["sum_open_interest", "sum_open_interest_value", "open_interest", "open_interest_value"],
    )

    # Binance context exports are not equally granular.  For a 5m price
    # frame, use the latest closed 1h premium/mark/index snapshot when a
    # native 5m file is unavailable; merge_asof keeps the value causal and
    # the audit layer records its staleness.
    context_timeframe = timeframe
    premium_path = future_root / f"{key}USDT_premium_index_{context_timeframe}.parquet"
    mark_path = future_root / f"{key}USDT_mark_price_{context_timeframe}.parquet"
    index_path = future_root / f"{key}USDT_index_price_{context_timeframe}.parquet"
    if timeframe == "5m" and not premium_path.exists():
        context_timeframe = "1h"
        premium_path = future_root / f"{key}USDT_premium_index_{context_timeframe}.parquet"
        mark_path = future_root / f"{key}USDT_mark_price_{context_timeframe}.parquet"
        index_path = future_root / f"{key}USDT_index_price_{context_timeframe}.parquet"
    premium = _read_context(premium_path)
    frame = _merge_asof_context(frame, premium, ["premium_index_close"])

    mark = _read_context(mark_path)
    index = _read_context(index_path)
    if not mark.empty and not index.empty:
        mark_col = "close" if "close" in mark.columns else "mark_price"
        index_col = "close" if "close" in index.columns else "index_price"
        if mark_col in mark.columns and index_col in index.columns:
            basis = pd.DataFrame({"basis_mark": mark[mark_col], "basis_index": index[index_col]}).dropna()
            basis["basis_pct"] = _safe_div(basis["basis_mark"] - basis["basis_index"], basis["basis_index"])
            frame = _merge_asof_context(frame, basis, ["basis_pct"])

    for column in ("sum_open_interest", "sum_open_interest_value", "open_interest", "open_interest_value"):
        if column in frame.columns:
            frame[f"oi_change_{column}"] = pd.to_numeric(frame[column], errors="coerce").pct_change()
    for column in ("funding_rate", "premium_index_close", "basis_pct"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["flow_context_ready"] = frame.get("agg_delta_ratio", pd.Series(np.nan, index=frame.index)).notna()
    frame["positioning_context_ready"] = frame[[
        column for column in ("funding_rate", "basis_pct", "sum_open_interest", "open_interest")
        if column in frame.columns
    ]].notna().any(axis=1) if any(
        column in frame.columns for column in ("funding_rate", "basis_pct", "sum_open_interest", "open_interest")
    ) else False
    return frame


def build_alpha_frame(
    raw: pd.DataFrame,
    *,
    symbol: str | None = None,
    timeframe: str = "1h",
    micro_dir: str | Path = "data/microstructure",
    futures_dir: str | Path = "data/futures_context",
) -> pd.DataFrame:
    """Build common features using current and prior closed candles only."""

    base = _timestamp_index(raw)
    required = {"open", "high", "low", "close", "volume"}
    missing = sorted(required - set(base.columns))
    if missing:
        raise ValueError(f"alpha frame missing OHLCV columns: {missing}")
    out = build_feature_frame(base)
    out = build_price_action_frame(out)
    out = _add_optional_context(
        out,
        symbol=symbol,
        timeframe=timeframe,
        micro_dir=micro_dir,
        futures_dir=futures_dir,
    )

    high = pd.to_numeric(out["high"], errors="coerce")
    low = pd.to_numeric(out["low"], errors="coerce")
    close = pd.to_numeric(out["close"], errors="coerce")
    open_price = pd.to_numeric(out["open"], errors="coerce")
    atr = pd.to_numeric(out.get("atr_14", out.get("pa_atr")), errors="coerce")
    prior_high_20 = high.shift(1).rolling(20, min_periods=20).max()
    prior_low_20 = low.shift(1).rolling(20, min_periods=20).min()
    prior_high_50 = high.shift(1).rolling(50, min_periods=50).max()
    prior_low_50 = low.shift(1).rolling(50, min_periods=50).min()
    out["prior_high_20"] = prior_high_20
    out["prior_low_20"] = prior_low_20
    out["prior_high_50"] = prior_high_50
    out["prior_low_50"] = prior_low_50
    out["range_width_atr_20"] = _safe_div(prior_high_20 - prior_low_20, atr)
    out["range_position_20"] = _safe_div(close - prior_low_20, prior_high_20 - prior_low_20).clip(0.0, 1.0)
    out["volatility_change"] = _safe_div(
        pd.to_numeric(out.get("atr_pct_14", atr / close), errors="coerce"),
        pd.to_numeric(out.get("atr_pct_14", atr / close), errors="coerce").shift(12),
    ) - 1.0
    out["impulse_signed_atr"] = _safe_div(close - open_price, atr)
    out["close_location_signed"] = pd.to_numeric(out.get("close_location_pct"), errors="coerce") * 2.0 - 1.0
    out["volume_percentile_96"] = pd.to_numeric(out["volume"], errors="coerce").rolling(
        96, min_periods=20
    ).rank(pct=True)
    out["sweep_low_reclaim"] = (low < prior_low_20) & (close > prior_low_20)
    out["sweep_high_rejection"] = (high > prior_high_20) & (close < prior_high_20)
    out["breakout_acceptance_up"] = (close > prior_high_20) & (close_location := pd.to_numeric(out.get("close_location_pct"), errors="coerce")).ge(0.55)
    out["breakout_acceptance_down"] = (close < prior_low_20) & close_location.le(0.45)
    day_key = out.index.normalize()
    daily = pd.DataFrame({"high": high, "low": low}).groupby(day_key).agg({"high": "max", "low": "min"}).shift(1)
    out["prior_day_high"] = pd.Series(daily["high"].reindex(day_key).to_numpy(), index=out.index)
    out["prior_day_low"] = pd.Series(daily["low"].reindex(day_key).to_numpy(), index=out.index)
    out["range"] = high - low
    out["rvol20"] = pd.to_numeric(out.get("rvol_20"), errors="coerce")
    out["atr_pct"] = _safe_div(atr, close)
    out["symbol"] = symbol.upper() if symbol else None
    out["timeframe"] = timeframe
    return out.replace([np.inf, -np.inf], np.nan)


def load_alpha_frame(
    symbol: str,
    *,
    timeframe: str = "1h",
    data_dir: str | Path = "data/historical",
    micro_dir: str | Path = "data/microstructure",
    futures_dir: str | Path = "data/futures_context",
) -> pd.DataFrame:
    raw = load_historical_ohlcv(symbol, Path(data_dir), timeframe=timeframe, index=True)
    return build_alpha_frame(
        raw,
        symbol=symbol,
        timeframe=timeframe,
        micro_dir=micro_dir,
        futures_dir=futures_dir,
    )


def build_cross_asset_frames(
    symbols: Iterable[str] = ("BTC", "ETH", "SOL"),
    *,
    timeframe: str = "1h",
    data_dir: str | Path = "data/historical",
    micro_dir: str | Path = "data/microstructure",
    futures_dir: str | Path = "data/futures_context",
) -> dict[str, pd.DataFrame]:
    """Load all available assets and append causal relative-strength features."""

    frames: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        try:
            frames[symbol.upper()] = load_alpha_frame(
                symbol,
                timeframe=timeframe,
                data_dir=data_dir,
                micro_dir=micro_dir,
                futures_dir=futures_dir,
            )
        except FileNotFoundError:
            continue
    if not frames:
        return frames

    returns = pd.DataFrame({symbol: frame["close"].pct_change(24) for symbol, frame in frames.items()})
    basket = returns.median(axis=1, skipna=True)
    for symbol, frame in frames.items():
        frame["peer_basket_return_24"] = basket.reindex(frame.index)
        frame["relative_strength_24"] = returns[symbol].reindex(frame.index) - frame["peer_basket_return_24"]
        frame["relative_strength_z_96"] = (
            frame["relative_strength_24"]
            - frame["relative_strength_24"].rolling(96, min_periods=24).mean()
        ) / frame["relative_strength_24"].rolling(96, min_periods=24).std().replace(0.0, np.nan)
        frame["cross_sectional_rank_24"] = returns.rank(axis=1, pct=True)[symbol].reindex(frame.index)
        frame["peer_count"] = returns.notna().sum(axis=1).reindex(frame.index)
    return frames
