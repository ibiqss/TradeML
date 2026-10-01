# -*- coding: utf-8 -*-
"""Research-only runtime context enrichment for shadow/paper strategies.

This module bridges live closed-candle OHLCV frames to the research feature
columns used by the current high-return shadow adapters. It does not enable
live execution and it does not invent missing external context: when local
futures/spot-perp context files are stale or absent, the downstream shadow
strategy will block via missing/false readiness columns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from analysis.spot_perp_flow_features import add_spot_perp_flow_context


ROOT = Path(__file__).resolve().parents[2]
FUTURES_CONTEXT_MAX_AGE = pd.Timedelta(hours=2)
OPEN_INTEREST_CONTEXT_MAX_AGE = pd.Timedelta(hours=8)
OPEN_INTEREST_5M_CONTEXT_MAX_AGE = pd.Timedelta(minutes=20)


def _ensure_index(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "timestamp" not in out.columns and "create_time" in out.columns:
        out = out.rename(columns={"create_time": "timestamp"})
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.dropna(subset=["timestamp"]).set_index("timestamp")
    out.index = pd.to_datetime(out.index)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    out.index = pd.DatetimeIndex(out.index.to_numpy(), name="timestamp")
    return out.sort_index()


def _symbol_key(symbol: str) -> str:
    raw = str(symbol).upper().replace("/", "").replace("-", "").replace(":USDT", "")
    return raw if raw.endswith("USDT") else f"{raw}USDT"


def _rolling_z(series: pd.Series, window: int) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    mean = values.rolling(window, min_periods=max(20, window // 2)).mean().shift(1)
    std = values.rolling(window, min_periods=max(20, window // 2)).std().shift(1)
    return (values - mean) / std.replace(0.0, np.nan)


def _rolling_rank(series: pd.Series, window: int) -> pd.Series:
    """Causal percentile rank used by the frozen regime definitions.

    The current closed bar is ranked only against the rolling history ending at
    that bar.  No future rows are consulted.  ``min_periods`` mirrors the
    research feature contract while still allowing a safe warm-up blocker.
    """

    values = pd.to_numeric(series, errors="coerce")
    return values.rolling(window, min_periods=max(20, window // 2)).apply(
        lambda sample: pd.Series(sample).rank(pct=True).iloc[-1], raw=False
    )


def _load_indexed(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    data = pd.read_parquet(path)
    return _ensure_index(data)


def _add_market_regime_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the small, frozen OHLCV feature bridge used by shadow candidates."""

    out = frame
    close = pd.to_numeric(out["close"], errors="coerce")
    high = pd.to_numeric(out["high"], errors="coerce")
    low = pd.to_numeric(out["low"], errors="coerce")
    out["atr_rank_240"] = _rolling_rank(out["atr14"] / close.replace(0.0, np.nan), 240)
    out["ema55"] = close.ewm(span=55, adjust=False, min_periods=55).mean()
    out["ema200"] = close.ewm(span=200, adjust=False, min_periods=200).mean()
    out["low50_prev"] = low.rolling(50, min_periods=50).min().shift(1)
    out["high20_prev"] = high.rolling(20, min_periods=20).max().shift(1)
    out["low48_prev"] = low.rolling(48, min_periods=48).min().shift(1)
    out["high48_prev"] = high.rolling(48, min_periods=48).max().shift(1)
    out["rvol20"] = (
        pd.to_numeric(out["volume"], errors="coerce")
        / pd.to_numeric(out["volume"], errors="coerce").rolling(20, min_periods=5).mean()
    ).replace([np.inf, -np.inf], np.nan)

    path = close.diff().abs().rolling(96, min_periods=96).sum()
    out["efficiency96"] = (close - close.shift(96)).abs() / path.replace(0.0, np.nan)
    prior_high = high.shift(1).rolling(96, min_periods=96).max()
    prior_low = low.shift(1).rolling(96, min_periods=96).min()
    out["range_width96"] = (prior_high - prior_low) / close.replace(0.0, np.nan)
    out["sideways_lowvol"] = (
        (out["efficiency96"] <= 0.35)
        & (out["range_width96"] <= 0.35)
        & (out["atr_rank_240"] <= 0.65)
    )

    # The research features use UTC sessions and previous-day liquidity.  A
    # timezone-naive UTC index is guaranteed by _ensure_index above.
    out["hour"] = out.index.hour
    out["session"] = np.select(
        [out["hour"] < 8, out["hour"] < 16], ["Asia", "Europe"], default="US"
    )
    out["_research_date"] = out.index.date
    previous_day = out.groupby("_research_date").agg(
        prev_low=("low", "min"), prev_high=("high", "max")
    ).shift(1)
    out = out.join(previous_day, on="_research_date").drop(columns=["_research_date"])
    position_range = (out["high20_prev"] - out["low20_prev"]).replace(0.0, np.nan)
    out["position20"] = (close - out["low20_prev"]) / position_range
    candle_range = (high - low).replace(0.0, np.nan)
    out["range_expansion"] = candle_range / candle_range.rolling(20, min_periods=5).mean()
    out["dist_mid_atr"] = (close - out["mid20"]) / out["atr"].replace(0.0, np.nan)
    atr48 = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1
    ).max(axis=1).rolling(48, min_periods=48).mean()
    out["atr_rel288"] = atr48 / atr48.rolling(288, min_periods=144).median()
    out["ret48"] = close.pct_change(48)
    return out


def add_open_interest_context(
    frame: pd.DataFrame,
    symbol: str,
    *,
    timeframe: str = "1h",
    futures_dir: str | Path = "data/futures_context",
    runtime_open_interest: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Join the locally refreshed Binance OI archive without forward inventing.

    OI is an external context.  If the public archive is absent or older than
    the tolerance, the derived columns remain NaN and high-vol LONG blocks.
    This is intentional: a stale OI value must never masquerade as a live
    liquidation signal.
    """

    out = _ensure_index(frame)
    key = _symbol_key(symbol)
    root = ROOT / futures_dir if not Path(futures_dir).is_absolute() else Path(futures_dir)
    tf = str(timeframe).lower().strip()
    path = root / f"{key}_open_interest_{tf}.parquet"
    oi = _load_indexed(path)
    # The compact open-interest archive is intentionally refreshed for the
    # live tail (currently roughly 30 days).  Research windows are longer and
    # must fall back to Binance's daily metrics archive, which carries the
    # same ``sum_open_interest_value`` field back to the historical boundary.
    # Prefer the compact archive where it covers the timestamp; the metrics
    # fallback is still subject to the same as-of freshness tolerance at the
    # final join, so it cannot turn a stale live context into a ready signal.
    frame_index = _ensure_index(frame).index
    metrics_path = root / f"{key}_metrics_{tf}.parquet"
    metrics = _load_indexed(metrics_path)
    # Combine whenever the compact archive does not cover the research start;
    # checking only the latest timestamp would incorrectly treat a fresh
    # 30-day tail as a complete 270-day sample.
    if not metrics.empty and (oi.empty or oi.index.min() > frame_index.min()):
        if oi.empty:
            oi = metrics
        else:
            oi = pd.concat([metrics, oi], axis=0, sort=False)
            oi = oi[~oi.index.duplicated(keep="last")].sort_index()
    # Runtime tail is the authoritative source for the current shadow window.
    # It is deliberately passed in-memory (and persisted by DataFetcher under
    # a separate runtime_tail directory) so research archives remain immutable.
    if runtime_open_interest is not None and not runtime_open_interest.empty:
        runtime = _ensure_index(runtime_open_interest)
        runtime_value = (
            "sum_open_interest_value"
            if "sum_open_interest_value" in runtime.columns
            else "sum_open_interest"
        )
        if runtime_value in runtime.columns:
            runtime = runtime[[runtime_value]]
            if not oi.empty:
                historical_value = (
                    "sum_open_interest_value"
                    if "sum_open_interest_value" in oi.columns
                    else "sum_open_interest"
                )
                if historical_value in oi.columns:
                    # Do not rename quantity into notional (or vice versa):
                    # those are different OI measures.  Keep both columns;
                    # the normal value-column preference below selects the
                    # semantically available series without contamination.
                    oi = pd.concat([oi, runtime], axis=0, sort=False)
                    oi = oi[~oi.index.duplicated(keep="last")].sort_index()
                else:
                    oi = runtime
            else:
                oi = runtime
    if oi.empty:
        out["oi_level"] = np.nan
        out["oi4"] = np.nan
        out["oi12"] = np.nan
        out["oi48"] = np.nan
        out["open_interest_ready"] = False
        return out
    value_col = "sum_open_interest_value" if "sum_open_interest_value" in oi.columns else "sum_open_interest"
    if value_col not in oi.columns:
        out["oi_level"] = np.nan
        out["oi4"] = np.nan
        out["oi12"] = np.nan
        out["oi48"] = np.nan
        out["open_interest_ready"] = False
        return out
    # Exact/backward joins are safe for completed bars; do not bridge a long
    # outage with an old observation.
    values = pd.to_numeric(oi[value_col], errors="coerce")
    lhs = out.reset_index(names="timestamp")
    rhs = values.rename("oi_level").rename_axis("oi_timestamp").reset_index()
    lhs["timestamp"] = pd.to_datetime(lhs["timestamp"], errors="coerce").astype("datetime64[ns]")
    rhs["oi_timestamp"] = pd.to_datetime(rhs["oi_timestamp"], errors="coerce").astype("datetime64[ns]")
    tolerance = (
        OPEN_INTEREST_5M_CONTEXT_MAX_AGE
        if str(timeframe).lower().strip() == "5m"
        else OPEN_INTEREST_CONTEXT_MAX_AGE
    )
    joined = pd.merge_asof(
        lhs.sort_values("timestamp"),
        rhs.sort_values("oi_timestamp"),
        left_on="timestamp",
        right_on="oi_timestamp",
        direction="backward",
        tolerance=tolerance,
    ).set_index("timestamp").reindex(out.index)
    out["oi_level"] = pd.to_numeric(joined["oi_level"], errors="coerce")
    oi_ts = pd.to_datetime(joined.get("oi_timestamp"), errors="coerce")
    out["oi_age_minutes"] = (pd.Series(out.index, index=out.index) - oi_ts).dt.total_seconds() / 60.0
    out["oi4"] = out["oi_level"].pct_change(4)
    out["oi12"] = out["oi_level"].pct_change(12)
    out["oi48"] = out["oi_level"].pct_change(48)
    out["open_interest_ready"] = out["oi_level"].notna() & out["oi_age_minutes"].le(tolerance.total_seconds() / 60.0)
    return out


def _join_asof(
    left: pd.DataFrame,
    right: pd.DataFrame,
    columns: list[str],
    *,
    tolerance: Optional[pd.Timedelta] = None,
) -> pd.DataFrame:
    if right.empty:
        for column in columns:
            left[column] = np.nan
        return left
    lhs = left.reset_index(names="timestamp").sort_values("timestamp")
    rhs = right.reset_index(names="timestamp").sort_values("timestamp")[["timestamp", *columns]]
    lhs["timestamp"] = pd.to_datetime(lhs["timestamp"], errors="coerce").astype("datetime64[ns]")
    rhs["timestamp"] = pd.to_datetime(rhs["timestamp"], errors="coerce").astype("datetime64[ns]")
    joined = pd.merge_asof(
        lhs,
        rhs,
        on="timestamp",
        direction="backward",
        tolerance=tolerance,
    )
    return joined.set_index("timestamp").reindex(left.index)


def add_base_research_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = _ensure_index(frame)
    for column in ("open", "high", "low", "close", "volume"):
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")

    if "taker_buy_ratio" not in out.columns:
        if {"taker_buy_volume", "volume"}.issubset(out.columns):
            out["taker_buy_ratio"] = (
                pd.to_numeric(out["taker_buy_volume"], errors="coerce")
                / pd.to_numeric(out["volume"], errors="coerce").replace(0.0, np.nan)
            ).clip(0.0, 1.0)
        else:
            out["taker_buy_ratio"] = np.nan

    prev_close = out["close"].shift(1)
    true_range = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = true_range.rolling(14, min_periods=14).mean()
    out["atr14"] = out["atr"]

    candle_range = (out["high"] - out["low"]).replace(0.0, np.nan)
    out["close_location"] = ((out["close"] - out["low"]) / candle_range).clip(0.0, 1.0)
    out["ema21"] = out["close"].ewm(span=21, adjust=False, min_periods=21).mean()
    out["ema21_reclaim"] = (out["close"].shift(1) <= out["ema21"].shift(1)) & (out["close"] > out["ema21"])
    high20_prev = out["high"].rolling(20, min_periods=20).max().shift(1)
    out["low20_prev"] = out["low"].rolling(20, min_periods=20).min().shift(1)
    out["mid20"] = (high20_prev + out["low20_prev"]) / 2.0
    out = _add_market_regime_features(out)
    return out


def add_futures_research_context(
    frame: pd.DataFrame,
    symbol: str,
    *,
    futures_dir: str | Path = "data/futures_context",
) -> pd.DataFrame:
    out = _ensure_index(frame)
    key = _symbol_key(symbol)
    root = ROOT / futures_dir if not Path(futures_dir).is_absolute() else Path(futures_dir)

    premium = _load_indexed(root / f"{key}_premium_index_1h.parquet")
    if not premium.empty and "premium_index_close" in premium.columns:
        out = _join_asof(
            out,
            premium[["premium_index_close"]],
            ["premium_index_close"],
            tolerance=FUTURES_CONTEXT_MAX_AGE,
        )
    else:
        out["premium_index_close"] = np.nan
    out["premium_bps"] = pd.to_numeric(out["premium_index_close"], errors="coerce") * 10000.0
    out["premium_z96"] = _rolling_z(out["premium_bps"], 96)
    out["premium_delta4"] = out["premium_bps"].diff(4)
    out["futures_context_ready"] = out["premium_index_close"].notna()
    out["futures_context_warning"] = np.where(
        out["futures_context_ready"], "", "premium_stale_or_missing"
    )
    return out


def add_research_context(
    frame: pd.DataFrame,
    symbol: str,
    *,
    runtime_flow_context: Optional[dict[str, pd.DataFrame]] = None,
    runtime_open_interest: Optional[pd.DataFrame] = None,
    timeframe: str = "1h",
) -> pd.DataFrame:
    out = add_base_research_features(frame)
    out = add_futures_research_context(out, symbol)
    out = add_open_interest_context(
        out,
        symbol,
        timeframe=timeframe,
        runtime_open_interest=runtime_open_interest,
    )
    # Runtime closed-bar rows win over the historical archive on an exact
    # timestamp only. Missing live flow remains missing: never forward-fill.
    runtime_flow_context = runtime_flow_context or {}
    native_delta_ratio = (
        pd.to_numeric(out["delta_ratio"], errors="coerce").copy()
        if "delta_ratio" in out.columns
        else pd.Series(np.nan, index=out.index)
    )
    out = add_spot_perp_flow_context(
        out,
        symbol,
        timeframe=timeframe,
        perp_runtime_completed=runtime_flow_context.get("perp"),
        spot_runtime_completed=runtime_flow_context.get("spot"),
    )
    # Research column aliases.  These remain NaN when the exact completed-bar
    # flow archive/stream is unavailable; downstream candidates then block.
    out["agg_large_sell_quote_10k"] = out["perp_agg_large_sell_quote_10k"]
    out["agg_large_buy_quote_10k"] = out["perp_agg_large_buy_quote_10k"]
    out["agg_large_sell_quote_50k"] = out["perp_agg_large_sell_quote_50k"]
    out["agg_large_buy_quote_50k"] = out["perp_agg_large_buy_quote_50k"]
    out["agg_large_delta_quote_10k"] = (
        out["perp_agg_large_buy_quote_10k"] - out["perp_agg_large_sell_quote_10k"]
    )
    out["delta_ratio"] = out["perp_agg_delta_ratio"].combine_first(native_delta_ratio)
    out["large_delta_ratio_10k"] = out["perp_large_delta_ratio_10k"]
    out["large_delta_ratio_50k"] = out["perp_large_delta_ratio_50k"]
    # Contract-native aliases used by the 1H regime research adapter.  The
    # historical research frame names these fields ``agg_trade_quote_volume``
    # and ``flow_delta``; keeping the same causal calculation here is
    # essential for a bundle to replay the exact failed-auction signal in
    # shadow.  Do not forward-fill: an absent completed-bar flow observation
    # must remain a safety block.
    out["agg_trade_quote_volume"] = out["perp_agg_trade_quote_volume"]
    out["agg_delta_ratio"] = out["perp_agg_delta_ratio"]
    large_delta_quote = (
        pd.to_numeric(out["perp_agg_large_buy_quote_10k"], errors="coerce")
        - pd.to_numeric(out["perp_agg_large_sell_quote_10k"], errors="coerce")
    )
    out["flow_delta"] = (
        large_delta_quote
        / pd.to_numeric(out["perp_agg_trade_quote_volume"], errors="coerce").replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).combine_first(
        pd.to_numeric(out["perp_agg_delta_ratio"], errors="coerce")
    )
    # ``regime_mechanism_search`` uses the unshifted rolling z-score; this is
    # intentionally not the shifted z-score used by unrelated strategies.
    close = pd.to_numeric(out["close"], errors="coerce")
    mean48 = close.rolling(48, min_periods=48).mean()
    std48 = close.rolling(48, min_periods=48).std().replace(0.0, np.nan)
    out["z48"] = ((close - mean48) / std48).replace([np.inf, -np.inf], np.nan)
    # ``flow12`` is a research microstructure feature, not a candle-volume
    # proxy.  The generic ``delta_ratio`` alias may fall back to Binance
    # kline taker flow for the 5M MSS trigger, but the frozen high-volatility
    # candidates require completed aggTrade flow specifically.  Keeping this
    # series NaN when the perp archive/stream is absent prevents a restart
    # from silently producing non-comparable signals.
    out["flow12"] = out["perp_agg_delta_ratio"].rolling(12, min_periods=12).mean()
    out["flow_flip_up"] = (out["flow12"] > out["flow12"].shift(12)) & (out["flow12"] >= 0.02)
    out["sell_p90_10k_240"] = out["agg_large_sell_quote_10k"].rolling(
        240, min_periods=120
    ).quantile(0.90).shift(1)
    out["sell_p95_50k_240"] = out["agg_large_sell_quote_50k"].rolling(
        240, min_periods=120
    ).quantile(0.95).shift(1)
    return out


def research_context_readiness(frame: pd.DataFrame, required: list[str]) -> dict:
    if frame is None or frame.empty:
        return {
            "ready": False,
            "missing_columns": list(required),
            "latest_null_columns": list(required),
            "latest_false_columns": [],
        }
    missing = [column for column in required if column not in frame.columns]
    latest_null = []
    latest_false = []
    if not missing:
        row = frame.iloc[-1]
        for column in required:
            try:
                value = row[column]
                if pd.isna(value):
                    latest_null.append(column)
                elif (
                    str(column).endswith("_ready")
                    and isinstance(value, (bool, np.bool_))
                    and not bool(value)
                ):
                    latest_false.append(column)
            except Exception:
                latest_null.append(column)
    return {
        "ready": not missing and not latest_null and not latest_false,
        "missing_columns": missing,
        "latest_null_columns": latest_null,
        "latest_false_columns": latest_false,
    }
