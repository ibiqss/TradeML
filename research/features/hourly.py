"""In-memory hourly OHLCV/flow features extracted without changing equations."""
from __future__ import annotations
import pandas as pd

def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, pd.NA)).replace([float("inf"), float("-inf")], pd.NA)


def _fast_asset_frame_from_frames(
    ohlcv: pd.DataFrame,
    aggtrades: pd.DataFrame,
    symbol: str,
) -> pd.DataFrame:
    """Build motif features from already-loaded OHLCV and aggtrade tables."""

    frame = ohlcv.copy()
    micro = aggtrades.copy()
    if "timestamp" in frame.columns:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        frame = frame.set_index("timestamp")
    else:
        frame.index = pd.to_datetime(frame.index, utc=True)
    if "timestamp" in micro.columns:
        micro["timestamp"] = pd.to_datetime(micro["timestamp"], utc=True)
        micro = micro.set_index("timestamp")
    else:
        micro.index = pd.to_datetime(micro.index, utc=True)
    frame = frame.sort_index()
    micro = micro.sort_index()
    cols = [
        "agg_trade_quote_volume",
        "agg_large_buy_quote_10k",
        "agg_large_sell_quote_10k",
        "agg_large_delta_quote_10k",
        "agg_large_buy_quote_50k",
        "agg_large_sell_quote_50k",
        "agg_large_delta_quote_50k",
    ]
    frame = frame.join(micro[cols], how="left")
    previous_close = frame["close"].shift(1)
    true_range = pd.concat(
        [frame["high"] - frame["low"], (frame["high"] - previous_close).abs(), (frame["low"] - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    frame["atr14"] = true_range.rolling(14, min_periods=14).mean()
    # Canonical regime volatility is normalized by price.  The old absolute
    # ATR rank made research labels differ from live runtime labels.
    frame["atr_rank_240"] = (frame["atr14"] / frame["close"].replace(0.0, float("nan"))).rolling(
        240, min_periods=120
    ).rank(pct=True)
    frame["range"] = (frame["high"] - frame["low"]).replace(0.0, pd.NA)
    frame["close_location"] = ((frame["close"] - frame["low"]) / frame["range"]).clip(0, 1).fillna(0.5)
    frame["rvol20"] = _safe_div(frame["volume"], frame["volume"].rolling(20, min_periods=5).mean()).fillna(0.0)
    frame["low20_prev"] = frame["low"].rolling(20, min_periods=20).min().shift(1)
    frame["high20_prev"] = frame["high"].rolling(20, min_periods=20).max().shift(1)
    frame["low50_prev"] = frame["low"].rolling(50, min_periods=50).min().shift(1)
    frame["date"] = frame.index.date
    previous_day = frame.groupby("date").agg(prev_low=("low", "min"), prev_high=("high", "max")).shift(1)
    frame = frame.join(previous_day, on="date")
    frame["hour"] = frame.index.hour
    frame["session"] = pd.Series(pd.NA, index=frame.index, dtype="string")
    frame.loc[frame["hour"] < 8, "session"] = "Asia"
    frame.loc[(frame["hour"] >= 8) & (frame["hour"] < 16), "session"] = "Europe"
    frame.loc[frame["hour"] >= 16, "session"] = "US"
    notional = frame["agg_trade_quote_volume"]
    frame["large_delta_ratio_10k"] = _safe_div(frame["agg_large_delta_quote_10k"], notional).clip(-1.0, 1.0)
    frame["large_delta_ratio_50k"] = _safe_div(frame["agg_large_delta_quote_50k"], notional).clip(-1.0, 1.0)
    frame["large_sell_p95_240"] = frame["agg_large_sell_quote_50k"].rolling(240, min_periods=120).quantile(0.95).shift(1)
    frame["large_buy_p95_240"] = frame["agg_large_buy_quote_50k"].rolling(240, min_periods=120).quantile(0.95).shift(1)
    frame["sell_p90_10k_240"] = frame["agg_large_sell_quote_10k"].rolling(240, min_periods=120).quantile(0.90).shift(1)
    frame.attrs["symbol"] = symbol
    frame.attrs["timeframe"] = "1h"
    return frame
