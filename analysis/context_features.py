# -*- coding: utf-8 -*-
"""Market context features for hypothesis research and live filters.

These features are not entry signals by themselves. They describe the market
state around a candidate trade: volume-weighted location, aggressive flow,
cross-asset correlation, and order-book imbalance.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def add_vwap_context(df: pd.DataFrame, window: int = 96) -> pd.DataFrame:
    """Add rolling VWAP and VWAP z/deviation features."""

    out = df.copy()
    typical = (out["high"] + out["low"] + out["close"]) / 3.0
    volume = out["volume"].replace(0, np.nan)
    pv = typical * volume
    vwap = pv.rolling(window, min_periods=max(10, window // 4)).sum() / volume.rolling(
        window, min_periods=max(10, window // 4)
    ).sum()
    dev = out["close"] - vwap
    dev_std = dev.rolling(window, min_periods=max(10, window // 4)).std().replace(0, np.nan)

    out["vwap"] = vwap
    out["vwap_dev_pct"] = (dev / vwap.replace(0, np.nan)) * 100.0
    out["vwap_z"] = dev / dev_std
    return out


def add_delta_context(df: pd.DataFrame, window: int = 96) -> pd.DataFrame:
    """Add taker-buy delta and rolling CVD features from Binance klines."""

    out = df.copy()
    if "taker_buy_volume" in out.columns:
        buy_volume = pd.to_numeric(out["taker_buy_volume"], errors="coerce")
        sell_volume = pd.to_numeric(out["volume"], errors="coerce") - buy_volume
        delta = buy_volume - sell_volume
    else:
        direction = np.sign(out["close"] - out["open"])
        delta = out["volume"] * direction

    out["delta"] = delta
    out["delta_ratio"] = delta / out["volume"].replace(0, np.nan)
    out["cvd"] = delta.cumsum()
    out["cvd_window"] = delta.rolling(window, min_periods=max(10, window // 4)).sum()
    out["cvd_slope"] = out["cvd_window"].diff(max(1, window // 8))
    return out


def add_correlation_context(
    base: pd.DataFrame,
    references: dict[str, pd.DataFrame],
    window: int = 96,
) -> pd.DataFrame:
    """Add rolling return correlation versus reference symbols."""

    out = base.copy()
    base_ret = out["close"].pct_change()
    for name, ref in references.items():
        aligned = ref[["close"]].rename(columns={"close": f"{name}_close"})
        joined = out[["close"]].join(aligned, how="left").ffill()
        ref_ret = joined[f"{name}_close"].pct_change()
        out[f"corr_{name.lower()}"] = base_ret.rolling(window, min_periods=max(20, window // 3)).corr(ref_ret)
    return out


def order_book_imbalance(
    bids: list[list[float]] | list[tuple[float, float]],
    asks: list[list[float]] | list[tuple[float, float]],
    levels: int = 20,
) -> dict[str, float]:
    """Compute depth imbalance from order-book levels.

    Returns values in [-1, +1]. Positive means bid depth dominates, negative
    means ask depth dominates. This is context, not a standalone buy/sell signal.
    """

    bid_slice = bids[:levels]
    ask_slice = asks[:levels]
    bid_notional = sum(float(price) * float(size) for price, size in bid_slice)
    ask_notional = sum(float(price) * float(size) for price, size in ask_slice)
    total = bid_notional + ask_notional
    imbalance = (bid_notional - ask_notional) / total if total > 0 else 0.0

    best_bid = float(bids[0][0]) if bids else 0.0
    best_ask = float(asks[0][0]) if asks else 0.0
    mid = (best_bid + best_ask) / 2.0 if best_bid > 0 and best_ask > 0 else 0.0
    spread_bps = ((best_ask - best_bid) / mid * 10000.0) if mid > 0 else 0.0
    return {
        "bid_notional": round(bid_notional, 6),
        "ask_notional": round(ask_notional, 6),
        "imbalance": round(float(imbalance), 6),
        "best_bid": best_bid,
        "best_ask": best_ask,
        "spread_bps": round(float(spread_bps), 6),
    }


def summarize_agg_trades(trades: list[dict[str, Any]]) -> dict[str, float]:
    """Summarize Binance aggTrade payloads into aggressive-flow metrics.

    Binance aggTrade field `m` means buyer is market maker. If buyer is maker,
    the aggressor was a seller; otherwise the aggressor was a buyer.
    """

    buy_qty = 0.0
    sell_qty = 0.0
    buy_notional = 0.0
    sell_notional = 0.0
    for trade in trades:
        price = float(trade.get("p", trade.get("price", 0.0)) or 0.0)
        qty = float(trade.get("q", trade.get("qty", 0.0)) or 0.0)
        buyer_is_maker = bool(trade.get("m", trade.get("buyer_is_maker", False)))
        if buyer_is_maker:
            sell_qty += qty
            sell_notional += price * qty
        else:
            buy_qty += qty
            buy_notional += price * qty

    total_notional = buy_notional + sell_notional
    delta_notional = buy_notional - sell_notional
    return {
        "trade_count": float(len(trades)),
        "buy_qty": round(buy_qty, 6),
        "sell_qty": round(sell_qty, 6),
        "buy_notional": round(buy_notional, 6),
        "sell_notional": round(sell_notional, 6),
        "delta_notional": round(delta_notional, 6),
        "delta_ratio": round(delta_notional / total_notional, 6) if total_notional > 0 else 0.0,
    }
