# -*- coding: utf-8 -*-
"""Broad, mechanism-shaped OI scan across the target USD-M universe.

This lab deliberately uses a small frozen library of market mechanisms rather
than a parameter optimizer.  It is a discovery pass: candidates are ranked on
recent performance and cadence, then must be sent through the full validation
gates before they can become a blueprint.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


SYMBOLS = ("SOL", "BTC", "ETH", "BNB", "XRP", "ADA", "DOGE", "AVAX", "LINK", "DOT", "LTC")
BASE_COST_BPS = 20.0


@dataclass(frozen=True)
class Candidate:
    name: str
    side: str
    family: str
    horizon: int
    mechanism: str
    signal: Callable[[pd.DataFrame], pd.Series]


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a / b.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _index(frame: pd.DataFrame, time_col: str) -> pd.DataFrame:
    out = frame.copy()
    out[time_col] = pd.to_datetime(out[time_col], errors="coerce")
    out = out.dropna(subset=[time_col]).set_index(time_col).sort_index()
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out


def _efficiency(close: pd.Series, window: int) -> pd.Series:
    path = close.diff().abs().rolling(window, min_periods=window).sum()
    return (close.diff(window).abs() / path.replace(0.0, np.nan)).clip(0.0, 1.0)


def build_frame(symbol: str) -> pd.DataFrame:
    root = Path("data")
    price = _index(pd.read_parquet(root / "historical" / f"{symbol}USDT_1h.parquet"), "timestamp")
    prev_close = price.close.shift(1)
    tr = pd.concat(
        [price.high - price.low, (price.high - prev_close).abs(), (price.low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    price["atr14"] = tr.rolling(14, min_periods=14).mean()
    price["atr_rel240"] = price["atr14"] / price["atr14"].rolling(240, min_periods=80).median()
    price["ret1"] = price.close.pct_change(1)
    price["ret4"] = price.close.pct_change(4)
    price["ret8"] = price.close.pct_change(8)
    price["ret16"] = price.close.pct_change(16)
    price["ret24"] = price.close.pct_change(24)
    price["ema21"] = price.close.ewm(span=21, adjust=False, min_periods=21).mean()
    price["ema55"] = price.close.ewm(span=55, adjust=False, min_periods=55).mean()
    price["ema200"] = price.close.ewm(span=200, adjust=False, min_periods=200).mean()
    price["ema55_slope8"] = price.ema55.pct_change(8)
    price["range"] = (price.high - price.low).replace(0.0, np.nan)
    price["close_location"] = ((price.close - price.low) / price.range).clip(0.0, 1.0).fillna(0.5)
    price["range_expansion"] = _safe_div(price.range, price.range.rolling(20, min_periods=10).median())
    price["rvol20"] = _safe_div(price.volume, price.volume.rolling(20, min_periods=10).median())
    price["high20_prev"] = price.high.rolling(20, min_periods=20).max().shift(1)
    price["low20_prev"] = price.low.rolling(20, min_periods=20).min().shift(1)
    price["high50_prev"] = price.high.rolling(50, min_periods=50).max().shift(1)
    price["low50_prev"] = price.low.rolling(50, min_periods=50).min().shift(1)
    price["position20"] = ((price.close - price.low20_prev) / (price.high20_prev - price.low20_prev)).clip(0.0, 1.0)
    price["range_width96"] = (price.high.rolling(96, min_periods=96).max() - price.low.rolling(96, min_periods=96).min()) / price.close
    price["efficiency48"] = _efficiency(price.close, 48)
    price["efficiency96"] = _efficiency(price.close, 96)

    micro_path = root / "microstructure" / f"{symbol}USDT_aggtrades_1h.parquet"
    if micro_path.exists():
        micro = _index(pd.read_parquet(micro_path), "timestamp")
        cols = [
            "agg_delta_ratio", "agg_large_delta_quote_10k", "agg_large_buy_quote_10k",
            "agg_large_sell_quote_10k", "agg_large_delta_quote_50k", "agg_buyer_maker_trade_ratio",
        ]
        cols = [c for c in cols if c in micro.columns]
        price = price.join(micro[cols].reindex(price.index), how="left")
    price["flow"] = price.get("agg_delta_ratio", price.delta_ratio).fillna(price.delta_ratio)
    if "agg_large_delta_quote_10k" in price:
        price["large_flow"] = _safe_div(price.agg_large_delta_quote_10k, price.quote_volume)
    else:
        price["large_flow"] = price.flow
    price["large_flow"] = price.large_flow.clip(-1.0, 1.0).fillna(price.flow)
    price["flow4"] = price.flow.rolling(4, min_periods=4).sum()
    price["flow8"] = price.flow.rolling(8, min_periods=8).sum()

    metrics = _index(
        pd.read_parquet(root / "futures_context" / f"{symbol}USDT_metrics_5m.parquet"),
        "create_time",
    )
    hourly = metrics.resample("1h", label="left", closed="left").last()
    metric_cols = [
        "sum_open_interest", "sum_open_interest_value", "sum_taker_long_short_vol_ratio",
        "sum_toptrader_long_short_ratio", "sum_long_short_ratio",
    ]
    metric_cols = [c for c in metric_cols if c in hourly.columns]
    price = price.join(hourly[metric_cols], how="left")
    oi_col = "sum_open_interest_value" if "sum_open_interest_value" in price else "sum_open_interest"
    price["oi_level"] = pd.to_numeric(price[oi_col], errors="coerce")
    price["oi1"] = price.oi_level.pct_change(1)
    price["oi4"] = price.oi_level.pct_change(4)
    price["oi8"] = price.oi_level.pct_change(8)
    price["oi24"] = price.oi_level.pct_change(24)
    price["oi4_z48"] = (price.oi4 - price.oi4.rolling(48, min_periods=24).mean()) / price.oi4.rolling(48, min_periods=24).std()
    price["oi8_z96"] = (price.oi8 - price.oi8.rolling(96, min_periods=48).mean()) / price.oi8.rolling(96, min_periods=48).std()
    price["top_ls_change4"] = price.get("sum_toptrader_long_short_ratio", pd.Series(index=price.index, dtype=float)).pct_change(4)
    price["taker_ls_change4"] = price.get("sum_taker_long_short_vol_ratio", pd.Series(index=price.index, dtype=float)).pct_change(4)

    # High-volatility is a state, not a single candle: elevated ATR plus either
    # a material 4h displacement or a range expansion.
    price["high_vol"] = (price.atr_rel240 >= 1.20) & ((price.ret4.abs() >= 0.010) | (price.range_expansion >= 1.30))
    price["trend_up"] = (price.ema55 > price.ema200) & (price.ema55_slope8 > 0)
    price["trend_down"] = (price.ema55 < price.ema200) & (price.ema55_slope8 < 0)
    price["sideways"] = (price.efficiency96 <= 0.35) & (price.range_width96 <= 0.35) & (price.atr_rel240 <= 1.15)
    return price.replace([np.inf, -np.inf], np.nan)


def candidates() -> list[Candidate]:
    c: list[Candidate] = []

    def add(name: str, side: str, family: str, mechanism: str, fn: Callable[[pd.DataFrame], pd.Series]) -> None:
        for horizon in (8, 16, 24):
            c.append(Candidate(name, side, family, horizon, mechanism, fn))

    def hv(f): return f.high_vol
    def side(f): return f.sideways
    def up(f): return f.ret4 >= 0.010
    def down(f): return f.ret4 <= -0.010
    def positive_flow(f): return (f.flow >= 0.02) | (f.large_flow >= 0.02)
    def negative_flow(f): return (f.flow <= -0.02) | (f.large_flow <= -0.02)

    add("hv_long_oi_buildup", "LONG", "high_vol_long", "High-volatility upside displacement with new OI and aggressive buyers.", lambda f: hv(f) & up(f) & (f.oi4 >= 0.005) & positive_flow(f) & (f.close_location >= 0.55))
    add("hv_long_breakout_oi_buildup", "LONG", "high_vol_long", "High-volatility range acceptance above the prior high with OI buildup.", lambda f: hv(f) & (f.close > f.high20_prev) & (f.oi4 >= 0.005) & positive_flow(f))
    add("hv_long_short_cover", "LONG", "high_vol_long", "Upside displacement while OI contracts: short covering continues after acceptance.", lambda f: hv(f) & up(f) & (f.oi4 <= -0.005) & (f.close_location >= 0.60))
    add("hv_long_liquidation_reclaim", "LONG", "high_vol_long", "Downside shock flushes OI, then the candle reclaims the prior range with a firm close.", lambda f: hv(f) & down(f) & (f.oi4 <= -0.005) & (f.low < f.low20_prev) & (f.close > f.low20_prev) & (f.close_location >= 0.60))
    add("hv_long_flush_recovery", "LONG", "high_vol_long", "Eight-hour price/OI flush followed by positive flow and a strong closing location.", lambda f: hv(f) & (f.ret8 <= -0.030) & (f.oi8 <= -0.015) & (f.close_location >= 0.60) & (f.flow >= 0))
    add("hv_long_trend_pullback_oi", "LONG", "high_vol_long", "Uptrend pullback holds EMA55 while OI rebuilds and flow turns positive.", lambda f: hv(f) & f.trend_up & (f.ret4 <= -0.005) & (f.close > f.ema55) & (f.oi4 >= 0.005) & (f.flow >= 0))

    add("hv_short_oi_buildup_breakdown", "SHORT", "high_vol_short", "High-volatility downside displacement with OI buildup and aggressive sellers.", lambda f: hv(f) & down(f) & (f.oi4 >= 0.005) & negative_flow(f) & (f.close_location <= 0.45))
    add("hv_short_breakdown_oi", "SHORT", "high_vol_short", "Acceptance below the prior low with new OI and sell pressure.", lambda f: hv(f) & (f.close < f.low20_prev) & (f.oi4 >= 0.005) & negative_flow(f))
    add("hv_short_long_liquidation", "SHORT", "high_vol_short", "Downside impulse with OI flush and weak close: liquidation continuation.", lambda f: hv(f) & down(f) & (f.oi4 <= -0.005) & negative_flow(f) & (f.close_location <= 0.45))
    add("hv_short_short_cover_exhaustion", "SHORT", "high_vol_short", "Upside displacement on falling OI rejects at the close: short-covering exhaustion.", lambda f: hv(f) & up(f) & (f.oi4 <= -0.005) & (f.close_location <= 0.45))
    add("hv_short_failed_breakout_oi", "SHORT", "high_vol_short", "High sweep fails while OI rises and aggressive buying is trapped.", lambda f: hv(f) & (f.high > f.high20_prev) & (f.close < f.high20_prev) & (f.oi4 >= 0.005) & positive_flow(f))
    add("hv_short_upper_rejection", "SHORT", "high_vol_short", "High-volatility upper rejection with negative flow, independent of OI direction.", lambda f: hv(f) & (f.high > f.high20_prev) & (f.close_location <= 0.40) & negative_flow(f))

    add("range_short_upper_oi_buy_trap", "SHORT", "sideways_short", "Upper-range aggressive buying plus OI buildup fails to achieve a strong close.", lambda f: side(f) & (f.position20 >= 0.70) & (f.close_location <= 0.45) & (f.oi4 >= 0.005) & positive_flow(f))
    add("range_short_upper_oi_z_buy_trap", "SHORT", "sideways_short", "Upper-range trapped buying coincides with an unusually high OI impulse.", lambda f: side(f) & (f.position20 >= 0.70) & (f.close_location <= 0.45) & (f.oi4_z48 >= 1.0) & positive_flow(f))
    add("range_short_upper_flow_rejection", "SHORT", "sideways_short", "Upper-range rejection with aggressive buying, without requiring OI.", lambda f: side(f) & (f.position20 >= 0.70) & (f.close_location <= 0.45) & positive_flow(f))
    add("range_short_upper_oi_fall", "SHORT", "sideways_short", "Upper-range rejection with OI contraction and aggressive selling.", lambda f: side(f) & (f.position20 >= 0.70) & (f.close_location <= 0.45) & (f.oi4 <= -0.005) & negative_flow(f))
    add("range_long_lower_oi_sell_trap", "LONG", "sideways_long", "Lower-range aggressive selling plus OI buildup fails to close weak.", lambda f: side(f) & (f.position20 <= 0.30) & (f.close_location >= 0.55) & (f.oi4 >= 0.005) & negative_flow(f))
    add("range_long_lower_oi_flush", "LONG", "sideways_long", "Lower-range OI flush and positive flow reclaim the range.", lambda f: side(f) & (f.position20 <= 0.30) & (f.close_location >= 0.55) & (f.oi4 <= -0.005) & (f.flow >= 0))
    add("range_long_lower_flow_reclaim", "LONG", "sideways_long", "Lower-range rejection with aggressive selling, without requiring OI.", lambda f: side(f) & (f.position20 <= 0.30) & (f.close_location >= 0.55) & negative_flow(f))
    add("range_long_lower_oi_z_sell_trap", "LONG", "sideways_long", "Lower-range trapped selling coincides with an unusually high OI impulse.", lambda f: side(f) & (f.position20 <= 0.30) & (f.close_location >= 0.55) & (f.oi4_z48 >= 1.0) & negative_flow(f))
    add("range_breakout_long_oi", "LONG", "sideways_breakout", "Compression resolves upward with OI buildup and aggressive buying.", lambda f: side(f) & (f.close > f.high20_prev) & (f.oi4 >= 0.005) & positive_flow(f))
    add("range_breakdown_short_oi", "SHORT", "sideways_breakout", "Compression resolves downward with OI buildup and aggressive selling.", lambda f: side(f) & (f.close < f.low20_prev) & (f.oi4 >= 0.005) & negative_flow(f))
    return c


def _returns(frame: pd.DataFrame, timestamps: pd.Index, side: str, horizon: int) -> pd.Series:
    entry = frame.open.shift(-1)
    direction = 1.0 if side == "LONG" else -1.0
    raw = ((frame.close.shift(-horizon) - entry) / entry) * 10000.0 * direction
    return raw.reindex(timestamps).dropna()


def _non_overlap(frame: pd.DataFrame, signal: pd.Series, side: str, horizon: int) -> pd.Series:
    idx = frame.index[signal.fillna(False)]
    if len(idx) == 0:
        return pd.Series(dtype=float)
    chosen: list[pd.Timestamp] = []
    last = None
    for ts in idx:
        if last is None or ts - last >= pd.Timedelta(hours=horizon):
            chosen.append(ts)
            last = ts
    return _returns(frame, pd.Index(chosen), side, horizon)


def _stats(values: pd.Series) -> dict[str, float | int | None]:
    arr = values.dropna().astype(float)
    if arr.empty:
        return {"trades": 0, "net_bps": None, "gross_bps": None, "pf": None, "win_rate": None, "max_dd_bps": None}
    net = arr - BASE_COST_BPS
    wins = net[net > 0].sum()
    losses = -net[net < 0].sum()
    curve = net.cumsum()
    dd = curve.cummax() - curve
    return {
        "trades": int(len(net)),
        "net_bps": float(net.sum()),
        "gross_bps": float(arr.sum()),
        "pf": float(wins / losses) if losses > 0 else None,
        "win_rate": float((net > 0).mean()),
        "max_dd_bps": float(dd.max()) if len(dd) else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/oi_mechanism_scan_11coin.json")
    args = parser.parse_args()
    frames: dict[str, pd.DataFrame] = {}
    for symbol in SYMBOLS:
        try:
            frames[symbol] = build_frame(symbol)
            print(f"loaded {symbol}: {len(frames[symbol])} rows, {frames[symbol].index.min()} -> {frames[symbol].index.max()}")
        except FileNotFoundError as exc:
            print(f"skip {symbol}: {exc}")

    rows: list[dict[str, object]] = []
    for candidate in candidates():
        per_symbol: dict[str, dict[str, object]] = {}
        for symbol, frame in frames.items():
            signal = candidate.signal(frame).fillna(False)
            end = frame.index.max()
            real = _non_overlap(frame, signal, candidate.side, candidate.horizon)
            r270 = real[real.index >= end - pd.Timedelta(days=270)]
            r120 = real[real.index >= end - pd.Timedelta(days=120)]
            hold_start = end - pd.Timedelta(days=81)
            hold = real[real.index >= hold_start]
            per_symbol[symbol] = {"full": _stats(real), "last270": _stats(r270), "last120": _stats(r120), "holdout81d": _stats(hold)}
        pooled: dict[str, pd.Series] = {}
        for window_name in ("full", "last270", "last120", "holdout81d"):
            chunks = []
            for symbol, frame in frames.items():
                signal = candidate.signal(frame).fillna(False)
                end = frame.index.max()
                values = _non_overlap(frame, signal, candidate.side, candidate.horizon)
                if window_name == "last270":
                    values = values[values.index >= end - pd.Timedelta(days=270)]
                elif window_name == "last120":
                    values = values[values.index >= end - pd.Timedelta(days=120)]
                elif window_name == "holdout81d":
                    values = values[values.index >= end - pd.Timedelta(days=81)]
                chunks.append(values)
            pooled[window_name] = pd.concat(chunks).sort_index() if chunks else pd.Series(dtype=float)
        r = {"candidate": candidate.name, "side": candidate.side, "family": candidate.family, "horizon": candidate.horizon, "mechanism": candidate.mechanism, "pooled": {k: _stats(v) for k, v in pooled.items()}, "per_symbol": per_symbol}
        rows.append(r)

    rows.sort(key=lambda x: ((x["pooled"]["last270"]["net_bps"] or -1e12), (x["pooled"]["last120"]["net_bps"] or -1e12)), reverse=True)
    output = {"base_cost_bps_per_trade": BASE_COST_BPS, "symbols": list(frames), "candidate_count": len(rows), "results": rows}
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"saved {path}")
    print("TOP_RECENT270")
    for item in rows[:20]:
        p = item["pooled"]["last270"]
        print(item["candidate"], item["side"], "H" + str(item["horizon"]), p["trades"], round(p["net_bps"] or 0, 1), round(p["pf"] or 0, 3), "R120", round(item["pooled"]["last120"]["net_bps"] or 0, 1))


if __name__ == "__main__":
    main()
