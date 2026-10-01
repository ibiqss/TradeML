# -*- coding: utf-8 -*-
"""Impulse -> OI unwind pullback -> reclaim continuation study on 5M data."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


SYMBOLS = ("SOL", "BTC", "ETH")
BASE_COST_BPS = 20.0
PULLBACK_BPS = (30.0, 50.0)
WINDOW_BARS = 96  # eight hours to form the pullback and reclaim
HORIZONS = (96, 288)


def _index(frame: pd.DataFrame, col: str) -> pd.DataFrame:
    out = frame.copy()
    out[col] = pd.to_datetime(out[col], errors="coerce")
    out = out.dropna(subset=[col]).set_index(col).sort_index()
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out


def build(symbol: str) -> pd.DataFrame:
    root = Path("data")
    f = _index(pd.read_parquet(root / "historical" / f"{symbol}USDT_5m.parquet"), "timestamp")
    prev = f.close.shift(1)
    tr = pd.concat([f.high - f.low, (f.high - prev).abs(), (f.low - prev).abs()], axis=1).max(axis=1)
    f["atr48"] = tr.rolling(48, min_periods=48).mean()
    f["atr_rel288"] = f.atr48 / f.atr48.rolling(288, min_periods=144).median()
    f["ret48"] = f.close.pct_change(48)
    f["range"] = (f.high - f.low).replace(0.0, np.nan)
    f["close_location"] = ((f.close - f.low) / f.range).clip(0.0, 1.0).fillna(0.5)
    f["high48_prev"] = f.high.rolling(48, min_periods=48).max().shift(1)
    f["low48_prev"] = f.low.rolling(48, min_periods=48).min().shift(1)
    f["flow12"] = pd.to_numeric(f.delta_ratio, errors="coerce").rolling(12, min_periods=12).mean()
    metrics = _index(pd.read_parquet(root / "futures_context" / f"{symbol}USDT_metrics_5m.parquet"), "create_time")
    oi_col = "sum_open_interest_value" if "sum_open_interest_value" in metrics.columns else "sum_open_interest"
    f["oi_level"] = pd.to_numeric(metrics[oi_col].reindex(f.index), errors="coerce")
    f["oi48"] = f.oi_level.pct_change(48)
    f["high_vol"] = (f.atr_rel288 >= 1.20) & (f.ret48.abs() >= 0.010)
    return f.replace([np.inf, -np.inf], np.nan)


def events(frame: pd.DataFrame, side: str, pullback_bps: float) -> pd.Index:
    close = frame.close.to_numpy(dtype=float)
    oi = frame.oi_level.to_numpy(dtype=float)
    flow = frame.flow12.to_numpy(dtype=float)
    loc = frame.close_location.to_numpy(dtype=float)
    hv = frame.high_vol.to_numpy(dtype=bool)
    ret48 = frame.ret48.to_numpy(dtype=float)
    high_prev = frame.high48_prev.to_numpy(dtype=float)
    low_prev = frame.low48_prev.to_numpy(dtype=float)
    idx = frame.index
    out: list[pd.Timestamp] = []
    direction = 1 if side == "LONG" else -1
    for i in range(len(frame) - WINDOW_BARS - 1):
        if not (hv[i] and np.isfinite(close[i]) and np.isfinite(oi[i]) and oi[i] > 0):
            continue
        if side == "LONG":
            impulse = ret48[i] >= 0.015 and oi[i] > 0 and close[i] > high_prev[i] and flow[i] >= 0.02
            level = close[i]
        else:
            impulse = ret48[i] <= -0.015 and oi[i] > 0 and close[i] < low_prev[i] and flow[i] <= -0.02
            level = close[i]
        if not impulse or not np.isfinite(level):
            continue
        pullback_seen = False
        oi_unwind_seen = False
        for j in range(i + 1, min(i + WINDOW_BARS + 1, len(frame) - 1)):
            if side == "LONG":
                pullback_seen = pullback_seen or close[j] <= level * (1.0 - pullback_bps / 10000.0)
                oi_unwind_seen = oi_unwind_seen or (np.isfinite(oi[j]) and oi[j] <= oi[i] * (1.0 - 0.002))
                trigger = pullback_seen and oi_unwind_seen and close[j] >= level and loc[j] >= 0.55 and flow[j] >= 0
            else:
                pullback_seen = pullback_seen or close[j] >= level * (1.0 + pullback_bps / 10000.0)
                oi_unwind_seen = oi_unwind_seen or (np.isfinite(oi[j]) and oi[j] <= oi[i] * (1.0 - 0.002))
                trigger = pullback_seen and oi_unwind_seen and close[j] <= level and loc[j] <= 0.45 and flow[j] <= 0
            if trigger:
                out.append(idx[j])
                break
    # Collapse clustered impulses into one execution event per horizon later;
    # the initial spacing here only removes exact duplicate triggers.
    return pd.Index(sorted(set(out)))


def non_overlap(events_idx: pd.Index, horizon: int) -> pd.Index:
    out: list[pd.Timestamp] = []
    last = None
    for ts in events_idx:
        if last is None or ts - last >= pd.Timedelta(minutes=5 * horizon):
            out.append(ts)
            last = ts
    return pd.Index(out)


def values(frame: pd.DataFrame, event_idx: pd.Index, side: str, horizon: int) -> pd.Series:
    ev = non_overlap(event_idx, horizon)
    if len(ev) == 0:
        return pd.Series(dtype=float)
    entry = frame.open.shift(-1)
    direction = 1.0 if side == "LONG" else -1.0
    gross = ((frame.close.shift(-horizon) - entry) / entry) * 10000.0 * direction
    return gross.reindex(ev).dropna()


def stats(v: pd.Series, extra_cost: float = 0.0) -> dict[str, float | int | None]:
    gross = v.dropna().astype(float)
    if gross.empty:
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None, "max_dd_bps": None}
    net = gross - BASE_COST_BPS - extra_cost
    wins, losses = net[net > 0].sum(), -net[net < 0].sum()
    curve = net.cumsum()
    return {"trades": int(len(net)), "net_bps": float(net.sum()), "pf": float(wins / losses) if losses else None, "win_rate": float((net > 0).mean()), "max_dd_bps": float((curve.cummax() - curve).max())}


def main() -> None:
    frames = {s: build(s) for s in SYMBOLS}
    rows = []
    for side in ("LONG", "SHORT"):
        for pb in PULLBACK_BPS:
            event_map = {s: events(frame, side, pb) for s, frame in frames.items()}
            for horizon in HORIZONS:
                pooled = []
                counts = {}
                for symbol, frame in frames.items():
                    end = frame.index.max()
                    ev = event_map[symbol]
                    ev = ev[ev >= end - pd.Timedelta(days=270)]
                    v = values(frame, ev, side, horizon)
                    pooled.append(v)
                    counts[symbol] = len(v)
                all_values = pd.concat(pooled).sort_index() if pooled else pd.Series(dtype=float)
                end = max(frame.index.max() for frame in frames.values())
                row = {"side": side, "pullback_bps": pb, "horizon_bars": horizon, "stats": stats(all_values), "last120": stats(all_values[all_values.index >= end - pd.Timedelta(days=120)]), "holdout81d": stats(all_values[all_values.index >= end - pd.Timedelta(days=81)]), "extra_cost_20bps": stats(all_values, extra_cost=20.0), "counts": counts}
                rows.append(row)
                print(side, "pb", pb, "H" + str(horizon), row["stats"], "R120", row["last120"], "hold", row["holdout81d"])
    path = Path("analysis/reports/high_vol_pullback_continuation_scan.json")
    path.write_text(json.dumps({"symbols": list(SYMBOLS), "base_cost_bps": BASE_COST_BPS, "window_bars": WINDOW_BARS, "results": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
