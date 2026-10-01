# -*- coding: utf-8 -*-
"""Dollar-volume bars for the high-volatility rejection mechanism."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.high_vol_state_transition_lab import BASE_COST_BPS, SYMBOLS, stats  # noqa: E402


MULTIPLE = 12.0


def build(symbol: str) -> pd.DataFrame:
    raw = pd.read_parquet(Path("data") / "historical" / f"{symbol}USDT_5m.parquet").copy()
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce")
    raw = raw.dropna(subset=["timestamp"]).sort_values("timestamp")
    threshold = float(raw.quote_volume.median()) * MULTIPLE
    rows = []
    current: list[pd.Series] = []
    qsum = 0.0
    for _, row in raw.iterrows():
        current.append(row)
        qsum += float(row.quote_volume)
        if qsum < threshold:
            continue
        block = pd.DataFrame(current)
        volume = float(block.volume.sum())
        rows.append({"timestamp": block.timestamp.iloc[-1], "open": float(block.open.iloc[0]), "high": float(block.high.max()), "low": float(block.low.min()), "close": float(block.close.iloc[-1]), "quote_volume": float(block.quote_volume.sum()), "flow": float((block.delta_ratio * block.quote_volume).sum() / max(block.quote_volume.sum(), 1e-12)), "duration_min": (block.timestamp.iloc[-1] - block.timestamp.iloc[0]).total_seconds() / 60.0})
        current = []
        qsum = 0.0
    f = pd.DataFrame(rows).set_index("timestamp").sort_index()
    prev = f.close.shift(1)
    tr = pd.concat([f.high - f.low, (f.high - prev).abs(), (f.low - prev).abs()], axis=1).max(axis=1)
    f["atr4"] = tr.rolling(4, min_periods=4).mean()
    f["atr_rel24"] = f.atr4 / f.atr4.rolling(24, min_periods=12).median()
    f["ret4"] = f.close.pct_change(4)
    f["range"] = (f.high - f.low).replace(0, np.nan)
    f["close_location"] = ((f.close - f.low) / f.range).clip(0, 1).fillna(0.5)
    f["high4_prev"] = f.high.rolling(4, min_periods=4).max().shift(1)
    f["low4_prev"] = f.low.rolling(4, min_periods=4).min().shift(1)
    f["flow3"] = f.flow.rolling(3, min_periods=3).mean()
    f["flow_flip_up"] = (f.flow3 > f.flow3.shift(3)) & (f.flow3 >= 0.02)
    f["flow_flip_down"] = (f.flow3 < f.flow3.shift(3)) & (f.flow3 <= -0.02)
    metrics = pd.read_parquet(Path("data") / "futures_context" / f"{symbol}USDT_metrics_5m.parquet").copy()
    metrics["create_time"] = pd.to_datetime(metrics["create_time"], errors="coerce")
    metrics = metrics.dropna(subset=["create_time"]).set_index("create_time").sort_index()
    oi_col = "sum_open_interest_value" if "sum_open_interest_value" in metrics.columns else "sum_open_interest"
    f["oi_level"] = pd.to_numeric(metrics[oi_col].reindex(f.index, method="ffill"), errors="coerce")
    f["oi4"] = f.oi_level.pct_change(4)
    return f.replace([np.inf, -np.inf], np.nan)


def variants(f: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    up = (f.atr_rel24 >= 1.20) & (f.ret4 >= 0.010)
    down = (f.atr_rel24 >= 1.20) & (f.ret4 <= -0.010)
    high_reject = (f.high >= f.high4_prev) & (f.close < f.high4_prev) & (f.close_location <= 0.40)
    low_reclaim = (f.low <= f.low4_prev) & (f.close > f.low4_prev) & (f.close_location >= 0.60)
    return {
        "short_flow": ("SHORT", up & (f.oi4 >= 0.002) & high_reject & (f.flow3 <= 0)),
        "short_confirmed": ("SHORT", up & (f.oi4 >= 0.002) & high_reject & (f.flow3 <= 0) & ((f.flow3 <= -0.02) | (f.close < f.open))),
        "long_flow": ("LONG", down & (f.oi4 <= -0.002) & low_reclaim & (f.flow3 >= 0)),
        "long_flip": ("LONG", down & (f.oi4 <= -0.002) & low_reclaim & f.flow_flip_up),
        "long_confirmed": ("LONG", down & (f.oi4 <= -0.002) & low_reclaim & (f.flow3 >= 0) & ((f.flow3 >= 0.02) | (f.close > f.open))),
    }


def selected(frame: pd.DataFrame, signal: pd.Series, horizon: int) -> pd.Index:
    idx = frame.index[signal.fillna(False)]
    out = []
    last = None
    for ts in idx:
        if last is None or ts - last >= pd.Timedelta(minutes=60 * horizon):
            out.append(ts)
            last = ts
    return pd.Index(out)


def values_at(frame: pd.DataFrame, events: pd.Index, side: str, horizon: int) -> pd.Series:
    entry = frame.open.shift(-1)
    direction = 1.0 if side == "LONG" else -1.0
    gross = ((frame.close.shift(-horizon) - entry) / entry) * 10000.0 * direction
    return gross.reindex(events).dropna()


def main() -> None:
    frames = {s: build(s) for s in SYMBOLS}
    print("bars", {s: (len(f), round(float(f.duration_min.median()), 1)) for s, f in frames.items()})
    end = max(f.index.max() for f in frames.values())
    rows = []
    for name in variants(frames["SOL"]):
        side = variants(frames["SOL"])[name][0]
        for horizon in (4, 8, 24, 48):
            parts = []
            counts = {}
            for symbol, frame in frames.items():
                ev = selected(frame, variants(frame)[name][1], horizon)
                ev = ev[ev >= frame.index.max() - pd.Timedelta(days=270)]
                parts.append(values_at(frame, ev, side, horizon))
                counts[symbol] = len(ev)
            pooled = pd.concat(parts).sort_index() if parts else pd.Series(dtype=float)
            row = {"mechanism": name, "side": side, "horizon_bars": horizon, "stats": stats(pooled), "last120": stats(pooled[pooled.index >= end - pd.Timedelta(days=120)]), "holdout81d": stats(pooled[pooled.index >= end - pd.Timedelta(days=81)]), "extra_cost_20bps": stats(pooled, extra_cost=20), "counts": counts}
            rows.append(row)
            print(name, "H" + str(horizon), row["stats"], "R120", row["last120"], "hold", row["holdout81d"], counts)
    path = Path("analysis/reports/high_vol_volume_bar_scan.json")
    path.write_text(json.dumps({"symbols": list(SYMBOLS), "multiple_median_quote_volume": MULTIPLE, "base_cost_bps": BASE_COST_BPS, "results": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
