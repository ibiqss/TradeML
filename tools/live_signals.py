"""Live daily signals for the basket legs (no orders): what each rule holds today, in USDT for a given equity.

Data: the research snapshot (metrics_5m ratios, perp 1h closes) plus Binance public futures endpoints for the recent part
(globalLongShortAccountRatio ~ count_long_short_ratio, topLongShortPositionRatio ~ sum_toptrader_long_short_ratio, daily
klines); verified 2026-10-13: hourly API values match the snapshot with correlation >= 0.999. Formulas follow
tools/crowd_basket.py / tools/basket_forward.py:
- CROWD_MA200: z24 = 24h mean of the 90-day z of the global account ratio; z24 > 0.5 short, < -0.5 long; full size with the
  200-day SMA side, half against; +-1/3 equity per coin.
- TOP_FOLLOW: 24h mean of the 90-day z of the top-trader position ratio; > 1.5 long, < -1.5 short; +-1/3 per coin.
- TREND_LONG: max(TSMOM 7/14/28/56 score, 0) x min(0.15 / (30-day EWMA vol x sqrt 365), 2) / 3.
- Basket EW = mean of the three legs; --scale multiplies it (e.g. 2 = EW_x2).
The decision is for the latest 00:00 UTC (held until the next 00:00). Each run appends one line per coin to an append-only
log (first-seen time = run time). Requires network access to fapi.binance.com. Not a trading instruction.

Usage: python tools/live_signals.py [--equity 10000] [--scale 1] [--log analysis/strategy_factory/ideas/live_signals/decisions.jsonl]
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data/snapshots/refresh_20261011"
API = "https://fapi.binance.com"
SYMBOLS = ("BTC", "ETH", "SOL")
Z_WIN, Z_MIN = 90 * 24, 30 * 24


def get(path):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(API + path, timeout=30) as r:
                return json.loads(r.read())
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def ratio_series(sym, endpoint, column):
    snap = pd.read_parquet(SNAP / f"futures_context/{sym}USDT_metrics_5m.parquet", columns=["create_time", column])
    s = pd.Series(snap[column].astype(float).to_numpy(), index=pd.to_datetime(snap["create_time"]).dt.tz_localize("UTC"))
    s = s[s.index.minute == 0]
    now = int(time.time() * 1000)
    rows, end = [], now
    for _ in range(3):
        page = get(f"/futures/data/{endpoint}?symbol={sym}USDT&period=1h&limit=500&endTime={end}")
        if not page:
            break
        rows += page
        end = min(int(p["timestamp"]) for p in page) - 1
    api = pd.Series({pd.Timestamp(int(p["timestamp"]), unit="ms", tz="UTC"): float(p["longShortRatio"]) for p in rows}).sort_index()
    merged = pd.concat([s[s.index < api.index.min()], api]).sort_index()
    merged = merged[~merged.index.duplicated(keep="last")]
    merged.index = merged.index + pd.Timedelta(hours=1)  # a value stamped T is used from T + 1h (conservative)
    grid = pd.date_range(merged.index.min(), merged.index.max(), freq="h", tz="UTC")
    return merged.reindex(grid).ffill(limit=2)


def z24(series):
    z = (series - series.rolling(Z_WIN, min_periods=Z_MIN).mean()) / series.rolling(Z_WIN, min_periods=Z_MIN).std()
    return z.rolling(24, min_periods=12).mean()


def daily_closes(sym):
    h = pd.read_parquet(SNAP / f"historical/{sym}USDT_1h.parquet", columns=["timestamp", "close"])
    h.index = pd.to_datetime(h["timestamp"]).dt.tz_localize("UTC") + pd.Timedelta(hours=1)
    snap = h["close"].astype(float)
    snap = snap[snap.index.hour == 0]
    kl = get(f"/fapi/v1/klines?symbol={sym}USDT&interval=1d&limit=400")
    api = pd.Series({pd.Timestamp(int(k[0]), unit="ms", tz="UTC") + pd.Timedelta(days=1): float(k[4]) for k in kl if int(k[6]) < time.time() * 1000})
    out = pd.concat([snap[snap.index < api.index.min()], api]).sort_index()
    return out[~out.index.duplicated(keep="last")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--equity", type=float, default=10000.0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--log", default=str(ROOT / "analysis/strategy_factory/ideas/live_signals/decisions.jsonl"))
    args = ap.parse_args()
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    run_at = pd.Timestamp.now(tz="UTC")
    decision_time = run_at.floor("D")
    rows = []
    for s in SYMBOLS:
        crowd = z24(ratio_series(s, "globalLongShortAccountRatio", "count_long_short_ratio"))
        top = z24(ratio_series(s, "topLongShortPositionRatio", "sum_toptrader_long_short_ratio"))
        zc, zt = float(crowd.asof(decision_time)), float(top.asof(decision_time))
        dc = daily_closes(s)
        dc = dc[dc.index <= decision_time]
        close = float(dc.iloc[-1])
        sma = float(dc.iloc[-200:].mean()) if len(dc) >= 60 else float("nan")
        regime = math.copysign(1.0, close - sma)
        side_a = -1.0 if zc > .5 else 1.0 if zc < -.5 else 0.0
        a = side_a * (1.0 if side_a * regime > 0 else 0.5) / 3
        b = (1.0 if zt > 1.5 else -1.0 if zt < -1.5 else 0.0) / 3
        score = np.mean([np.sign(dc.iloc[-1] / dc.iloc[-1 - L] - 1) for L in (7, 14, 28, 56)])
        vol = float(dc.pct_change().ewm(span=30, min_periods=30).std().iloc[-1] * math.sqrt(365))
        c = max(score, 0.0) * min(0.15 / vol, 2.0) / 3
        basket = (a + b + c) / 3 * args.scale
        rows.append(dict(symbol=s, decision_time=str(decision_time), run_at=str(run_at), close=close, sma200=round(sma, 2),
                         crowd_z24=round(zc, 3), top_z24=round(zt, 3), tsmom=round(float(score), 2), vol_ann=round(vol, 3),
                         CROWD_MA200=round(a, 4), TOP_FOLLOW=round(b, 4), TREND_LONG=round(c, 4), basket_weight=round(basket, 4),
                         basket_usdt=round(basket * args.equity, 2), scale=args.scale))
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"Karar zamanı {decision_time} (çalıştırma {run_at:%Y-%m-%d %H:%M} UTC) — sermaye {args.equity:,.0f} USDT, ölçek x{args.scale}")
    print(f"{'coin':5}{'fiyat':>11}{'SMA200':>11}{'kalabalık z':>13}{'top-trader z':>14}{'trend':>7}  {'A kalabalık':>12}{'B top':>8}{'C trend':>9}  {'SEPET':>8}{'USDT':>11}")
    for r in rows:
        print(f"{r['symbol']:5}{r['close']:>11,.2f}{r['sma200']:>11,.2f}{r['crowd_z24']:>13.2f}{r['top_z24']:>14.2f}{r['tsmom']:>7.2f}  "
              f"{r['CROWD_MA200']:>+12.3f}{r['TOP_FOLLOW']:>+8.3f}{r['TREND_LONG']:>+9.3f}  {r['basket_weight']:>+8.3f}{r['basket_usdt']:>+11,.0f}")
    print("Ağırlık = özsermayenin oranı (+ long, − short). Emir değildir.")


if __name__ == "__main__":
    main()
