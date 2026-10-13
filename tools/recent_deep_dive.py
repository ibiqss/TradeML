"""Deep dive of the last ~40 days: daily market state per coin (price, range, volume, funding, OI, crowd, top traders,
perp/spot flow, Coinbase and perp premium, DVOL), big days, and what our rules did. Descriptive only.

Usage: python tools/recent_deep_dive.py OUT_DIR [--start 2026-09-01]
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import crowd_basket as cb  # noqa: E402
import cvd_oi_wf as cv  # noqa: E402


def daily_state(f, a, s, start):
    at = f.index.hour == 0
    c = f["close"]
    idx = f.index[at & (f.index >= start)]
    rows = []
    for t in idx:
        j = f.index.get_loc(t)
        prev = j - 24
        if prev < 0:
            continue
        day = slice(prev + 1, j + 1)
        hi, lo = f["high"].iloc[day].max(), f["low"].iloc[day].min()
        perp = cc.read(cc.SNAP / f"historical/{s}USDT_1h.parquet", ["volume", "delta_volume"], shift=cc.HOUR) if False else None
        rows.append(dict(
            day=str((t - pd.Timedelta(hours=1)).date()), close=round(float(c.iloc[j]), 2), ret_pct=round(float((c.iloc[j] / c.iloc[prev] - 1) * 100), 2),
            range_pct=round(float((hi / lo - 1) * 100), 2), funding_ann_pct=round(float(np.nansum(f["fund_hourly"].iloc[day]) * 365 * 100), 1),
            oi_24h_pct=round(float((math.exp(a["oi_24h"][j]) - 1) * 100), 2) if np.isfinite(a["oi_24h"][j]) else None,
            crowd_z24=round(float(np.nanmean(a["global_ls_z"][prev + 1:j + 1])), 2), top_pos_z24=round(float(np.nanmean(a["toptrader_z"][prev + 1:j + 1])), 2),
            perp_cvd_24h_z=round(float(a["pcvd24_z"][j]), 2) if np.isfinite(a["pcvd24_z"][j]) else None,
            spot_cvd_24h_z=round(float(a["scvd24_z"][j]), 2) if np.isfinite(a["scvd24_z"][j]) else None,
            cb_prem_z=round(float(a["cb_premium_z"][j]), 2) if np.isfinite(a["cb_premium_z"][j]) else None,
            perp_prem_z=round(float(a["premium_z"][j]), 2) if np.isfinite(a["premium_z"][j]) else None,
            dvol_pct=round(float(a["dvol_pct90"][j]), 2) if np.isfinite(a["dvol_pct90"][j]) else None,
            vol_z=round(float(a["volume_z"][j]), 2) if np.isfinite(a["volume_z"][j]) else None))
    return pd.DataFrame(rows)


def rule_pnl(f, fn, start):
    w = pd.Series(fn(f), index=f.index)
    pos = w.where(f.index.hour == 0).ffill().fillna(0) / 3
    held = pos.shift(1).fillna(0)
    pnl = held * f["close"].pct_change().fillna(0) - held.diff().abs().fillna(0) * 0.001 - held * f["fund_hourly"]
    d = pnl.groupby((pnl.index - pd.Timedelta(hours=1)).floor("D")).sum()
    p = held.groupby((held.index - pd.Timedelta(hours=1)).floor("D")).last()
    return d[d.index >= start.floor("D")], p[p.index >= start.floor("D")]


def server_tail(path):
    if not Path(path).exists():
        return {}
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    out = {}
    for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        rows = con.execute("select event_time, payload from market_evidence where kind='candle_1h' and symbol=? and event_time >= '2026-10-10' order by event_time", (s,)).fetchall()
        closes = []
        for t, p in rows:
            try:
                closes.append((t, float(json.loads(p).get("close"))))
            except Exception:
                pass
        out[s] = closes[-1:] + closes[:1] if closes else []
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--start", default="2026-09-01")
    args = ap.parse_args()
    start = pd.Timestamp(args.start, tz="UTC")
    frames, _ = cc.build()
    lib = pd.read_parquet(ROOT / "analysis/strategy_factory/ideas/strategy_rotation_20261013/library.parquet")
    lib.index = pd.DatetimeIndex(lib.index)
    lib.index = lib.index.tz_localize("UTC") if lib.index.tz is None else lib.index.tz_convert("UTC")
    res = dict(window=[str(start.date()), "data end"], coins={}, rules={})
    for s in cc.SYMBOLS:
        f = frames[s]
        a = cv.extras(f, s)
        st = daily_state(f, a, s, start)
        res["coins"][s] = st.to_dict(orient="records")
        for name, fn in (("CROWD_MA200", cb.crowd_ma200), ("TOP_FOLLOW", cb.top_follow)):
            d, p = rule_pnl(f, fn, start)
            res["rules"].setdefault(name, {})[s] = dict(total_pct=round(float(d.sum() * 100), 2),
                                                       daily=[(str(k.date()), round(float(v * 100), 2), round(float(p.get(k, 0) * 3), 2)) for k, v in d.items()])
    tl = lib["ARCH_TREND_LONG"]
    res["rules"]["TREND_LONG_book"] = round(float(((1 + tl[tl.index >= start.floor("D")]).prod() - 1) * 100), 2)
    res["server_tail_last_close"] = server_tail(ROOT / "analysis/input/server_market_20261012.sqlite3")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "deep_dive.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    for s in cc.SYMBOLS:
        df = pd.DataFrame(res["coins"][s])
        print(f"\n=== {s} ===")
        print(df.to_string(index=False))
    for name in ("CROWD_MA200", "TOP_FOLLOW"):
        print(name, {s: v["total_pct"] for s, v in res["rules"][name].items()})
    print("TREND_LONG book", res["rules"]["TREND_LONG_book"], "server tail", res["server_tail_last_close"])


if __name__ == "__main__":
    main()
