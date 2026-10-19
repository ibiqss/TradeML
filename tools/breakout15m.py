"""15m breakouts with a fixed bracket (TP +2%, SL -1.2%, 48h max): B1 fast (20-bar high + volume x1.5), B2 balanced (96-bar high + 1h EMA50 slope).

Plan: analysis/reports/breakout15m_20261019/PLAN_breakout15m.md (commit 0472446d, written before results).
Usage: python tools/breakout15m.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT / "data/snapshots/refresh_20261014/historical"
SEL0, HALF, SEL1, END = (pd.Timestamp(x) for x in ("2022-03-01", "2024-01-01", "2025-11-01", "2026-10-14"))
TP, SL, HOLD_MIN = 0.02, 0.012, 48 * 60
C_IN, C_TP, C_SL = 0.0005, 0.00018, 0.0006


def load(s):
    k = pd.read_parquet(HIST / f"{s}USDT_5m.parquet", columns=["timestamp", "open", "high", "low", "close", "volume"])
    k["timestamp"] = pd.to_datetime(k["timestamp"]).dt.tz_localize(None)
    k = k.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    k = k[k.index >= SEL0 - pd.Timedelta(days=10)]
    q = k.resample("15min").agg(dict(open="first", high="max", low="min", close="last", volume="sum")).dropna()
    h = k["close"].resample("1h").last().dropna()
    return k, q, h


def signals(q, h, rule):
    if rule == "B1":
        hi, lo = q["high"].shift(1).rolling(20).max(), q["low"].shift(1).rolling(20).min()
        vok = q["volume"] > 1.5 * q["volume"].shift(1).rolling(20).mean()
        up, dn = (q["close"] > hi) & vok, (q["close"] < lo) & vok
    else:
        hi, lo = q["high"].shift(1).rolling(96).max(), q["low"].shift(1).rolling(96).min()
        ema = h.ewm(span=50, adjust=False).mean()
        slope = (ema - ema.shift(4))
        slope.index = slope.index + pd.Timedelta(hours=1)  # hourly bar known at its close
        sl = slope.reindex(q.index + pd.Timedelta(minutes=15), method="ffill").to_numpy()
        up, dn = (q["close"] > hi) & (sl > 0), (q["close"] < lo) & (sl < 0)
    return pd.Series(np.where(up, 1.0, np.where(dn, -1.0, 0.0)), index=q.index)


def bracket(k5, t_entry, side):
    """Enter at the open of the 5m bar starting t_entry; TP/SL on 5m bars (SL first on ties); exit at 48h."""
    t5 = k5.index.to_numpy()
    a = int(np.searchsorted(t5, np.datetime64(t_entry)))
    if a >= len(t5):
        return None
    b = min(a + HOLD_MIN // 5, len(t5) - 1)
    o, hi, lo = k5["open"].to_numpy(), k5["high"].to_numpy(), k5["low"].to_numpy()
    e = o[a]
    tp, sl = e * (1 + side * TP), e * (1 - side * SL)
    hh, ll = hi[a:b], lo[a:b]
    hit_tp = (hh >= tp) if side > 0 else (ll <= tp)
    hit_sl = (ll <= sl) if side > 0 else (hh >= sl)
    i_tp = int(np.argmax(hit_tp)) if hit_tp.any() else 10 ** 9
    i_sl = int(np.argmax(hit_sl)) if hit_sl.any() else 10 ** 9
    if i_sl <= i_tp and i_sl < 10 ** 9:
        px = o[a + i_sl] if ((o[a + i_sl] <= sl) if side > 0 else (o[a + i_sl] >= sl)) else sl
        return side * (px / e - 1) - C_IN - C_SL, "SL", a + i_sl
    if i_tp < 10 ** 9:
        return side * (tp / e - 1) - C_IN - C_TP, "TP", a + i_tp
    return side * (o[b] / e - 1) - C_IN - C_SL, "TIME", b


def tclust(x):
    d = x.groupby(x["t"].dt.floor("D"))["net"].mean()
    return float(d.mean() / d.std() * math.sqrt(len(d))) if len(d) > 2 and d.std() > 0 else float("nan")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261019)
    D = {s: load(s) for s in ("BTC", "ETH", "SOL")}
    res = dict(schema_version="breakout15m_v1", plan="analysis/reports/breakout15m_20261019/PLAN_breakout15m.md", rules={})
    pv = {}
    for rule in ("B1", "B2"):
        trades = []
        for s, (k5, q, h) in D.items():
            sig = signals(q, h, rule)
            t5 = k5.index.to_numpy()
            busy = np.datetime64("1970-01-01")
            for t, sd in sig[sig != 0].items():
                te = t + pd.Timedelta(minutes=15)  # next 15m bar open
                if te < SEL0 or te > END or np.datetime64(te) < busy:
                    continue
                r = bracket(k5, te, sd)
                if r is None:
                    continue
                trades.append(dict(coin=s, t=te, side=sd, net=r[0], how=r[1]))
                busy = t5[r[2]] + np.timedelta64(5, "m")
        T = pd.DataFrame(trades)
        row = {}
        for per, a, b in (("selection", SEL0, SEL1), ("half1", SEL0, HALF), ("half2", HALF, SEL1), ("last11m", SEL1, END)):
            x = T[(T.t >= a) & (T.t < b)]
            row[per] = dict(n=len(x), bps=round(float(x.net.mean() * 1e4), 1), t=round(tclust(x), 2), win=round(float((x.how == "TP").mean()), 3),
                            sl=round(float((x.how == "SL").mean()), 3), time=round(float((x.how == "TIME").mean()), 3),
                            per_day=round(len(x) / max((b - a).days, 1), 2))
        sel = T[(T.t >= SEL0) & (T.t < SEL1)]
        samp = sel.sample(min(len(sel), 400), random_state=1)  # null on a fixed subsample for speed
        null = []
        for _ in range(300):
            vals = []
            for qrow in samp.itertuples():
                k5 = D[qrow.coin][0]
                m0 = qrow.t.to_period("M").start_time
                t_rand = m0 + pd.Timedelta(minutes=15 * int(rng.integers(0, int((qrow.t.to_period("M").end_time - m0).total_seconds() // 900))))
                r = bracket(k5, t_rand, qrow.side)
                if r is not None:
                    vals.append(r[0])
            null.append(np.mean(vals))
        p = float(np.mean(np.array(null) >= samp.net.mean()))
        row["null_bps"] = round(float(np.mean(null) * 1e4), 1)
        row["sample_bps"] = round(float(samp.net.mean() * 1e4), 1)
        row["p"] = round(p, 3)
        pv[rule] = p
        res["rules"][rule] = row
    order = sorted(pv, key=pv.get)
    run = 0.0
    for i, k_ in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pv[k_]))
        r = res["rules"][k_]
        r["holm_p"] = round(run, 3)
        s_ = r["selection"]
        r["accepted"] = bool(s_["bps"] > 0 and s_["t"] >= 2 and r["p"] <= 0.05 and run <= 0.10 and r["half1"]["bps"] > 0 and r["half2"]["bps"] > 0
                             and r["last11m"]["bps"] > 0)
    for k_, r in res["rules"].items():
        print(k_, json.dumps(r), flush=True)
    (out / "breakout15m.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
