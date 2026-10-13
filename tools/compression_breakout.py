"""Compression breakout + trend ride (daily), selected on 2022-03 .. 2025-11, tested on the last 11 months.

Plan: analysis/strategy_factory/ideas/compression_breakout_20261013/PLAN.md (commit 60a3deae). Exploration only.

Usage: python tools/compression_breakout.py OUT_DIR
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data/snapshots/refresh_20261011"
SYMBOLS = ("BTC", "ETH", "SOL")
START, SPLIT, END = pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC")
COST, RISK, CAP = 0.001, 0.01, 2.0
GRID = dict(N=(10, 20, 30), comp=(False, True), m=(2.0, 3.0, 4.0), conf=(False, True))


def load():
    out = {}
    for s in SYMBOLS:
        h = pd.read_parquet(SNAP / f"historical/{s}USDT_1h.parquet", columns=["timestamp", "open", "high", "low", "close"])
        h.index = pd.to_datetime(h["timestamp"], utc=True)
        h = h[h.index >= pd.Timestamp("2021-06-01", tz="UTC")]
        d = h.resample("1D").agg(dict(open="first", high="max", low="min", close="last")).dropna()
        d = d[d.index < END]
        f = pd.read_parquet(SNAP / f"futures_context/{s}USDT_funding.parquet")
        f.index = pd.to_datetime(f["timestamp"], utc=True)
        d["funding"] = f["funding_rate"].astype(float).groupby(f.index.floor("D")).sum().reindex(d.index).fillna(0.0)
        oi = pd.read_parquet(SNAP / f"futures_context/{s}USDT_open_interest_1h.parquet", columns=["timestamp", "sum_open_interest"])
        oi.index = pd.to_datetime(oi["timestamp"], utc=True)
        d["oi"] = oi["sum_open_interest"].astype(float).resample("1D").last().reindex(d.index)
        r = d["close"].pct_change()
        d["vol14"] = r.rolling(14).std()
        d["comp_ratio"] = d["vol14"] / d["vol14"].rolling(180, min_periods=90).median()
        prev = d["close"].shift(1)
        tr = pd.concat([d["high"] - d["low"], (d["high"] - prev).abs(), (d["low"] - prev).abs()], axis=1).max(axis=1)
        d["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        d["oi3"] = d["oi"] / d["oi"].shift(3) - 1
        for n in GRID["N"]:
            d[f"rh{n}"], d[f"rl{n}"] = d["high"].rolling(n).max().shift(1), d["low"].rolling(n).min().shift(1)
        out[s] = d[d.index >= pd.Timestamp("2022-01-01", tz="UTC")]
    return out


def simulate(data, N, comp, m, conf):
    days = data["BTC"].index
    eq, state, rets, trades = 1.0, {s: None for s in SYMBOLS}, [], []
    for i, t in enumerate(days):
        pnl, cost = 0.0, 0.0
        for s in SYMBOLS:
            d = data[s]
            if t not in d.index:
                continue
            row = d.loc[t]
            prev_close = d["close"].shift(1).get(t)
            st = state[s]
            if st is not None:
                side, qty = st["side"], st["qty"]
                hit = (side > 0 and row["low"] <= st["stop"]) or (side < 0 and row["high"] >= st["stop"])
                if hit:
                    px = min(row["open"], st["stop"]) if side > 0 else max(row["open"], st["stop"])
                    pnl += side * qty * (px - prev_close) - side * qty * prev_close * row["funding"]
                    cost += COST * qty * px
                    trades.append(dict(symbol=s, side=side, entry_time=st["t"], exit_time=t, ret=side * (px / st["entry"] - 1) - 2 * COST, risk=st["risk"]))
                    state[s] = None
                    continue
                pnl += side * qty * (row["close"] - prev_close) - side * qty * prev_close * row["funding"]
                st["best"] = max(st["best"], row["close"]) if side > 0 else min(st["best"], row["close"])
                trail = st["best"] - side * m * row["atr"]
                st["stop"] = max(st["stop"], trail) if side > 0 else min(st["stop"], trail)
                continue
            if t < START or not np.isfinite(row[f"rh{N}"]) or not np.isfinite(row["atr"]):
                continue
            if comp and not (row["comp_ratio"] <= .85):
                continue
            if conf and not (row["oi3"] > 0):
                continue
            side = 1 if row["close"] > row[f"rh{N}"] else -1 if row["close"] < row[f"rl{N}"] else 0
            if side == 0:
                continue
            stop = (row[f"rh{N}"] + row[f"rl{N}"]) / 2
            dist = abs(row["close"] - stop)
            if dist <= 0:
                continue
            qty = min(RISK * eq / dist, CAP * eq / row["close"])
            cost += COST * qty * row["close"]
            state[s] = dict(side=side, qty=qty, entry=row["close"], stop=stop, best=row["close"], t=t, risk=dist / row["close"])
        rets.append((pnl - cost) / eq)
        eq += pnl - cost
    open_pos = {s: (None if st is None else dict(side=st["side"], entry=round(float(st["entry"]), 2), stop=round(float(st["stop"]), 2), since=str(st["t"].date())))
                for s, st in state.items()}
    return pd.Series(rets, index=days), trades, open_pos


def sharpe(x):
    return float(x.mean() / x.std(ddof=1) * math.sqrt(365)) if len(x) > 2 and x.std() > 0 else 0.0


def summary(r, trades, lo, hi):
    x = r[(r.index >= lo) & (r.index < hi)]
    eq = (1 + x).cumprod()
    tr = [t for t in trades if lo <= t["entry_time"] < hi]
    wins = [t["ret"] for t in tr if t["ret"] > 0]
    losses = [t["ret"] for t in tr if t["ret"] <= 0]
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), sharpe=round(sharpe(x), 2), max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1),
                trades=len(tr), win_rate=round(len(wins) / len(tr), 2) if tr else None,
                avg_win_pct=round(float(np.mean(wins) * 100), 1) if wins else None, avg_loss_pct=round(float(np.mean(losses) * 100), 1) if losses else None)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    data = load()
    keys = list(GRID)
    pts = {}
    for idx in itertools.product(*(range(len(GRID[k])) for k in keys)):
        p = {k: GRID[k][i] for k, i in zip(keys, idx)}
        r, trades, open_pos = simulate(data, **p)
        pts[idx] = dict(params=p, train_sharpe=sharpe(r[(r.index >= START) & (r.index < SPLIT)]), r=r, trades=trades, open=open_pos)
    def plateau(idx):
        vals = [pts[idx]["train_sharpe"]]
        for k in range(len(keys)):
            for step in (-1, 1):
                nb = list(idx)
                nb[k] += step
                if 0 <= nb[k] < len(GRID[keys[k]]):
                    vals.append(pts[tuple(nb)]["train_sharpe"])
        return float(np.median(vals))
    chosen = max(pts, key=plateau)
    c = pts[chosen]
    tests = [summary(p["r"], p["trades"], SPLIT, END)["total_pct"] for p in pts.values()]
    btc_eth_sol = pd.concat([data[s]["close"].pct_change() for s in SYMBOLS], axis=1).mean(axis=1).fillna(0)
    lib = pd.read_parquet(ROOT / "analysis/strategy_factory/ideas/strategy_rotation_20261013/library.parquet")
    lib.index = pd.DatetimeIndex(lib.index)
    tl = lib["ARCH_TREND_LONG"]
    res = dict(schema_version="compression_breakout_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE", plan_commit="60a3deae",
               chosen=dict(params=c["params"], plateau_train_sharpe=round(plateau(chosen), 2), train_sharpe=round(c["train_sharpe"], 2)),
               train=summary(c["r"], c["trades"], START, SPLIT), test_last11=summary(c["r"], c["trades"], SPLIT, END),
               last3m=summary(c["r"], c["trades"], pd.Timestamp("2026-07-11", tz="UTC"), END),
               by_year={str(y): round(float(((1 + g).prod() - 1) * 100), 1) for y, g in c["r"][c["r"].index >= START].groupby(c["r"][c["r"].index >= START].index.year)},
               grid_test_last11=dict(median_pct=round(float(np.median(tests)), 1), positive_share=round(float(np.mean(np.array(tests) > 0)), 2),
                                     min_pct=round(float(min(tests)), 1), max_pct=round(float(max(tests)), 1)),
               benchmarks_last11=dict(buy_hold_pct=round(float(((1 + btc_eth_sol[(btc_eth_sol.index >= SPLIT) & (btc_eth_sol.index < END)]).prod() - 1) * 100), 1),
                                      trend_long_pct=round(float(((1 + tl[(tl.index >= SPLIT) & (tl.index < END)]).prod() - 1) * 100), 1)),
               open_positions_at_data_end=c["open"],
               levels_now={s: dict(date=str(data[s].index[-1].date()), close=round(float(data[s]["close"].iloc[-1]), 2),
                                   range_high=round(float(data[s]["high"].iloc[-c["params"]["N"]:].max()), 2),
                                   range_low=round(float(data[s]["low"].iloc[-c["params"]["N"]:].min()), 2),
                                   compression_ratio=round(float(data[s]["comp_ratio"].iloc[-1]), 2),
                                   oi_3d_pct=round(float(data[s]["oi3"].iloc[-1] * 100), 1)) for s in SYMBOLS},
               grid=[dict(p["params"], train_sharpe=round(p["train_sharpe"], 2), **{f"test_{k}": v for k, v in summary(p["r"], p["trades"], SPLIT, END).items()})
                     for p in pts.values()])
    out.mkdir(parents=True, exist_ok=True)
    (out / "compression_breakout.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "grid"}, indent=1, default=str))


if __name__ == "__main__":
    main()
