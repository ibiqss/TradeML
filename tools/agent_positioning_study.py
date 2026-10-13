"""Derivatives-positioning daily strategies P1-P5 + COMBO, selected on 2022-03..2025-10, tested on the last 11 months.

Plan: analysis/strategy_factory/ideas/agent_positioning_20261013/PLAN.md (written before outcomes). Exploration only.
Features come from tools/combo_context_study.build() (imported, unchanged).

Usage: python tools/agent_positioning_study.py OUT_DIR
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402

warnings.filterwarnings("ignore")
SYMBOLS = ("BTC", "ETH", "SOL")
START, SPLIT, END = pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2026-10-11 01:00", tz="UTC")
LAST3 = pd.Timestamp("2026-07-11", tz="UTC")
COST, W = 0.001, 1.0 / 3
GRIDS = {
    "P1_crowd_contrarian": dict(L=(24, 72), k=(0.5, 1.0, 1.5)),
    "P2_smart_minus_crowd": dict(L=(24, 72), k=(0.5, 1.0, 1.5)),
    "P3_trapped_crowd": dict(L=(24, 72), k=(0.5, 1.0, 1.5)),
    "P4_leverage_cost_contrarian": dict(L=(24, 72), k=(0.5, 1.0, 1.5)),
    "P5_oi_confirmed_trend": dict(m=(0.5, 1.0), k=(0.5, 1.0, 1.5)),
}


def mean_l(x, L):
    return x.rolling(L, min_periods=L // 2).mean()


def signal(name, f, p):
    """Side in {-1,0,1} per hourly known time (only evaluated at decision rows later)."""
    side = pd.Series(0.0, index=f.index)
    if name == "P1_crowd_contrarian":
        c = mean_l(f["global_ls_z"], p["L"])
        side[c > p["k"]], side[c < -p["k"]] = -1, 1
    elif name == "P2_smart_minus_crowd":
        d = mean_l(f["toptrader_z"] - f["global_ls_z"], p["L"])
        side[d > p["k"]], side[d < -p["k"]] = 1, -1
    elif name == "P3_trapped_crowd":
        c = mean_l(f["global_ls_z"], p["L"])
        side[(c < -p["k"]) & (f["ret_7d"] > 0)] = 1
        side[(c > p["k"]) & (f["ret_7d"] < 0)] = -1
    elif name == "P4_leverage_cost_contrarian":
        lev = mean_l((f["funding_z"] + f["premium_z"]) / 2, p["L"])
        build = f["oi_72h"] > 0
        side[(lev > p["k"]) & build], side[(lev < -p["k"]) & build] = -1, 1
    elif name == "P5_oi_confirmed_trend":
        build = f["oi_72h"] > 0
        side[(f["tsmom"] >= p["m"]) & build & (f["funding_z"] < p["k"])] = 1
        side[(f["tsmom"] <= -p["m"]) & build & (f["funding_z"] > -p["k"])] = -1
    return side


def to_weights(side, idx):
    """Daily decision at the 00:00 known time; held 24h. Before START: flat."""
    dec = side.where(idx.hour == 0)
    w = dec.ffill().fillna(0.0)
    w[idx < START] = 0.0
    return w


def run_weights(frames, weights):
    """weights: {sym: hourly target side (-1..1) at known time t}; returns portfolio hourly return, per-coin pnl, trades."""
    port = None
    coin_pnl, trades = {}, []
    for s in SYMBOLS:
        f = frames[s]
        side = weights[s]
        w = side * W
        r_next = (f["close"].shift(-1) / f["close"] - 1).fillna(0.0)
        fund_next = f["fund_hourly"].shift(-1).fillna(0.0)
        pnl = (w * (r_next - fund_next)).shift(1).fillna(0.0)  # realised at t+1
        cost = COST * w.diff().abs().fillna(w.abs())
        net = pnl - cost
        coin_pnl[s] = net
        port = net if port is None else port + net
        # trades: contiguous same-sign runs
        sgn = np.sign(side.to_numpy())
        unit = (np.sign(side) * (r_next - fund_next)).to_numpy()
        i, n = 0, len(sgn)
        while i < n:
            if sgn[i] == 0:
                i += 1
                continue
            j = i
            while j + 1 < n and sgn[j + 1] == sgn[i]:
                j += 1
            trades.append(dict(symbol=s, side=int(sgn[i]), entry_time=f.index[i], exit_time=f.index[min(j + 1, n - 1)],
                               ret=float(unit[i:j + 1].sum() - 2 * COST * (abs(side.iloc[i]))), open=bool(j == n - 1)))
            i = j + 1
    return port, coin_pnl, trades


def daily(r):
    return (1 + r).groupby(r.index.floor("D")).prod() - 1


def sharpe(x):
    return float(x.mean() / x.std(ddof=1) * math.sqrt(365)) if len(x) > 2 and x.std() > 0 else 0.0


def summary(r, trades, lo, hi, side=None):
    x = r[(r.index >= lo) & (r.index < hi)]
    eq = (1 + x).cumprod()
    d = daily(x)
    tr = [t for t in trades if lo <= t["entry_time"] < hi and (side is None or t["side"] == side)]
    wins = [t["ret"] for t in tr if t["ret"] > 0]
    losses = [t["ret"] for t in tr if t["ret"] <= 0]
    expo = None
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 1) if len(eq) else 0.0, sharpe=round(sharpe(d), 2),
                max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1) if len(eq) else 0.0,
                trades=len(tr), win_rate=round(len(wins) / len(tr), 2) if tr else None,
                avg_trade_pct=round(float(np.mean([t["ret"] for t in tr]) * 100), 2) if tr else None,
                avg_win_pct=round(float(np.mean(wins) * 100), 1) if wins else None,
                avg_loss_pct=round(float(np.mean(losses) * 100), 1) if losses else None)


def side_split(frames, weights, lo, hi):
    out = {}
    for lab, keep in (("long_only", 1), ("short_only", -1)):
        ww = {s: weights[s].where(np.sign(weights[s]) == keep, 0.0) for s in SYMBOLS}
        r, _, tr = run_weights(frames, ww)
        out[lab] = summary(r, tr, lo, hi)
    return out


def exposure(weights, lo, hi):
    return {s: dict(long_share=round(float((weights[s][(weights[s].index >= lo) & (weights[s].index < hi)] > 0).mean()), 2),
                    short_share=round(float((weights[s][(weights[s].index >= lo) & (weights[s].index < hi)] < 0).mean()), 2)) for s in SYMBOLS}


def account_toptrader_z(s, grid):
    m = cc.read(cc.SNAP / f"futures_context/{s}USDT_metrics_5m.parquet", ["count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio", "count_long_short_ratio"],
                time_col="create_time", shift=pd.Timedelta(minutes=5))
    acc = cc.known(m["count_toptrader_long_short_ratio"].dropna(), grid)
    pos = cc.known(m["sum_toptrader_long_short_ratio"].dropna(), grid)
    glob = cc.known(m["count_long_short_ratio"].dropna(), grid)
    return acc, cc.z(acc), pos, glob


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, grid = cc.build()
    for s in SYMBOLS:
        frames[s] = frames[s][frames[s].index < END]
    idx = frames["BTC"].index
    bh = sum(W * (frames[s]["close"].shift(-1) / frames[s]["close"] - 1).shift(1).fillna(0.0) for s in SYMBOLS)

    res = dict(schema_version="agent_positioning_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
               plan="analysis/strategy_factory/ideas/agent_positioning_20261013/PLAN.md", hypotheses={})
    chosen_w = {}
    for name, g in GRIDS.items():
        keys = list(g)
        pts = {}
        for ix in itertools.product(*(range(len(g[k])) for k in keys)):
            p = {k: g[k][i] for k, i in zip(keys, ix)}
            weights = {s: to_weights(signal(name, frames[s], p), idx) for s in SYMBOLS}
            r, cp, tr = run_weights(frames, weights)
            tr_sel = summary(r, tr, START, SPLIT)
            pts[ix] = dict(params=p, r=r, cp=cp, tr=tr, w=weights, sel_sharpe=sharpe(daily(r[(r.index >= START) & (r.index < SPLIT)])), sel_trades=tr_sel["trades"])

        def plateau(ix):
            vals = [pts[ix]["sel_sharpe"]]
            for k in range(len(keys)):
                for st in (-1, 1):
                    nb = list(ix)
                    nb[k] += st
                    if 0 <= nb[k] < len(g[keys[k]]):
                        vals.append(pts[tuple(nb)]["sel_sharpe"])
            return float(np.median(vals))
        order = sorted(pts, key=plateau, reverse=True)
        eligible = [ix for ix in order if pts[ix]["sel_trades"] >= 30]
        ch = eligible[0] if eligible else order[0]
        c = pts[ch]
        chosen_w[name] = c["w"]
        tests = [summary(p["r"], p["tr"], SPLIT, END)["total_pct"] for p in pts.values()]
        last = {s: int(c["w"][s].iloc[-1]) for s in SYMBOLS}
        res["hypotheses"][name] = dict(
            chosen=c["params"], plateau_sel_sharpe=round(plateau(ch), 2), sel_sharpe=round(c["sel_sharpe"], 2),
            selection=summary(c["r"], c["tr"], START, SPLIT), test_last11=summary(c["r"], c["tr"], SPLIT, END),
            last3m=summary(c["r"], c["tr"], LAST3, END),
            test_side_split=side_split(frames, c["w"], SPLIT, END), test_exposure=exposure(c["w"], SPLIT, END),
            test_per_coin_pct={s: round(float(((1 + c["cp"][s][(idx >= SPLIT) & (idx < END)]).prod() - 1) * 100), 1) for s in SYMBOLS},
            by_year={str(y): round(float(((1 + gg).prod() - 1) * 100), 1) for y, gg in c["r"][c["r"].index >= START].groupby(c["r"][c["r"].index >= START].index.year)},
            position_at_data_end=last,
            grid_test_last11=dict(median_pct=round(float(np.median(tests)), 1), positive_share=round(float(np.mean(np.array(tests) > 0)), 2),
                                  min_pct=round(float(min(tests)), 1), max_pct=round(float(max(tests)), 1)),
            grid=[dict(p["params"], sel_sharpe=round(p["sel_sharpe"], 2), plateau=round(plateau(ix), 2), sel_trades=p["sel_trades"],
                       **{f"test_{k}": v for k, v in summary(p["r"], p["tr"], SPLIT, END).items() if k in ("total_pct", "sharpe", "max_dd_pct", "trades")},
                       last3m_pct=summary(p["r"], p["tr"], LAST3, END)["total_pct"]) for ix, p in pts.items()])
    best = max(res["hypotheses"], key=lambda n: res["hypotheses"][n]["plateau_sel_sharpe"])
    members = [n for n, h in res["hypotheses"].items() if h["sel_sharpe"] > 0]
    res["best_by_selection"] = best
    if members:
        cw = {s: sum(chosen_w[n][s] for n in members) / len(members) for s in SYMBOLS}
        r, cp, tr = run_weights(frames, cw)
        res["COMBO"] = dict(members=members, selection=summary(r, tr, START, SPLIT), test_last11=summary(r, tr, SPLIT, END),
                            last3m=summary(r, tr, LAST3, END), by_year={str(y): round(float(((1 + gg).prod() - 1) * 100), 1) for y, gg in r[r.index >= START].groupby(r[r.index >= START].index.year)},
                            position_at_data_end={s: round(float(cw[s].iloc[-1]), 2) for s in SYMBOLS})
    res["buy_hold"] = {lab: summary(bh, [], lo, hi) for lab, lo, hi in (("selection", START, SPLIT), ("test_last11", SPLIT, END), ("last3m", LAST3, END))}

    now = {}
    for s in SYMBOLS:
        f = frames[s]
        acc, acc_z, pos, glob = account_toptrader_z(s, grid)
        t = f.index[-1]
        row = f.iloc[-1]
        pick = lambda x: None if not np.isfinite(x) else round(float(x), 3)  # noqa: E731
        now[s] = dict(time=str(t), close=pick(row["close"]),
                      global_account_ls=pick(glob.reindex(f.index).iloc[-1]), global_ls_z=pick(row["global_ls_z"]), global_ls_z_72h=pick(f["global_ls_z"].iloc[-72:].mean()),
                      toptrader_position_ls=pick(pos.reindex(f.index).iloc[-1]), toptrader_z=pick(row["toptrader_z"]), toptrader_chg24=pick(row["toptrader_chg24"]),
                      toptrader_account_ls=pick(acc.reindex(f.index).iloc[-1]), toptrader_account_z=pick(acc_z.reindex(f.index).iloc[-1]),
                      smart_minus_crowd_72h=pick((f["toptrader_z"] - f["global_ls_z"]).iloc[-72:].mean()),
                      funding_last_bps=pick(row["funding_last"] * 1e4), funding_7d_bps=pick(row["funding_7d"] * 1e4), funding_z=pick(row["funding_z"]),
                      premium_z=pick(row["premium_z"]), basis_z=pick(row["basis_z"]),
                      oi_24h_pct=pick(row["oi_24h"] * 100), oi_72h_pct=pick(row["oi_72h"] * 100), oi_72h_z=pick(row["oi_72h_z"]),
                      bybit_oi_24h_pct=pick(row["bybit_oi_24h"] * 100), bybit_minus_binance_funding_bps=pick(row["bybit_minus_binance_funding"] * 1e4),
                      taker_ls_24h=pick(row["taker_ls_24h"]), ret_7d_pct=pick(row["ret_7d"] * 100), tsmom=pick(row["tsmom"]),
                      live_signal_chosen={n: int(signal(n, f, res["hypotheses"][n]["chosen"]).iloc[-1]) for n in GRIDS})
    res["now"] = now
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    brief = {k: v for k, v in res.items() if k not in ("hypotheses",)}
    brief["hypotheses"] = {n: {k: v for k, v in h.items() if k != "grid"} for n, h in res["hypotheses"].items()}
    print(json.dumps(brief, indent=1, default=str))


if __name__ == "__main__":
    main()
