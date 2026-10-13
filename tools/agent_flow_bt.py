"""Agent flow 2026-10-13: run the 52 pre-registered flow configurations of
analysis/strategy_factory/ideas/agent_flow_20261013/PLAN.md on a 4h decision grid, select on 2022-03 -> 2025-10,
report the untouched test 2025-11-01 -> 2026-10-11 and the last 3 months. Exploration only, not evidence.

Usage: python tools/agent_flow_bt.py FRAMES_PICKLE OUT_JSON
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SYMS = ("BTC", "ETH", "SOL")
SEL = ("2022-03-01", "2025-11-01")
HALVES = {"sel_h1": ("2022-03-01", "2024-01-01"), "sel_h2": ("2024-01-01", "2025-11-01")}
TEST = ("2025-11-01", "2026-10-11 01:00")
LAST3 = ("2026-07-11", "2026-10-11 01:00")
WINDOWS = {"selection": SEL, **HALVES, "test_11m": TEST, "last_3m": LAST3}
COST = 0.001


def ts(x):
    return pd.Timestamp(x, tz="UTC")


def prepare(frames):
    out = {}
    for s in SYMS:
        f = frames[s]
        g = f.index[(f.index.hour % 4 == 0)]
        g = g[g >= ts("2022-01-01")]
        c = f["close"]
        cs = f["fund_hourly"].fillna(0).cumsum()
        d = f.loc[g].copy()
        nxt = g + pd.Timedelta(hours=4)
        d["ret"] = c.reindex(nxt).to_numpy() / c.reindex(g).to_numpy() - 1
        d["fund"] = cs.reindex(nxt).to_numpy() - cs.reindex(g).to_numpy()
        D = (d["scvd72_z"] - d["pcvd72_z"]).clip(-3, 3) / 2
        comps = pd.concat([D, d["cb_premium_z"].clip(-3, 3), d["lg50_72_z"].clip(-3, 3), np.sign(d["etf_5d"]),
                           np.sign(d["stable_30d"] - 0.005)], axis=1)
        d["S"] = comps.mean(axis=1).where(comps.notna().sum(axis=1) >= 3)
        out[s] = d
    return out


def side(long_c, short_c, mode):
    pos = np.where(long_c.fillna(False), 1.0, 0.0)
    if mode == "LS":
        pos = np.where(short_c.fillna(False), -1.0, pos)
    return pos


def rule(fam, p, d):
    with np.errstate(invalid="ignore"):
        if fam == "F1":
            N, k, mode = p
            D = d[f"scvd{N}_z"] - d[f"pcvd{N}_z"]
            return side(D >= k, D <= -k, mode)
        if fam == "F2":
            k, mode = p
            return side(d["cb_premium_z"] >= k, d["cb_premium_z"] <= -k, mode)
        if fam == "F3":
            W, mode = p
            e = d[f"etf_{W}"]
            return side(e > 0, e < 0, mode)
        if fam == "F4":
            N, k, mode = p
            lg, sm = d[f"lg50_{N}_z"], d[f"sm_{N}_z"]
            return side((lg >= k) & (sm <= 0), (lg <= -k) & (sm >= 0), mode)
        if fam == "F5":
            g, mode = p
            return side(d["stable_30d"] >= g, d["stable_30d"] < 0, mode)
        if fam == "F6":
            k, mode = p
            return side(d["S"] >= k, d["S"] <= -k, mode)
        if fam == "F7":
            k, mode = p
            t = d["tsmom"]
            dirn = np.sign(t).where(t.abs() >= 0.5, 0)
            ok = (dirn * d["S"]) >= k
            return side((dirn > 0) & ok, (dirn < 0) & ok, mode)
        if fam == "TSMOM":
            t = d["tsmom"]
            return side(t >= 0.5, t <= -0.5, "LS")
        if fam == "BH":
            return np.ones(len(d))
    raise KeyError(fam)


GRID = {
    "F1": list(itertools.product((24, 72), (0.5, 1.0, 1.5), ("LS", "LO"))),
    "F2": list(itertools.product((0.5, 1.0, 1.5), ("LS", "LO"))),
    "F3": list(itertools.product(("5d", "20d"), ("LS", "LO"))),
    "F4": list(itertools.product((24, 72), (0.5, 1.0, 1.5), ("LS", "LO"))),
    "F5": list(itertools.product((0.005, 0.01, 0.02), ("LS", "LO"))),
    "F6": list(itertools.product((0.25, 0.5, 0.75), ("LS", "LO"))),
    "F7": list(itertools.product((0.0, 0.25, 0.5), ("LS", "LO"))),
}


def simulate(fam, p, data, costs=True):
    legs, trades = {}, []
    data = {s: data[s][data[s]["ret"].notna()] for s in SYMS}
    for s in SYMS:
        d = data[s]
        pos = pd.Series(rule(fam, p, d), index=d.index).fillna(0.0)
        prev = pos.shift(1).fillna(0.0)
        cost = COST * (pos - prev).abs() if (costs and fam != "BH") else 0.0 * pos
        fund = 0.0 if fam == "BH" else pos * d["fund"]
        net = pos * d["ret"] - fund - cost
        legs[s] = net
        # trades: runs of constant non-zero position
        run_id = (pos != prev).cumsum()
        gross = (pos * d["ret"] - fund)
        for rid, idx in pos[pos != 0].groupby(run_id[pos != 0]).groups.items():
            r = gross.loc[idx]
            trades.append(dict(sym=s, side=int(pos.loc[idx[0]]), entry=idx[0], bars=len(idx),
                               pnl=float(np.prod(1 + r.to_numpy()) - 1 - 2 * COST)))
    port = pd.concat(legs, axis=1).fillna(0.0).mean(axis=1)
    pos_all = {s: pd.Series(rule(fam, p, data[s]), index=data[s].index).fillna(0.0) for s in SYMS}
    return port, pd.DataFrame(trades), legs, pos_all


def stats(port, trades, a, b, pos_all=None):
    r = port[(port.index >= ts(a)) & (port.index < ts(b))]
    if len(r) == 0:
        return {}
    eq = (1 + r).cumprod()
    daily = (1 + r).groupby(r.index.normalize()).prod() - 1
    sh = float(daily.mean() / daily.std() * np.sqrt(365)) if daily.std() > 0 else 0.0
    dd = float((eq / eq.cummax() - 1).min())
    yrs = (r.index[-1] - r.index[0]).days / 365.25
    tot = float(eq.iloc[-1] - 1)
    out = dict(total=round(tot, 4), cagr=round(float((1 + tot) ** (1 / max(yrs, 1e-9)) - 1), 4) if yrs > 0.3 else None,
               sharpe=round(sh, 2), maxdd=round(dd, 4))
    if trades is not None and len(trades):
        t = trades[(trades["entry"] >= ts(a)) & (trades["entry"] < ts(b))]
        out.update(trades=int(len(t)), win=round(float((t["pnl"] > 0).mean()), 3) if len(t) else None,
                   avg_trade=round(float(t["pnl"].mean()), 4) if len(t) else None,
                   n_long=int((t["side"] > 0).sum()), n_short=int((t["side"] < 0).sum()),
                   long_pnl_sum=round(float(t.loc[t.side > 0, "pnl"].sum()), 4),
                   short_pnl_sum=round(float(t.loc[t.side < 0, "pnl"].sum()), 4))
    if pos_all is not None:
        ex = pd.concat(pos_all, axis=1)
        ex = ex[(ex.index >= ts(a)) & (ex.index < ts(b))]
        out["exposure"] = round(float(ex.abs().mean().mean()), 3)
        out["net_long"] = round(float(ex.mean().mean()), 3)
    return out


def eligible(fam, st):
    s, h1, h2 = st["selection"], st["sel_h1"], st["sel_h2"]
    if fam == "F3":
        return s.get("trades", 0) >= 15 and h2["total"] > 0
    return s.get("trades", 0) >= 30 and h1["total"] > 0 and h2["total"] > 0


def main():
    frames = pd.read_pickle(sys.argv[1])
    out_path = Path(sys.argv[2])
    data = prepare(frames)
    rows = []
    for fam, grid in [("BH", [()]), ("TSMOM", [()])] + list(GRID.items()):
        for p in grid:
            port, trades, legs, pos_all = simulate(fam, p, data)
            st = {w: stats(port, trades if fam != "BH" else None, a, b, pos_all) for w, (a, b) in WINDOWS.items()}
            rows.append(dict(family=fam, params=list(p), stats=st,
                             eligible=(eligible(fam, st) if fam in GRID else None)))
    winners = {}
    for fam in GRID:
        cand = [r for r in rows if r["family"] == fam and r["eligible"]]
        if cand:
            best = max(cand, key=lambda r: (r["stats"]["selection"]["sharpe"], -r["stats"]["selection"]["trades"]))
            winners[fam] = best
    overall = max(winners.values(), key=lambda r: r["stats"]["selection"]["sharpe"]) if winners else None
    grid_rows = [r for r in rows if r["family"] in GRID]
    tt = np.array([r["stats"]["test_11m"]["total"] for r in grid_rows])
    summary = dict(test_median_all=float(np.median(tt)), test_share_positive=float((tt > 0).mean()), n_configs=len(grid_rows))

    # per-coin / last-3m detail for the overall winner and family winners
    detail = {}
    for fam, r in winners.items():
        port, trades, legs, pos_all = simulate(fam, tuple(r["params"]), data)
        per = {}
        for s in SYMS:
            leg = legs[s]
            per[s] = {w: round(float((1 + leg[(leg.index >= ts(a)) & (leg.index < ts(b))]).prod() - 1), 4)
                      for w, (a, b) in (("selection", SEL), ("test_11m", TEST), ("last_3m", LAST3))}
        r_m = port[(port.index >= ts(TEST[0]))]
        monthly = ((1 + r_m).groupby(r_m.index.strftime("%Y-%m")).prod() - 1).round(4).to_dict()
        yearly = ((1 + port).groupby(port.index.year).prod() - 1).round(4).to_dict()
        last = {s: float(pos_all[s].iloc[-1]) for s in SYMS}
        detail[fam] = dict(params=r["params"], per_coin_leg_return=per, test_monthly=monthly,
                           yearly={str(k): v for k, v in yearly.items()}, current_position=last,
                           last_decision=str(pos_all["BTC"].index[-1]))
    # current read: latest component values
    cur = {}
    for s in SYMS:
        d = data[s]
        row = frames[s].iloc[-1]
        cur[s] = dict(time=str(frames[s].index[-1]),
                      **{k: (None if pd.isna(row[k]) else round(float(row[k]), 3)) for k in
                         ("pcvd24_z", "pcvd72_z", "scvd24_z", "scvd72_z", "cb_premium_z", "etf_1d", "etf_5d", "etf_20d",
                          "stable_7d", "stable_30d", "tsmom", "ret_7d", "ret_28d", "funding_z", "oi_72h_z")},
                      lg50_72_z_last_valid=round(float(frames[s]["lg50_72_z"].dropna().iloc[-1]), 3),
                      lg50_72_z_time=str(frames[s]["lg50_72_z"].last_valid_index()),
                      S_last=round(float(d["S"].iloc[-1]), 3) if pd.notna(d["S"].iloc[-1]) else None,
                      positions={f"{fam}{tuple(p)}": float(rule(fam, p, d.iloc[-1:])[0]) for fam in GRID for p in GRID[fam]})
    res = dict(plan="analysis/strategy_factory/ideas/agent_flow_20261013/PLAN.md", windows=WINDOWS, summary=summary,
               winners={k: dict(params=v["params"], stats=v["stats"]) for k, v in winners.items()},
               overall=(dict(family=overall["family"], params=overall["params"], stats=overall["stats"]) if overall else None),
               detail=detail, current=cur, rows=rows)
    out_path.write_text(json.dumps(res, indent=1, default=str))
    # console table
    print(f"{'fam':6}{'params':22}{'el':3}{'selSh':>6}{'selTot':>8}{'h1':>7}{'h2':>7}{'nSel':>5}{'test':>8}{'tSh':>6}{'tDD':>7}{'nT':>4}{'win':>6}{'l3m':>7}")
    for r in rows:
        S, T, L = r["stats"]["selection"], r["stats"]["test_11m"], r["stats"]["last_3m"]
        print(f"{r['family']:6}{str(r['params']):22}{'*' if r['eligible'] else ' ':3}{S['sharpe']:6.2f}{S['total']:8.2%}"
              f"{r['stats']['sel_h1']['total']:7.1%}{r['stats']['sel_h2']['total']:7.1%}{S.get('trades', 0):5d}"
              f"{T['total']:8.2%}{T['sharpe']:6.2f}{T['maxdd']:7.1%}{T.get('trades', 0):4d}{(T.get('win') or 0):6.2f}{L['total']:7.1%}")
    print("winners", {k: v["params"] for k, v in winners.items()}, "overall", overall and (overall["family"], overall["params"]))
    print(summary)


if __name__ == "__main__":
    main()
