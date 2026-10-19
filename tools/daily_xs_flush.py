"""Daily cross-sectional basket: LONG flushed coins (OI cleaned, price down, crowd lighter than usual), SHORT swollen ones. XS1 (3 factors), XS2 (OI + crowd).

Plan: analysis/reports/weekly_xs_20261018/PLAN_daily_xs_flush.md (commit 5c8c7ed6, written before results).
Usage: python tools/daily_xs_flush.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import weekly_xs as wx  # noqa: E402

SEL0, HALF, SEL1, END = (pd.Timestamp(x, tz="UTC") for x in ("2022-03-01", "2024-01-01", "2025-11-01", "2026-10-14"))
COST = 0.0007


def ratio(s):
    p = (wx.MAJ / f"futures_context/{s}USDT_metrics_5m.parquet") if s in ("BTC", "ETH", "SOL") else (wx.ALT / f"{s}USDT_metrics_5m.parquet")
    m = pd.read_parquet(p, columns=["create_time", "count_long_short_ratio"])
    x = pd.Series(m["count_long_short_ratio"].astype(float).to_numpy(), index=wx.utc(m["create_time"]) + pd.Timedelta(minutes=5))
    return x[x > 0].sort_index()[lambda v: ~v.index.duplicated()]


def asof_series(s, grid, max_age):
    i = s.index.searchsorted(grid, side="right") - 1
    ok = i >= 0
    v = np.full(len(grid), np.nan)
    v[ok] = s.to_numpy()[i[ok]]
    age = np.full(len(grid), np.inf)
    age[ok] = (grid[ok] - s.index[i[ok]]).total_seconds()
    v[age > max_age.total_seconds()] = np.nan
    return pd.Series(v, index=grid)


def build():
    grid = pd.date_range(SEL0 - pd.Timedelta(days=120), END + pd.Timedelta(days=1), freq="D", tz="UTC")
    C, OI, LS, F = {}, {}, {}, {}
    for s in wx.COINS:
        close, oi, fund = wx.load(s)
        C[s] = asof_series(close, grid, 2 * wx.H)
        OI[s] = asof_series(oi, grid, 2 * wx.H)
        LS[s] = asof_series(ratio(s), grid, 2 * wx.H)
        cf = fund.cumsum()
        F[s] = asof_series(cf, grid, pd.Timedelta(days=3650))
    C, OI, LS, F = (pd.DataFrame(d) for d in (C, OI, LS, F))
    ret = C.shift(-1) / C - 1                       # held from t to t+1d
    fund_next = F.shift(-1) - F                    # funding settled in (t, t+1d]
    net_long = ret - fund_next                     # long position return incl. funding
    hist_ok = C.notna() & C.shift(60).notna()
    oi_clean = -np.log(OI / OI.shift(3))
    price_drop = -(C / C.shift(3) - 1)
    lz = np.log(LS)
    crowd_light = -(lz - lz.rolling(90, min_periods=30).mean()) / lz.rolling(90, min_periods=30).std()
    return grid, net_long, hist_ok, oi_clean, price_drop, crowd_light


def book(score, net_long, ok):
    S = score.where(ok & net_long.notna())
    rk = S.rank(axis=1, pct=True)
    n = S.notna().sum(axis=1)
    k = (n // 3).replace(0, np.nan)
    ordinal = S.rank(axis=1, method="first")
    top = ordinal.gt(n - k, axis=0)
    bot = ordinal.le(k, axis=0)
    W = (top.astype(float).mul(0.5 / k, axis=0) - bot.astype(float).mul(0.5 / k, axis=0)).fillna(0.0)
    W[n < 6] = 0.0
    pnl = (W * net_long.fillna(0.0)).sum(axis=1) - W.diff().abs().sum(axis=1) * COST
    return pnl, rk


def sh(x):
    return float(x.mean() / x.std() * math.sqrt(365)) if len(x) > 30 and x.std() > 0 else float("nan")


def periods(x):
    o = {}
    for name, a, b in (("selection", SEL0, SEL1), ("half1", SEL0, HALF), ("half2", HALF, SEL1), ("last11m", SEL1, END)):
        r = x[(x.index >= a) & (x.index < b)]
        eq = (1 + r).cumprod()
        o[name] = dict(days=len(r), sharpe=round(sh(r), 2), total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1))
    return o


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    grid, net_long, ok, oc, pdp, cl = build()
    cs = lambda d: d.where(ok).rank(axis=1, pct=True)
    scores = {"XS1": (cs(oc) + cs(pdp) + cs(cl)) / 3, "XS2": (cs(oc) + cs(cl)) / 2}
    rng = np.random.default_rng(20261019)
    res = dict(schema_version="daily_xs_flush_v1", plan="analysis/reports/weekly_xs_20261018/PLAN_daily_xs_flush.md", rules={})
    pv, pnls = {}, {}
    sel_mask = lambda x: (x.index >= SEL0) & (x.index < SEL1)
    for name, sc in scores.items():
        pnl, _ = book(sc, net_long, ok)
        pnls[name] = pnl
        obs = sh(pnl[sel_mask(pnl)])
        null = []
        vals = sc.to_numpy()
        for _ in range(500):
            perm = vals.copy()
            for i in range(perm.shape[0]):
                m = ~np.isnan(perm[i])
                perm[i, m] = rng.permutation(perm[i, m])
            pn, _ = book(pd.DataFrame(perm, index=sc.index, columns=sc.columns), net_long, ok)
            null.append(sh(pn[sel_mask(pn)]))
        p = float(np.mean(np.array(null) >= obs))
        pv[name] = p
        res["rules"][name] = dict(**periods(pnl), perm_p=round(p, 3), null_median=round(float(np.nanmedian(null)), 2),
                                  yearly={str(y): round(sh(pnl[pnl.index.year == y]), 2) for y in range(2022, 2027)})
    order = sorted(pv, key=pv.get)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pv[k]))
        r = res["rules"][k]
        r["holm_p"] = round(run, 3)
        r["accepted"] = bool(r["selection"]["sharpe"] >= 0.7 and r["half1"]["sharpe"] > 0 and r["half2"]["sharpe"] > 0 and r["last11m"]["sharpe"] > 0
                             and r["perm_p"] <= 0.05 and run <= 0.10)
    # portfolio contribution (report only)
    import crowd_context_all as ca
    import crowd_economics as ce
    import crowd_stack_robust as sr
    import k2c4_core as core
    import k2c4_reeval as kr
    ce.MAKER, ce.FALLBACK, core.COST = 0.00018, 0.0005, 0.001
    lab = sr.Lab()
    days = lab.days
    cp, tp = [], []
    for s in ca.REF:
        f = lab.fr[s]
        w = lab.w[s].fillna(0.0).where(f["z24"].reindex(days).abs() >= 0.75, 0.0)
        cp.append(ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))[0])
        c = f["close"].reindex(days)
        vol = c.pct_change(fill_method=None).rolling(30, min_periods=20).std() * math.sqrt(365)
        tw = (f["tsmom"].reindex(days).clip(lower=0) * (0.20 / vol).clip(upper=2.0)).fillna(0.0)
        tp.append(ce.coin_book(f, tw, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))[0])
    data = kr.load()
    items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
    tr, _ = core.execute(items, {"K2": 168, "C4": 72}, start=sr.START)
    X = pd.DataFrame(dict(CROWD_F1=pd.concat(cp, axis=1).fillna(0).sum(axis=1), TREND_LONG=pd.concat(tp, axis=1).fillna(0).sum(axis=1),
                          K2C4=kr.daily_mtm([t for t in tr if t["status"] != "PENDING"], data)))
    X = X[(X.index >= SEL0) & (X.index < END)].fillna(0.0)
    sel = X.index < SEL1

    def trio(extra=None):
        Y = X.copy()
        if extra is not None:
            Y["XS"] = extra.reindex(Y.index).fillna(0.0)
        w = {c: 1 / Y.loc[sel, c].std() for c in Y}
        tot = sum(w.values())
        return sum(Y[c] * w[c] / tot for c in Y)
    b = trio()
    res["trio_base"] = dict(selection=round(sh(b[sel]), 2), last11m=round(sh(b[~sel]), 2))
    for name, pnl in pnls.items():
        p3 = trio(pnl)
        p3 = p3 * (b[sel].std() / p3[sel].std())
        res["rules"][name]["corr_crowd"] = round(float(pnl.reindex(X.index).corr(X["CROWD_F1"])), 2)
        res["rules"][name]["corr_k2c4"] = round(float(pnl.reindex(X.index).corr(X["K2C4"])), 2)
        res["rules"][name]["corr_trend"] = round(float(pnl.reindex(X.index).corr(X["TREND_LONG"])), 2)
        res["rules"][name]["trio_plus"] = dict(selection=round(sh(p3[sel]), 2), last11m=round(sh(p3[~sel]), 2))
    print("trio base", res["trio_base"], flush=True)
    for k, r in res["rules"].items():
        print(k, json.dumps(r), flush=True)
    (out / "daily_xs_flush.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
