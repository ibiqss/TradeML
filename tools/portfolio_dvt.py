"""Portfolio-level volatility targeting at 40% annual risk: P0 static, P1 portfolio DVT, P2 dynamic sleeve risk-parity + portfolio DVT.

Plan: analysis/reports/real_cost_20261018/PLAN_portfolio_dvt.md (commit 7e949bbc, written before results).
DVT multiplier = clip(own selection-period vol / trailing 60-day vol, 0.25, 2), then the whole series is scaled to TARGET.
Rebalancing cost of the scaling: |change in multiplier| x gross exposure x 5 bps (taker-level, conservative).
Usage: python tools/portfolio_dvt.py OUT_DIR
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
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import k2c4_core as core  # noqa: E402
import k2c4_reeval as kr  # noqa: E402

TARGET, REB = 0.40, 0.0005


def stats(x):
    eq = (1 + x).cumprod()
    yrs = len(x) / 365
    dd = float((eq / eq.cummax() - 1).min())
    cagr = float(eq.iloc[-1] ** (1 / yrs) - 1)
    mon = x.groupby(x.index.to_period("M")).apply(lambda r: (1 + r).prod() - 1)
    return dict(cagr_pct=round(cagr * 100, 1), max_dd_pct=round(dd * 100, 1), calmar=round(cagr / abs(dd), 2) if dd < 0 else None,
                worst_month_pct=round(float(mon.min() * 100), 1), worst_day_pct=round(float(x.min() * 100), 1),
                sharpe=round(float(x.mean() / x.std() * math.sqrt(365)), 2))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ce.MAKER, ce.FALLBACK, core.COST = 0.00018, 0.0005, 0.001
    lab = sr.Lab()
    days = lab.days
    S, G = {}, {}
    cp, cg, tp, tg = [], [], [], []
    for s in ca.REF:
        f = lab.fr[s]
        w = lab.w[s].fillna(0.0).where(f["z24"].reindex(days).abs() >= 0.75, 0.0)
        n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
        cp.append(s20.win(n, sr.START, sr.END))
        cg.append(w.abs() / 3)
        c = f["close"].reindex(days)
        vol = c.pct_change(fill_method=None).rolling(30, min_periods=20).std() * math.sqrt(365)
        tw = (f["tsmom"].reindex(days).clip(lower=0) * (0.20 / vol).clip(upper=2.0)).fillna(0.0)
        n, _, _ = ce.coin_book(f, tw, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
        tp.append(s20.win(n, sr.START, sr.END))
        tg.append(tw / 3)
    S["CROWD_F1"], G["CROWD_F1"] = pd.concat(cp, axis=1).fillna(0).sum(axis=1), pd.concat(cg, axis=1).fillna(0).sum(axis=1)
    S["TREND_LONG"], G["TREND_LONG"] = pd.concat(tp, axis=1).fillna(0).sum(axis=1), pd.concat(tg, axis=1).fillna(0).sum(axis=1)
    data = kr.load()
    items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
    tr = [t for t in core.execute(items, {"K2": 168, "C4": 72}, start=sr.START)[0] if t["status"] != "PENDING"]
    S["K2C4"] = kr.daily_mtm(tr, data)
    kg = pd.Series(0.0, index=days)
    for t in tr:
        a, b = t["entry_time"].floor("D"), data[t["symbol"]]["_index"][t["exit_j"]].floor("D")
        kg[(kg.index >= a) & (kg.index <= b)] += kr.F
    G["K2C4"] = kg
    idx = S["CROWD_F1"].index
    X = pd.DataFrame(S).reindex(idx).fillna(0.0)
    GX = pd.DataFrame(G).reindex(idx).fillna(0.0)
    sel = X.index < s20.SEL1
    w0 = {c: 1 / X.loc[sel, c].std() for c in X}
    tot = sum(w0.values())
    w0 = {c: v / tot for c, v in w0.items()}

    def finish(r, gross, mult):
        cost = mult.diff().abs().fillna(0.0) * gross * REB
        r = r * mult - cost
        k = TARGET / (r[sel].std() * math.sqrt(365))
        return r * k
    base = sum(X[c] * w0[c] for c in X)
    gross0 = sum(GX[c] * w0[c] for c in X)
    P = {"P0": finish(base, gross0, pd.Series(1.0, index=idx))}
    rv = base.rolling(60, min_periods=30).std().shift(1) * math.sqrt(365)
    ref1 = base[sel].std() * math.sqrt(365)  # the series' own normal risk (fix: TARGET here pinned the multiplier at the 2.0 cap)
    m1 = (ref1 / rv).clip(0.25, 2.0).fillna(1.0)
    P["P1"] = finish(base, gross0, m1)
    sv = X.rolling(60, min_periods=30).std().shift(1)
    wd = (1 / sv).div((1 / sv).sum(axis=1), axis=0)
    wd = wd.fillna(pd.Series(w0))
    dyn = (X * wd).sum(axis=1)
    gdyn = (GX * wd).sum(axis=1)
    rv2 = dyn.rolling(60, min_periods=30).std().shift(1) * math.sqrt(365)
    ref2 = dyn[sel].std() * math.sqrt(365)
    m2 = (ref2 / rv2).clip(0.25, 2.0).fillna(1.0)
    P["P2"] = finish(dyn, gdyn, m2)
    res = dict(schema_version="portfolio_dvt_v1", plan="analysis/reports/real_cost_20261018/PLAN_portfolio_dvt.md", target_vol=TARGET, rows={})
    for k, x in P.items():
        res["rows"][k] = dict(selection=stats(x[sel]), last11m=stats(x[~sel]), all=stats(x))
    res["mult_share_at_cap"] = dict(P1=round(float((m1 >= 2.0).mean()), 2), P2=round(float((m2 >= 2.0).mean()), 2), P1_median=round(float(m1.median()), 2), P2_median=round(float(m2.median()), 2))
    for k in ("P1", "P2"):
        a, b = res["rows"][k], res["rows"]["P0"]
        res["rows"][k]["accepted"] = bool(all(a[p]["max_dd_pct"] >= b[p]["max_dd_pct"] + 2 and a[p]["sharpe"] >= b[p]["sharpe"] - 0.05 for p in ("selection", "last11m")))
    for k, r in res["rows"].items():
        print(k, "| selection", r["selection"], "| last11m", r["last11m"], "| accepted", r.get("accepted"), flush=True)
    (out / "portfolio_dvt.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
