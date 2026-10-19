"""CROWD-independent liquidation sleeves: X1 = C1 only when CROWD-F1 holds no position in that coin that day; X2 = C3 (funding fuel).

Plan: analysis/reports/liquidations_20261018/PLAN_liquidation_sleeves.md, amendment 2 (commit 258ac518, written before these results).
Usage: python tools/liquidation_indep.py OUT_DIR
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
import crowd_stack_robust as sr  # noqa: E402
import k2c4_core as core  # noqa: E402
import k2c4_reeval as kr  # noqa: E402
import liquidations_edge as le  # noqa: E402
from liquidation_sleeves import HOLD, sh  # noqa: E402


def mtm(side, k, fund):
    o = k["open"].to_numpy()
    ret_next = np.concatenate([o[1:] / o[:-1] - 1, [np.nan]])
    idx = k.index
    pos, cost, busy, n = np.zeros(len(o)), np.zeros(len(o)), -1, 0
    for i in np.flatnonzero(side != 0):
        if idx[i] < le.D0 or idx[i] > le.END - pd.Timedelta(hours=HOLD + 2) or i < busy:
            continue
        e, x = i + 1, i + 1 + HOLD
        if x >= len(o):
            continue
        pos[e:x] = side[i] / 3
        cost[e] += le.COST / 3
        cost[x - 1] += le.COST / 3
        busy, n = x, n + 1
    pnl = pd.Series(np.nan_to_num(pos * ret_next) - pos * fund.to_numpy() - cost, index=idx)
    return pnl.groupby(pnl.index.floor("D")).sum(), n


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ce.MAKER, ce.FALLBACK, core.COST = 0.00018, 0.0005, 0.001
    lab = sr.Lab()
    days = lab.days
    parts = {k: [] for k in ("CROWD_F1", "TREND_LONG", "X1", "X2")}
    ntr = {"X1": 0, "X2": 0}
    for s in ca.REF:
        f = lab.fr[s]
        w = lab.w[s].fillna(0.0).where(f["z24"].reindex(days).abs() >= 0.75, 0.0)
        n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
        parts["CROWD_F1"].append(n)
        c = f["close"].reindex(days)
        vol = c.pct_change(fill_method=None).rolling(30, min_periods=20).std() * math.sqrt(365)
        tw = (f["tsmom"].reindex(days).clip(lower=0) * (0.20 / vol).clip(upper=2.0)).fillna(0.0)
        n, _, _ = ce.coin_book(f, tw, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
        parts["TREND_LONG"].append(n)
        L = le.hourly_liq(s)
        k, fund = le.bars(s)
        lq = L.reindex(k.index)
        r = k["close"] / k["open"] - 1
        sig = r.shift(1).rolling(720, min_periods=240).std()
        hl = lq["LL"] > lq["LL"].shift(1).rolling(720, min_periods=240).quantile(0.99)
        hs = lq["LS"] > lq["LS"].shift(1).rolling(720, min_periods=240).quantile(0.99)
        lfl = (hl & (r <= -1.5 * sig)).fillna(False).to_numpy()
        sfl = (hs & (r >= 1.5 * sig)).fillna(False).to_numpy()
        close_t = k.index + pd.Timedelta(hours=1)
        cz = f["global_ls_z"].reindex(close_t).to_numpy()
        fz = f["funding_z"].reindex(close_t).to_numpy()
        crowd_pos = w.reindex(close_t.floor("D")).fillna(0.0).to_numpy()  # CROWD-F1 position held over the event day
        with np.errstate(invalid="ignore"):
            c1 = np.where(lfl & (cz >= 0.5), -1.0, np.where(sfl & (cz <= -0.5), 1.0, 0.0))
            x1 = np.where(crowd_pos == 0, c1, 0.0)
            x2 = np.where(sfl & (fz <= 0), 1.0, np.where(lfl & (fz >= 0), -1.0, 0.0))
        for name, side in (("X1", x1), ("X2", x2)):
            d, m = mtm(side, k, fund)
            parts[name].append(d)
            ntr[name] += m
    data = kr.load()
    items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
    tr, _ = core.execute(items, {"K2": 168, "C4": 72}, start=sr.START)
    win = (days >= le.D0) & (days < le.END)
    X = pd.DataFrame({k: pd.concat(v, axis=1).fillna(0).sum(axis=1) for k, v in parts.items()}).reindex(days[win]).fillna(0.0)
    X["K2C4"] = kr.daily_mtm([t for t in tr if t["status"] != "PENDING"], data).reindex(X.index).fillna(0.0)
    kur, tst = X.index < le.SPLIT, X.index >= le.SPLIT

    def port(cols, scale_to=None):
        w_ = {c: 1 / X.loc[kur, c].std() for c in cols}
        tot = sum(w_.values())
        P = sum(X[c] * w_[c] / tot for c in cols)
        return P if scale_to is None else P * (scale_to[kur].std() / P[kur].std())
    base = port(("CROWD_F1", "K2C4", "TREND_LONG"))
    res = dict(schema_version="liquidation_indep_v1", trades=ntr,
               base_trio=dict(KURMA=round(sh(base[kur]), 2), TEST=round(sh(base[tst]), 2)), sleeves={})
    for name in ("X1", "X2"):
        P = port(("CROWD_F1", "K2C4", "TREND_LONG", name), base)
        r = dict(trades=ntr[name], standalone=dict(KURMA=round(sh(X.loc[kur, name]), 2), TEST=round(sh(X.loc[tst, name]), 2)),
                 corr_crowd=dict(KURMA=round(float(X.loc[kur, name].corr(X.loc[kur, "CROWD_F1"])), 2), TEST=round(float(X.loc[tst, name].corr(X.loc[tst, "CROWD_F1"])), 2)),
                 corr_trend=round(float(X[name].corr(X["TREND_LONG"])), 2), corr_k2c4=round(float(X[name].corr(X["K2C4"])), 2),
                 trio_plus=dict(KURMA=round(sh(P[kur]), 2), TEST=round(sh(P[tst]), 2)))
        r["accepted"] = bool(max(abs(r["corr_crowd"]["KURMA"]), abs(r["corr_crowd"]["TEST"])) <= 0.2 and min(r["standalone"].values()) > 0
                             and r["trio_plus"]["KURMA"] >= res["base_trio"]["KURMA"] + 0.05 and r["trio_plus"]["TEST"] >= res["base_trio"]["TEST"] + 0.05)
        res["sleeves"][name] = r
    res["corr_X1_X2"] = round(float(X["X1"].corr(X["X2"])), 2)
    print("base trio", res["base_trio"], flush=True)
    for k_, r in res["sleeves"].items():
        print(k_, r, flush=True)
    print("corr X1-X2", res["corr_X1_X2"], flush=True)
    (out / "liquidation_indep.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
