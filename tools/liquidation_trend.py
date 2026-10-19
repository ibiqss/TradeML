"""Liquidations directly in the TREND_LONG sleeve: S2 (boost after short squeeze), T1 (cut after long flush), T2 (both), T3 (72h imbalance).

Plan: analysis/reports/liquidations_20261018/PLAN_liquidation_sleeves.md, amendment commit d88a907a (written before T1-T3 results).
Usage: python tools/liquidation_trend.py OUT_DIR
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
from liquidation_sleeves import sh  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ce.MAKER, ce.FALLBACK, core.COST = 0.00018, 0.0005, 0.001
    lab = sr.Lab()
    days = lab.days
    parts = {k: [] for k in ("TREND_LONG", "S2", "T1", "T2", "T3")}
    crowd = []
    for s in ca.REF:
        f = lab.fr[s]
        w = lab.w[s].fillna(0.0).where(f["z24"].reindex(days).abs() >= 0.75, 0.0)
        n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
        crowd.append(n)
        c = f["close"].reindex(days)
        vol = c.pct_change(fill_method=None).rolling(30, min_periods=20).std() * math.sqrt(365)
        tw = (f["tsmom"].reindex(days).clip(lower=0) * (0.20 / vol).clip(upper=2.0)).fillna(0.0)
        L = le.hourly_liq(s)
        k, _ = le.bars(s)
        lq = L.reindex(k.index)
        r = k["close"] / k["open"] - 1
        sig = r.shift(1).rolling(720, min_periods=240).std()
        hl = lq["LL"] > lq["LL"].shift(1).rolling(720, min_periods=240).quantile(0.99)
        hs = lq["LS"] > lq["LS"].shift(1).rolling(720, min_periods=240).quantile(0.99)
        lf = (hl & (r <= -1.5 * sig)).fillna(False).astype(float).rolling(24, min_periods=1).max().shift(1).reindex(days).fillna(0.0) > 0
        sf = (hs & (r >= 1.5 * sig)).fillna(False).astype(float).rolling(24, min_periods=1).max().shift(1).reindex(days).fillna(0.0) > 0
        ll72, ls72 = lq["LL"].rolling(72, min_periods=48).sum().shift(1), lq["LS"].rolling(72, min_periods=48).sum().shift(1)
        share = (ls72 / (ll72 + ls72)).reindex(days)
        mult = dict(TREND_LONG=pd.Series(1.0, index=days),
                    S2=pd.Series(np.where(sf, 1.5, 1.0), index=days),
                    T1=pd.Series(np.where(lf, 0.5, 1.0), index=days),
                    T2=pd.Series(np.where(lf & ~sf, 0.5, np.where(sf & ~lf, 1.5, 1.0)), index=days),
                    T3=pd.Series(np.where(share >= 0.6, 1.5, np.where(share <= 0.4, 0.5, 1.0)), index=days))
        for name, m in mult.items():
            n, _, _ = ce.coin_book(f, tw * m, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts[name].append(n)
    win = (days >= le.D0) & (days < le.END)
    X = pd.DataFrame({k: pd.concat(v, axis=1).fillna(0).sum(axis=1) for k, v in parts.items()}).reindex(days[win]).fillna(0.0)
    data = kr.load()
    items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
    tr, _ = core.execute(items, {"K2": 168, "C4": 72}, start=sr.START)
    K = kr.daily_mtm([t for t in tr if t["status"] != "PENDING"], data).reindex(X.index).fillna(0.0)
    C = pd.concat(crowd, axis=1).fillna(0).sum(axis=1).reindex(X.index).fillna(0.0)
    kur, tst = X.index < le.SPLIT, X.index >= le.SPLIT
    base = X["TREND_LONG"]
    res = dict(schema_version="liquidation_trend_v1", sleeve={}, trio={})

    def trio(t):
        Y = pd.DataFrame(dict(C=C, K=K, T=t))
        w = {c: 1 / Y.loc[kur, c].std() for c in Y}
        tot = sum(w.values())
        return sum(Y[c] * w[c] / tot for c in Y)
    b3 = trio(base)
    res["trio"]["TREND_LONG"] = dict(KURMA=round(sh(b3[kur]), 2), TEST=round(sh(b3[tst]), 2), TEST_pct=round(float(b3[tst].sum() * 100), 1))
    for name in X:
        x = X[name] * (base[kur].std() / X.loc[kur, name].std())
        r = dict(KURMA=round(sh(x[kur]), 2), TEST=round(sh(x[tst]), 2), TEST_pct=round(float(x[tst].sum() * 100), 1))
        if name != "TREND_LONG":
            r["accepted"] = bool(r["KURMA"] >= res["sleeve"]["TREND_LONG"]["KURMA"] + 0.05 and r["TEST"] >= res["sleeve"]["TREND_LONG"]["TEST"] + 0.05)
            if r["accepted"]:
                p3 = trio(X[name])
                p3 = p3 * (b3[kur].std() / p3[kur].std())
                res["trio"][name] = dict(KURMA=round(sh(p3[kur]), 2), TEST=round(sh(p3[tst]), 2), TEST_pct=round(float(p3[tst].sum() * 100), 1))
        res["sleeve"][name] = r
    for k, r in res["sleeve"].items():
        print(f"sleeve {k:10s} {r}", flush=True)
    for k, r in res["trio"].items():
        print(f"trio CROWD-F1 + K2C4 + {k:10s} {r}", flush=True)
    (out / "liquidation_trend.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
