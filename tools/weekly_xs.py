"""Weekly cross-sectional X1 funding carry and X2 leverage build-up over BTC/ETH/SOL + the serious-20 alts (market-neutral).

Plan: analysis/reports/weekly_xs_20261018/PLAN_weekly_xs.md (commit 944687a6, written before results).
Usage: python tools/weekly_xs.py OUT_DIR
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
MAJ = ROOT / "data/snapshots/refresh_20261014"
ALT = ROOT / "data/snapshots/xcoinsS_20261016"
ALTS = ("XRP", "SUI", "BNB", "ADA", "ZEC", "ENA", "LINK", "AVAX", "LTC", "WLD", "AAVE", "BCH", "TAO", "NEAR", "FIL", "UNI", "DOT", "ONDO", "ARB", "TIA")
COINS = ("BTC", "ETH", "SOL") + ALTS
SEL0, HALF, SEL1, END = (pd.Timestamp(x, tz="UTC") for x in ("2022-03-07", "2024-01-01", "2025-11-01", "2026-10-14"))
COST = 0.0007
H = pd.Timedelta(hours=1)


def utc(x):
    t = pd.to_datetime(x)
    return t.dt.tz_localize("UTC") if t.dt.tz is None else t.dt.tz_convert("UTC")


def load(s):
    if s in ("BTC", "ETH", "SOL"):
        kp, mp, fp = MAJ / f"historical/{s}USDT_1h.parquet", MAJ / f"futures_context/{s}USDT_metrics_5m.parquet", MAJ / f"futures_context/{s}USDT_funding.parquet"
    else:
        kp, mp, fp = ALT / f"{s}USDT_klines_1h.parquet", ALT / f"{s}USDT_metrics_5m.parquet", ALT / f"{s}USDT_funding.parquet"
    k = pd.read_parquet(kp, columns=["timestamp", "close"])
    close = pd.Series(k["close"].astype(float).to_numpy(), index=utc(k["timestamp"]) + H).sort_index()
    m = pd.read_parquet(mp, columns=["create_time", "sum_open_interest"])
    oi = pd.Series(m["sum_open_interest"].astype(float).to_numpy(), index=utc(m["create_time"]) + pd.Timedelta(minutes=5)).replace(0.0, np.nan).dropna().sort_index()
    f = pd.read_parquet(fp, columns=["timestamp", "funding_rate"])
    fund = pd.Series(f["funding_rate"].astype(float).to_numpy(), index=utc(f["timestamp"])).sort_index()
    return close[~close.index.duplicated()], oi[~oi.index.duplicated()], fund


def asof(s, t, max_age):
    i = s.index.searchsorted(t, side="right") - 1
    if i < 0 or t - s.index[i] > max_age:
        return np.nan
    return float(s.iloc[i])


def fsum(fund, a, b):
    return float(fund[(fund.index > a) & (fund.index <= b)].sum())


def build():
    D = {s: load(s) for s in COINS}
    weeks = pd.date_range(SEL0, END - pd.Timedelta(days=7), freq="7D")
    rows = []
    for t in weeks:
        t1 = t + pd.Timedelta(days=7)
        for s, (close, oi, fund) in D.items():
            c0, c1, cold = asof(close, t, 2 * H), asof(close, t1, 2 * H), asof(close, t - pd.Timedelta(days=60), 2 * H)
            if not (np.isfinite(c0) and np.isfinite(c1) and np.isfinite(cold)):
                continue
            o0, o7 = asof(oi, t, 2 * H), asof(oi, t - pd.Timedelta(days=7), 2 * H)
            rows.append(dict(t=t, coin=s, ret=c1 / c0 - 1, fund_next=fsum(fund, t, t1), fund_past=fsum(fund, t - pd.Timedelta(days=7), t),
                             oi_chg=math.log(o0 / o7) if np.isfinite(o0) and np.isfinite(o7) and o7 > 0 else np.nan))
    return pd.DataFrame(rows)


def portfolio(P, score, sign):
    """sign = +1: long low-score tercile / short high-score tercile."""
    out, prev = [], {}
    for t, g in P.groupby("t"):
        g = g.dropna(subset=[score])
        n = len(g) // 3
        if n < 2:
            out.append(dict(t=t, net=0.0, price=0.0, funding=0.0, cost=0.0, n=len(g)))
            prev = {}
            continue
        g = g.sort_values(score)
        lo, hi = g.iloc[:n], g.iloc[-n:]
        w = {c: 0.5 / n * sign for c in lo["coin"]}
        w.update({c: -0.5 / n * sign for c in hi["coin"]})
        gi = g.set_index("coin")
        price = sum(w[c] * gi.at[c, "ret"] for c in w)
        funding = -sum(w[c] * gi.at[c, "fund_next"] for c in w)
        cost = sum(abs(w.get(c, 0) - prev.get(c, 0)) for c in set(w) | set(prev)) * COST
        out.append(dict(t=t, net=price + funding - cost, price=price, funding=funding, cost=cost, n=len(g)))
        prev = w
    return pd.DataFrame(out).set_index("t")


def sh(x):
    return float(x.mean() / x.std() * math.sqrt(52)) if len(x) > 8 and x.std() > 0 else float("nan")


def periods(x):
    o = {}
    for name, a, b in (("selection", SEL0, SEL1), ("half1", SEL0, HALF), ("half2", HALF, SEL1), ("test", SEL1, END), ("last3m", END - pd.Timedelta(days=92), END)):
        r = x[(x.index >= a) & (x.index < b)]
        eq = (1 + r["net"]).cumprod()
        o[name] = dict(weeks=len(r), sharpe=round(sh(r["net"]), 2), total_pct=round(float((eq.iloc[-1] - 1) * 100), 1) if len(r) else None,
                       max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1) if len(r) else None,
                       price_pct_yr=round(float(r["price"].mean() * 52 * 100), 1) if len(r) else None,
                       funding_pct_yr=round(float(r["funding"].mean() * 52 * 100), 1) if len(r) else None,
                       cost_pct_yr=round(float(r["cost"].mean() * 52 * 100), 1) if len(r) else None)
    return o


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    P = build()
    print("panel", len(P), "rows; coins per week median", int(P.groupby("t").size().median()), flush=True)
    rng = np.random.default_rng(20261018)
    res = dict(schema_version="weekly_xs_v1", plan="analysis/reports/weekly_xs_20261018/PLAN_weekly_xs.md", tests={})
    pv = {}
    for name, score, sign in (("X1_funding_carry", "fund_past", 1), ("X2_leverage_buildup", "oi_chg", 1)):
        x = portfolio(P, score, sign)
        p = periods(x)
        obs = p["selection"]["sharpe"]
        null = []
        for _ in range(500):
            Q = P.copy()
            Q[score] = Q.groupby("t")[score].transform(lambda v: rng.permutation(v.to_numpy()))
            xn = portfolio(Q, score, sign)
            null.append(sh(xn[(xn.index >= SEL0) & (xn.index < SEL1)]["net"]))
        pval = float(np.mean(np.array(null) >= obs))
        pv[name] = pval
        res["tests"][name] = dict(**p, perm_p=round(pval, 3), null_median_sharpe=round(float(np.nanmedian(null)), 2),
                                  yearly={str(y): round(sh(x[x.index.year == y]["net"]), 2) for y in range(2022, 2027)})
        x.to_csv(out / f"{name}_weekly.csv")
    order = sorted(pv, key=pv.get)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pv[k]))
        r = res["tests"][k]
        r["holm_p"] = round(run, 3)
        r["accepted"] = bool(r["selection"]["sharpe"] >= 0.7 and r["half1"]["sharpe"] > 0 and r["half2"]["sharpe"] > 0 and r["test"]["sharpe"] > 0
                             and r["perm_p"] <= 0.05 and run <= 0.10)
    for k, r in res["tests"].items():
        print(f"\n{k}: perm p {r['perm_p']} (null median {r['null_median_sharpe']}) holm {r['holm_p']} accepted {r['accepted']}\n  yearly {r['yearly']}", flush=True)
        for per in ("selection", "half1", "half2", "test", "last3m"):
            print(f"  {per:9s} {r[per]}", flush=True)
    (out / "weekly_xs.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
