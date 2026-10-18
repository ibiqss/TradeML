"""Dealer gamma tests G1 / G1b (mechanism), G2 / G3 (trades), G4 (TREND_LONG gate) + post-hoc IN_LONG bull sleeve.

Plan: analysis/reports/gamma_20261018/PLAN_dealer_gamma.md (commit 5d66b2ad, written before results). GEX from tools/deribit_gex.py.
Usage: python tools/gamma_edge.py OUT_DIR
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
import crowd_variants as cv  # noqa: E402
import k2c4_core as core  # noqa: E402
import k2c4_reeval as kr  # noqa: E402
import money_flow as mf  # noqa: E402
import options_edge as oe  # noqa: E402

GEX = ROOT / "analysis/strategy_factory/ideas/gamma_20261018"
HIST = ROOT / "data/snapshots/refresh_20261014/historical"
SEL0 = pd.Timestamp("2022-03-01", tz="UTC")


def z90(x):
    return (x - x.rolling(90, min_periods=60).mean()) / x.rolling(90, min_periods=60).std()


def nw_ols(y, X, lags):
    X = np.column_stack([np.ones(len(y)), X])
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    u = (X * (y - X @ b)[:, None])
    S = u.T @ u
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = u[L:].T @ u[:-L]
        S += w * (G + G.T)
    V = XtX @ S @ XtX
    return b, b / np.sqrt(np.diag(V))


def daily_market(s):
    k = pd.read_parquet(HIST / f"{s}USDT_5m.parquet", columns=["timestamp", "close"])
    k.index = pd.to_datetime(k["timestamp"], utc=True)
    r = np.log(k["close"].astype(float)).diff()
    rv = (r ** 2).groupby(r.index.floor("D")).sum()
    h = pd.read_parquet(HIST / f"{s}USDT_1h.parquet", columns=["timestamp", "close", "quote_volume"])
    h.index = pd.to_datetime(h["timestamp"], utc=True)
    rh = np.log(h["close"].astype(float)).diff()
    ac = rh.groupby(rh.index.floor("D")).apply(lambda x: x.autocorr(1) if x.notna().sum() > 12 else np.nan)
    vol = h["quote_volume"].astype(float).groupby(h.index.floor("D")).sum()
    return pd.DataFrame(dict(rv=rv, ac=ac, vol=vol))


def gex_z(cur, mk):
    g = pd.read_parquet(GEX / f"{cur}_gex_daily.parquet")
    g.index = pd.to_datetime(g["known_at"], utc=True)
    base = mk["vol"].shift(1).rolling(30, min_periods=20).median().reindex(g.index)  # volume through D-1, known at D 00:00
    return z90(g["gex"] / base), z90(g["gex0"] / base), g


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    lab = sr.Lab()
    days, grid = lab.days, lab.grid
    M = lab.p3(1, 0, 0, 0)
    res = dict(schema_version="dealer_gamma_v1", plan="analysis/reports/gamma_20261018/PLAN_dealer_gamma.md", G1={}, G1b={}, trades={}, G4={}, posthoc_in_long={})
    MK = {s: daily_market(s) for s in ca.REF}
    Z, Z0, RAW = {}, {}, {}
    for cur in ("BTC", "ETH"):
        Z[cur], Z0[cur], RAW[cur] = gex_z(cur, MK[cur])
    res["gex_sign_share_dealer_long"] = {c: round(float((RAW[c]["gex"] > 0).mean()), 2) for c in Z}
    res["gex_over_volume_median_pct"] = {c: round(float((RAW[c]["gex"].abs() / MK[c]["vol"].reindex(RAW[c].index).shift(1)).median() * 100), 4) for c in Z}

    # G1 / G1b — mechanism
    for zname, ZZ in (("GEX", Z), ("GEX0", Z0)):
        stacks = []
        for cur in ("BTC", "ETH"):
            mk = MK[cur]
            lrv = np.log(mk["rv"])
            df = pd.DataFrame(dict(y=lrv, x1=lrv.shift(1), x2=np.log(mk["rv"].shift(1).rolling(7).mean()), ac=mk["ac"], z=ZZ[cur].reindex(mk.index)))
            df = df[(df.index >= SEL0) & (df.index < s20.END)].dropna()
            df["coin"] = cur
            stacks.append(df)
            for per, a, b in (("all", SEL0, s20.END), ("selection", SEL0, s20.SEL1), ("test", s20.SEL1, s20.END)):
                d = df[(df.index >= a) & (df.index < b)]
                bb, tt = nw_ols(d["y"].to_numpy(), d[["x1", "x2", "z"]].to_numpy(), 5)
                b2, t2 = nw_ols(d["ac"].to_numpy(), d[["z"]].to_numpy(), 5)
                res["G1"][f"{zname}|{cur}|{per}"] = dict(n=len(d), c=round(float(bb[3]), 4), t=round(float(tt[3]), 2))
                res["G1b"][f"{zname}|{cur}|{per}"] = dict(n=len(d), c=round(float(b2[1]), 4), t=round(float(t2[1]), 2))
        P = pd.concat(stacks).sort_index()
        X = np.column_stack([P[["x1", "x2", "z"]].to_numpy(), (P["coin"] == "ETH").to_numpy(float)])
        bb, tt = nw_ols(P["y"].to_numpy(), X, 10)
        b2, t2 = nw_ols(P["ac"].to_numpy(), np.column_stack([P["z"].to_numpy(), (P["coin"] == "ETH").to_numpy(float)]), 10)
        res["G1"][f"{zname}|pooled|all"] = dict(n=len(P), c=round(float(bb[3]), 4), t=round(float(tt[3]), 2))
        res["G1b"][f"{zname}|pooled|all"] = dict(n=len(P), c=round(float(b2[1]), 4), t=round(float(t2[1]), 2))
    for k in res["G1"]:
        print(f"G1 {k:22s} {res['G1'][k]} | G1b {res['G1b'][k]}", flush=True)
    # conditional RV ratio by gamma terciles (descriptive)
    for cur in ("BTC", "ETH"):
        mk = MK[cur]
        d = pd.DataFrame(dict(rv=mk["rv"], prev=mk["rv"].shift(1), z=Z[cur].reindex(mk.index))).dropna()
        d = d[d.index >= SEL0]
        q = pd.qcut(d["z"], 3, labels=["low (dealer short)", "mid", "high (dealer long)"])
        res.setdefault("rv_ratio_by_tercile", {})[cur] = {str(k): round(float(v), 3) for k, v in (d["rv"] / d["prev"]).apply(np.log).groupby(q, observed=True).mean().items()}
    print("log RV(D)/RV(D-1) by GEX tercile", res["rv_ratio_by_tercile"], flush=True)

    # G2 / G3 — trades
    close = {s: lab.fr[s]["close"].reindex(days) for s in ca.REF}
    prev = {s: np.sign(close[s].pct_change(fill_method=None)) for s in ca.REF}

    def book(sig):
        parts = [s20.win(s20.alt_book(lab.fr[s], sig[s].reindex(grid).to_numpy(), cv.COST), sr.START, sr.END) for s in ("BTC", "ETH")]
        return pd.concat(parts, axis=1).fillna(0).mean(axis=1)

    def sigs(name, zz):
        o = {}
        for s in ("BTC", "ETH"):
            z = zz[s].reindex(days)
            o[s] = (prev[s].where(z <= -0.5, 0.0) if name == "G2" else (-prev[s]).where(z >= 0.5, 0.0)).fillna(0.0)
        return o

    rng = np.random.default_rng(20261018)
    pv = {}
    msel = M[M.index < s20.SEL1]
    for name in ("G2", "G3"):
        x = book(sigs(name, Z))
        sel = x[x.index < s20.SEL1]
        h = (oe.sh(sel[sel.index < oe.HALF]), oe.sh(sel[sel.index >= oe.HALF]))
        null = []
        for _ in range(500):
            zz = {}
            for s in ("BTC", "ETH"):
                v = Z[s].reindex(days).to_numpy()
                zz[s] = pd.Series(np.roll(v, int(rng.integers(90, len(v) - 90))), index=days)
            xn = book(sigs(name, zz))
            null.append(oe.sh(xn[xn.index < s20.SEL1]))
        p = float(np.mean(np.array(null) >= oe.sh(sel)))
        pv[name] = p
        res["trades"][name] = dict(**s20.periods(x), halves=[round(v, 2) for v in h], shift_p=round(p, 3),
                                   corr_crowd_sel=round(float(pd.concat([sel, msel], axis=1).corr().iloc[0, 1]), 2),
                                   active_share=round(float((sigs(name, Z)["BTC"] != 0).mean()), 2))
    order = sorted(pv, key=pv.get)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pv[k]))
        r = res["trades"][k]
        r["holm_p"] = round(run, 3)
        r["accepted"] = bool(r["selection"].get("sharpe", -9) >= 0.7 and min(r["halves"]) > 0 and r["test"].get("sharpe", -9) > 0 and r["shift_p"] <= 0.05 and run <= 0.10)
    for k, r in res["trades"].items():
        print(f"{k} sel {r['selection'].get('sharpe')} halves {r['halves']} 11m {r['test'].get('sharpe')} 3m {r['last3m'].get('total_pct')}% p {r['shift_p']} holm {r['holm_p']} "
              f"active {r['active_share']} corr {r['corr_crowd_sel']} accepted {r['accepted']}", flush=True)

    # G4 — TREND_LONG gate
    def trend(gated):
        parts = []
        for s in ca.REF:
            f = lab.fr[s]
            c = close[s]
            vol = c.pct_change(fill_method=None).rolling(30, min_periods=20).std() * math.sqrt(365)
            w = f["tsmom"].reindex(days).clip(lower=0) * (0.20 / vol).clip(upper=2.0)
            if gated:
                z = Z["BTC" if s == "SOL" else s].reindex(days)
                w = w * np.where(z > 0, 0.5, 1.0)
            n, _, _ = ce.coin_book(f, w.fillna(0.0), pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        return pd.concat(parts, axis=1).fillna(0).sum(axis=1)

    T0, T1 = trend(False), trend(True)
    for nm, x in (("TREND_LONG", T0), ("TREND_LONG_GEX_GATE", T1)):
        sel = x[x.index < s20.SEL1]
        res["G4"][nm] = dict(**s20.periods(x), halves=[round(oe.sh(sel[sel.index < oe.HALF]), 2), round(oe.sh(sel[sel.index >= oe.HALF]), 2)])
    a, b = res["G4"]["TREND_LONG"], res["G4"]["TREND_LONG_GEX_GATE"]
    res["G4"]["accepted"] = bool(b["selection"]["sharpe"] >= a["selection"]["sharpe"] + 0.05 and b["test"]["sharpe"] >= a["test"]["sharpe"]
                                 and all(x >= y for x, y in zip(b["halves"], a["halves"])))
    print("G4", {k: (v["selection"]["sharpe"], v["halves"], v["test"]["sharpe"], v["last3m"].get("total_pct")) for k, v in res["G4"].items() if k != "accepted"},
          "accepted", res["G4"]["accepted"], flush=True)

    # post-hoc — IN_LONG (MACRO, 72h) as the bull sleeve of the trio
    parts = []
    for s in ca.REF:
        F = mf.features(s, lab)
        sig = pd.Series(mf.signal("IN_LONG", F), index=grid)
        sig = sig.where((sig > 0) & (F.STAB > 0), 0.0)
        sv, dec = sig.to_numpy(), (grid.hour % 4 == 0)
        w = np.zeros(len(grid))
        i, n = 0, len(grid)
        while i < n:
            if dec[i] and sv[i] > 0 and grid[i] >= sr.START:
                w[i + 1:min(i + 73, n)] = 1 / 3  # entered at the decision close, held 72h
                i += 72
            else:
                i += 1
        held = pd.Series(w, index=grid)
        r = held * F["close"].pct_change(fill_method=None).fillna(0.0) - held.diff().abs().fillna(0.0) * mf.COST - held * F["fund"].fillna(0.0)
        parts.append(s20.win(r.groupby(r.index.floor("D")).sum(), sr.START, sr.END))
    IN = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
    data = kr.load()
    items = [(d, aa) for s, aa in data.items() for d in core.decisions(aa, aa["_index"], s)]
    tr, _ = core.execute(items, {"K2": 168, "C4": 72}, start=sr.START)
    K = kr.daily_mtm([t for t in tr if t["status"] != "PENDING"], data).reindex(M.index).fillna(0.0)
    X = pd.DataFrame(dict(CROWD=M, K2C4=K, TREND_LONG=T0.reindex(M.index), IN_LONG=IN.reindex(M.index))).fillna(0.0)
    X["TREND+IN"] = 0.5 * X["TREND_LONG"] / X["TREND_LONG"][X.index < s20.SEL1].std() + 0.5 * X["IN_LONG"] / X["IN_LONG"][X.index < s20.SEL1].std()
    sel = X[X.index < s20.SEL1]
    res["posthoc_in_long"]["sleeves"] = {k: s20.periods(X[k]) for k in ("TREND_LONG", "IN_LONG")}
    res["posthoc_in_long"]["corr_sel"] = sel.corr().round(2).to_dict()
    for bull in ("TREND_LONG", "IN_LONG", "TREND+IN"):
        combo = ("CROWD", "K2C4", bull)
        w = {k: 1 / sel[k].std() for k in combo}
        tot = sum(w.values())
        x = sum(X[k] * w[k] / tot for k in combo)
        x = x * (msel.std() / x[x.index < s20.SEL1].std())
        xs = x[x.index < s20.SEL1]
        res["posthoc_in_long"][f"trio_{bull}"] = dict(**s20.periods(x), halves=[round(oe.sh(xs[xs.index < oe.HALF]), 2), round(oe.sh(xs[xs.index >= oe.HALF]), 2)])
        r = res["posthoc_in_long"][f"trio_{bull}"]
        print(f"trio with {bull:10s} sel {r['selection']['sharpe']} halves {r['halves']} 11m {r['test']['sharpe']} ({r['test']['total_pct']}%) 3m {r['last3m'].get('total_pct')}% "
              f"dd {r['selection']['max_dd_pct']}", flush=True)
    print("IN_LONG sleeve", res["posthoc_in_long"]["sleeves"]["IN_LONG"], "| corr", res["posthoc_in_long"]["corr_sel"]["IN_LONG"], flush=True)
    (out / "dealer_gamma.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
