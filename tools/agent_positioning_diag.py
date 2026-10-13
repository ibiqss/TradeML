"""POST-HOC diagnostics for the chosen positioning rules (written after the test results were seen; no re-selection).

Checks: beta/alpha vs buy-and-hold, positioning-beyond-price (global L/S residualised on past returns, coefficients fit
on the selection window only), decision-hour and 1h-delay sensitivity, 2x cost, side split in the selection window,
rolling 3-month path in the test window.

Usage: python tools/agent_positioning_diag.py OUT_DIR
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
import agent_positioning_study as ap  # noqa: E402
cc = ap.cc
S, SPLIT, END, LAST3 = ap.START, ap.SPLIT, ap.END, ap.LAST3
CHOSEN = {"P1_crowd_contrarian": dict(L=24, k=0.5), "P2_smart_minus_crowd": dict(L=24, k=1.0), "P3_trapped_crowd": dict(L=24, k=0.5)}


def weights_at(side, idx, hour=0, delay=0):
    dec = side.where(idx.hour == hour)
    w = dec.ffill().fillna(0.0).shift(delay).fillna(0.0)
    w[idx < S] = 0.0
    return w


def reg(y, x):
    d = pd.concat([y, x], axis=1).dropna()
    X = np.column_stack([np.ones(len(d)), d.iloc[:, 1]])
    b, *_ = np.linalg.lstsq(X, d.iloc[:, 0].to_numpy(), rcond=None)
    e = d.iloc[:, 0].to_numpy() - X @ b
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * e.var(ddof=2))
    return dict(alpha_ann_pct=round(float(b[0] * 365 * 100), 1), alpha_t=round(float(b[0] / se[0]), 2), beta=round(float(b[1]), 2))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, grid = cc.build()
    for s in ap.SYMBOLS:
        frames[s] = frames[s][frames[s].index < END]
    idx = frames["BTC"].index
    bh = sum(ap.W * (frames[s]["close"].shift(-1) / frames[s]["close"] - 1).shift(1).fillna(0.0) for s in ap.SYMBOLS)
    bhd = ap.daily(bh)
    res = dict(status="POST_HOC_DIAGNOSTIC_NOT_SELECTION")

    def run(ws, lo, hi, cost=ap.COST):
        old = ap.COST
        ap.COST = cost
        r, _, tr = ap.run_weights(frames, ws)
        ap.COST = old
        return ap.summary(r, tr, lo, hi), r

    for name, p in CHOSEN.items():
        sides = {s: ap.signal(name, frames[s], p) for s in ap.SYMBOLS}
        base = {s: weights_at(sides[s], idx) for s in ap.SYMBOLS}
        _, r = run(base, S, END)
        d = ap.daily(r)
        o = dict()
        for lab, lo, hi in (("selection", S, SPLIT), ("test", SPLIT, END)):
            m = (d.index >= lo) & (d.index < hi)
            o[f"vs_buyhold_{lab}"] = reg(d[m], bhd[m])
        o["selection_side_split"] = ap.side_split(frames, base, S, SPLIT)
        for h in (8, 16):
            o[f"decide_{h:02d}utc_test"] = run({s: weights_at(sides[s], idx, hour=h) for s in ap.SYMBOLS}, SPLIT, END)[0]["total_pct"]
            o[f"decide_{h:02d}utc_sel"] = run({s: weights_at(sides[s], idx, hour=h) for s in ap.SYMBOLS}, S, SPLIT)[0]["total_pct"]
        o["delay_1h_test"] = run({s: weights_at(sides[s], idx, delay=1) for s in ap.SYMBOLS}, SPLIT, END)[0]["total_pct"]
        o["cost_20bps_test"] = run(base, SPLIT, END, cost=0.002)[0]["total_pct"]
        o["cost_20bps_sel"] = run(base, S, SPLIT, cost=0.002)[0]["total_pct"]
        rt = r[(r.index >= SPLIT) & (r.index < END)]
        q = (1 + rt).groupby(rt.index.to_period("M").astype(str)).prod() - 1
        bq = (1 + bh[(bh.index >= SPLIT) & (bh.index < END)]).groupby(rt.index.to_period("M").astype(str)).prod() - 1
        o["test_monthly_pct"] = {k: [round(float(q[k] * 100), 1), round(float(bq[k] * 100), 1)] for k in q.index}
        res[name] = o

    # positioning beyond price: residualise global_ls_z on past returns (fit on selection window, per coin)
    k, L = 0.5, 24
    resid_w, price_w = {}, {}
    coefs = {}
    for s in ap.SYMBOLS:
        f = frames[s]
        X = f[["ret_24h", "ret_72h", "ret_7d", "ret_28d"]]
        y = f["global_ls_z"]
        m = (f.index >= S) & (f.index < SPLIT)
        d = pd.concat([y, X], axis=1)[m].dropna()
        A = np.column_stack([np.ones(len(d)), d.iloc[:, 1:].to_numpy()])
        b, *_ = np.linalg.lstsq(A, d.iloc[:, 0].to_numpy(), rcond=None)
        fit = b[0] + X.to_numpy() @ b[1:]
        r2 = 1 - np.var(d.iloc[:, 0].to_numpy() - A @ b) / np.var(d.iloc[:, 0].to_numpy())
        coefs[s] = dict(r2_selection=round(float(r2), 3), coef=[round(float(v), 2) for v in b])
        e = y - fit
        e = e / e[m].std()
        fitted = pd.Series(fit, index=f.index)
        fitted = fitted / fitted[m].std()
        for store, x in ((resid_w, e), (price_w, fitted)):
            c = ap.mean_l(x, L)
            side = pd.Series(0.0, index=f.index)
            side[c > k], side[c < -k] = -1, 1
            store[s] = weights_at(side, idx)
    res["P1_positioning_beyond_price"] = dict(
        note="global_ls_z regressed on ret_24h/72h/7d/28d (selection fit). 'residual' = positioning not explained by past price; 'price_fitted' = price-only proxy.",
        coefs=coefs,
        residual=dict(selection=run(resid_w, S, SPLIT)[0], test=run(resid_w, SPLIT, END)[0], last3m=run(resid_w, LAST3, END)[0]),
        price_fitted=dict(selection=run(price_w, S, SPLIT)[0], test=run(price_w, SPLIT, END)[0], last3m=run(price_w, LAST3, END)[0]))
    out.mkdir(parents=True, exist_ok=True)
    (out / "diagnostics_posthoc.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
