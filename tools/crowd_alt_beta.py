"""Do alts add information, or are they a reflection of BTC? Descriptive decomposition (no selection, post-hoc on seen history).

(a) Each alt's CROWD book (OWN and BTCSIG_BTCREG, taker) regressed on BTC's own CROWD book and BTC price return (daily, 2022-03 -> 2026-10):
    beta, annualised alpha, alpha t (Newey-West 5 lags), R^2; also the equal-weight basket.
(b) Breadth: correlation of the alt-breadth share with BTC/ETH/SOL's own |z24|; 'residual breadth' = breadth from alt z24 minus their rolling
    90-day regression on BTC z24, used as the same 0.5/1/1.5 P3 multiplier; compared with raw breadth (1B-ALT) and M.
Usage: python tools/crowd_alt_beta.py OUT_DIR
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
import crowd_multicoin as cm  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_variants as cv  # noqa: E402
from crowd_sizing import pct  # noqa: E402


def ols_nw(y, X, lags=5):
    X = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])
        S += w * (G + G.T)
    se = np.sqrt(np.diag(XtX_inv @ S @ XtX_inv))
    r2 = 1 - e.var() / y.var()
    return b, b / se, r2


def decompose(y, x1, x2):
    d = pd.concat([y, x1, x2], axis=1).dropna()
    if len(d) < 200:
        return None
    b, t, r2 = ols_nw(d.iloc[:, 0].to_numpy(), d.iloc[:, 1:].to_numpy())
    return dict(days=len(d), alpha_ann_pct=round(float(b[0] * 365 * 100), 1), alpha_t=round(float(t[0]), 2), beta_btc_crowd=round(float(b[1]), 2),
                beta_btc_price=round(float(b[2]), 2), r2=round(float(r2), 2))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    cm.XSNAP = cm.XSNAP_OLD = s20.XS
    grid = lab.grid
    V = cv.variants()
    bf = lab.fr["BTC"]
    btc_w = pd.Series(V["BASE"](bf), index=grid)
    btc_book = s20.win(s20.alt_book(bf, btc_w.to_numpy(), cv.COST), sr.START, sr.END)
    btc_px = s20.win(bf["close"].pct_change(fill_method=None).groupby(bf.index.floor("D")).sum(), sr.START, sr.END)
    res = dict(schema_version="crowd_alt_beta_v1", status="DESCRIPTIVE_POST_HOC", a={}, b={})
    books, Z = {"OWN": {}, "BTCSIG_BTCREG": {}}, {}
    for s in s20.ALTS:
        f = cm.new_frame(s, grid)
        valid = f["global_ls_z"].notna().groupby(f.index.floor("D")).any()
        Z[s] = f["global_ls_z"].rolling(24, min_periods=12).mean()
        for k, w in (("OWN", V["BASE"](f)), ("BTCSIG_BTCREG", btc_w.to_numpy())):
            b = s20.win(s20.alt_book(f, w, cv.COST), sr.START, sr.END)
            books[k][s] = b.where(valid.reindex(b.index).fillna(False))
    for k, bk in books.items():
        rows = {s: decompose(x, btc_book, btc_px) for s, x in bk.items()}
        basket = pd.DataFrame(bk).mean(axis=1)
        rows["BASKET"] = decompose(basket, btc_book, btc_px)
        res["a"][k] = rows
        print(f"(a) {k}:", flush=True)
        for s, r in rows.items():
            if r:
                print(f"   {s:6s} alpha {r['alpha_ann_pct']:+6.1f}%/yr t {r['alpha_t']:+.2f} | beta BTC-crowd {r['beta_btc_crowd']:.2f} BTC-price {r['beta_btc_price']:+.2f} | R2 {r['r2']}", flush=True)
    # (b) breadth information
    days = lab.days
    zA = pd.DataFrame({s: z.reindex(days) for s, z in Z.items()})
    zB = bf["global_ls_z"].rolling(24, min_periods=12).mean().reindex(days)
    resid = {}
    for s in zA:
        y, x = zA[s], zB
        cov = (y * x).rolling(90, min_periods=60).mean() - y.rolling(90, min_periods=60).mean() * x.rolling(90, min_periods=60).mean()
        beta = (cov / x.rolling(90, min_periods=60).var()).shift(1)
        alpha = (y.rolling(90, min_periods=60).mean() - beta * x.rolling(90, min_periods=60).mean()).shift(1)
        r = y - alpha - beta * x
        resid[s] = r / r.rolling(90, min_periods=60).std().shift(1)
    zR = pd.DataFrame(resid)
    share_long = (zA > .5).where(zA.notna()).mean(axis=1)
    share_short = (zA < -.5).where(zA.notna()).mean(axis=1)
    corr = {s: dict(long_share_vs_z=round(float(share_long.corr(lab.fr[s]["global_ls_z"].rolling(24, min_periods=12).mean().reindex(days))), 2),
                    short_share_vs_z=round(float(share_short.corr(lab.fr[s]["global_ls_z"].rolling(24, min_periods=12).mean().reindex(days))), 2))
            for s in ca.REF}
    res["b"]["corr_alt_breadth_share_with_core_z24"] = corr
    res["b"]["mean_corr_alt_z24_with_btc_z24"] = round(float(np.nanmean([zA[s].corr(zB) for s in zA])), 2)
    print("(b) corr breadth share vs own z24", corr, "| mean corr alt z24 vs BTC z24", res["b"]["mean_corr_alt_z24_with_btc_z24"], flush=True)

    def sized(zz):
        parts = []
        for s in ca.REF:
            lp, sp = pct((zz > .5).where(zz.notna()).mean(axis=1)), pct((zz < -.5).where(zz.notna()).mean(axis=1))
            m = sr.m2(pd.Series(np.where(lab.w[s] < 0, lp, sp), index=days), sr.CENTER["thr"], sr.CENTER["mults"])
            n, _, _ = ce.coin_book(lab.fr[s], lab.w[s] * m, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        return pd.concat(parts, axis=1).fillna(0).sum(axis=1)

    M = lab.p3(1, 0, 0, 0)
    books = dict(M=M, RAW_ALT_BREADTH=sized(zA), RESIDUAL_ALT_BREADTH=sized(zR))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(books).to_parquet(out / "crowd_alt_beta_series.parquet")  # for re-evaluation (2026-10-23 rejection ledger)
    for name, x in books.items():
        p = s20.periods(x)
        yearly = {str(y): round(float(x[x.index.year == y].mean() / x[x.index.year == y].std() * math.sqrt(365)), 2) for y in range(2022, 2027)}
        res["b"][name] = dict(**p, yearly=yearly)
        print(f"(b) {name:21s} sel {p['selection'].get('sharpe')} 11m {p['test'].get('sharpe')} dd {p['selection'].get('max_dd_pct')} | yearly {yearly}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_alt_beta.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
