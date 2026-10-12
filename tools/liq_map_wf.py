"""Modelled leverage/liquidation map (OI by entry price and leverage tier) and playbooks M1-M3.

Rules fixed in analysis/strategy_factory/ideas/liq_map_20261012/HYPOTHESES.md (commit 972309d7) before this tool was
run. Protocol: tools/playbook2_wf.run. Exploration only, not evidence.

Usage: python tools/liq_map_wf.py OUT_DIR
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import cvd_oi_wf as cv  # noqa: E402
import playbook2_wf as p2  # noqa: E402

WIDTH = 0.0025
GRID_LNMIN = math.log(0.01)
GRID_BINS = int(math.ceil((math.log(1e6) - GRID_LNMIN) / WIDTH)) + 1
LEVERAGE = np.array([10.0, 25.0, 50.0])
F_LONG, F_SHORT = 1 - 0.9 / LEVERAGE, 1 + 0.9 / LEVERAGE
XS = (0.02, 0.03, 0.05)
NS = (4, 12, 24)
GRIDS = {
    "M1": ((0.02, 0.03, 0.05), (1, 1.5, 2), (0, 1, 2), (12, 24, 48)),
    "M2": ((1.5, 2, 2.5), (4, 12, 24), (0, 1, 2), (24, 48, 72)),
    "M3": ((.6, .7, .8), (.5, .55, .6), (6, 12, 24), (48, 72, 168)),
}


def build_map(high, low, close, volume, buy, oi):
    n = len(close)
    lnmin = GRID_LNMIN  # fixed anchor: a later price can never move earlier bins (2026-10-12 review fix)
    bins = GRID_BINS
    centers = np.exp(lnmin + (np.arange(bins) + 0.5) * WIDTH)
    book_l, book_s = np.zeros((3, bins)), np.zeros((3, bins))
    out = {k: np.full(n, np.nan) for k in [f"LL{int(x*100)}" for x in XS] + [f"SL{int(x*100)}" for x in XS] + ["uw_long", "uw_short", "short_share", "liq_l", "liq_s"]}
    started, prev_oi = False, np.nan
    for i in range(n):
        h, l, c, v, b, o = high[i], low[i], close[i], volume[i], buy[i], oi[i]
        if not (np.isfinite(h) and np.isfinite(l) and np.isfinite(c) and np.isfinite(o)):
            continue
        tp = (h + l + c) / 3
        k_tp = min(max(int((math.log(tp) - lnmin) / WIDTH), 0), bins - 1)
        if not started:
            book_l[:, k_tp] += o / 6
            book_s[:, k_tp] += o / 6
            started, prev_oi = True, o
            continue
        liq_l = liq_s = 0.0
        for t in range(3):
            kl = int(np.searchsorted(centers, l / F_LONG[t], "left"))
            liq_l += book_l[t, kl:].sum()
            book_l[t, kl:] = 0.0
            ks = int(np.searchsorted(centers, h / F_SHORT[t], "right"))
            liq_s += book_s[t, :ks].sum()
            book_s[t, :ks] = 0.0
        share = (b / v) if (np.isfinite(b) and np.isfinite(v) and v > 0) else 0.5
        resid = (o - prev_oi) + liq_l + liq_s
        prev_oi = o
        if resid > 0:
            book_l[:, k_tp] += resid * share / 3
            book_s[:, k_tp] += resid * (1 - share) / 3
        elif resid < 0:
            tl, ts = book_l.sum(), book_s.sum()
            if tl > 0:
                book_l *= 1 - min(-resid * (1 - share), tl) / tl
            if ts > 0:
                book_s *= 1 - min(-resid * share, ts) / ts
        tl, ts = book_l.sum(), book_s.sum()
        tot = tl + ts
        if tot <= 0:
            continue
        for x in XS:
            ll = ss = 0.0
            for t in range(3):
                a0, a1 = np.searchsorted(centers, [c * (1 - x) / F_LONG[t], c / F_LONG[t]])
                ll += book_l[t, a0:a1].sum()
                b0, b1 = np.searchsorted(centers, [c / F_SHORT[t], c * (1 + x) / F_SHORT[t]], "right")
                ss += book_s[t, b0:b1].sum()
            out[f"LL{int(x*100)}"][i], out[f"SL{int(x*100)}"][i] = ll / tot, ss / tot
        k_c = int(np.searchsorted(centers, c, "right"))
        out["uw_long"][i] = book_l[:, k_c:].sum() / tl if tl > 0 else np.nan
        out["uw_short"][i] = book_s[:, :k_c].sum() / ts if ts > 0 else np.nan
        out["short_share"][i] = ts / tot
        out["liq_l"][i], out["liq_s"][i] = liq_l / (tot + liq_l + liq_s), liq_s / (tot + liq_l + liq_s)
    return out


def extras(f, s):
    a = cv.extras(f, s)
    grid = f.index
    perp = cc.read(cc.SNAP / f"historical/{s}USDT_1h.parquet", ["high", "low", "close", "volume", "taker_buy_volume"], shift=cc.HOUR).reindex(grid)
    oi = cc.known(cc.read(cc.SNAP / f"futures_context/{s}USDT_open_interest_1h.parquet", ["sum_open_interest"])["sum_open_interest"], grid)
    m = build_map(*(perp[k].to_numpy(dtype=float) for k in ("high", "low", "close", "volume", "taker_buy_volume")), oi.to_numpy(dtype=float))
    for x in XS:
        k = int(x * 100)
        a[f"imb{k}_z"] = cc.z(pd.Series(m[f"SL{k}"] - m[f"LL{k}"], index=grid)).to_numpy()
    for n in NS:
        a[f"lql{n}_z"] = cc.z(pd.Series(m["liq_l"], index=grid).fillna(0).rolling(n).sum()).to_numpy()
        a[f"lqs{n}_z"] = cc.z(pd.Series(m["liq_s"], index=grid).fillna(0).rolling(n).sum()).to_numpy()
    a["uw_long"], a["uw_short"], a["short_share"] = m["uw_long"], m["uw_short"], m["short_share"]
    print(s, "map ready; mean short share", round(float(np.nanmean(m["short_share"])), 3), "mean uw long/short",
          round(float(np.nanmean(m["uw_long"])), 3), round(float(np.nanmean(m["uw_short"])), 3), flush=True)
    return a


def spec(code, p, a):
    c, n = a["close"], len(a["close"])
    ones = np.ones(n, bool)
    p1, q2, q3, q4 = p
    st = np.sign(np.nan_to_num(a["tsmom"]))
    reclaim = lambda d: (lambda i, j: (d[i] > 0 and c[j] > a["p4h"][j]) or (d[i] < 0 and c[j] < a["p4l"][j]))
    with np.errstate(invalid="ignore"):
        if code == "M1":
            z = a[f"imb{int(p1 * 100)}_z"]
            d = np.sign(np.nan_to_num(z))
            ctx = p2.context_filter(q3, d, a["tsmom"]) & (d != 0)
            return d, ctx & (np.abs(z) >= q2), 0, True, (lambda i, j: True), ones, q4, ctx
        if code == "M2":
            zl, zs = a[f"lql{q2}_z"], a[f"lqs{q2}_z"]
            d0 = np.where((zl >= p1) & ~(zs >= p1), 1.0, np.where((zs >= p1) & ~(zl >= p1), -1.0, 0.0))
            setup = (d0 != 0) & p2.context_filter(q3, d0, a["tsmom"])
            side = pd.Series(np.where(d0 != 0, d0, np.nan)).ffill(limit=12).fillna(0).to_numpy()
            dn = np.sign(np.nan_to_num(zl) - np.nan_to_num(zs))
            ctx = p2.context_filter(q3, dn, a["tsmom"]) & (dn != 0)
            null_side_ok = ctx
            return np.where(setup | (side != 0), side, dn), setup, 12, False, reclaim(d0), ones, q4, null_side_ok
        if code == "M3":
            ctx = np.abs(np.nan_to_num(a["tsmom"])) >= .5
            uw = np.where(st > 0, a["uw_short"], a["uw_long"])
            share = np.where(st > 0, a["short_share"], 1 - a["short_share"])
            setup = ctx & (uw >= p1) & (share >= q2) & (a["pcvd24_z"] * st >= 0)
            return st, setup, q3, False, reclaim(st), ones, q4, ctx
    raise KeyError(code)


def main():
    p2.run(GRIDS, spec, extras, Path(sys.argv[1]), "liq_map", "972309d7")


if __name__ == "__main__":
    main()
