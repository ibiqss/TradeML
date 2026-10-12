"""Market-structure levels (anchored VWAP, volume profile value area, previous-week high/low) and playbooks V1-V4.

Rules fixed in analysis/strategy_factory/ideas/levels_20261012/HYPOTHESES.md (commit daacf5ab) before this tool was
run. Protocol: tools/playbook2_wf.run. Exploration only, not evidence.

Usage: python tools/levels_wf.py OUT_DIR
"""
from __future__ import annotations

import math
import sys
from collections import deque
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
GRIDS = {
    "V1": ((.005, .01, .02), (14, 30, 60), (0, 1, 2), (48, 72, 168)),
    "V2": ((7, 14, 30), (4, 8, 12), (0, .5, 1), (12, 24, 48)),
    "V3": ((7, 14, 30), (2, 4, 8), (0, .5, 1), (24, 48, 72)),
    "V4": ((2, 6, 12), (0, .5, 1), (0, 1, 2), (24, 48, 72)),
}


def sliding_extreme(x, window, mode):
    """Index of the window min (mode 'min') or max over the last `window` values, inclusive."""
    out, dq = np.full(len(x), -1), deque()
    better = (lambda a, b: a <= b) if mode == "min" else (lambda a, b: a >= b)
    for i, v in enumerate(x):
        if np.isfinite(v):
            while dq and better(v, x[dq[-1]]):
                dq.pop()
            dq.append(i)
        while dq and dq[0] <= i - window:
            dq.popleft()
        out[i] = dq[0] if dq else -1
    return out


def avwap(anchor, cum_pv, cum_v):
    n = len(anchor)
    out = np.full(n, np.nan)
    ok = anchor >= 0
    idx = np.arange(n)[ok]
    a = anchor[ok]
    base_pv = np.where(a > 0, cum_pv[np.maximum(a - 1, 0)], 0.0)
    base_v = np.where(a > 0, cum_v[np.maximum(a - 1, 0)], 0.0)
    den = cum_v[idx] - base_v
    out[idx] = np.where(den > 0, (cum_pv[idx] - base_pv) / np.where(den > 0, den, 1), np.nan)
    return out


def value_area(high, low, volume, days):
    n = len(high)
    lnmin = math.log(0.01)  # fixed anchor: later prices never move earlier bins (2026-10-12 review fix)
    bins = int(math.ceil((math.log(1e6) - lnmin) / WIDTH)) + 1
    hist = np.zeros(bins)
    poc, vah, val = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    edges = lambda h, l: (min(max(int((math.log(l) - lnmin) / WIDTH), 0), bins - 1), min(max(int((math.log(h) - lnmin) / WIDTH), 0), bins - 1))
    window = days * 24
    for i in range(n):
        if np.isfinite(high[i]) and np.isfinite(low[i]) and np.isfinite(volume[i]):
            a, b = edges(high[i], low[i])
            hist[a:b + 1] += volume[i] / (b - a + 1)
        j = i - window
        if j >= 0 and np.isfinite(high[j]) and np.isfinite(low[j]) and np.isfinite(volume[j]):
            a, b = edges(high[j], low[j])
            hist[a:b + 1] -= volume[j] / (b - a + 1)
        if i < window:
            continue
        nz = np.flatnonzero(hist > 1e-12)
        if not len(nz):
            continue
        vals = hist[nz]
        order = np.argsort(vals)[::-1]
        cum = np.cumsum(vals[order])
        take = nz[order[:int(np.searchsorted(cum, 0.7 * cum[-1])) + 1]]
        centre = lambda k: math.exp(lnmin + (k + 0.5) * WIDTH)
        poc[i], val[i], vah[i] = centre(nz[order[0]]), centre(take.min()), centre(take.max())
    return poc, vah, val


def extras(f, s):
    a = cv.extras(f, s)
    grid = f.index
    perp = cc.read(cc.SNAP / f"historical/{s}USDT_1h.parquet", ["high", "low", "close", "volume"], shift=cc.HOUR).reindex(grid)
    h, l, c, v = (perp[k].to_numpy(dtype=float) for k in ("high", "low", "close", "volume"))
    tp = (h + l + c) / 3
    pv = np.nan_to_num(tp * v)
    cum_pv, cum_v = np.cumsum(pv), np.cumsum(np.nan_to_num(v))
    for L in (14, 30, 60):
        a[f"avwap_up{L}"] = avwap(sliding_extreme(l, L * 24, "min"), cum_pv, cum_v)
        a[f"avwap_dn{L}"] = avwap(sliding_extreme(h, L * 24, "max"), cum_pv, cum_v)
    for N in (7, 14, 30):
        poc, vah, val = value_area(h, l, v, N)
        a[f"poc{N}"], a[f"vah{N}"], a[f"val{N}"] = (np.concatenate([[np.nan], x[:-1]]) for x in (poc, vah, val))  # previous hour's profile
    week = (grid - cc.HOUR).to_period("W-SUN") if grid.tz is None else (grid - cc.HOUR).tz_convert(None).to_period("W-SUN")
    wk = pd.DataFrame(dict(h=h, l=l, w=week)).groupby("w").agg(h=("h", "max"), l=("l", "min"))
    prev = wk.shift(1)
    a["pwh"] = prev["h"].reindex(week).to_numpy()
    a["pwl"] = prev["l"].reindex(week).to_numpy()
    a["oi4_z"] = cc.z(pd.Series(a["oi_4h"], index=grid)).to_numpy()
    print(s, "levels ready", flush=True)
    return a


def ffill_side(d, limit):
    return pd.Series(np.where(d != 0, d, np.nan)).ffill(limit=limit).fillna(0).to_numpy()


def spec(code, p, a):
    c, h, l, n = a["close"], a["high"], a["low"], len(a["close"])
    ones = np.ones(n, bool)
    p1, q2, q3, q4 = p
    tsm = np.nan_to_num(a["tsmom"])
    st = np.sign(tsm)
    trend = np.abs(tsm) >= .5
    with np.errstate(invalid="ignore"):
        if code == "V1":
            av = np.where(st > 0, a[f"avwap_up{q2}"], a[f"avwap_dn{q2}"])
            touch = np.where(st > 0, (l <= av * (1 + p1)) & (c >= av * (1 - p1)), (h >= av * (1 - p1)) & (c <= av * (1 + p1)))
            oi = ones if q3 == 0 else (a["oi24_z"] >= 0) if q3 == 1 else (a["oi24_z"] <= 0)
            conf = st * (a["taker_buy_4h"] - .5) >= 0
            trig = lambda i, j: (st[i] > 0 and c[j] > a["p4h"][j]) or (st[i] < 0 and c[j] < a["p4l"][j])
            return st, trend & touch & oi, 12, False, trig, conf, q4, trend
        if code == "V2":
            vah, val, poc = a[f"vah{p1}"], a[f"val{p1}"], a[f"poc{p1}"]
            rng = np.abs(tsm) <= .25
            d0 = np.where(rng & (c > vah), -1.0, np.where(rng & (c < val), 1.0, 0.0))
            side = ffill_side(d0, q2)
            conf = side * a["pcvd12_z"] <= -q3
            trig = lambda i, j: (d0[i] < 0 and c[j] < vah[i]) or (d0[i] > 0 and c[j] > val[i])
            null_side = -np.sign(np.nan_to_num(c - poc))
            return np.where(side != 0, side, null_side), d0 != 0, q2, False, trig, conf, q4, rng & (null_side != 0)
        if code == "V3":
            vah, val = a[f"vah{p1}"], a[f"val{p1}"]
            beyond = pd.Series(np.where(st > 0, c > vah, np.where(st < 0, c < val, False)))
            acc = beyond.rolling(q2).sum().to_numpy() >= q2
            first = acc & ~np.concatenate([[False], acc[:-1]])
            setup = trend & first & (a["oi24_z"] >= q3) & (a["scvd24_z"] * st >= 0)
            return st, setup, 0, True, (lambda i, j: True), ones, q4, trend
        if code == "V4":
            pwh, pwl = a["pwh"], a["pwl"]
            down, up = l < pwl, h > pwh
            d0 = np.where(down & ~up, 1.0, np.where(up & ~down, -1.0, 0.0))
            d0 = np.where(p2.context_filter(q3, d0, a["tsmom"]), d0, 0.0)
            side = ffill_side(d0, p1)
            conf = a["oi4_z"] <= -q2
            trig = lambda i, j: (d0[i] > 0 and c[j] > pwl[i]) or (d0[i] < 0 and c[j] < pwh[i])
            null_side = -np.sign(np.nan_to_num(c - (pwh + pwl) / 2))
            ctx = p2.context_filter(q3, null_side, a["tsmom"]) & (null_side != 0)
            return np.where(side != 0, side, null_side), d0 != 0, p1, False, trig, conf, q4, ctx
    raise KeyError(code)


def main():
    p2.run(GRIDS, spec, extras, Path(sys.argv[1]), "levels", "daacf5ab")


if __name__ == "__main__":
    main()
