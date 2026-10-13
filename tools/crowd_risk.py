"""CROWD_MA200 loss diagnosis and risk-control grid.

Plan: analysis/strategy_factory/ideas/crowd_risk_20261013/PLAN.md (commit 70764ffc). Exploration only.

Usage: python tools/crowd_risk.py OUT_DIR
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402

S0, SPLIT, END = pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC")
L3 = pd.Timestamp("2026-07-11", tz="UTC")
COST = 0.001
GRID = dict(sizing=("equal", "invvol"), oi=(False, True), stop=(None, 1.5, 2.5), volskip=(False, True))


def prepare(f):
    c = f["close"]
    at = np.flatnonzero(f.index.hour == 0)
    daily = c.iloc[at]
    dret = daily.pct_change()
    hi24, lo24 = f["high"].rolling(24).max().iloc[at], f["low"].rolling(24).min().iloc[at]
    tr = pd.concat([hi24 - lo24, (hi24 - daily.shift(1)).abs(), (lo24 - daily.shift(1)).abs()], axis=1).max(axis=1)
    z = f["global_ls_z"].rolling(24, min_periods=12).mean().iloc[at]
    side = np.where(z > .5, -1.0, np.where(z < -.5, 1.0, 0.0))
    side[np.isnan(z.to_numpy())] = 0.0
    reg = np.sign(daily - daily.rolling(200, min_periods=60).mean()).to_numpy()
    vol14 = dret.rolling(14).std()
    vol30 = dret.rolling(30).std()
    return dict(at=at, side=side, regime=reg, z=z.to_numpy(), w_base=side * np.where(side * reg > 0, 1.0, 0.5),
                atr=tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy(),
                volratio=(vol14 / vol14.rolling(180, min_periods=90).median()).to_numpy(),
                invvol=np.clip((vol30.rolling(365, min_periods=120).median() / vol30).to_numpy(), .5, 2.0),
                oi=f["oi_72h_z"].iloc[at].to_numpy(), times=f.index[at])


def run(frames, preps, sizing, oi, stop, volskip, detail=False):
    hourly, events = [], []
    for s in cc.SYMBOLS:
        f, p = frames[s], preps[s]
        o, h, l, c, fund = (f[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close", "fund_hourly"))
        n = len(c)
        w_h = np.zeros(n)
        pnl = np.zeros(n)
        for d, j in enumerate(p["at"]):
            w = p["w_base"][d]
            if sizing == "invvol" and np.isfinite(p["invvol"][d]):
                w *= p["invvol"][d]
            if oi and not (p["oi"][d] > 0):
                w = 0.0
            if volskip and p["volratio"][d] > 1.5:
                w = 0.0
            w /= 3
            end = min(j + 24, n - 1)
            entry, stopped = c[j], False
            lvl = None
            if stop is not None and w != 0 and np.isfinite(p["atr"][d]):
                lvl = entry - np.sign(w) * stop * p["atr"][d]
            seg = 0.0
            for k in range(j + 1, end + 1):
                if stopped:
                    w_h[k] = 0.0
                    continue
                w_h[k] = w
                if lvl is not None and ((w > 0 and l[k] <= lvl) or (w < 0 and h[k] >= lvl)):
                    px = min(o[k], lvl) if w > 0 else max(o[k], lvl)
                    pnl[k] = w * (px / c[k - 1] - 1) - w * fund[k]
                    stopped = True
                    w_h[k] = w  # cost of closing charged below via the next hour's change
                    continue
                pnl[k] = w * (c[k] / c[k - 1] - 1) - w * fund[k]
                seg += pnl[k]
            if detail and w != 0:
                events.append(dict(symbol=s, time=p["times"][d], side=float(np.sign(w)), with_sma=bool(p["side"][d] * p["regime"][d] > 0),
                                   absz=float(abs(p["z"][d])), highvol=bool(p["volratio"][d] > 1.25), pnl=float(np.nansum(pnl[j + 1:end + 1]))))
        turn = np.abs(np.diff(w_h, prepend=0.0)) * COST
        hourly.append(pd.Series(pnl - turn, index=f.index))
    x = pd.concat(hourly, axis=1).sum(axis=1)
    daily = x.groupby(x.index.floor("D")).sum()
    return daily[(daily.index >= S0) & (daily.index < END)], events


def metrics(d, lo, hi):
    x = d[(d.index >= lo) & (d.index < hi)]
    eq = (1 + x).cumprod()
    dd = float((eq / eq.cummax() - 1).min())
    yrs = len(x) / 365
    ann = float(eq.iloc[-1] ** (1 / yrs) - 1) if yrs > 0 else 0.0
    neg = (x < 0).astype(int).to_numpy()
    streak, best = 0, 0
    for v in neg:
        streak = streak + 1 if v else 0
        best = max(best, streak)
    months = (1 + x).groupby(x.index.to_period("M") if x.index.tz is None else x.index.tz_convert(None).to_period("M")).prod() - 1
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), annual_pct=round(ann * 100, 1), sharpe=round(float(x.mean() / x.std() * math.sqrt(365)), 2),
                max_dd_pct=round(dd * 100, 1), calmar=round(ann / abs(dd), 2) if dd < 0 else None, worst_month_pct=round(float(months.min() * 100), 1),
                longest_losing_day_streak=int(best))


def diagnosis(d, events):
    eq = (1 + d).cumprod()
    dd = eq / eq.cummax() - 1
    episodes, i = [], 0
    vals, idx = dd.to_numpy(), dd.index
    while i < len(vals):
        if vals[i] < 0:
            j = i
            while j < len(vals) and vals[j] < 0:
                j += 1
            k = i + int(np.argmin(vals[i:j]))
            episodes.append(dict(start=str(idx[i - 1].date()) if i > 0 else str(idx[i].date()), trough=str(idx[k].date()),
                                 recovered=str(idx[j].date()) if j < len(vals) else None, depth_pct=round(float(vals[k] * 100), 1), days=int(j - i)))
            i = j
        else:
            i += 1
    episodes = sorted(episodes, key=lambda e: e["depth_pct"])[:5]
    ev = pd.DataFrame(events)
    ev["zbucket"] = pd.cut(ev["absz"], [0.5, 1, 1.5, 99], labels=["0.5-1", "1-1.5", ">1.5"])
    contrib = {}
    for key in ("symbol", "side", "with_sma", "zbucket", "highvol"):
        g = ev.groupby(key, observed=True)["pnl"]
        contrib[key] = {str(k): dict(n=int(v.count()), sum_pct=round(float(v.sum() * 100), 1), mean_bps=round(float(v.mean() * 1e4), 1),
                                     win=round(float((v > 0).mean()), 2)) for k, v in g}
    for e in episodes:
        m = (ev["time"] >= pd.Timestamp(e["start"], tz="UTC")) & (ev["time"] <= pd.Timestamp(e["trough"], tz="UTC"))
        e["losers"] = {f"{r.symbol}_{'L' if r.side > 0 else 'S'}": round(float(r.pnl * 100), 1)
                       for r in ev[m].groupby(["symbol", "side"])["pnl"].sum().reset_index().itertuples()}
    return dict(worst_drawdowns=episodes, worst_days=[(str(t.date()), round(float(v * 100), 2)) for t, v in d.nsmallest(10).items()], contributions=contrib)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, _ = cc.build()
    preps = {s: prepare(frames[s]) for s in cc.SYMBOLS}
    base, events = run(frames, preps, "equal", False, None, False, detail=True)
    diag = diagnosis(base, events)
    keys = list(GRID)
    pts = {}
    for idx in itertools.product(*(range(len(GRID[k])) for k in keys)):
        p = {k: GRID[k][i] for k, i in zip(keys, idx)}
        d, _ = run(frames, preps, **p)
        pts[idx] = dict(params=p, sel=metrics(d, S0, SPLIT), test=metrics(d, SPLIT, END), last3m=metrics(d, L3, END))
        print(p, "sel", pts[idx]["sel"]["calmar"], pts[idx]["sel"]["max_dd_pct"], "| test", pts[idx]["test"]["total_pct"], pts[idx]["test"]["max_dd_pct"], flush=True)
    def plateau(idx):
        vals = [pts[idx]["sel"]["calmar"] or 0]
        for k in range(len(keys)):
            for step in (-1, 1):
                nb = list(idx)
                nb[k] += step
                if 0 <= nb[k] < len(GRID[keys[k]]):
                    vals.append(pts[tuple(nb)]["sel"]["calmar"] or 0)
        return float(np.median(vals))
    chosen = max(pts, key=plateau)
    base_key = (0, 0, 0, 0)
    tests = [v["test"]["total_pct"] for v in pts.values()]
    dds = [v["test"]["max_dd_pct"] for v in pts.values()]
    res = dict(schema_version="crowd_risk_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE", plan_commit="70764ffc", diagnosis=diag,
               base=pts[base_key], chosen=dict(pts[chosen], plateau_calmar=round(plateau(chosen), 2)),
               grid_test=dict(median_total_pct=float(np.median(tests)), positive_share=round(float(np.mean(np.array(tests) > 0)), 2),
                              median_max_dd_pct=float(np.median(dds))),
               grid=[dict(v["params"], sel=v["sel"], test=v["test"], last3m=v["last3m"]) for v in pts.values()])
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_risk.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("base", "chosen", "grid_test")}, indent=1, default=str))
    print(json.dumps(diag, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
