"""In-strategy optimisation for CROWD_MA200 (A) and TOP_FOLLOW (B): let winners run, pyramiding, conviction sizing,
signal agreement. Plan: analysis/strategy_factory/ideas/crowd_strategy_opt_20261013/PLAN.md (commit a6531ce0). Exploration only.

Usage: python tools/crowd_strategy_opt.py OUT_DIR
"""
from __future__ import annotations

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

A0, B0 = pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2023-03-01", tz="UTC")
SPLIT, END, L3 = pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC"), pd.Timestamp("2026-07-11", tz="UTC")
COST = 0.001


def signals(f):
    c = f["close"]
    at = np.flatnonzero(f.index.hour == 0)
    za = f["global_ls_z"].rolling(24, min_periods=12).mean().to_numpy()[at]
    sa = np.where(za > .5, -1.0, np.where(za < -.5, 1.0, 0.0))
    sa[np.isnan(za)] = 0.0
    daily = c.iloc[at]
    reg = np.sign(daily - daily.rolling(200, min_periods=60).mean()).to_numpy()
    wa = sa * np.where(sa * reg > 0, 1.0, 0.5)
    xb = f["toptrader_z"].rolling(24, min_periods=12).mean().to_numpy()[at]
    wb = np.where(xb > 1.5, 1.0, np.where(xb < -1.5, -1.0, 0.0))
    wb[np.isnan(xb)] = 0.0
    return dict(at=at, za=za, wa=wa, xb=xb, wb=wb, price=c.to_numpy()[at])


def path_weights(sig, kind, variant, param):
    """Daily target weights (per coin, units of 1/3 equity) with path-dependent rules."""
    base = sig["wa"] if kind == "A" else sig["wb"]
    z = sig["za"] if kind == "A" else sig["xb"]
    px = sig["price"]
    out = np.zeros(len(base))
    cur, entry, pyr = 0.0, np.nan, False
    for d in range(len(base)):
        b = base[d]
        w = b
        if cur != 0 and np.isfinite(entry):
            profit = np.sign(cur) * (px[d] / entry - 1) > 0
            still = (np.sign(cur) < 0 and z[d] > param) if (kind == "A") else (np.sign(cur) > 0 and z[d] > param) or (np.sign(cur) < 0 and z[d] < -param)
            if kind == "A" and np.sign(cur) > 0:
                still = z[d] < -param
            if variant == "X1" and b == 0 and profit and still:
                w = cur
            if variant == "X2" and b != 0 and np.sign(b) == np.sign(cur) and profit:
                w = b * (param if not pyr else 1.0) if not pyr else cur
                pyr = True
        if np.sign(w) != np.sign(cur) or cur == 0:
            entry, pyr = (px[d] if w != 0 else np.nan), False if variant != "X2" or np.sign(w) != np.sign(cur) else pyr
        cur = w
        out[d] = w
    return out


def book(frames, weights_by_coin, lo):
    parts = []
    for s in cc.SYMBOLS:
        f = frames[s]
        sig = signals(f)
        w = pd.Series(np.nan, index=f.index)
        w.iloc[sig["at"]] = weights_by_coin[s]
        pos = w.ffill().fillna(0.0) / 3
        held = pos.shift(1).fillna(0.0)
        parts.append(held * f["close"].pct_change().fillna(0.0) - held.diff().abs().fillna(0.0) * COST - held * f["fund_hourly"])
    p = pd.concat(parts, axis=1).sum(axis=1)
    d = p.groupby(p.index.floor("D")).sum()
    return d[(d.index >= lo) & (d.index < END)]


def metrics(d, lo, hi):
    x = d[(d.index >= lo) & (d.index < hi)]
    eq = (1 + x).cumprod()
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), sharpe=round(float(x.mean() / x.std() * math.sqrt(365)), 2),
                max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1))


def report(d, lo):
    return dict(selection=metrics(d, lo, SPLIT), test=metrics(d, SPLIT, END), last3m=metrics(d, L3, END))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, _ = cc.build()
    sigs = {s: signals(frames[s]) for s in cc.SYMBOLS}
    res = {}
    for kind, lo in (("A", A0), ("B", B0)):
        key = "wa" if kind == "A" else "wb"
        base = book(frames, {s: sigs[s][key] for s in cc.SYMBOLS}, lo)
        res[f"{kind}_base"] = report(base, lo)
        for variant, params in (("X1", (0.0, 0.25) if kind == "A" else (0.75, 1.0)), ("X2", (1.5, 2.0))):
            for p in params:
                d = book(frames, {s: path_weights(sigs[s], kind, variant, p) for s in cc.SYMBOLS}, lo)
                res[f"{kind}_{variant}_{p}"] = report(d, lo)
        zkey, unit = ("za", 1.0) if kind == "A" else ("xb", 1.5)
        for cap in (1.5, 2.0):
            raw = {s: sigs[s][key] * np.clip(np.abs(np.nan_to_num(sigs[s][zkey])) / unit, .5, cap) for s in cc.SYMBOLS}
            sel_mask = {s: (frames[s].index[sigs[s]["at"]] >= lo) & (frames[s].index[sigs[s]["at"]] < SPLIT) for s in cc.SYMBOLS}
            num = sum(np.abs(sigs[s][key][sel_mask[s]]).sum() for s in cc.SYMBOLS)
            den = sum(np.abs(raw[s][sel_mask[s]]).sum() for s in cc.SYMBOLS)
            k = num / den if den > 0 else 1.0
            d = book(frames, {s: raw[s] * k for s in cc.SYMBOLS}, lo)
            res[f"{kind}_X3_cap{cap}"] = report(d, lo)
    sep = {s: sigs[s]["wa"] + sigs[s]["wb"] for s in cc.SYMBOLS}
    agree = {}
    for s in cc.SYMBOLS:
        a, b = sigs[s]["wa"], sigs[s]["wb"]
        conflict = (a * b) < 0
        agree[s] = np.clip(np.where(conflict, 0.0, a + b), -1.5, 1.5)
    sel_mask = {s: (frames[s].index[sigs[s]["at"]] >= B0) & (frames[s].index[sigs[s]["at"]] < SPLIT) for s in cc.SYMBOLS}
    k = sum(np.abs(sep[s][sel_mask[s]]).sum() for s in cc.SYMBOLS) / sum(np.abs(agree[s][sel_mask[s]]).sum() for s in cc.SYMBOLS)
    res["AB_separate_sum"] = report(book(frames, sep, B0), B0)
    res["AB_X4_agreement"] = report(book(frames, {s: agree[s] * k for s in cc.SYMBOLS}, B0), B0)
    for name, v in res.items():
        ref = res["A_base"] if name.startswith("A_") else res["B_base"] if name.startswith("B_") else res["AB_separate_sum"]
        better = v["selection"]["sharpe"] > ref["selection"]["sharpe"] and v["selection"]["max_dd_pct"] > ref["selection"]["max_dd_pct"]
        either = v["selection"]["sharpe"] > ref["selection"]["sharpe"] or v["selection"]["max_dd_pct"] > ref["selection"]["max_dd_pct"]
        v["verdict"] = "base" if v is ref else ("iyileştirir" if better else "karışık" if either else "kötüleştirir")
        print(f"{name:20s} sel {v['selection']['total_pct']:>7} / {v['selection']['sharpe']:>5} / {v['selection']['max_dd_pct']:>6} | test {v['test']['total_pct']:>6} / {v['test']['sharpe']:>5} / {v['test']['max_dd_pct']:>6} | 3m {v['last3m']['total_pct']:>5} | {v['verdict']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_strategy_opt.json").write_text(json.dumps(dict(schema_version="crowd_strategy_opt_v1", plan_commit="a6531ce0", results=res), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
