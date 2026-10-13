"""DVOL fear rule: long when the options-implied vol index is high versus its last 90 days (optionally short when low).

Plan: analysis/strategy_factory/ideas/dvol_fear_20261013/PLAN.md (commit 86bae8c6). Exploration only.

Usage: python tools/dvol_fear.py OUT_DIR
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
import crowd_basket as cb  # noqa: E402

SEL = (pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2024-07-01", tz="UTC"))
TEST = (pd.Timestamp("2024-07-01", tz="UTC"), pd.Timestamp("2026-04-11", tz="UTC"))
DISC = (pd.Timestamp("2026-04-11", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC"))
L11 = (pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC"))
BASKET_SEL = (pd.Timestamp("2023-03-01", tz="UTC"), pd.Timestamp("2024-07-01", tz="UTC"))
GRID = dict(p=(0.7, 0.8, 0.9), H=(3, 7), two_sided=(False, True))


def weight_fn(p, H, two_sided):
    def fn(f):
        at = f.index.hour == 0
        x = f["dvol_pct90"].where(at)
        trig_long = (x >= p).astype(float).where(at)
        trig_short = (x <= 1 - p).astype(float).where(at) if two_sided else pd.Series(0.0, index=f.index).where(at)
        d_long = trig_long[at].fillna(0).rolling(H, min_periods=1).max()
        d_short = trig_short[at].fillna(0).rolling(H, min_periods=1).max()
        w = (d_long - d_short).clip(-1, 1)
        return w.reindex(f.index).to_numpy()
    return fn


def metrics(d, w):
    x = d[(d.index >= w[0]) & (d.index < w[1])]
    eq = (1 + x).cumprod()
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), sharpe=round(float(x.mean() / x.std() * math.sqrt(365)), 2) if x.std() > 0 else 0.0,
                max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1))


def trades(frames, fn, w):
    n = wins = 0
    for s in cc.SYMBOLS:
        f = frames[s]
        pos = pd.Series(fn(f), index=f.index).where(f.index.hour == 0).ffill().fillna(0)
        held = pos.shift(1).fillna(0)
        pnl = held * f["close"].pct_change().fillna(0)
        m = (f.index >= w[0]) & (f.index < w[1])
        sg = np.sign(held[m])
        run = (sg != sg.shift()).cumsum()
        for _, g in pd.DataFrame(dict(sg=sg, p=pnl[m])).groupby(run):
            if g.sg.iloc[0] != 0:
                n += 1
                wins += g.p.sum() > 0
    return n, round(wins / n, 2) if n else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, _ = cc.build()
    keys = list(GRID)
    pts = {}
    for idx in itertools.product(*(range(len(GRID[k])) for k in keys)):
        prm = {k: GRID[k][i] for k, i in zip(keys, idx)}
        d = cb.daily_book(frames, weight_fn(**prm))
        n, win = trades(frames, weight_fn(**prm), SEL)
        pts[idx] = dict(params=prm, d=d, sel=metrics(d, SEL), sel_trades=n, test=metrics(d, TEST), disc=metrics(d, DISC), last11=metrics(d, L11))
    def plateau(idx):
        vals = [pts[idx]["sel"]["sharpe"]]
        for k in range(len(keys)):
            for step in (-1, 1):
                nb = list(idx)
                nb[k] += step
                if 0 <= nb[k] < len(GRID[keys[k]]):
                    vals.append(pts[tuple(nb)]["sel"]["sharpe"])
        return float(np.median(vals))
    eligible = [i for i, v in pts.items() if v["sel_trades"] >= 30]
    chosen = max(eligible, key=plateau)
    c = pts[chosen]
    lib = pd.read_parquet(ROOT / "analysis/strategy_factory/ideas/strategy_rotation_20261013/library.parquet")
    lib.index = pd.DatetimeIndex(lib.index)
    lib.index = lib.index.tz_localize("UTC") if lib.index.tz is None else lib.index.tz_convert("UTC")
    legs = pd.DataFrame(dict(A=cb.daily_book(frames, cb.crowd_ma200), B=cb.daily_book(frames, cb.top_follow), C=lib["ARCH_TREND_LONG"], D=c["d"])).fillna(0)
    base, plus = legs[["A", "B", "C"]].mean(axis=1), legs.mean(axis=1)
    bs = legs[(legs.index >= BASKET_SEL[0]) & (legs.index < BASKET_SEL[1])]
    corr = float(bs["D"].corr(bs[["A", "B", "C"]].mean(axis=1)))
    admit = bool(c["sel"]["sharpe"] > 0 and corr < 0.3 and metrics(plus, BASKET_SEL)["sharpe"] > metrics(base, BASKET_SEL)["sharpe"])
    ntest, wtest = trades(frames, weight_fn(**c["params"]), TEST)
    res = dict(schema_version="dvol_fear_v1", plan_commit="86bae8c6", chosen=dict(params=c["params"], plateau_sharpe=round(plateau(chosen), 2),
               selection=dict(c["sel"], trades=c["sel_trades"]), test=dict(c["test"], trades=ntest, win=wtest), discovery_6m=c["disc"], last11=c["last11"]),
               grid_test=dict(positive_share=round(float(np.mean([v["test"]["total_pct"] > 0 for v in pts.values()])), 2),
                              median_total_pct=float(np.median([v["test"]["total_pct"] for v in pts.values()]))),
               basket=dict(corr_with_basket_selection=round(corr, 2), admitted=admit,
                           without=dict(sel=metrics(base, BASKET_SEL), test=metrics(base, TEST), disc=metrics(base, DISC), last11=metrics(base, L11)),
                           with_D=dict(sel=metrics(plus, BASKET_SEL), test=metrics(plus, TEST), disc=metrics(plus, DISC), last11=metrics(plus, L11))),
               grid=[dict(v["params"], sel=v["sel"], sel_trades=v["sel_trades"], test=v["test"], disc=v["disc"], last11=v["last11"]) for v in pts.values()])
    out.mkdir(parents=True, exist_ok=True)
    (out / "dvol_fear.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    for g in res["grid"]:
        print(g["p"], g["H"], "2y" if g["two_sided"] else "L ", "| sel", g["sel"]["total_pct"], g["sel"]["sharpe"], g["sel_trades"], "| test", g["test"]["total_pct"], g["test"]["sharpe"], g["test"]["max_dd_pct"], "| disc", g["disc"]["total_pct"], "| l11", g["last11"]["total_pct"])
    print(json.dumps({k: res[k] for k in ("chosen", "grid_test", "basket")}, indent=1, default=str))


if __name__ == "__main__":
    main()
