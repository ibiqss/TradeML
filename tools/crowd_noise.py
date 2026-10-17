"""Noise-reduction variants of CROWD_MA200 (same edge): parameter ensemble, 8h intraday tranches, 3-day stagger, ex-ante covariance targeting.

Plan: analysis/reports/crowd_risk_20261015/PLAN_crowd_noise.md (written before results).
Usage: python tools/crowd_noise.py OUT_DIR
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
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_variants as cv  # noqa: E402
import options_edge as oe  # noqa: E402

H = pd.Timedelta(hours=1)


def glob_ratio(s, grid):
    m = pd.read_parquet(ca.REFSNAP / f"futures_context/{s}USDT_metrics_5m.parquet", columns=["create_time", "count_long_short_ratio"])
    m.index = cc._utc(m["create_time"]) + pd.Timedelta(minutes=5)
    return cc.known(m.sort_index()["count_long_short_ratio"].astype(float).dropna(), grid)


def crowd_w(glob, reg, W, S, k):
    z = cc.z(glob, W * 24, W * 8)
    zs = z.rolling(S, min_periods=S // 2).mean().to_numpy()
    side = np.where(zs > k, -1.0, np.where(zs < -k, 1.0, 0.0))
    side[np.isnan(zs)] = 0.0
    return side * np.where(side * reg > 0, 1.0, 0.5)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    grid, days = lab.grid, lab.days
    M = lab.p3(1, 0, 0, 0)
    msel = M[M.index < s20.SEL1]
    mh = (oe.sh(msel[msel.index < oe.HALF]), oe.sh(msel[msel.index >= oe.HALF]))
    Mp = s20.periods(M)
    G = {s: glob_ratio(s, grid) for s in ca.REF}
    REG = {s: cv.regime(lab.fr[s]) for s in ca.REF}
    base_hourly = {s: pd.Series(crowd_w(G[s], REG[s], 90, 24, 0.5), index=grid) for s in ca.REF}
    chk = float(np.mean([(base_hourly[s].reindex(days) == lab.w[s]).mean() for s in ca.REF]))
    print("base reproduction (share of identical daily weights)", round(chk, 4), flush=True)

    def book(weights_at, times=None, scale=None):
        """weights_at: {coin: Series of weights at decision times}; coef 1/3; maker at those times."""
        parts = []
        for s in ca.REF:
            w = weights_at[s]
            coef = pd.Series(1 / 3, index=w.index) if scale is None else (scale.reindex(w.index).fillna(1.0) / 3)
            n, _, _ = ce.coin_book(lab.fr[s], w, coef, "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        return pd.concat(parts, axis=1).fillna(0).sum(axis=1)

    def report(name, x, turnover=None):
        x = x * (msel.std() / x[x.index < s20.SEL1].std())
        p = s20.periods(x)
        sel = x[x.index < s20.SEL1]
        h = (oe.sh(sel[sel.index < oe.HALF]), oe.sh(sel[sel.index >= oe.HALF]))
        ok = bool(p["selection"]["sharpe"] >= Mp["selection"]["sharpe"] + 0.05 and p["test"]["sharpe"] >= Mp["test"]["sharpe"] + 0.05 and h[0] >= mh[0] and h[1] >= mh[1])
        r = dict(**p, halves=[round(v, 2) for v in h], accepted=ok, yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
        if turnover is not None:
            r["turnover_per_day"] = round(turnover, 3)
        print(f"{name:12s} sel {p['selection']['sharpe']} (h {r['halves']}) 11m {p['test']['sharpe']} 3m {p['last3m'].get('total_pct')}% dd {p['selection']['max_dd_pct']} "
              f"| accepted {ok} | {r['yearly']}" + (f" | turnover {r.get('turnover_per_day')}" if turnover is not None else ""), flush=True)
        return r

    def turn(wd):
        return float(np.mean([wd[s].diff().abs().mean() / 3 for s in ca.REF]))

    res = dict(schema_version="crowd_noise_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", M=Mp, M_halves=[round(v, 2) for v in mh], base_reproduction=chk, variants={})
    res["variants"]["M_reference"] = report("M", M, turn({s: lab.w[s] for s in ca.REF}))
    # 1 ENSEMBLE
    combos = list(itertools.product((30, 60, 90, 180), (12, 24, 48), (0.25, 0.5, 0.75)))
    ens = {s: pd.Series(np.mean([crowd_w(G[s], REG[s], W, S, k) for W, S, k in combos], axis=0), index=grid).reindex(days) for s in ca.REF}
    res["variants"]["ENSEMBLE"] = report("ENSEMBLE", book(ens), turn(ens))
    # 2 TRANCHE_8H
    parts = []
    for hh in (0, 8, 16):
        t = days + pd.Timedelta(hours=hh)
        parts.append(book({s: base_hourly[s].reindex(t) for s in ca.REF}))
    res["variants"]["TRANCHE_8H"] = report("TRANCHE_8H", pd.concat(parts, axis=1).fillna(0).mean(axis=1))
    # 3 STAGGER_3D
    stg = {s: lab.w[s].rolling(3, min_periods=1).mean() for s in ca.REF}
    res["variants"]["STAGGER_3D"] = report("STAGGER_3D", book(stg), turn(stg))
    # 4 COV_TARGET
    rets = pd.DataFrame({s: lab.fr[s]["close"].reindex(days).pct_change() for s in ca.REF})
    target = float(msel.std())
    scale = []
    for i, d in enumerate(days):
        win = rets.iloc[max(0, i - 60):i].dropna()
        p = np.array([lab.w[s].iloc[i] / 3 for s in ca.REF])
        if len(win) < 30 or not np.any(p):
            scale.append(1.0)
            continue
        v = math.sqrt(max(float(p @ win.cov().to_numpy() @ p), 1e-12))
        scale.append(min(2.0, max(0.25, target / v)))
    scale = pd.Series(scale, index=days)
    res["variants"]["COV_TARGET"] = report("COV_TARGET", book({s: lab.w[s] for s in ca.REF}, scale=scale))
    acc = [k for k, v in res["variants"].items() if v.get("accepted")]
    res["accepted"] = acc
    print("accepted", acc, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_noise.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
