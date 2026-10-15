"""CROWD_MA200 risk package at 15% target volatility: constant scale vs dynamic vol targeting, 4-sigma disaster stop, -15% kill-switch.

Plan: analysis/reports/crowd_risk_20261015/PLAN_risk_package.md, written before results.
Usage: python tools/crowd_risk_package.py OUT_DIR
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
import crowd_risk_report as rr  # noqa: E402
import crowd_timestop as ts  # noqa: E402
import crowd_variants as cv  # noqa: E402
import combo_context_study as cc  # noqa: E402

TARGET = 0.15
START, END = rr.START, rr.END
SEED = 20261015


def m(r):
    r = r[(r.index >= START) & (r.index < END)]
    eq = (1 + r).cumprod()
    yrs = len(r) / 365
    dd = eq / eq.cummax() - 1
    t = r[r.index >= cv.TEST[0]]
    hit15 = dd[dd <= -0.15]
    return dict(cagr_pct=round(float((eq.iloc[-1] ** (1 / yrs) - 1) * 100), 1), vol_pct=round(float(r.std() * math.sqrt(365) * 100), 1),
                sharpe=round(float(r.mean() / r.std() * math.sqrt(365)), 2), max_dd_pct=round(float(dd.min() * 100), 1),
                worst_month_pct=round(float(((1 + r).resample("ME").prod() - 1).min() * 100), 1),
                last11m_pct=round(float(((1 + t).prod() - 1) * 100), 1), kill_switch_15_first_hit=str(hit15.index[0].date()) if len(hit15) else None)


def dvt(r, L):
    vol = r.rolling(L, min_periods=max(20, L // 2)).std().shift(1) * math.sqrt(365)
    mult = (TARGET / vol).clip(0.25, 2.0).fillna(1.0)
    return r * mult, mult


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    res = dict(schema_version="crowd_risk_package_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", target_vol=TARGET, books={})
    for name, (d, p) in rr.books().items():
        r = d["net"]
        k = TARGET / (r.std() * math.sqrt(365))
        gross_nat = p.abs().sum(axis=1)
        b = dict(CONST=dict(scale=round(float(k), 3), max_gross=round(float(gross_nat.max() * k), 2), **m(r * k)))
        best = None
        for L in (60, 90, 180):
            x, mult = dvt(r, L)
            row = dict(mult_median=round(float(mult.median()), 2), mult_p95=round(float(mult.quantile(.95)), 2),
                       max_gross=round(float((gross_nat * mult.reindex(gross_nat.index)).max()), 2), **m(x))
            row["accepted"] = bool(13 <= row["vol_pct"] <= 17 and row["max_dd_pct"] > b["CONST"]["max_dd_pct"] and row["sharpe"] >= b["CONST"]["sharpe"] - 0.05)
            b[f"DVT_{L}"] = row
            if row["accepted"] and best is None:
                best = (L, x)
        if best is not None:
            b["bootstrap_12m_best_dvt_mean_halved"] = dict(L=best[0], **rr.bootstrap(best[1], rng, haircut=True))
        b["bootstrap_12m_const_mean_halved"] = rr.bootstrap((r * k)[(r.index >= START) & (r.index < END)], rng, haircut=True)
        res["books"][name] = b
        print(f"== {name}")
        for kk, v in b.items():
            print(f"  {kk:34s} {v}")
    # disaster stop (official book, 5m path, fixed 4 sigma from each day's entry)
    frames, _ = cc.build()
    data = {s: ts.load(s, frames[s]) for s in cc.SYMBOLS}
    parts, stp = [], dict(trades=0, stopped=0)
    for s, d in data.items():
        rr_, st = ts.run(d, (4.0, 4.0))
        parts.append(rr_)
        stp["trades"] += st["trades"]
        stp["stopped"] += st["stopped"]
    port = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
    k = TARGET / (port[(port.index >= START) & (port.index < END)].std() * math.sqrt(365))
    base_parts = [ts.run(d, None)[0] for d in data.values()]
    base = pd.concat(base_parts, axis=1).fillna(0).sum(axis=1)
    kb = TARGET / (base[(base.index >= START) & (base.index < END)].std() * math.sqrt(365))
    res["disaster_stop_4sigma_official"] = dict(stop_rate=round(stp["stopped"] / max(stp["trades"], 1), 4), stopped_days=stp["stopped"],
                                                with_stop=m(port * k), without_stop=m(base * kb))
    print("disaster stop 4 sigma:", res["disaster_stop_4sigma_official"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_risk_package.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
