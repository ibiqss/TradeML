"""CROWD-F1 risk layer: R1 correlation cap (all three same side -> x0.6), R2 daily 2-sigma stop, R3 daily 2-sigma take-profit.

Plan: analysis/reports/loss_postmortem_20261018/PLAN_crowd_risk_layer.md (commit 7134a025, written before results).
R2 / R3 are an hourly delta book on top of the CROWD-F1 daily book: after the trigger hour the rest of the day's position is removed
(its price and funding pnl), plus taker 5.5 bps for the exit and for the next day's re-entry.
Usage: python tools/crowd_risk_layer.py OUT_DIR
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
import k2c4_core as core  # noqa: E402
import k2c4_reeval as kr  # noqa: E402
import options_edge as oe  # noqa: E402

K_SIG, CAP, TAKER = 2.0, 0.6, 0.00055


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ce.MAKER, ce.FALLBACK, core.COST = 0.00018, 0.0005, 0.001
    lab = sr.Lab()
    days, grid = lab.days, lab.grid
    W = {s: lab.w[s].fillna(0.0).where(lab.fr[s]["z24"].reindex(days).abs() >= 0.75, 0.0) for s in ca.REF}
    sides = pd.DataFrame({s: np.sign(W[s]) for s in ca.REF})
    same3 = (sides.abs().sum(axis=1) == 3) & (sides.sum(axis=1).abs() == 3)
    books = {"F1": [], "R1": []}
    deltas = {"R2": [], "R3": []}
    trig = {"R2": 0, "R3": 0, "R1_days": int(same3[(days >= sr.START) & (days < sr.END)].sum())}
    for s in ca.REF:
        f = lab.fr[s]
        for name, w in (("F1", W[s]), ("R1", W[s] * np.where(same3, CAP, 1.0))):
            n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            books[name].append(s20.win(n, sr.START, sr.END))
        c = f["close"]
        cd = c.reindex(days)
        sig = cd.pct_change(fill_method=None).rolling(30, min_periods=20).std()
        ret = c.pct_change(fill_method=None).fillna(0.0).to_numpy()
        fund = f["fund_hourly"].fillna(0.0).to_numpy()
        cv = c.to_numpy()
        gpos = {t: i for i, t in enumerate(grid)}
        for name, sgn in (("R2", -1.0), ("R3", 1.0)):
            d_pnl = pd.Series(0.0, index=days)
            for d in days[(days >= sr.START) & (days < sr.END)]:
                p = float(W[s].get(d, 0.0)) / 3
                sd = float(sig.get(d, np.nan))
                i0 = gpos.get(d)
                if p == 0 or not np.isfinite(sd) or i0 is None or i0 + 24 >= len(cv) or not np.isfinite(cv[i0]):
                    continue
                path = np.sign(p) * (cv[i0 + 1:i0 + 25] / cv[i0] - 1)
                hit = np.flatnonzero(path * sgn >= K_SIG * sd)
                if not len(hit):
                    continue
                j = i0 + 1 + hit[0]                      # exit at the close of the trigger hour
                rest = slice(j + 1, i0 + 25)             # hours whose returns we no longer hold
                d_pnl[d] = -p * np.nansum(ret[rest]) + p * np.nansum(fund[rest]) - 2 * abs(p) * TAKER
                trig[name] += 1
            deltas[name].append(d_pnl)
    F1 = pd.concat(books["F1"], axis=1).fillna(0).sum(axis=1)
    S = {"F1": F1, "R1": pd.concat(books["R1"], axis=1).fillna(0).sum(axis=1)}
    for name in ("R2", "R3"):
        S[name] = F1 + pd.concat(deltas[name], axis=1).fillna(0).sum(axis=1).reindex(F1.index).fillna(0.0)
    sel = F1.index < s20.SEL1
    pd.DataFrame(S).to_parquet(out / "crowd_risk_layer_series.parquet")  # daily series for re-evaluation (2026-10-19 gate audit)
    data = kr.load()
    items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
    tr, _ = core.execute(items, {"K2": 168, "C4": 72}, start=sr.START)
    K = kr.daily_mtm([t for t in tr if t["status"] != "PENDING"], data).reindex(F1.index).fillna(0.0)
    res = dict(schema_version="crowd_risk_layer_v1", plan="analysis/reports/loss_postmortem_20261018/PLAN_crowd_risk_layer.md", triggers=trig, rows={})
    for name, x in S.items():
        x = x * (F1[sel].std() / x[sel].std())
        xs = x[sel]
        eq = (1 + x).cumprod()
        X = pd.DataFrame(dict(C=x, K=K))
        w = {c: 1 / X.loc[sel, c].std() for c in X}
        tot = sum(w.values())
        P = sum(X[c] * w[c] / tot for c in X)
        p = s20.periods(x)
        res["rows"][name] = dict(**p, halves=[round(oe.sh(xs[xs.index < oe.HALF]), 2), round(oe.sh(xs[xs.index >= oe.HALF]), 2)],
                                 worst_day_pct=round(float(x.min() * 100), 2), with_k2c4=dict(selection=round(oe.sh(P[sel]), 2), last11m=round(oe.sh(P[~sel]), 2)))
    b = res["rows"]["F1"]
    for name in ("R1", "R2", "R3"):
        r = res["rows"][name]
        r["accepted"] = bool(r["selection"]["sharpe"] >= b["selection"]["sharpe"] + 0.05 and r["test"]["sharpe"] >= b["test"]["sharpe"] + 0.05
                             and all(x >= y for x, y in zip(r["halves"], b["halves"])))
    print("triggers", trig, flush=True)
    for name, r in res["rows"].items():
        print(f"{name}: sel {r['selection']['sharpe']} (h {r['halves']}) DD {r['selection']['max_dd_pct']} | 11m {r['test']['sharpe']} ({r['test']['total_pct']}%) "
              f"DD {r['test']['max_dd_pct']} | worst day {r['worst_day_pct']} | +K2C4 {r['with_k2c4']} | accepted {r.get('accepted')}", flush=True)
    (out / "crowd_risk_layer.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
