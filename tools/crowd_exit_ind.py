"""CROWD fixed exit hours (8/12/16/20h, 2-day tranche) and classic-indicator confirmations as sizing (RSI, Bollinger z, MA20 distance, MACD).

Plan: analysis/reports/crowd_risk_20261015/PLAN_exit_hours_indicators.md (written before results).
Usage: python tools/crowd_exit_ind.py OUT_DIR
"""
from __future__ import annotations

import json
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
import options_edge as oe  # noqa: E402
from crowd_sizing import pct  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    days = lab.days
    M = lab.p3(1, 0, 0, 0)
    msel = M[M.index < s20.SEL1]
    mh = (oe.sh(msel[msel.index < oe.HALF]), oe.sh(msel[msel.index >= oe.HALF]))
    Mp = s20.periods(M)

    def run(name, weights, coefs=None):
        parts = []
        for s in ca.REF:
            w = weights[s]
            c = pd.Series(1 / 3, index=w.index) if coefs is None else coefs[s]
            n, _, _ = ce.coin_book(lab.fr[s], w, c, "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        x = x * (msel.std() / x[x.index < s20.SEL1].std())
        p = s20.periods(x)
        sel = x[x.index < s20.SEL1]
        h = (oe.sh(sel[sel.index < oe.HALF]), oe.sh(sel[sel.index >= oe.HALF]))
        ok = bool(p["selection"]["sharpe"] >= Mp["selection"]["sharpe"] + 0.05 and p["test"]["sharpe"] >= Mp["test"]["sharpe"] + 0.05 and h[0] >= mh[0] and h[1] >= mh[1])
        r = dict(**p, halves=[round(v, 2) for v in h], accepted=ok, yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
        print(f"{name:12s} sel {p['selection']['sharpe']} (h {r['halves']}) 11m {p['test']['sharpe']} 3m {p['last3m'].get('total_pct')}% dd {p['selection']['max_dd_pct']} "
              f"| accepted {ok} | {r['yearly']}", flush=True)
        return r

    res = dict(schema_version="crowd_exit_ind_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", M=Mp, M_halves=[round(v, 2) for v in mh], exits={}, indicators={})
    print("M", Mp["selection"]["sharpe"], Mp["test"]["sharpe"], "halves", res["M_halves"], flush=True)
    for Hh in (8, 12, 16, 20):
        W = {}
        for s in ca.REF:
            w = lab.w[s]
            ex = pd.Series(0.0, index=days + pd.Timedelta(hours=Hh))
            W[s] = pd.concat([w, ex]).sort_index()
        res["exits"][f"H{Hh}"] = run(f"EXIT_H{Hh}", W)
    res["exits"]["H48_tranche"] = run("EXIT_H48", {s: lab.w[s].rolling(2, min_periods=1).mean() for s in ca.REF})
    for name in ("RSI14", "BBZ20", "MA20DIST", "MACDH"):
        coefs = {}
        for s in ca.REF:
            c = lab.fr[s]["close"].reindex(days)
            vol = c.pct_change().rolling(60, min_periods=30).std()
            if name == "RSI14":
                d = c.diff()
                up, dn = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
                ind = 100 - 100 / (1 + up / dn) - 50
            elif name == "BBZ20":
                ind = (c - c.rolling(20).mean()) / c.rolling(20).std()
            elif name == "MA20DIST":
                ind = (c / c.rolling(20).mean() - 1) / vol
            else:
                macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
                ind = (macd - macd.ewm(span=9, adjust=False).mean()) / (vol * c)
            a = ind * (-np.sign(lab.w[s])).replace(0, np.nan)
            coefs[s] = sr.m2(pct(a), sr.CENTER["thr"], sr.CENTER["mults"]) / 3
        res["indicators"][name] = run(name, {s: lab.w[s] for s in ca.REF}, coefs)
    res["accepted"] = [k for g in ("exits", "indicators") for k, v in res[g].items() if v["accepted"]]
    print("accepted", res["accepted"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_exit_ind.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
