"""CROWD + long-only trend sleeve (capture bull markets): equal-risk portfolios vs CROWD, monthly table, up / down month averages.

Plan: analysis/reports/crowd_risk_20261015/PLAN_crowd_trend_long.md (written before results).
Usage: python tools/crowd_trend_long.py OUT_DIR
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


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    days = lab.days
    M = lab.p3(1, 0, 0, 0)
    S = {"CROWD": M}
    for name, binary in (("TREND_LONG", False), ("TREND_LONG_BIN", True)):
        parts = []
        for s in ca.REF:
            f = lab.fr[s]
            c = f["close"].reindex(days)
            vol = c.pct_change().rolling(30, min_periods=20).std() * math.sqrt(365)
            t = f["tsmom"].reindex(days)
            sig = (t > 0).astype(float) if binary else t.clip(lower=0)
            w = (sig * (0.20 / vol).clip(upper=2.0)).fillna(0.0)
            n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        S[name] = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
    data = kr.load()
    items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
    tr, _ = core.execute(items, {"K2": 168, "C4": 72}, start=sr.START)
    S["K2C4"] = kr.daily_mtm([t for t in tr if t["status"] != "PENDING"], data).reindex(M.index).fillna(0.0)
    X = pd.DataFrame(S).reindex(M.index).fillna(0.0)
    sel = X[X.index < s20.SEL1]
    msel = M[M.index < s20.SEL1]
    mh = (oe.sh(msel[msel.index < oe.HALF]), oe.sh(msel[msel.index >= oe.HALF]))
    Mp = s20.periods(M)
    bh = pd.concat([lab.fr[s]["close"].reindex(days).pct_change() for s in ca.REF], axis=1).mean(axis=1).reindex(M.index)
    res = dict(schema_version="crowd_trend_long_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", corr_selection=sel.corr().round(2).to_dict(),
               corr_last11m=X[X.index >= s20.SEL1].corr().round(2).to_dict(), sleeves={k: s20.periods(X[k]) for k in X}, portfolios={})
    print("corr selection:\n", sel.corr().round(2).to_string(), "\ncorr last 11m:\n", X[X.index >= s20.SEL1].corr().round(2).to_string(), flush=True)
    mon = lambda x: x.groupby(x.index.to_period("M")).apply(lambda r: (1 + r).prod() - 1) * 100
    bm = mon(bh)
    table = {"market": bm}
    for combo in (("CROWD", "TREND_LONG"), ("CROWD", "TREND_LONG_BIN"), ("CROWD", "K2C4", "TREND_LONG")):
        w = {k: 1 / sel[k].std() for k in combo}
        tot = sum(w.values())
        x = sum(X[k] * w[k] / tot for k in combo)
        x = x * (msel.std() / x[x.index < s20.SEL1].std())
        p = s20.periods(x)
        xs = x[x.index < s20.SEL1]
        h = (oe.sh(xs[xs.index < oe.HALF]), oe.sh(xs[xs.index >= oe.HALF]))
        ok = bool(p["selection"]["sharpe"] >= Mp["selection"]["sharpe"] + 0.05 and p["test"]["sharpe"] >= Mp["test"]["sharpe"] and h[0] >= mh[0] and h[1] >= mh[1]
                  and p["selection"]["max_dd_pct"] >= Mp["selection"]["max_dd_pct"] - 3)
        mm = mon(x)
        name = "+".join(combo)
        table[name] = mm
        up, dn = bm > 0, bm <= 0
        res["portfolios"][name] = dict(**p, halves=[round(v, 2) for v in h], weights={k: round(w[k] / tot, 3) for k in combo}, accepted=ok,
                                       up_month_avg=round(float(mm[up].mean()), 1), down_month_avg=round(float(mm[dn].mean()), 1),
                                       monthly_mean=round(float(mm.mean()), 1), positive_months=round(float((mm > 0).mean()), 2))
        r = res["portfolios"][name]
        print(f"{name:24s} sel {p['selection']['sharpe']} (h {r['halves']}) 11m {p['test']['sharpe']} ({p['test']['total_pct']}%) 3m {p['last3m'].get('total_pct')}% "
              f"dd {p['selection']['max_dd_pct']} | up-month avg {r['up_month_avg']}% down-month avg {r['down_month_avg']}% | weights {r['weights']} | accepted {ok}", flush=True)
    cm = mon(M)
    table["CROWD"] = cm
    up, dn = bm > 0, bm <= 0
    res["crowd_up_down"] = dict(up_month_avg=round(float(cm[up].mean()), 1), down_month_avg=round(float(cm[dn].mean()), 1), monthly_mean=round(float(cm.mean()), 1))
    print("CROWD alone: up-month avg", res["crowd_up_down"]["up_month_avg"], "% down-month avg", res["crowd_up_down"]["down_month_avg"], "% | 11m",
          Mp["test"]["total_pct"], "% 3m", Mp["last3m"]["total_pct"], "%", flush=True)
    T = pd.DataFrame(table).round(1)
    print(T.loc["2025-11":].to_string(), flush=True)
    res["monthly_last12"] = {str(k): v for k, v in T.loc["2025-11":].to_dict(orient="index").items()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_trend_long.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
