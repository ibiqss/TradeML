"""Equal-risk portfolios of CROWD with TREND (TSMOM), K2/C4 and C3 sleeves; correlations and portfolio Sharpe vs CROWD alone.

Plan: analysis/reports/crowd_risk_20261015/PLAN_portfolio_sleeves.md (written before results).
Usage: python tools/portfolio_sleeves.py OUT_DIR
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
import crowd_variants as cv  # noqa: E402
import k2c4_core as core  # noqa: E402
import k2c4_reeval as kr  # noqa: E402
import options_edge as oe  # noqa: E402
import spot_whales_c3 as sw  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    days, grid = lab.days, lab.grid
    M = lab.p3(1, 0, 0, 0)
    S = {"CROWD": M}
    # TREND
    parts = []
    for s in ca.REF:
        f = lab.fr[s]
        c = f["close"].reindex(days)
        vol = c.pct_change().rolling(30, min_periods=20).std() * math.sqrt(365)
        w = (f["tsmom"].reindex(days) * (0.20 / vol).clip(upper=2.0)).fillna(0.0)
        n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
        parts.append(s20.win(n, sr.START, sr.END))
    S["TREND"] = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
    # K2C4 (forward spec holds)
    data = kr.load()
    items = []
    for s, a in data.items():
        for d in core.decisions(a, a["_index"], s):
            items.append((d, a))
    trades, _ = core.execute(items, {"K2": 168, "C4": 72}, start=sr.START)
    trades = [t for t in trades if t["status"] != "PENDING"]
    S["K2C4"] = kr.daily_mtm(trades, data).reindex(M.index).fillna(0.0)
    print("K2C4 trades", len(trades), "by playbook", pd.Series([t["playbook"] for t in trades]).value_counts().to_dict(), flush=True)
    # C3
    parts = []
    for s in ca.REF:
        zs = sw.daily_feats(sw.hourly("microstructure_spot", s)[0], days, 24)["flow"]
        zp = sw.daily_feats(sw.hourly("microstructure", s)[0], days, 24)["flow"]
        d = np.sign(zs)
        w = d.where((zs * d >= 1) & (zp * d <= -1), 0.0).fillna(0.0)
        parts.append(s20.win(s20.alt_book(lab.fr[s], w.reindex(grid).to_numpy(), cv.COST), sr.START, sr.END))
    S["C3"] = pd.concat(parts, axis=1).fillna(0).mean(axis=1)
    X = pd.DataFrame(S).reindex(M.index).fillna(0.0)
    sel = X[X.index < s20.SEL1]
    res = dict(schema_version="portfolio_sleeves_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY",
               sleeves={k: dict(**s20.periods(X[k]), yearly={str(y): round(oe.sh(X[k][X.index.year == y]), 2) for y in range(2022, 2027)}) for k in X},
               corr_selection=sel.corr().round(2).to_dict(), corr_last11m=X[X.index >= s20.SEL1].corr().round(2).to_dict(), portfolios={})
    for k in X:
        p = res["sleeves"][k]
        print(f"sleeve {k:6s} sel sh {p['selection'].get('sharpe')} 11m {p['test'].get('sharpe')} dd {p['selection'].get('max_dd_pct')} | {p['yearly']}", flush=True)
    print("corr (selection):\n", sel.corr().round(2).to_string(), flush=True)
    print("corr (last 11m):\n", X[X.index >= s20.SEL1].corr().round(2).to_string(), flush=True)
    Mp = res["sleeves"]["CROWD"]
    msel = M[M.index < s20.SEL1]
    mh = (oe.sh(msel[msel.index < oe.HALF]), oe.sh(msel[msel.index >= oe.HALF]))
    for combo in (("CROWD", "TREND"), ("CROWD", "K2C4"), ("CROWD", "C3"), ("CROWD", "TREND", "K2C4"), ("CROWD", "TREND", "K2C4", "C3")):
        w = {k: 1 / sel[k].std() for k in combo}
        tot = sum(w.values())
        x = sum(X[k] * w[k] / tot for k in combo)
        x = x * (msel.std() / x[x.index < s20.SEL1].std())
        p = s20.periods(x)
        xs = x[x.index < s20.SEL1]
        h = (oe.sh(xs[xs.index < oe.HALF]), oe.sh(xs[xs.index >= oe.HALF]))
        ok = bool(p["selection"]["sharpe"] >= Mp["selection"]["sharpe"] + 0.10 and p["test"]["sharpe"] >= Mp["test"]["sharpe"] and h[0] >= mh[0] and h[1] >= mh[1]
                  and p["selection"]["max_dd_pct"] >= Mp["selection"]["max_dd_pct"] - 3)
        name = "+".join(combo)
        res["portfolios"][name] = dict(**p, halves=[round(v, 2) for v in h], risk_weights={k: round(w[k] / tot, 3) for k in combo}, accepted=ok,
                                       yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
        r = res["portfolios"][name]
        print(f"{name:26s} sel {p['selection']['sharpe']} (h {r['halves']}) 11m {p['test']['sharpe']} 3m {p['last3m'].get('total_pct')}% dd {p['selection']['max_dd_pct']} "
              f"| weights {r['risk_weights']} | accepted {ok} | {r['yearly']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "portfolio_sleeves.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
