"""CROWD whipsaw / trend-against filters F1 (|z| >= 0.75), F2 (no counter-TSMOM), F3 (both) vs BASE, risk-matched; plus CROWD + K2C4 portfolio.

Plan: analysis/reports/loss_postmortem_20261018/PLAN_crowd_filters.md (commit 3cd37b90).
Usage: python tools/crowd_filters.py OUT_DIR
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
import k2c4_core as core  # noqa: E402
import k2c4_reeval as kr  # noqa: E402
import options_edge as oe  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ce.MAKER, ce.FALLBACK, core.COST = 0.00018, 0.0005, 0.001
    lab = sr.Lab()
    days = lab.days

    def book(rule):
        parts, ntr = [], 0
        for s in ca.REF:
            f = lab.fr[s]
            w = lab.w[s].fillna(0.0)
            z = f["z24"].reindex(days).abs()
            ts = np.sign(f["tsmom"].reindex(days))
            if rule in ("F1", "F3"):
                w = w.where(z >= 0.75, 0.0)
            if rule in ("F2", "F3"):
                w = w.where(~(ts * np.sign(w) < 0), 0.0)
            sd = np.sign(w)
            ntr += int(((sd != sd.shift()) & (sd != 0)).sum())
            n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        return pd.concat(parts, axis=1).fillna(0).sum(axis=1), ntr

    B, nb = book("BASE")
    bsel = B[B.index < s20.SEL1]
    data = kr.load()
    items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
    tr, _ = core.execute(items, {"K2": 168, "C4": 72}, start=sr.START)
    K = kr.daily_mtm([t for t in tr if t["status"] != "PENDING"], data).reindex(B.index).fillna(0.0)
    res = dict(schema_version="crowd_filters_v1", plan="analysis/reports/loss_postmortem_20261018/PLAN_crowd_filters.md", rows={})

    def row(x, ntr):
        x = x * (bsel.std() / x[x.index < s20.SEL1].std())
        xs = x[x.index < s20.SEL1]
        p = s20.periods(x)
        X = pd.DataFrame(dict(C=x, K=K))
        sel = X[X.index < s20.SEL1]
        w = {k: 1 / sel[k].std() for k in X}
        tot = sum(w.values())
        P = sum(X[k] * w[k] / tot for k in X)
        P = P * (bsel.std() / P[P.index < s20.SEL1].std())
        return x, dict(**p, halves=[round(oe.sh(xs[xs.index < oe.HALF]), 2), round(oe.sh(xs[xs.index >= oe.HALF]), 2)], trades=ntr,
                       yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)}, with_k2c4=s20.periods(P))

    _, base = row(B, nb)
    res["rows"]["BASE"] = base
    for rule in ("F1", "F2", "F3"):
        x, ntr = book(rule)
        _, r = row(x, ntr)
        r["accepted"] = bool(r["selection"]["sharpe"] >= base["selection"]["sharpe"] + 0.05 and r["test"]["sharpe"] >= base["test"]["sharpe"] + 0.05
                             and all(a >= b for a, b in zip(r["halves"], base["halves"])))
        res["rows"][rule] = r
    for k, r in res["rows"].items():
        print(f"{k:5s} trades {r['trades']:4d} | sel {r['selection']['sharpe']} (h {r['halves']}) DD {r['selection']['max_dd_pct']} | 11m {r['test']['sharpe']} "
              f"({r['test']['total_pct']}%) DD {r['test']['max_dd_pct']} | 3m {r['last3m'].get('total_pct')}% | yearly {r['yearly']} | +K2C4 sel "
              f"{r['with_k2c4']['selection']['sharpe']} 11m {r['with_k2c4']['test']['sharpe']} | accepted {r.get('accepted')}", flush=True)
    (out / "crowd_filters.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
