"""How often do our acceptance rules pass a candidate whose true Sharpe is known? (2026-10-19 audit, critique item 4)

Synthetic daily candidates with true annual Sharpe S in {0, 0.5, 0.8, 1.0, 1.5}, fat tails (Student t, 4 df), correlation rho with CROWD-F1
in {0, 0.3}, over the real calendar (selection 2022-03 -> 2025-10, test = last 11 months). Rules:
  STANDALONE: selection Sharpe >= 0.7, both halves > 0, test Sharpe > 0.
  PORTFOLIO:  adding the candidate at equal risk to CROWD-F1 + K2C4 + TREND_LONG raises Sharpe by >= 0.05 in selection AND test.
  PORTFOLIO_POOLED: the same, but one pooled gain over selection + test >= 0.05 (one test instead of two).
  WATCHLIST: standalone Sharpe > 0 in both halves and in test (a "paper candidate" filter, no level threshold).
Usage: python tools/gate_power_core.py OUT_DIR [--reps 500]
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
import research_core as rc  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    reps = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 500
    X = rc.sleeves()
    X = X[(X.index >= rc.SEL0) & (X.index < rc.END)]
    sel = X.index < rc.SEL1
    tst = ~sel
    h1, h2 = sel & (X.index < rc.HALF), sel & (X.index >= rc.HALF)
    crowd = X["CROWD_F1"]
    cz = ((crowd - crowd.mean()) / crowd.std()).to_numpy()
    w0 = rc.equal_risk(X, sel)
    base = sum(X[c] * w0[c] for c in X)
    b_sel, b_tst, b_all = rc.sharpe(base[sel]), rc.sharpe(base[tst]), rc.sharpe(base)
    rng = np.random.default_rng(20261019)
    n = len(X)
    res = dict(schema_version="gate_power_core_v1", reps=reps, base_portfolio=dict(selection=round(b_sel, 2), test=round(b_tst, 2)), rows=[])
    for rho in (0.0, 0.3):
        for S in (0.0, 0.5, 0.8, 1.0, 1.5):
            hits = dict(STANDALONE=0, PORTFOLIO=0, PORTFOLIO_POOLED=0, WATCHLIST=0)
            for _ in range(reps):
                e = rng.standard_t(4, n) / math.sqrt(2.0)          # unit-variance t(4)
                z = rho * cz + math.sqrt(1 - rho ** 2) * e
                daily_sd = 0.02
                cand = pd.Series(daily_sd * z + S * daily_sd / math.sqrt(365), index=X.index)
                s_sel, s_tst = rc.sharpe(cand[sel]), rc.sharpe(cand[tst])
                s_h1, s_h2 = rc.sharpe(cand[h1]), rc.sharpe(cand[h2])
                if s_sel >= 0.7 and s_h1 > 0 and s_h2 > 0 and s_tst > 0:
                    hits["STANDALONE"] += 1
                if s_h1 > 0 and s_h2 > 0 and s_tst > 0:
                    hits["WATCHLIST"] += 1
                Y = X.assign(C=cand)
                w = rc.equal_risk(Y, sel)
                P = sum(Y[c] * w[c] for c in Y)
                P = P * (base[sel].std() / P[sel].std())
                p_sel, p_tst, p_all = rc.sharpe(P[sel]), rc.sharpe(P[tst]), rc.sharpe(P)
                if p_sel >= b_sel + 0.05 and p_tst >= b_tst + 0.05:
                    hits["PORTFOLIO"] += 1
                if p_all >= b_all + 0.05:
                    hits["PORTFOLIO_POOLED"] += 1
            row = dict(rho=rho, true_sharpe=S, **{k: round(v / reps, 3) for k, v in hits.items()})
            res["rows"].append(row)
            print(row, flush=True)
    (out / "gate_power_core.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
