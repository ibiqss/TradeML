"""Gate audit part A (analysis/reports/audit_20261019/PLAN_gates.md): power and false positives of the five gate families used in the
2026-10-09 .. 10-19 plans, plus the pre-registered PAPER-WATCH tier, on the real calendar with synthetic candidates of known quality.

G1 standalone signal, G2 trade rule, G3 overlay on CROWD-F1, G4 portfolio addition, G5 liquidation-history overlay. For every family and
true quality: pass rate of the full rule, of each sub-condition, and the share of runs where that sub-condition alone killed the candidate
(all others passed). Usage: python tools/gate_audit.py OUT_DIR [--reps 1000]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import research_core as rc  # noqa: E402

A = math.sqrt(365)
LIQ0, LIQ1, LIQ2 = pd.Timestamp("2025-06-28", tz="UTC"), pd.Timestamp("2026-03-01", tz="UTC"), rc.END


def sr(x, m):
    v = x[m]
    return v.mean() / v.std() * A


def t4(rng, n):
    return rng.standard_t(4, n) / math.sqrt(2.0)  # unit variance


def holm_adj(p, others):
    """Holm-adjusted p of p among p + others (others: null p values)."""
    allp = np.sort(np.append(others, p))
    n = len(allp)
    adj = np.maximum.accumulate((n - np.arange(n)) * allp)
    return float(min(1.0, adj[np.searchsorted(allp, p, side="left")]))


def bh_pass(p, others, q):
    allp = np.sort(np.append(others, p))
    n = len(allp)
    ok = np.nonzero(allp <= q * np.arange(1, n + 1) / n)[0]
    return bool(len(ok)) and p <= allp[ok[-1]]


def tally(rows_conds):
    """rows_conds: list of dict cond -> bool (the 'rule' key = all rule conditions). Returns pass rates and sole-killer shares."""
    keys = [k for k in rows_conds[0] if not k.startswith("_")]
    rule = [k for k in keys if k not in ("PAPER_WATCH",)]
    n = len(rows_conds)
    out = dict(RULE=round(sum(all(r[k] for k in rule) for r in rows_conds) / n, 3),
               PAPER_WATCH=round(sum(r["PAPER_WATCH"] for r in rows_conds) / n, 3) if "PAPER_WATCH" in keys else None,
               ACCEPT_OR_WATCH=round(sum(all(r[k] for k in rule) or r.get("PAPER_WATCH", False) for r in rows_conds) / n, 3),
               marginal={k: round(sum(r[k] for r in rows_conds) / n, 3) for k in rule},
               sole_killer={k: round(sum((not r[k]) and all(r[j] for j in rule if j != k) for r in rows_conds) / n, 3) for k in rule})
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    reps = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 1000
    X = rc.sleeves()
    X = X[(X.index >= rc.SEL0) & (X.index < rc.END)]
    idx = X.index
    sel, tst = (idx < rc.SEL1), (idx >= rc.SEL1)
    h1, h2 = sel & (idx < rc.HALF), sel & (idx >= rc.HALF)
    allm = np.ones(len(idx), bool)
    T_sel, T_all = sel.sum() / 365, len(idx) / 365
    crowd = X["CROWD_F1"].to_numpy()
    cz = (crowd - crowd.mean()) / crowd.std()
    n = len(idx)
    rng = np.random.default_rng(20261019)
    res = dict(schema_version="gate_audit_v1", reps=reps, calendar=dict(selection_years=round(T_sel, 2), test_days=int(tst.sum())), families={})
    sd = 0.02

    # ---------------- G1 standalone signal
    g1 = []
    for rho in (0.0, 0.3):
        for N in (2, 16):
            for S in (0.0, 0.5, 0.8, 1.0, 1.5, 2.0):
                rows = []
                for _ in range(reps):
                    c = sd * (rho * cz + math.sqrt(1 - rho ** 2) * t4(rng, n)) + S * sd / A
                    s_sel = sr(c, sel)
                    p = 1 - norm.cdf(s_sel * math.sqrt(T_sel))
                    nulls = rng.uniform(size=N - 1)
                    comb = 0.7 * crowd[sel] / crowd[sel].std() + 0.3 * c[sel] / c[sel].std()
                    s_all = sr(c, allm)
                    p_all = 1 - norm.cdf(s_all * math.sqrt(T_all))
                    r = dict(sel_ge_0_7=s_sel >= 0.7, halves_pos=sr(c, h1) > 0 and sr(c, h2) > 0, test_pos=sr(c, tst) > 0, shift_p=p <= 0.05,
                             holm=holm_adj(p, nulls) <= 0.10, corr_lt_0_3=abs(np.corrcoef(c[sel], crowd[sel])[0, 1]) < 0.3,
                             adds_30pct=comb.mean() / comb.std() * A > sr(crowd, sel))
                    r["PAPER_WATCH"] = (p_all <= 0.10 and bh_pass(p_all, rng.uniform(size=N - 1), 0.20) and sr(c, h1) >= 0 and sr(c, h2) >= 0
                                        and sr(c, tst) >= 0)
                    rows.append(r)
                g1.append(dict(rho=rho, N=N, true_sharpe=S, **tally(rows)))
                print("G1", g1[-1]["rho"], N, S, g1[-1]["RULE"], g1[-1]["PAPER_WATCH"], flush=True)
    res["families"]["G1_standalone"] = g1

    # ---------------- G2 trade rule (40 trades / year, t(4) trade returns; annualised Sharpe of the sleeve = mu / s * sqrt(40))
    g2 = []
    ntr = 40
    days = np.arange(n)
    for N in (4, 24):
        for S in (0.0, 0.5, 0.8, 1.0, 1.5, 2.0):
            rows = []
            for _ in range(reps):
                k = rng.poisson(ntr * n / 365)
                at = np.sort(rng.choice(days, size=k, replace=False))
                r_ = S / math.sqrt(ntr) + t4(rng, k)          # per-trade: mean mu, sd 1 (scale free)
                ms, mh1, mh2, mt = sel[at], h1[at], h2[at], tst[at]

                def tt(m):
                    v = r_[m]
                    return v.mean() / (v.std() / math.sqrt(len(v))) if len(v) > 2 else float("nan")
                t_sel = tt(ms)
                p = 1 - norm.cdf(t_sel)
                p_all = 1 - norm.cdf(tt(np.ones(k, bool)))
                r = dict(n30=ms.sum() >= 30, mean_pos=r_[ms].mean() > 0, t_ge_2=t_sel >= 2, halves_pos=r_[mh1].mean() > 0 and r_[mh2].mean() > 0,
                         test_pos=r_[mt].mean() > 0, random_p=p <= 0.05, holm=holm_adj(p, rng.uniform(size=N - 1)) <= 0.10)
                r["PAPER_WATCH"] = (p_all <= 0.10 and bh_pass(p_all, rng.uniform(size=N - 1), 0.20) and r_[mh1].mean() >= 0 and r_[mh2].mean() >= 0
                                    and r_[mt].mean() >= 0)
                rows.append(r)
            g2.append(dict(N=N, true_sharpe=S, **tally(rows)))
            print("G2", N, S, g2[-1]["RULE"], g2[-1]["PAPER_WATCH"], flush=True)
    res["families"]["G2_trade_rule"] = g2

    # ---------------- G3 overlay on CROWD-F1 and G5 liquidation-history overlay
    sb = crowd.std()
    SRb = crowd.mean() / sb  # daily
    liqK = (idx >= LIQ0) & (idx < LIQ1)
    liqT = (idx >= LIQ1) & (idx < LIQ2)
    g3, g5 = [], []
    for k in (0.3, 0.6):
        sa = k * sb
        for d in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5):
            mu_a = (SRb + d / A) * math.sqrt(sb ** 2 + sa ** 2) - crowd.mean()
            rows3, rows5 = [], []
            for _ in range(reps):
                v = crowd + mu_a + sa * t4(rng, n)
                g = {m: sr(v, mm) - sr(crowd, mm) for m, mm in (("sel", sel), ("tst", tst), ("h1", h1), ("h2", h2), ("all", allm), ("K", liqK), ("T", liqT))}
                r = dict(sel_gain=g["sel"] >= 0.05, test_gain=g["tst"] >= 0.05, halves_not_worse=g["h1"] >= 0 and g["h2"] >= 0)
                r["PAPER_WATCH"] = g["all"] >= 0.05 and g["h1"] >= 0 and g["h2"] >= 0 and g["tst"] >= 0
                rows3.append(r)
                kt = (idx >= LIQ0) & (idx < LIQ2)
                gp = sr(v, kt) - sr(crowd, kt)
                rows5.append(dict(kurma_gain=g["K"] >= 0.05, test_gain=g["T"] >= 0.05, PAPER_WATCH=gp >= 0.05 and g["K"] >= 0 and g["T"] >= 0))
            g3.append(dict(vol_ratio=k, true_gain=d, **tally(rows3)))
            g5.append(dict(vol_ratio=k, true_gain=d, **tally(rows5)))
            print("G3/G5", k, d, g3[-1]["RULE"], g3[-1]["PAPER_WATCH"], g5[-1]["RULE"], g5[-1]["PAPER_WATCH"], flush=True)
    res["families"]["G3_overlay"] = g3
    res["families"]["G5_liquidation_overlay"] = g5

    # ---------------- G4 portfolio addition to CROWD-F1 + K2C4 + TREND_LONG
    Xn = X.to_numpy()
    w0 = np.array([1 / Xn[sel, j].std() for j in range(Xn.shape[1])])
    base = Xn @ (w0 / w0.sum())
    g4 = []
    for S in (0.0, 0.5, 0.8, 1.0, 1.5):
        rows = []
        for _ in range(reps):
            c = sd * t4(rng, n) + S * sd / A
            Y = np.column_stack([Xn, c])
            w = np.array([1 / Y[sel, j].std() for j in range(Y.shape[1])])
            P = Y @ (w / w.sum())
            g = {m: sr(P, mm) - sr(base, mm) for m, mm in (("sel", sel), ("tst", tst), ("h1", h1), ("h2", h2), ("all", allm))}
            r = dict(sel_gain=g["sel"] >= 0.05, test_gain=g["tst"] >= 0.05)
            r["PAPER_WATCH"] = g["all"] >= 0.05 and g["h1"] >= 0 and g["h2"] >= 0 and g["tst"] >= 0
            rows.append(r)
        g4.append(dict(true_sharpe=S, **tally(rows)))
        print("G4", S, g4[-1]["RULE"], g4[-1]["PAPER_WATCH"], flush=True)
    res["families"]["G4_portfolio"] = g4
    (out / "gate_audit.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
