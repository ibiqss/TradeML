"""POST-HOC diagnostics for agent_vol_20261013 (written after test results were seen; not part of the plan).

Decomposes the C/vrp regime switch into its mean-reversion (VRP<0) and trend (VRP>=0) legs, checks concentration,
and runs the MR leg alone. Usage: python tools/agent_vol_posthoc.py OUT_JSON
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from agent_vol_study import LAST3, SEL, SYMS, TEST, book, prepare, signals, stats


def cut(x, lo, hi):
    return x[(x.index >= pd.Timestamp(lo, tz="UTC")) & (x.index < pd.Timestamp(hi, tz="UTC"))]


def main(out):
    hourly, daily = prepare()
    res = {}
    for L in ("72h", "7d"):
        sig, vc = signals(daily, "C", dict(state="vrp", L=L))
        r, W, P = book(daily, sig, vc)
        mr_mask = pd.DataFrame({s: daily[s]["vrp"] < 0 for s in SYMS})
        leg = {}
        for name, (lo, hi) in dict(sel=SEL, test=TEST, last3=LAST3).items():
            Pw = cut(P, lo, hi)
            m = mr_mask.reindex(Pw.index).fillna(False)
            leg[name] = dict(mr_leg_sum_pct=round(float((Pw.where(m, 0).sum(axis=1) / 3).sum() * 100), 1),
                             trend_leg_sum_pct=round(float((Pw.where(~m, 0).sum(axis=1) / 3).sum() * 100), 1),
                             mr_share_of_coin_days=round(float(m.to_numpy().mean()), 2))
            rr = cut(r, lo, hi)
            top = rr.sort_values(ascending=False)
            leg[name]["top5_days_sum_pct"] = round(float(top.iloc[:5].sum() * 100), 1)
            leg[name]["total_sum_pct"] = round(float(rr.sum() * 100), 1)
        # MR leg alone (flat when VRP >= 0)
        sig_mr = {s: sig[s].where(mr_mask[s], 0.0) for s in SYMS}
        r2, W2, P2 = book(daily, sig_mr, vc)
        leg["mr_alone"] = {k: stats(r2, W2, P2, *w) for k, w in dict(sel=SEL, test=TEST, last3=LAST3).items()}
        # monthly returns in test for the full switch book
        mo = cut(r, *TEST).groupby(cut(r, *TEST).index.strftime("%Y-%m")).apply(lambda x: round(float((1 + x).prod() - 1) * 100, 1))
        leg["test_monthly_pct"] = mo.to_dict()
        res[f"C_vrp_{L}"] = leg
    # how often VRP<0 per coin per year
    res["vrp_neg_share_by_year"] = {s: daily[s]["vrp"].lt(0).groupby(daily[s].index.year).mean().round(2).to_dict() for s in SYMS}
    # A0 reference monthly in test
    sig, vc = signals(daily, "A", dict(vol="RV", sides="both", ref=True))
    r, W, P = book(daily, sig, vc)
    rt = cut(r, *TEST)
    res["A0_test_monthly_pct"] = rt.groupby(rt.index.strftime("%Y-%m")).apply(lambda x: round(float((1 + x).prod() - 1) * 100, 1)).to_dict()
    doc = dict(status="POST_HOC_DIAGNOSTIC_NOT_SELECTION", results=res)
    open(out, "w").write(json.dumps(doc, indent=1, default=str))
    print(json.dumps(doc, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
