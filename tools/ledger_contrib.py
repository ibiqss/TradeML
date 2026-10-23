"""Rejection ledger R2, portfolio contribution of the standalone PAPER-WATCH candidates (PLAN_ledger.md; RESEARCH_PROTOCOL 2026-10-23 rule 2).

Candidates: OUT_FLUSH BASE 24 h (money_flow; daily book = trade nets on the entry day / 3, as money_flow), spot-whale family rows that passed the
tiered rule (spot_whales_series.parquet). Each is added at equal risk to CROWD-F1 + K2C4 (research_core, REAL_USDT_BNB); full-period Sharpe gain
with the paired block bootstrap, gains by period, correlations, and research_core.contribution.
Usage: python tools/ledger_contrib.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import research_core as rc  # noqa: E402
from gate_reeval import paired_gain, split_gains  # noqa: E402

CANDIDATES = ("C3D_flow_N24|H1", "C3D_flow_N72|H3", "WH_w10_N24|H3", "K2_SMART_VS_RETAIL|H1", "K2_SMART_VS_RETAIL|H3")


def out_flush_book(lab):
    import crowd_context_all as ca
    import crowd_stack_robust as sr
    import money_flow as mf
    grid = lab.grid
    dec = (grid.hour % 4 == 0) & (grid >= sr.START) & (grid < sr.END - pd.Timedelta(hours=25))
    idx = np.where(dec)[0]
    rows = []
    for s in ca.REF:
        F = mf.features(s, lab)
        sv = mf.signal("OUT_FLUSH", F)
        c = F["close"].to_numpy()
        fcum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(F["fund"].to_numpy()))])
        busy = -1
        for i in idx:
            if sv[i] != 0 and np.isfinite(sv[i]) and i >= busy and np.isfinite(c[i]) and np.isfinite(c[i + 24]):
                n = sv[i] * (c[i + 24] / c[i] - 1) - sv[i] * (fcum[i + 25] - fcum[i + 1]) - 2 * mf.COST
                rows.append((grid[i].floor("D"), n / 3))
                busy = i + 24
    return pd.Series([r[1] for r in rows], index=pd.DatetimeIndex([r[0] for r in rows])).groupby(level=0).sum()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    import crowd_stack_robust as sr
    X = rc.sleeves("REAL_USDT_BNB")
    X = X[(X.index >= rc.SEL0) & (X.index < rc.END)]
    idx = X.index
    sel = idx < rc.SEL1
    masks = dict(h1=idx < rc.HALF, h2=(idx >= rc.HALF) & sel, test=~sel)
    B = rc.combine(X, ("CROWD_F1", "K2C4"), sel)
    cands = {"OUT_FLUSH_BASE_24h": out_flush_book(sr.Lab())}
    W = pd.read_parquet(out / "spot_whales_series.parquet")
    cands.update({k: W[k] for k in CANDIDATES})
    res = {}
    for name, x in cands.items():
        x = x.reindex(idx).fillna(0.0)
        Y = X[["CROWD_F1", "K2C4"]].assign(C=x)
        P = rc.combine(Y, ("CROWD_F1", "K2C4", "C"), sel, scale_to=B)
        w = rc.equal_risk(Y, sel)
        r = dict(standalone={k: v.get("sharpe") for k, v in rc.periods(x).items()}, corr={c: round(float(x[sel].corr(X.loc[sel, c])), 2) for c in X},
                 weight_in_equal_risk=round(w["C"], 3), active_days=round(float((x != 0).mean()), 3),
                 add_to_CROWD_F1_K2C4=dict(pooled=paired_gain(B.to_numpy(), P.to_numpy()), by_period=split_gains(B.to_numpy(), P.to_numpy(), masks)))
        res[name] = r
        print(name, json.dumps(r), flush=True)
    (out / "ledger_contrib.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
