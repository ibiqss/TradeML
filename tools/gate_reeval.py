"""Gate audit part D (analysis/reports/audit_20261019/PLAN_gates.md): accepted and near-miss candidates re-tested with paired statistics.

Overlays (a variant of a base sleeve): pooled Sharpe gain with a paired stationary block bootstrap (mean block 10 days, 2000 draws, base and
variant resampled on the same days): 90 % interval and P(gain <= 0). Standalone sleeves: pooled Sharpe, one-sided p, PAPER-WATCH rule, and the
gain when added at equal risk to the sleeves available over the same window (paired bootstrap as above).
Inputs: research_core (CROWD BASE / F1, K2C4, TREND_LONG) and the series exported by liquidation_sleeves, crowd_risk_layer, in_long_robust
into raw/reeval. Usage: python tools/gate_reeval.py RAW_REEVAL_DIR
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
LIQ_SPLIT = pd.Timestamp("2026-03-01", tz="UTC")


def sr(x):
    x = np.asarray(x, float)
    return float(x.mean() / x.std() * A) if len(x) > 20 and x.std() > 0 else float("nan")


def blocks(n, rng, mean_block=10):
    """Stationary bootstrap index (Politis-Romano)."""
    idx = np.empty(n, int)
    i = rng.integers(n)
    for k in range(n):
        idx[k] = i
        i = rng.integers(n) if rng.random() < 1 / mean_block else (i + 1) % n
    return idx


def paired_gain(b, v, reps=2000, seed=7):
    b, v = np.asarray(b, float), np.asarray(v, float)
    rng = np.random.default_rng(seed)
    g = sr(v) - sr(b)
    bs = np.array([sr(v[ix]) - sr(b[ix]) for ix in (blocks(len(b), rng) for _ in range(reps))])
    return dict(gain=round(g, 3), ci90=[round(float(np.quantile(bs, 0.05)), 3), round(float(np.quantile(bs, 0.95)), 3)],
                p_gain_le_0=round(float((bs <= 0).mean()), 3))


def split_gains(b, v, masks):
    return {k: round(sr(v[m]) - sr(b[m]), 3) for k, m in masks.items()}


def eq_risk(df, mask):
    w = {c: 1 / df.loc[mask, c].std() for c in df}
    tot = sum(w.values())
    return sum(df[c] * w[c] / tot for c in df)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    raw = Path(sys.argv[1])
    res = dict(schema_version="gate_reeval_v1", overlays={}, standalone={})
    X = rc.sleeves("REAL_USDT_BNB")
    X = X[(X.index >= rc.SEL0) & (X.index < rc.END)]
    idx = X.index
    full = dict(h1=idx < rc.HALF, h2=(idx >= rc.HALF) & (idx < rc.SEL1), test=idx >= rc.SEL1)

    def overlay(name, b, v, masks, note):
        b, v = b.align(v, join="inner")
        b, v = b.fillna(0.0), v.fillna(0.0)
        v = v * (b.std() / v.std())  # risk-equalised (Sharpe is scale free; kept for the PnL view)
        m = {k: mm[: len(b)] if isinstance(mm, np.ndarray) else mm.reindex(b.index).to_numpy() for k, mm in masks.items()}
        r = dict(note=note, pooled=paired_gain(b.to_numpy(), v.to_numpy()), by_period=split_gains(b.to_numpy(), v.to_numpy(), m),
                 base_sharpe=round(sr(b), 2), variant_sharpe=round(sr(v), 2), days=int(len(b)))
        res["overlays"][name] = r
        print(name, r, flush=True)

    fm = {k: pd.Series(v, index=idx) for k, v in full.items()}
    base = rc.crowd(0.5, "REAL_USDT_BNB").reindex(idx).fillna(0.0)
    overlay("F1_vs_BASE (CROWD threshold 0.75)", base, X["CROWD_F1"], fm, "accepted 2026-10-18 by the +0.05 overlay rule")

    rl = raw / "crowd_risk_layer_series.parquet"
    if rl.exists():
        R = pd.read_parquet(rl)
        rm = {k: pd.Series(v, index=idx).reindex(R.index).fillna(False) for k, v in full.items()}
        for c in ("R1", "R2", "R3"):
            overlay(f"{c}_vs_F1 (risk layer)", R["F1"], R[c], rm, "R2 trimmed DD, not accepted on Sharpe")

    ls = raw / "liquidation_sleeves_series.parquet"
    if ls.exists():
        L = pd.read_parquet(ls)
        lm = dict(kurma=pd.Series(L.index < LIQ_SPLIT, index=L.index), test=pd.Series(L.index >= LIQ_SPLIT, index=L.index))
        overlay("S2_vs_TREND_LONG (squeeze boost, 16 months)", L["TREND_LONG"], L["TREND_SQUEEZE"], lm, "accepted by the 16-month overlay rule")
        kur = L.index < LIQ_SPLIT
        for c in ("C1", "C1a"):
            x = L[c]
            s = sr(x)
            T = len(x) / 365
            p = 1 - norm.cdf(s * math.sqrt(T))
            r = dict(sharpe_pooled=round(s, 2), p_one_sided=round(float(p), 3), kurma=round(sr(x[kur]), 2), test=round(sr(x[~kur]), 2),
                     corr={k: round(float(x.corr(L[k])), 2) for k in ("CROWD_F1", "K2C4", "TREND_LONG")})
            for bname, cols in (("TREND_LONG", ["TREND_LONG"]), ("trio", ["CROWD_F1", "K2C4", "TREND_LONG"])):
                B = eq_risk(L[cols], kur)
                P = eq_risk(L[cols + [c]], kur)
                r[f"add_to_{bname}"] = dict(pooled=paired_gain(B.to_numpy(), (P * (B.std() / P.std())).to_numpy()),
                                            by_period=split_gains(B.to_numpy(), P.to_numpy(), {k: v.to_numpy() for k, v in lm.items()}))
            res["standalone"][c] = r
            print(c, r, flush=True)

    il = raw / "in_long_robust_series.parquet"
    if il.exists():
        Iv = pd.read_parquet(il)
        Iv = Iv[(Iv.index >= rc.SEL0) & (Iv.index < rc.END)]
        im = {k: pd.Series(v, index=idx).reindex(Iv.index).fillna(False).to_numpy() for k, v in full.items()}
        sel = Iv.index < rc.SEL1
        for c in [k for k in Iv if k.startswith("IN_LONG")]:
            x = Iv[c]
            s = sr(x)
            p = 1 - norm.cdf(s * math.sqrt(len(x) / 365))
            r = dict(sharpe_pooled=round(s, 2), p_one_sided=round(float(p), 3), by_period={k: round(sr(x[m]), 2) for k, m in im.items()},
                     corr={k: round(float(x.corr(Iv[k])), 2) for k in ("CROWD", "K2C4", "TREND_LONG")})
            B = eq_risk(Iv[["CROWD", "K2C4", "TREND_LONG"]], sel)
            P = eq_risk(Iv[["CROWD", "K2C4", "TREND_LONG", c]], sel)
            P = P * (B.std() / P.std())
            r["add_to_trio"] = dict(pooled=paired_gain(B.to_numpy(), P.to_numpy()), by_period=split_gains(B.to_numpy(), P.to_numpy(), im))
            mix = 0.5 * x / x[sel].std() + 0.5 * Iv["TREND_LONG"] / Iv.loc[sel, "TREND_LONG"].std()
            P2 = eq_risk(pd.DataFrame(dict(C=Iv["CROWD"], K=Iv["K2C4"], M=mix)), sel)
            P2 = P2 * (B.std() / P2.std())
            r["trend_mix_vs_trio"] = dict(pooled=paired_gain(B.to_numpy(), P2.to_numpy()), by_period=split_gains(B.to_numpy(), P2.to_numpy(), im))
            res["standalone"][c] = r
            print(c, r, flush=True)
    (raw / "gate_reeval.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
