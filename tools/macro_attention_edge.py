"""Independent daily edges from cross-asset macro (FRED) and retail attention (Wikipedia pageviews): M1-M6, A1-A2.

Plan: analysis/reports/crowd_risk_20261015/PLAN_macro_attention_edge.md (written before results).
Usage: python tools/macro_attention_edge.py OUT_DIR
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
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_variants as cv  # noqa: E402
import options_edge as oe  # noqa: E402

SNAP = ROOT / "data/snapshots/macro_attention_20261016"
WIKI = dict(BTC="wiki_Bitcoin", ETH="wiki_Ethereum", SOL="wiki_Solana")
STALE = pd.Timedelta(days=5)


def load(name):
    f = pd.read_parquet(SNAP / f"{name}.parquet")
    f["known_at"] = pd.to_datetime(f["known_at"], utc=True)
    return f.sort_values("date").reset_index(drop=True)


def on_days(f, col, days, fresh_only=False):
    """As-of value at each 00:00 decision; NaN when older than STALE; fresh_only keeps only days whose value became known that day."""
    s = pd.Series(f[col].to_numpy(), index=f["known_at"]).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    t = pd.Series(s.index, index=s.index)
    idx = s.index.union(days)
    v, kt = s.reindex(idx).ffill().reindex(days), t.reindex(idx).ffill().reindex(days)
    age = days.to_series(index=days) - kt
    v = v.where(age <= STALE)
    if fresh_only:
        v = v.where(age < pd.Timedelta(days=1))
    return v


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    days, grid = lab.days, lab.grid
    M = lab.p3(1, 0, 0, 0)
    close = {s: lab.fr[s]["close"].reindex(days) for s in ca.REF}
    nas = load("fred_NASDAQCOM")
    nas["r1"] = np.log(nas["value"]).diff()
    nas["z1"] = oe.z90(nas["r1"])
    nas["r5z"] = oe.z90(np.log(nas["value"]).diff(5))
    vix = load("fred_VIXCLS")
    vix["z1"] = oe.z90(np.log(vix["value"]).diff())
    hy = load("fred_BAMLH0A0HYM2")
    hy["z5"] = oe.z90(hy["value"].diff(5))
    real = load("fred_DFII10")
    real["z20"] = oe.z90(real["value"].diff(20))
    usd = load("fred_DTWEXBGS")
    usd["z20"] = oe.z90(np.log(usd["value"]).diff(20))
    Z = {}
    for s in ca.REF:
        w = load(WIKI[s])
        w["attn"] = np.log(w["value"].rolling(7, min_periods=7).mean() / w["value"].rolling(90, min_periods=60).mean())
        w["attn_z"] = oe.z90(w["attn"])
        r5 = oe.z90(np.log(close[s]).diff(5))
        r7 = np.log(close[s]).diff(7)
        Z[s] = dict(M1_EQ_LEAD=on_days(nas, "z1", days, fresh_only=True), M2_VIX=on_days(vix, "z1", days, fresh_only=True),
                    M3_HY=on_days(hy, "z5", days), M4_REAL=on_days(real, "z20", days), M5_DOLLAR=on_days(usd, "z20", days),
                    M6_EQ_GAP=on_days(nas, "r5z", days) - r5, A1_ATTN=on_days(w, "attn_z", days), A2_FOMO=on_days(w, "attn_z", days), ret7=r7)
    RULES = dict(M1_EQ_LEAD=(+1, 1.0), M2_VIX=(-1, 1.5), M3_HY=(-1, 1.0), M4_REAL=(-1, 1.0), M5_DOLLAR=(-1, 1.0), M6_EQ_GAP=(+1, 1.5), A1_ATTN=(-1, 1.0))

    def signal(name, s, zz):
        if name == "A2_FOMO":
            r7 = Z[s]["ret7"]
            return pd.Series(np.where(zz > 1, np.where(r7 > 0, -1.0, np.where(r7 < 0, 1.0, 0.0)), 0.0), index=days).where(zz.notna(), 0.0)
        d, thr = RULES[name]
        return (d * np.sign(zz)).where(zz.abs() > thr, 0.0).fillna(0.0)

    def book(sig, H):
        parts = []
        for s in ca.REF:
            w = sig[s].rolling(H, min_periods=1).mean() if H > 1 else sig[s]
            parts.append(s20.win(s20.alt_book(lab.fr[s], w.reindex(grid).to_numpy(), cv.COST), sr.START, sr.END))
        return pd.concat(parts, axis=1).fillna(0).mean(axis=1)

    rng = np.random.default_rng(20261016)
    msel = M[M.index < s20.SEL1]
    res = dict(schema_version="macro_attention_edge_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", M=s20.periods(M), rows={})
    pvals = {}
    for name in list(RULES) + ["A2_FOMO"]:
        for H in (1, 3):
            sig = {s: signal(name, s, Z[s][name]) for s in ca.REF}
            x = book(sig, H)
            sel = x[x.index < s20.SEL1]
            null = []
            for _ in range(500):
                k = int(rng.integers(90, len(days) - 90))
                sz = {s: signal(name, s, pd.Series(np.roll(Z[s][name].to_numpy(), k), index=days)) for s in ca.REF}
                xn = book(sz, H)
                null.append(oe.sh(xn[xn.index < s20.SEL1]))
            p = float(np.mean(np.array(null) >= oe.sh(sel)))
            comb = 0.7 * msel / msel.std() + 0.3 * sel / sel.std() if sel.std() > 0 else msel
            key = f"{name}|H{H}"
            row = dict(**s20.periods(x), half1=round(oe.sh(sel[sel.index < oe.HALF]), 2), half2=round(oe.sh(sel[sel.index >= oe.HALF]), 2), shift_p=round(p, 3),
                       corr_crowd_sel=round(float(pd.concat([sel, msel], axis=1).corr().iloc[0, 1]), 2), blend_sel_sharpe=round(oe.sh(comb), 2),
                       M_sel_sharpe=round(oe.sh(msel), 2), active_share=round(float(np.mean([(sig[s] != 0).mean() for s in ca.REF])), 2),
                       yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
            res["rows"][key] = row
            pvals[key] = p
            print(f"{key:14s} sel {row['selection'].get('sharpe')} (h1 {row['half1']} h2 {row['half2']}) 11m {row['test'].get('sharpe')} 3m {row['last3m'].get('total_pct')}% "
                  f"| p {p:.3f} | corr {row['corr_crowd_sel']} | blend {row['blend_sel_sharpe']} (M {row['M_sel_sharpe']}) | active {row['active_share']} | {row['yearly']}", flush=True)
    keys = sorted(pvals, key=pvals.get)
    run = 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * pvals[k]))
        r = res["rows"][k]
        r["holm_p"] = round(run, 3)
        r["accepted"] = bool(r["selection"].get("sharpe", -9) >= 0.7 and r["half1"] > 0 and r["half2"] > 0 and r["test"].get("sharpe", -9) > 0
                             and r["shift_p"] <= 0.05 and run <= 0.10 and r["corr_crowd_sel"] < 0.3 and r["blend_sel_sharpe"] > r["M_sel_sharpe"])
    res["accepted"] = [k for k, v in res["rows"].items() if v["accepted"]]
    print("accepted", res["accepted"], "| holm", {k: res["rows"][k]["holm_p"] for k in keys[:5]})
    out.mkdir(parents=True, exist_ok=True)
    (out / "macro_attention_edge.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
