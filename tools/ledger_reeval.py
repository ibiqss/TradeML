"""Rejection ledger R2 (analysis/reports/audit_20261019/PLAN_ledger.md): re-measure flagged candidates under the 2026-10-23 tiered rule.

S  daily-signal families (options, macro, newdata3, spot whales, weekly xs) from their saved JSON: pooled (selection + test) Sharpe, one-sided
   parametric p, Benjamini-Hochberg q = 0.20 inside each family, halves and test >= 0 -> PAPER-WATCH flag. The selection-only chance-test p
   (circular shift / permutation) is shown next to it.
T  OUT_FLUSH (money_flow, BASE, 24 h): same-month random-entry null over the full period (selection + test), 300 draws.
O  overlays on the paper legs, paired stationary block bootstrap of the full-period Sharpe gain: B (DVT 60) vs A, C (residual alt breadth) vs A,
   D (BTC fee sizing) vs A, and TREND_LONG added to CROWD-F1 + K2C4.
Usage: python tools/ledger_reeval.py OUT_DIR   (OUT_DIR holds the exported *_series.parquet files)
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
from gate_reeval import paired_gain, split_gains  # noqa: E402

REP = ROOT / "analysis/reports"
FAMILIES = {
    "options": (REP / "crowd_risk_20261015/options_edge/options_edge.json", "standalone", "shift_p"),
    "macro": (REP / "crowd_risk_20261015/macro_attention/macro_attention_edge.json", "rows", "shift_p"),
    "newdata3": (REP / "crowd_risk_20261015/newdata3/newdata3_edge.json", "rows", "shift_p"),
    "spot_whales": (REP / "crowd_risk_20261015/spot_whales/spot_whales_c3.json", "rows", "shift_p"),
    "weekly_xs": (REP / "weekly_xs_20261018/raw/weekly_xs.json", "tests", "perm_p"),
}


def bh(pvals, q=0.20):
    keys = sorted(pvals, key=pvals.get)
    n = len(keys)
    passed = 0
    for i, k in enumerate(keys, 1):
        if pvals[k] <= q * i / n:
            passed = i
    return set(keys[:passed])


def part_s():
    out = {}
    for fam, (path, key, pkey) in FAMILIES.items():
        rows = json.loads(path.read_text(encoding="utf-8"))[key]
        ev = {}
        for name, r in rows.items():
            sel, tst = r.get("selection") or {}, r.get("test") or {}
            if sel.get("sharpe") is None or tst.get("sharpe") is None:
                continue
            ann = 52 if fam == "weekly_xs" else 365
            ds, dt = sel.get("days") or sel.get("weeks") or 1341, tst.get("days") or tst.get("weeks") or 347
            if fam == "weekly_xs":
                ds, dt = 191, 49  # weeks: selection 2022-03 -> 2025-10, test 11 months
            pooled = (sel["sharpe"] * ds + tst["sharpe"] * dt) / (ds + dt)
            p = float(1 - norm.cdf(pooled * math.sqrt((ds + dt) / ann)))
            ev[name] = dict(sel=sel["sharpe"], h1=r.get("half1"), h2=r.get("half2"), test=tst["sharpe"], pooled=round(pooled, 2), p_pooled=round(p, 3),
                            p_chance_sel=r.get(pkey), corr_crowd=r.get("corr_crowd_sel"), accepted_old=r.get("accepted"))
        ok = bh({k: v["p_pooled"] for k, v in ev.items()})
        for k, v in ev.items():
            v["bh"] = k in ok
            v["paper_watch"] = bool(v["p_pooled"] <= 0.10 and v["bh"] and all(x is not None and x >= 0 for x in (v["h1"], v["h2"], v["test"])))
        out[fam] = ev
        print(fam, "PAPER-WATCH:", [k for k, v in ev.items() if v["paper_watch"]], "| old accepted:", [k for k, v in ev.items() if v["accepted_old"]], flush=True)
    return out


def part_t(lab):
    import crowd_context_all as ca
    import crowd_stack_robust as sr
    import money_flow as mf
    grid = lab.grid
    rng = np.random.default_rng(20261023)
    trades, pools = [], {}
    dec = (grid.hour % 4 == 0) & (grid >= sr.START) & (grid < sr.END - pd.Timedelta(hours=25))
    idx = np.where(dec)[0]
    months = grid[idx].to_period("M")
    for s in ca.REF:
        F = mf.features(s, lab)
        sv = mf.signal("OUT_FLUSH", F)
        c = F["close"].to_numpy()
        fcum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(F["fund"].to_numpy()))])

        def net(i, side, c=c, fcum=fcum):
            j = i + 24
            if not (np.isfinite(c[i]) and np.isfinite(c[j])):
                return np.nan
            return side * (c[j] / c[i] - 1) - side * (fcum[j + 1] - fcum[i + 1]) - 2 * mf.COST
        busy = -1
        for i in idx:
            if sv[i] != 0 and np.isfinite(sv[i]) and i >= busy:
                n = net(i, sv[i])
                if np.isfinite(n):
                    trades.append(dict(coin=s, i=int(i), t=grid[i], side=float(sv[i]), net=n))
                    busy = i + 24
        pools[s] = net
    T = pd.DataFrame(trades)
    obs = float(T["net"].mean())
    null = []
    for _ in range(300):
        vals = []
        for r in T.itertuples():
            cand = idx[months == r.t.to_period("M")]
            v = pools[r.coin](int(rng.choice(cand)), r.side)
            if np.isfinite(v):
                vals.append(v)
        null.append(np.mean(vals))
    null = np.array(null)
    sel = T.t < rc.SEL1
    res = dict(trades=len(T), mean_bps=round(obs * 1e4, 1), random_mean_bps=round(float(null.mean()) * 1e4, 1), p_full=round(float((null >= obs).mean()), 3),
               sel_bps=round(float(T[sel]["net"].mean()) * 1e4, 1), test_bps=round(float(T[~sel]["net"].mean()) * 1e4, 1),
               half1_bps=round(float(T[sel & (T.t < rc.HALF)]["net"].mean()) * 1e4, 1), half2_bps=round(float(T[sel & (T.t >= rc.HALF)]["net"].mean()) * 1e4, 1))
    res["paper_watch"] = bool(res["p_full"] <= 0.10 and min(res["half1_bps"], res["half2_bps"], res["test_bps"]) >= 0)
    print("OUT_FLUSH BASE 24h", res, flush=True)
    return res


def part_o(out_dir, lab):
    X = rc.sleeves("REAL_USDT_BNB")
    idx = X.index
    full = dict(h1=idx < rc.HALF, h2=(idx >= rc.HALF) & (idx < rc.SEL1), test=idx >= rc.SEL1)
    res = {}

    def overlay(name, b, v, note):
        b, v = b.align(v, join="inner")
        b, v = b.fillna(0.0), v.fillna(0.0)
        m = {k: pd.Series(mm, index=idx).reindex(b.index).fillna(False).to_numpy() for k, mm in full.items()}
        r = dict(note=note, pooled=paired_gain(b.to_numpy(), v.to_numpy()), by_period=split_gains(b.to_numpy(), v.to_numpy(), m))
        r["paper_watch"] = bool(r["pooled"]["p_gain_le_0"] <= 0.10 and min(r["by_period"].values()) >= 0)
        res[name] = r
        print(name, r, flush=True)

    nd = pd.read_parquet(out_dir / "crowd_newdata2_series.parquet")
    overlay("D_OC_FEES_vs_A", nd["M"], nd["OC_FEES|raw"], "paper leg D; accepted 1 of 15 variants (+0.05 rule)")
    ab = pd.read_parquet(out_dir / "crowd_alt_beta_series.parquet")
    overlay("C_RESIDUAL_ALT_BREADTH_vs_A", ab["M"], ab["RESIDUAL_ALT_BREADTH"], "paper leg C; designed after seeing results")
    overlay("B_DVT60_vs_A", lab.p3(1, 0, 0, 0), lab.p3(1, 0, 0, 1), "paper leg B; pre-registered DVT rejected, warm-up-fixed version post-hoc")
    sel = idx < rc.SEL1
    B = rc.combine(X, ("CROWD_F1", "K2C4"), sel)
    P = rc.combine(X, ("CROWD_F1", "K2C4", "TREND_LONG"), sel, scale_to=B)
    overlay("TREND_LONG_added_to_CROWD_F1+K2C4", B, P, "paper PORTFOLIO3 line; accepted vs CROWD alone (motivated by the last 3 months)")
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    import crowd_stack_robust as sr
    res = dict(schema_version="ledger_reeval_v1", S=part_s())
    lab = sr.Lab()
    res["T_OUT_FLUSH"] = part_t(lab)
    res["O"] = part_o(out, lab)
    (out / "ledger_reeval.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
