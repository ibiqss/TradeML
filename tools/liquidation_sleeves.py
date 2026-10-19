"""Liquidation contribution to other sleeves: S1 C1 / C1a added to TREND_LONG, K2C4 and the full portfolio; S2 squeeze-boosted TREND_LONG.

Plan: analysis/reports/liquidations_20261018/PLAN_liquidation_sleeves.md (commit d12b0673, written before results).
Usage: python tools/liquidation_sleeves.py OUT_DIR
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
import crowd_stack_robust as sr  # noqa: E402
import k2c4_core as core  # noqa: E402
import k2c4_reeval as kr  # noqa: E402
import liquidations_edge as le  # noqa: E402

HOLD = 24


def sh(x):
    return float(x.mean() / x.std() * math.sqrt(365)) if len(x) > 20 and x.std() > 0 else float("nan")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ce.MAKER, ce.FALLBACK, core.COST = 0.00018, 0.0005, 0.001
    lab = sr.Lab()
    days = lab.days
    win = (days >= le.D0) & (days < le.END)
    S, short_ev = {}, {}
    c1_parts = {"C1": [], "C1a": []}
    crowd_parts, trend_parts, trend_boost_parts = [], [], []
    for s in ca.REF:
        f = lab.fr[s]
        # CROWD-F1 and TREND_LONG as on the server
        w = lab.w[s].fillna(0.0).where(f["z24"].reindex(days).abs() >= 0.75, 0.0)
        n, _, _ = ce.coin_book(f, w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
        crowd_parts.append(n)
        c = f["close"].reindex(days)
        vol = c.pct_change(fill_method=None).rolling(30, min_periods=20).std() * math.sqrt(365)
        tw = (f["tsmom"].reindex(days).clip(lower=0) * (0.20 / vol).clip(upper=2.0)).fillna(0.0)
        n, _, _ = ce.coin_book(f, tw, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
        trend_parts.append(n)
        # liquidation events (LQ1b trigger)
        L = le.hourly_liq(s)
        k, fund = le.bars(s)
        lq = L.reindex(k.index)
        r = k["close"] / k["open"] - 1
        sig = r.shift(1).rolling(720, min_periods=240).std()
        hl = lq["LL"] > lq["LL"].shift(1).rolling(720, min_periods=240).quantile(0.99)
        hs = lq["LS"] > lq["LS"].shift(1).rolling(720, min_periods=240).quantile(0.99)
        long_flush = (hl & (r <= -1.5 * sig)).fillna(False)
        short_flush = (hs & (r >= 1.5 * sig)).fillna(False)
        # S2: short squeeze in the last 24h before the 00:00 decision (event bars opened d-24h .. d-1h, closed by d)
        sq = short_flush.astype(float).rolling(24, min_periods=1).max().shift(1)  # value at bar d = events in bars d-24 .. d-1
        boost = pd.Series(np.where(sq.reindex(days).fillna(0.0) > 0, 1.5, 1.0), index=days)
        n, _, _ = ce.coin_book(f, tw * boost, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
        trend_boost_parts.append(n)
        # C1 / C1a hourly MTM
        close_t = k.index + pd.Timedelta(hours=1)
        cz = f["global_ls_z"].reindex(close_t).to_numpy()
        with np.errstate(invalid="ignore"):
            c1 = np.where(long_flush.to_numpy() & (cz >= 0.5), -1.0, np.where(short_flush.to_numpy() & (cz <= -0.5), 1.0, 0.0))
        rules = {"C1": c1, "C1a": np.where(np.abs(cz) >= 1.0, c1, 0.0)}
        o = k["open"].to_numpy()
        ret_next = np.concatenate([o[1:] / o[:-1] - 1, [np.nan]])  # return held over bar t (open t -> open t+1)
        fr = fund.to_numpy()
        idx = k.index
        for name, side in rules.items():
            pos = np.zeros(len(o))
            cost = np.zeros(len(o))
            busy = -1
            for i in np.flatnonzero(side != 0):
                if idx[i] < le.D0 or idx[i] > le.END - pd.Timedelta(hours=HOLD + 2) or i < busy:
                    continue
                e, x = i + 1, i + 1 + HOLD
                if x >= len(o):
                    continue
                pos[e:x] = side[i] / 3
                cost[e] += le.COST / 3
                cost[x - 1] += le.COST / 3
                busy = x
            pnl = pd.Series(np.nan_to_num(pos * ret_next) - pos * fr - cost, index=idx)
            c1_parts[name].append(pnl.groupby(pnl.index.floor("D")).sum())
    S["CROWD_F1"] = pd.concat(crowd_parts, axis=1).fillna(0).sum(axis=1)
    S["TREND_LONG"] = pd.concat(trend_parts, axis=1).fillna(0).sum(axis=1)
    S["TREND_SQUEEZE"] = pd.concat(trend_boost_parts, axis=1).fillna(0).sum(axis=1)
    for name in ("C1", "C1a"):
        S[name] = pd.concat(c1_parts[name], axis=1).fillna(0).sum(axis=1)
    data = kr.load()
    items = [(d, a) for s, a in data.items() for d in core.decisions(a, a["_index"], s)]
    tr, _ = core.execute(items, {"K2": 168, "C4": 72}, start=sr.START)
    S["K2C4"] = kr.daily_mtm([t for t in tr if t["status"] != "PENDING"], data)
    X = pd.DataFrame(S).reindex(days[win]).fillna(0.0)
    X.to_parquet(out / "liquidation_sleeves_series.parquet")  # daily series for re-evaluation (2026-10-19 gate audit)
    kur, tst = X.index < le.SPLIT, X.index >= le.SPLIT

    def combo(cols, base_cols):
        w = {c: 1 / X.loc[kur, c].std() for c in cols}
        tot = sum(w.values())
        P = sum(X[c] * w[c] / tot for c in cols)
        bw = {c: 1 / X.loc[kur, c].std() for c in base_cols}
        btot = sum(bw.values())
        B = sum(X[c] * bw[c] / btot for c in base_cols)
        P = P * (B[kur].std() / P[kur].std())
        return P, B

    res = dict(schema_version="liquidation_sleeves_v1", plan="analysis/reports/liquidations_20261018/PLAN_liquidation_sleeves.md",
               standalone={c: dict(KURMA=round(sh(X.loc[kur, c]), 2), TEST=round(sh(X.loc[tst, c]), 2)) for c in X},
               corr_kurma=X[kur].corr().round(2).to_dict(), S1={}, S2={})
    for add in ("C1", "C1a"):
        for base in (("TREND_LONG",), ("K2C4",), ("CROWD_F1", "K2C4", "TREND_LONG")):
            P, B = combo(base + (add,), base)
            key = "+".join(base) + f" + {add}"
            r = dict(base_KURMA=round(sh(B[kur]), 2), base_TEST=round(sh(B[tst]), 2), with_KURMA=round(sh(P[kur]), 2), with_TEST=round(sh(P[tst]), 2),
                     base_TEST_pct=round(float(B[tst].sum() * 100), 1), with_TEST_pct=round(float(P[tst].sum() * 100), 1))
            r["accepted"] = bool(r["with_KURMA"] >= r["base_KURMA"] + 0.05 and r["with_TEST"] >= r["base_TEST"] + 0.05)
            res["S1"][key] = r
    t0, t1 = X["TREND_LONG"], X["TREND_SQUEEZE"] * (X.loc[kur, "TREND_LONG"].std() / X.loc[kur, "TREND_SQUEEZE"].std())
    res["S2"] = dict(TREND_LONG=dict(KURMA=round(sh(t0[kur]), 2), TEST=round(sh(t0[tst]), 2)),
                     TREND_SQUEEZE=dict(KURMA=round(sh(t1[kur]), 2), TEST=round(sh(t1[tst]), 2)))
    res["S2"]["accepted"] = bool(res["S2"]["TREND_SQUEEZE"]["KURMA"] >= res["S2"]["TREND_LONG"]["KURMA"] + 0.05
                                 and res["S2"]["TREND_SQUEEZE"]["TEST"] >= res["S2"]["TREND_LONG"]["TEST"] + 0.05)
    print("standalone Sharpe (KURMA / TEST):", res["standalone"], flush=True)
    print("corr KURMA C1 vs:", {k: v for k, v in res["corr_kurma"]["C1"].items()}, flush=True)
    for k, r in res["S1"].items():
        print(f"S1 {k:42s} base {r['base_KURMA']} / {r['base_TEST']} -> with {r['with_KURMA']} / {r['with_TEST']} (TEST {r['base_TEST_pct']}% -> {r['with_TEST_pct']}%) accepted {r['accepted']}", flush=True)
    print("S2", res["S2"], flush=True)
    (out / "liquidation_sleeves.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
