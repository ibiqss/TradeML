"""Market stories L1-L4 / S1-S4 on the translator layer (tools/market_story.py).

Plan: analysis/reports/market_story_20261018/PLAN_market_story.md (commit fa60197b, written before results).
By default ONLY the selection period (2022-03 -> 2025-10) is evaluated; --open-test opens the last 11 months once for all eight stories.
Usage: python tools/market_story_test.py OUT_DIR [--open-test]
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
import crowd_stack_robust as sr  # noqa: E402
import market_story as ms  # noqa: E402
import money_flow as mf  # noqa: E402

SEL0, HALF, SEL1 = (pd.Timestamp(x, tz="UTC") for x in ("2022-03-01", "2024-01-01", "2025-11-01"))
STORIES = dict(L1=(1, 72), L2=(1, 72), L3=(1, 72), L4=(1, 72), S1=(-1, 72), S2=(-1, 72), S3=(-1, 24), S4=(-1, 72))


def fires(D, fz):
    A, tag = D["action"].to_numpy(), D["tag"].to_numpy()
    tr, loc, fu, cr = (D[k].to_numpy() for k in ("trend", "loc", "funding", "crowd"))
    stb, vr, c = D["stbz"].to_numpy(), D["vr"].to_numpy(), D["close"].to_numpy()
    fzz = fz.reindex(D.index).to_numpy()
    n = len(D)
    out = {k: np.zeros(n, bool) for k in STORIES}
    for k in range(12, n):
        p48 = A[k - 12:k]
        if tr[k] == "UP" and A[k] in ("NEW_LONGS", "PASSIVE_LONGS") and stb[k] > 0 and (p48 == "LONG_FLUSH").any() and fu[k] != "HOT":
            out["L1"][k] = True
        if loc[k] == "BOTTOM" and A[k] == "SELL_ABSORBED" and ((A[k - 6:k] == "LONG_FLUSH") & (vr[k - 6:k] >= 1.5)).sum() >= 2:
            out["L2"][k] = True
        sb = np.flatnonzero(np.isin(p48, ("NEW_SHORTS", "PASSIVE_SHORTS")))
        if len(sb) >= 2 and A[k] == "SHORT_COVER" and c[k] >= c[k - 12 + sb[-1]] and (fu[k] == "COLD" or cr[k] == "RETAIL_SHORT"):
            out["L3"][k] = True
        if tag[k] == "SPOT_BUY_PERP_SELL" and (tag[k - 11:k + 1] == "SPOT_BUY_PERP_SELL").sum() >= 2 and c[k] >= c[k - 12] and fu[k] != "HOT":
            out["L4"][k] = True
        if (tr[k] == "DOWN" and A[k] == "SHORT_COVER" and not np.isin(p48, ("NEW_LONGS", "PASSIVE_LONGS")).any() and c[k] > c[k - 12]
                and np.isfinite(fzz[k]) and np.isfinite(fzz[k - 12]) and fzz[k] > fzz[k - 12]):
            out["S1"][k] = True
        if loc[k] == "TOP" and A[k] == "BUY_ABSORBED" and (A[k - 5:k + 1] == "BUY_ABSORBED").sum() >= 2 and cr[k] == "RETAIL_LONG":
            out["S2"][k] = True
        if tr[k] == "UP" and loc[k] == "TOP" and fu[k] == "HOT" and cr[k] == "RETAIL_LONG" and A[k] == "NEW_LONGS" and stb[k] < 0:
            out["S3"][k] = True
        if tr[k] == "DOWN" and A[k] in ("NEW_SHORTS", "PASSIVE_SHORTS") and stb[k] < 0 and (p48 == "SHORT_COVER").any() and fu[k] != "COLD":
            out["S4"][k] = True
    return out


def tclust(x):
    d = x.groupby(x["t"].dt.floor("D"))["net"].mean()
    return float(d.mean() / d.std() * math.sqrt(len(d))) if len(d) > 2 and d.std() > 0 else float("nan")


def summ(x):
    if len(x) == 0:
        return dict(n=0)
    return dict(n=len(x), bps=round(float(x["net"].mean() * 1e4), 1), t=round(tclust(x), 2), win=round(float((x["net"] > 0).mean()), 3))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    open_test = "--open-test" in sys.argv
    out.mkdir(parents=True, exist_ok=True)
    lab = sr.Lab()
    grid = lab.grid
    pos = pd.Series(np.arange(len(grid)), index=grid)
    dec_all = np.flatnonzero((grid.hour % 4 == 0) & (grid >= SEL0))
    months_all = grid[dec_all].to_period("M")
    rng = np.random.default_rng(20261018)
    trades = {k: [] for k in STORIES}
    pools = {}
    for s in ca.REF:
        D = ms.translate(s, lab)
        F = mf.features(s, lab)
        c = F["close"].to_numpy()
        fcum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(F["fund"].to_numpy()))])

        def net(i, side, H, c=c, fcum=fcum):
            j = i + H
            if j >= len(c) or not (np.isfinite(c[i]) and np.isfinite(c[j])):
                return np.nan
            return side * (c[j] / c[i] - 1) - side * (fcum[j + 1] - fcum[i + 1]) - 2 * mf.COST
        pools[s] = net
        fz = lab.fr[s]["funding_z"]
        fr = fires(D, fz)
        for k, (side, H) in STORIES.items():
            busy = -1
            for t in D.index[fr[k]]:
                i = int(pos[t])
                if t < SEL0 or i < busy or (not open_test and t >= SEL1):
                    continue
                v = net(i, side, H)
                if np.isfinite(v):
                    trades[k].append(dict(coin=s, t=t, net=v, side=side, H=H))
                    busy = i + H
    res = dict(schema_version="market_story_v1", plan="analysis/reports/market_story_20261018/PLAN_market_story.md", test_opened=open_test, stories={})
    pv = {}
    for k, (side, H) in STORIES.items():
        T = pd.DataFrame(trades[k])
        if T.empty:
            res["stories"][k] = dict(selection=dict(n=0), half1={}, half2={}, shift_p=1.0, test=dict(n=0), last3m=dict(n=0))
            pv[k] = 1.0
            continue
        sel = T[T["t"] < SEL1]
        row = dict(selection=summ(sel), half1=summ(sel[sel["t"] < HALF]), half2=summ(sel[sel["t"] >= HALF]),
                   yearly={str(y): summ(sel[sel["t"].dt.year == y]).get("bps") for y in range(2022, 2026)},
                   coins={s: summ(sel[sel["coin"] == s]).get("bps") for s in ca.REF})
        p = 1.0
        if len(sel) >= 30:
            obs = sel["net"].mean()
            null = []
            for _ in range(300):
                vals = []
                for r in sel.itertuples():
                    cand = dec_all[(months_all == pd.Period(r.t, "M"))]
                    v = pools[r.coin](int(rng.choice(cand)), r.side, r.H)
                    if np.isfinite(v):
                        vals.append(v)
                null.append(np.mean(vals))
            p = float(np.mean(np.array(null) >= obs))
            row["null_mean_bps"] = round(float(np.mean(null) * 1e4), 1)
        row["shift_p"] = round(p, 3)
        pv[k] = p
        if open_test:
            row["test"] = summ(T[T["t"] >= SEL1])
            row["last3m"] = summ(T[T["t"] >= pd.Timestamp("2026-07-14", tz="UTC")])
        res["stories"][k] = row
    order = sorted(pv, key=pv.get)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pv[k]))
        r = res["stories"][k]
        r["holm_p"] = round(run, 3)
        s_ = r["selection"]
        r["selection_ok"] = bool(s_.get("n", 0) >= 30 and s_.get("bps", -1) > 0 and s_.get("t", 0) >= 2 and r["half1"].get("bps", -1) > 0
                                 and r["half2"].get("bps", -1) > 0 and r["shift_p"] <= 0.05 and run <= 0.10)
        if open_test:
            r["accepted"] = bool(r["selection_ok"] and r["test"].get("bps", -1) > 0)
    for k, r in res["stories"].items():
        extra = f" | test {r.get('test')} 3m {r.get('last3m')} accepted {r.get('accepted')}" if open_test else ""
        print(f"{k} sel {r['selection']} h1 {r.get('half1')} h2 {r.get('half2')} null {r.get('null_mean_bps')} p {r['shift_p']} holm {r['holm_p']} "
              f"ok {r['selection_ok']} | yearly {r.get('yearly')} coins {r.get('coins')}{extra}", flush=True)
    (out / ("market_story_full.json" if open_test else "market_story_selection.json")).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
