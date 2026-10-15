"""Conditional map of CROWD_MA200 decisions by context (15 variables, tercile splits). Plan:
analysis/strategy_factory/ideas/crowd_context_20261015/PLAN.md, written before results. Descriptive, previously inspected history.
Usage: python tools/crowd_context.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import crowd_variants as cv  # noqa: E402  (refresh_20261014 paths)
import combo_context_study as cc  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402

SEL0, END = pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2026-10-14", tz="UTC")
HALF = pd.Timestamp("2024-07-01", tz="UTC")
SIGNED = ("funding_z", "toptrader_z", "taker_buy_24h", "taker_ls_24h", "premium_z", "basis_z", "cb_premium_z", "ret_72h", "tsmom")
UNSIGNED = ("oi_24h_z", "oi_72h_z", "dvol_pct90", "rv7_rv90", "volume_z", "abs_z24")
SEED = 20261015


def decisions(frames):
    rows = []
    for s in cc.SYMBOLS:
        f = frames[s]
        w = pd.Series(cv.variants()["BASE"](f), index=f.index)
        pos = w.where(f.index.hour == 0).ffill().fillna(0.0) / 3
        held = pos.shift(1).fillna(0.0)
        hr = held * f["close"].pct_change().fillna(0.0) - held.diff().abs().fillna(0.0) * cv.COST - held * f["fund_hourly"]
        fwd = hr[::-1].rolling(24, min_periods=24).sum()[::-1].shift(-1)  # hours (t, t+24] after the decision at t
        at = f.index[f.index.hour == 0]
        z24 = f["global_ls_z"].rolling(24, min_periods=12).mean()
        d = pd.DataFrame(index=at)
        d["symbol"], d["w"] = s, w.reindex(at).to_numpy()
        d["net"] = fwd.reindex(at).to_numpy()
        crowd_dir = -np.sign(d["w"])
        ctx = f.reindex(at)
        for c in SIGNED:
            x = ctx[c] - (0.5 if c == "taker_buy_24h" else 0.0)
            if c == "taker_ls_24h":
                x = np.log(ctx[c])
            d[c] = x * crowd_dir
        for c in UNSIGNED[:-1]:
            d[c] = ctx[c]
        d["abs_z24"] = z24.reindex(at).abs()
        rows.append(d[(d["w"] != 0) & (d.index >= SEL0) & (d.index < END)])
    return pd.concat(rows).sort_index()


def boot(x, hi, lo, rng, draws=1000, blk=30):
    days = (x.index - x.index.min()).days.to_numpy() // blk
    groups = np.unique(days)
    vals, h, l = x.to_numpy(), hi.to_numpy(), lo.to_numpy()
    out = []
    for _ in range(draws):
        pick = rng.choice(groups, len(groups))
        idx = np.concatenate([np.flatnonzero(days == g) for g in pick])
        a, b = vals[idx][h[idx]], vals[idx][l[idx]]
        if len(a) and len(b):
            out.append(a.mean() - b.mean())
    out = np.array(out)
    return np.quantile(out, [.05, .95]), out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    frames, _ = cc.build()
    d = decisions(frames)
    res = dict(schema_version="crowd_context_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", decisions=int(len(d)),
               mean_net_bps=round(float(d["net"].mean() * 1e4), 1), contexts={})
    pvals = {}
    for c in SIGNED + UNSIGNED:
        x = d[[c, "net", "symbol"]].dropna()
        q1, q2 = x[c].quantile(1 / 3), x[c].quantile(2 / 3)
        lo, hi = x[c] <= q1, x[c] >= q2
        mid = ~(lo | hi)
        ci, dist = boot(x["net"], hi, lo, rng)
        diff = x.loc[hi, "net"].mean() - x.loc[lo, "net"].mean()
        se = dist.std(ddof=1)
        p = float(2 * (1 - __import__("statistics").NormalDist().cdf(abs(diff / se)))) if se > 0 else 1.0
        pvals[c] = p
        halves = {}
        for hk, m in (("half1", x.index < HALF), ("half2", x.index >= HALF)):
            halves[hk] = round(float((x.loc[hi & m, "net"].mean() - x.loc[lo & m, "net"].mean()) * 1e4), 1)
        coins = {s: round(float((g.loc[g[c] >= q2, "net"].mean() - g.loc[g[c] <= q1, "net"].mean()) * 1e4), 1) for s, g in x.groupby("symbol")}
        res["contexts"][c] = dict(n=int(len(x)), low_bps=round(float(x.loc[lo, "net"].mean() * 1e4), 1), mid_bps=round(float(x.loc[mid, "net"].mean() * 1e4), 1),
                                  high_bps=round(float(x.loc[hi, "net"].mean() * 1e4), 1), hi_minus_lo_bps=round(float(diff * 1e4), 1),
                                  ci90_bps=[round(float(v * 1e4), 1) for v in ci], p=round(p, 4), **halves, by_coin=coins)
    q = adjusted_pvalues(pvals, method="BH")
    useful = []
    for c, v in res["contexts"].items():
        v["q_bh"] = round(float(q[c]), 4)
        sgn = np.sign(v["hi_minus_lo_bps"])
        v["useful"] = bool((v["ci90_bps"][0] > 0 or v["ci90_bps"][1] < 0) and np.sign(v["half1"]) == np.sign(v["half2"]) == sgn
                           and sum(np.sign(x) == sgn for x in v["by_coin"].values()) >= 2 and v["q_bh"] <= 0.10)
        if v["useful"]:
            useful.append(c)
    res["useful"] = useful
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_context.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("decisions", res["decisions"], "mean net bps", res["mean_net_bps"])
    for c, v in res["contexts"].items():
        print(f"{c:14s} low {v['low_bps']:6.1f} mid {v['mid_bps']:6.1f} high {v['high_bps']:6.1f} | hi-lo {v['hi_minus_lo_bps']:6.1f} ci {v['ci90_bps']} "
              f"h {v['half1']}/{v['half2']} coins {v['by_coin']} q {v['q_bh']} {'USEFUL' if v['useful'] else ''}")
    print("useful", useful)


if __name__ == "__main__":
    main()
