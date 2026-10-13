"""Post-hoc diagnostics for tools/agent_book_study.py (NOT used for selection; written after the pre-registered run).

1. bookDepth cadence/quality by quarter (snapshot count, max gap, share failing the plan's quality filter).
2. H1 sign stability: follow-vs-fade Sharpe of the H1 pick's mirror by half-year.
3. H3 pick vs exposure-matched CROWD_MA200 (constant scale) and 50 random-gating placebos with the same disagree rate.

Usage: python tools/agent_book_diag.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import agent_book_study as ab  # noqa: E402
import combo_context_study as cc  # noqa: E402
import crowd_basket as cb  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    res = {}
    q = {}
    for s in cc.SYMBOLS:
        d = pd.read_parquet(ab.BOOK / f"{s}USDT_bookdepth_1h.parquet")
        d["q"] = pd.to_datetime(d["timestamp"]).dt.to_period("Q").astype(str)
        d["bad"] = (d["book_snapshot_count"] < 60) | (d["book_max_gap_seconds"] > 120)
        q[s] = d.groupby("q").agg(hours=("bad", "size"), bad_share=("bad", "mean"), med_count=("book_snapshot_count", "median"),
                                  med_gap=("book_max_gap_seconds", "median")).round(3).to_dict(orient="index")
    res["quality_by_quarter"] = q
    frames, _ = cc.build()
    ab.book_features(frames)

    halves = [("2023-03-01", "2023-09-01"), ("2023-09-01", "2024-03-01"), ("2024-03-01", "2024-09-01"), ("2024-09-01", "2025-03-01"),
              ("2025-03-01", "2025-09-01"), ("2025-09-01", "2026-03-01"), ("2026-03-01", "2026-10-11")]
    stab = {}
    for sign in ("fade", "follow"):
        pnl = cb.daily_book(frames, ab.h1_fn("1pct", 1.5, sign, 3))
        stab[sign] = {f"{a}..{b}": round(ab.sh(pnl, pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")), 2) for a, b in halves}
    res["h1_sign_by_halfyear_1pct_k1.5_hold3"] = stab

    A = cb.daily_book(frames, cb.crowd_ma200)
    pick = ab.h3_fn("1pct", 0.5, 0.5)
    P = cb.daily_book(frames, pick)
    expo = {}
    for name, fn in (("crowd", cb.crowd_ma200), ("pick", pick)):
        g = []
        for s in cc.SYMBOLS:
            f = frames[s]
            w = pd.Series(fn(f), index=f.index)[f.index.hour == 0]
            g.append(w[(w.index >= ab.SEL0) & (w.index < ab.SPLIT)].abs() / 3)
        expo[name] = float(pd.concat(g, axis=1).sum(axis=1).mean())
    scale = expo["pick"] / expo["crowd"]
    res["h3_exposure"] = dict(crowd_gross=round(expo["crowd"], 3), pick_gross=round(expo["pick"], 3), scale=round(scale, 3))
    res["h3_crowd_scaled"] = {k: {kk: vv for kk, vv in cb.metrics(A * scale, lo, hi).items() if kk != "by_year"}
                              for k, (lo, hi) in dict(selection=(ab.SEL0, ab.SPLIT), test=(ab.SPLIT, ab.END), last3m=(ab.L3, ab.END)).items()}
    # disagree rate of the pick among active CROWD hours, then random gating with the same rate (daily, per coin)
    rates = []
    for s in cc.SYMBOLS:
        f = frames[s]
        base = cb.crowd_ma200(f)
        zz = f["imb_z_1pct"].to_numpy()
        act = (base != 0) & ~np.isnan(zz) & (f.index.hour == 0)
        rates.append(float((np.sign(base[act]) * zz[act] <= 0.5).mean()))
    rate = float(np.mean(rates))
    rng = np.random.default_rng(20261013)
    plac = []
    for i in range(50):
        seeds = {s: rng.random(len(frames[s])) for s in cc.SYMBOLS}

        def fn(f, _seeds=seeds):
            base = cb.crowd_ma200(f)
            u = pd.Series(_seeds[[s for s in cc.SYMBOLS if frames[s] is f][0]], index=f.index)
            u = u.where(f.index.hour == 0).ffill().to_numpy()  # one draw per day, held for the day
            return base * np.where(u < rate, 0.5, 1.0)
        p = cb.daily_book(frames, fn)
        plac.append(dict(sel_sharpe=ab.sh(p), sel_dd=cb.metrics(p, ab.SEL0, ab.SPLIT)["max_dd_pct"], test_sharpe=ab.sh(p, ab.SPLIT, ab.END)))
    ps = np.array([x["sel_sharpe"] for x in plac])
    res["h3_placebo"] = dict(disagree_rate=round(rate, 3), n=len(plac), sel_sharpe_mean=round(float(ps.mean()), 3), sel_sharpe_p95=round(float(np.quantile(ps, .95)), 3),
                             pick_sel_sharpe=round(ab.sh(P), 3), pick_rank_pct=round(float((ps < ab.sh(P)).mean()), 3),
                             sel_dd_mean=round(float(np.mean([x["sel_dd"] for x in plac])), 1),
                             test_sharpe_mean=round(float(np.mean([x["test_sharpe"] for x in plac])), 3), pick_test_sharpe=round(ab.sh(P, ab.SPLIT, ab.END), 3))
    (out / "agent_book_diag.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "quality_by_quarter"}, indent=1))
    for s in cc.SYMBOLS:
        print(s, {k: (v["bad_share"], v["med_count"], v["med_gap"]) for k, v in q[s].items()})


if __name__ == "__main__":
    main()
