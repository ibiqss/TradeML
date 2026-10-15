"""CROWD_MA200 with causal size multipliers from volume spike (S_VOL) and cross-coin crowd breadth (S_BREADTH), S_BOTH = mean.

Plan: analysis/strategy_factory/ideas/crowd_sizing_20261015/PLAN.md (commit 0fe08c3a), written before results.
Idea came from the same history (crowd_context_20261015) -> candidate only, not evidence.
Usage: python tools/crowd_sizing.py OUT_DIR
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
import crowd_variants as cv  # noqa: E402
import crowd_multicoin as cm  # noqa: E402
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import combo_context_study as cc  # noqa: E402

REF, ALTS = ca.REF, ca.ALTS
SEL, TEST, L3W = cv.SEL, cv.TEST, cv.L3
HOUR = pd.Timedelta(hours=1)


def pct(x):
    return x.rolling(365, min_periods=120).rank(pct=True)


def mult(p):
    return np.where(p <= 1 / 3, 0.5, np.where(p >= 2 / 3, 1.5, 1.0))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    grid = pd.date_range(cc.START + HOUR, cc.END, freq="h", tz="UTC")
    frames = {s: ca.ctx_frame(s, grid) for s in REF + ALTS}
    days = grid[grid.hour == 0]
    z = pd.DataFrame({s: f["z24"].reindex(days) for s, f in frames.items()})
    base = cv.variants()["BASE"]
    btc_w = pd.Series(base(frames["BTC"]), index=grid)
    rules = {}
    for s, f in frames.items():
        others = [o for o in z.columns if o != s]
        zo = z[others]
        long_share = (zo > 0.5).where(zo.notna()).mean(axis=1)
        short_share = (zo < -0.5).where(zo.notna()).mean(axis=1)
        vol_p = pct(f["volume_z"].reindex(days))
        rules[s] = dict(vol=pd.Series(mult(vol_p.fillna(0.5)), index=days),
                        long=pd.Series(mult(pct(long_share).fillna(0.5)), index=days),
                        short=pd.Series(mult(pct(short_share).fillna(0.5)), index=days))

    def weight(s, f, use_btc, rule):
        w = (btc_w if use_btc else pd.Series(base(f), index=grid)).reindex(days)
        if rule == "BASE":
            return w
        crowd_long = w < 0  # short trade = crowd long
        m_b = pd.Series(np.where(crowd_long, rules[s]["long"], rules[s]["short"]), index=days)
        m_v = rules[s]["vol"]
        m = dict(S_VOL=m_v, S_BREADTH=m_b, S_BOTH=(m_v + m_b) / 2)[rule]
        return w * m

    import maker_execution as mx
    wins = {s: mx.windows(s) for s in REF}
    res = dict(schema_version="crowd_sizing_v1", plan_commit="0fe08c3a", status="CANDIDATE_FROM_SEEN_HISTORY", configs={})
    base_vol = None
    for leg, coins, use_btc in (("P3", REF, False), ("ALTS_BTC", ALTS, True)):
        for cost in ("taker", "maker"):
            if leg == "ALTS_BTC" and cost == "maker":
                continue
            for rule in ("BASE", "S_VOL", "S_BREADTH", "S_BOTH"):
                nets, grosses = [], []
                for s in coins:
                    f = frames[s]
                    w = weight(s, f, use_btc, rule)
                    coef = pd.Series(1 / len(coins), index=days)
                    n, g, _ = ce.coin_book(f, w, coef, cost if s in REF else "taker", wins.get(s))
                    nets.append(n)
                    grosses.append(g)
                d = pd.DataFrame(dict(net=pd.concat(nets, axis=1).fillna(0.0).sum(axis=1), gross=pd.concat(grosses, axis=1).fillna(0.0).sum(axis=1)))
                sel = d[(d.index >= SEL[0]) & (d.index < SEL[1])]["net"]
                if base_vol is None:
                    base_vol = sel.std()
                scale = float(base_vol / sel.std())
                dm = d.copy()
                dm["net"], dm["gross"] = d["net"] * scale, d["gross"] * scale
                s20 = float(0.20 / (sel.std() * math.sqrt(365)))
                d20 = d.copy()
                d20["net"] = d["net"] * s20
                r = {p: cm.metrics(dm, *w) for p, w in (("selection", SEL), ("test", TEST), ("last3m", L3W))}
                key = f"{leg}|{cost}|{rule}"
                res["configs"][key] = dict(scale=round(scale, 3), risk_matched=r,
                                           at_20pct_vol=dict(selection_cagr_pct=cm.metrics(d20, *SEL).get("cagr_pct"), test_total_pct=cm.metrics(d20, *TEST).get("total_pct")))
                print(f"{key:24s} scale {scale:4.2f} | SEL cagr {r['selection']['cagr_pct']:5.1f} sh {r['selection']['sharpe']:4.2f} dd {r['selection']['max_dd_pct']:6.1f} "
                      f"cal {r['selection']['calmar']} | TEST {r['test']['total_pct']:6.1f} sh {r['test']['sharpe']:4.2f} dd {r['test']['max_dd_pct']:6.1f} "
                      f"-b5 {r['test']['without_best5_pct']} | L3 {r['last3m']['total_pct']} | @20% SEL {res['configs'][key]['at_20pct_vol']['selection_cagr_pct']} "
                      f"TEST {res['configs'][key]['at_20pct_vol']['test_total_pct']}", flush=True)
    works = {}
    for k, v in res["configs"].items():
        b = res["configs"][k.rsplit("|", 1)[0] + "|BASE"]["risk_matched"]
        if k.endswith("BASE"):
            b = res["configs"]["P3|taker|BASE"]["risk_matched"]
        r = v["risk_matched"]
        works[k] = bool((r["selection"]["calmar"] or -9) > (b["selection"]["calmar"] or 9) and r["selection"]["sharpe"] > b["selection"]["sharpe"]
                        and r["test"]["sharpe"] >= b["test"]["sharpe"] - 0.1)
    res["works_vs_same_leg_cost_base"] = works
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_sizing.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("works:", [k for k, v in works.items() if v])


if __name__ == "__main__":
    main()
