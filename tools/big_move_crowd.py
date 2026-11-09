"""New legs with crowd data: condition screen and four fixed rules (plan analysis/reports/big_move_20261109/PLAN_big_move_crowd.md).
Usage: python tools/big_move_crowd.py OUT_DIR [--draws 2000] [--reps 300]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import big_move_study as b  # noqa: E402

CROWD_FEATURES = ("crowd", "top", "div", "dz72")
MAX_F1_CORR = 0.60


# ------------------------------------------------------------------ rules (pure: d adds z, P_div to the big_move_study frame)
def break_side(d, n=20):
    up, dn = d["c"] > d["c"].shift(1).rolling(n, min_periods=n).max(), d["c"] < d["c"].shift(1).rolling(n, min_periods=n).min()
    return pd.Series(np.where(up, 1.0, np.where(dn, -1.0, 0.0)), index=d.index)


def break_against(d):
    s = b.coil_break(d)
    return s.where((np.sign(d["z"]) == -s) & (d["z"].abs() >= 0.5), 0.0)


def idle_break(d):
    return break_side(d).where(d["z"].abs() < 0.75, 0.0)


def top_vs_retail(d):
    return pd.Series(np.where(d["P_div"] >= b.HIGH, 1.0, np.where(d["P_div"] <= b.LOW, -1.0, 0.0)), index=d.index)


def crowd_coil(d):
    return (-np.sign(d["z"])).where((d["P_rv"] <= b.LOW) & (d["z"].abs() >= 0.75), 0.0).fillna(0.0)


def crowd_state(z, side):
    """Crowd relative to a trade side: against / same / idle (|z| < 0.5) / missing."""
    if not np.isfinite(z):
        return "missing"
    if abs(z) < 0.5:
        return "idle"
    return "against" if np.sign(z) == -side else "same"


RULES = dict(BREAK_AGAINST=break_against, IDLE_BREAK=idle_break, TOP_VS_RETAIL=top_vs_retail, CROWD_COIL=crowd_coil)


def add_crowd(P, lab):
    for s, d in P.items():
        f = lab.fr[s]
        z, top = f["z24"], f["toptrader_z"].rolling(24, min_periods=12).mean()
        d["z"], d["crowd"], d["top"] = z.reindex(d.index), z.reindex(d.index), top.reindex(d.index)
        d["div"] = d["top"] - d["z"]
        d["dz72"] = (z - z.shift(72)).reindex(d.index)
        for k in CROWD_FEATURES:
            d[f"P_{k}"] = b.trailing_pct(d[k]).to_numpy()
    return P


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=300)
    a = ap.parse_args()
    import crowd_context_all as ca
    import crowd_economics as ce
    import crowd_serious20 as s20
    import crowd_stack_robust as sr
    import research_core as rc
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    costs = rc.use_costs("REAL_USDT_BNB")
    lab = rc.lab()
    days = lab.days
    rng = np.random.default_rng(20261110)
    P = add_crowd(b.panel(lab, ca), lab)
    b.FEATURES = CROWD_FEATURES  # the screen reads the module's feature list; the panel above was built with the original one
    res = dict(schema_version="big_move_crowd_v1", costs=costs, screen=b.screen(P, rc, a.draws, rng), rules={}, posthoc={})
    print(json.dumps(res["screen"], ensure_ascii=False), flush=True)

    def book(W, mode):
        parts = []
        for s in ca.REF:
            n, _, _ = ce.coin_book(lab.fr[s], W[s], pd.Series(1 / 3, index=days), mode, lab.wins.get(s) if mode == "maker" else None)
            x = s20.win(n, sr.START, sr.END)
            parts.append(x[(x.index >= rc.SEL0) & (x.index < rc.END)])
        return pd.concat(parts, axis=1).fillna(0).sum(axis=1)

    C = {s: d["c"].to_numpy() for s, d in P.items()}

    def net_fn(s, i, side):
        return side * (C[s][i + b.HOLD] / C[s][i] - 1) - b.ROUND_TRIP if i + b.HOLD < len(C[s]) else float("nan")

    cand = {s: {} for s in P}
    for s, d in P.items():
        m = (d.index >= rc.SEL0) & (d.index < rc.END)
        ix = pd.Series(np.flatnonzero(m), index=d.index[m])
        for per, g in ix.groupby(ix.index.tz_localize(None).to_period("M")):
            cand[s][per] = g.to_numpy()
    sl = rc.sleeves()

    def evaluate(SIG):
        W, trades = {}, []
        for s, d in P.items():
            sig = SIG[s].reindex(d.index).fillna(0.0)
            W[s], ent = b.weights(sig, d["size"])
            trades += [dict(coin=s, i=i, t=d.index[i], side=float(sig.iloc[i]), norm=float(d["norm"].iloc[i])) for i in ent if rc.SEL0 <= d.index[i] < rc.END]
        x, tk = book(W, "maker"), book(W, "taker")
        per = dict(half1=x[x.index < rc.HALF].sum(), half2=x[(x.index >= rc.HALF) & (x.index < rc.SEL1)].sum(), test=x[x.index >= rc.SEL1].sum())
        nets = [v for v in (net_fn(q["coin"], q["i"], q["side"]) for q in trades) if np.isfinite(v)]
        rnd = rc.same_month_random(trades, net_fn, cand, reps=a.reps) if trades else np.array([np.nan])
        act = float(np.mean(nets)) if nets else float("nan")
        n = np.array([q["norm"] * q["side"] for q in trades if np.isfinite(q["norm"])])
        sides = np.array([q["side"] for q in trades]) if trades else np.array([0.0])
        return dict(net=x, summary=dict(
            trades=len(trades), long_share=round(float(np.mean(sides > 0)), 3), by_coin={s: int(sum(q["coin"] == s for q in trades)) for s in P},
            perf=rc.perf(x), periods_sum_pct={k: round(float(v) * 100, 2) for k, v in per.items()}, sharpe_taker=round(rc.sharpe(tk), 2), p_mean_le_0=round(b.p_mean_le_zero(x, a.draws, rng), 4),
            trade_net_bps=round(act * 1e4, 1), random_net_bps=round(float(np.nanmean(rnd)) * 1e4, 1), random_p=round(float(np.mean(rnd >= act)), 4),
            hit=dict(big_right=round(float(np.mean(n >= b.BIG)), 3), big_wrong=round(float(np.mean(n <= -b.BIG)), 3), no_big=round(float(np.mean(np.abs(n) < b.BIG)), 3)) if len(n) else None,
            contribution=rc.contribution(x.reindex(sl.index).fillna(0.0), sl)))

    def decide(items, need_random_all=False):
        q = b.bh({k: v["summary"]["p_mean_le_0"] for k, v in items.items()})
        for k, v in items.items():
            r = v["summary"]
            one = need_random_all or max(r["long_share"], 1 - r["long_share"]) > 0.80
            corr = r["contribution"]["corr"]["CROWD_F1"]
            r.update(q=round(q[k], 4), needs_random_control=bool(one), f1_copy=bool(corr >= MAX_F1_CORR))
            r["paper_watch"] = bool(r["p_mean_le_0"] <= 0.10 and q[k] <= 0.20 and all(x >= 0 for x in r["periods_sum_pct"].values()) and r["trades"] >= b.MIN_TRADES and (not one or r["random_p"] <= 0.10) and not r["f1_copy"])

    items = {k: evaluate({s: fn(d) for s, d in P.items()}) for k, fn in RULES.items()}
    decide(items)
    res["rules"] = {k: v["summary"] for k, v in items.items()}
    print(json.dumps(res["rules"], ensure_ascii=False, default=str), flush=True)

    # descriptive: COIL_BREAK trades by crowd state
    rows = []
    for s, d in P.items():
        sig = b.coil_break(d).fillna(0.0)
        for i in b.one_at_a_time(sig):
            if rc.SEL0 <= d.index[i] < rc.END and i + b.HOLD < len(C[s]):
                rows.append(dict(state=crowd_state(float(d["z"].iloc[i]), float(sig.iloc[i])), gross=float(sig.iloc[i]) * (C[s][i + b.HOLD] / C[s][i] - 1), period=("half1" if d.index[i] < rc.HALF else "half2" if d.index[i] < rc.SEL1 else "test")))
    T = pd.DataFrame(rows)
    res["coil_break_by_crowd"] = {st: dict(n=int(len(g)), gross_bps=round(float(g["gross"].mean()) * 1e4, 1), by_period_bps={p: round(float(x["gross"].mean()) * 1e4, 1) for p, x in g.groupby("period")}) for st, g in T.groupby("state")}
    print(json.dumps(res["coil_break_by_crowd"], ensure_ascii=False), flush=True)

    gated = [k for k, v in res["screen"].items() if v["dir_gate"]]
    if gated:
        post = {}
        for k in gated:
            f, level = k.rsplit("_", 1)
            side = 1.0 if res["screen"][k]["dir_diff"] > 0 else -1.0
            post[k] = evaluate({s: pd.Series(np.where((d[f"P_{f}"] <= b.LOW) if level == "low" else (d[f"P_{f}"] >= b.HIGH), side, 0.0), index=d.index) for s, d in P.items()})
        decide(post, need_random_all=True)
        res["posthoc"] = {k: v["summary"] for k, v in post.items()}
        print("POSTHOC", json.dumps(res["posthoc"], ensure_ascii=False, default=str), flush=True)
        pd.DataFrame({k: v["net"] for k, v in post.items()}).to_parquet(out / "crowd_posthoc_daily_net.parquet")
    pd.DataFrame({k: v["net"] for k, v in items.items()}).to_parquet(out / "crowd_rules_daily_net.parquet")
    (out / "big_move_crowd.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
