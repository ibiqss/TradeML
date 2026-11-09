"""Big directional moves on BTC / ETH / SOL without crowd data: condition screen and four fixed rules (plan analysis/reports/big_move_20261109/PLAN_big_move.md).
Usage: python tools/big_move_study.py OUT_DIR [--draws 2000] [--reps 300]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

TRAIN, MINP, HOLD = 365, 120, 3  # days; HOLD days = 72 h
BIG = 1.5
LOW, HIGH = 0.20, 0.80
MIN_BIG, MIN_TRADES = 30, 30
ROUND_TRIP = 0.001
FEATURES = ("rv", "oi", "funding", "volume", "taker", "pos30", "r72z", "impulse")


# ------------------------------------------------------------------ formulas (pure)
def trailing_pct(x, win=TRAIN, minp=MINP):
    """Share of the previous `win` values (min `minp`, current value excluded) that are <= the current value. NaN during the warm-up."""
    v, out = np.asarray(x, float), np.full(len(x), np.nan)
    for i in range(len(v)):
        h = v[max(0, i - win):i]
        h = h[np.isfinite(h)]
        if np.isfinite(v[i]) and len(h) >= minp:
            out[i] = float(np.mean(h <= v[i]))
    return pd.Series(out, index=getattr(x, "index", None))


def forward_norm(c, sig, hold=HOLD):
    """ln(c[t + hold] / c[t]) / (sig[t] * sqrt(hold)); c and sig are daily and known at t."""
    return np.log(c.shift(-hold) / c) / (sig * math.sqrt(hold))


def one_at_a_time(sig, hold=HOLD):
    """Entry indices of a -1/0/+1 array when a position blocks new entries for `hold` days."""
    s, i, out = np.nan_to_num(np.asarray(sig, float)), 0, []
    while i < len(s):
        if s[i] != 0:
            out.append(i)
            i += hold
        else:
            i += 1
    return out


def weights(sig, size, hold=HOLD):
    """Daily position: side * size fixed at entry, held for `hold` days. Returns (weights Series, entry indices)."""
    w, s, z = np.zeros(len(sig)), np.nan_to_num(np.asarray(sig, float)), np.nan_to_num(np.asarray(size, float))
    ent = one_at_a_time(s, hold)
    for i in ent:
        w[i:i + hold] = s[i] * z[i]
    return pd.Series(w, index=sig.index), ent


def bh(p):
    """Benjamini-Hochberg q-values for a dict {name: p}."""
    keys = sorted(p, key=p.get)
    m, run, out = len(keys), 1.0, {}
    for i, k in reversed(list(enumerate(keys))):
        run = min(run, p[k] * m / (i + 1))
        out[k] = float(run)
    return out


def boot_ratio_diff(a1, b1, a2, b2, draws, rng):
    """Bootstrap over calendar blocks of (sum a1 / sum b1) - (sum a2 / sum b2); arrays have one row per block. Returns (estimate, two-sided p)."""
    a1, b1, a2, b2 = (np.asarray(v, float) for v in (a1, b1, a2, b2))
    idx = rng.integers(0, len(a1), (draws, len(a1)))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = a1[idx].sum(1) / b1[idx].sum(1) - a2[idx].sum(1) / b2[idx].sum(1)
        est = a1.sum() / b1.sum() - a2.sum() / b2.sum()
    r = r[np.isfinite(r)]
    return float(est), min(1.0, 2 * min(float(np.mean(r <= 0)), float(np.mean(r >= 0)))) if len(r) else float("nan")


def p_mean_le_zero(x, draws, rng):
    """P(mean <= 0) of a daily series, resampling calendar months."""
    x = pd.Series(x).dropna()
    g = x.groupby(x.index.tz_localize(None).to_period("M"))
    s, n = g.sum().to_numpy(), g.count().to_numpy()
    idx = rng.integers(0, len(s), (draws, len(s)))
    return float(np.mean(s[idx].sum(1) / n[idx].sum(1) <= 0))


# ------------------------------------------------------------------ rules (pure: d has c, sig, r24, r72, pos30, funding, P_rv, P_oi, P_volume)
def coil_break(d):
    recent = d["P_rv"].shift(1).rolling(5, min_periods=1).min() <= LOW
    up = d["c"] > d["c"].shift(1).rolling(20, min_periods=20).max()
    dn = d["c"] < d["c"].shift(1).rolling(20, min_periods=20).min()
    return pd.Series(np.where(recent & up, 1.0, np.where(recent & dn, -1.0, 0.0)), index=d.index)


def lever_coil(d):
    on = (d["P_oi"] >= HIGH) & ((d["r72"] / (d["sig"] * math.sqrt(3))).abs() <= 0.5)
    return (-np.sign(d["funding"])).where(on, 0.0).fillna(0.0)


def range_press(d):
    coil = d["P_rv"] <= LOW
    return pd.Series(np.where(coil & (d["pos30"] >= 0.8), 1.0, np.where(coil & (d["pos30"] <= 0.2), -1.0, 0.0)), index=d.index)


def impulse(d):
    on = ((d["r24"] / d["sig"]).abs() >= 2) & (d["P_volume"] >= HIGH)
    return np.sign(d["r24"]).where(on, 0.0).fillna(0.0)


RULES = dict(COIL_BREAK=coil_break, LEVER_COIL=lever_coil, RANGE_PRESS=range_press, IMPULSE=impulse)


# ------------------------------------------------------------------ study
def panel(lab, ca):
    out = {}
    for s in ca.REF:
        f, days = lab.fr[s], lab.days
        c = f["close"].reindex(days)
        lc = np.log(f["close"])
        d = pd.DataFrame(dict(c=c, sig=c.pct_change(fill_method=None).rolling(30, min_periods=20).std()))
        d["r24"], d["r72"] = (lc - lc.shift(24)).reindex(days), (lc - lc.shift(72)).reindex(days)
        hi, lo = f["close"].rolling(720, min_periods=500).max(), f["close"].rolling(720, min_periods=500).min()
        d["pos30"] = ((f["close"] - lo) / (hi - lo)).reindex(days)
        for new, col in (("rv", "rv7_rv90"), ("oi", "oi_72h_z"), ("funding", "funding_z"), ("volume", "volume_z"), ("taker", "taker_buy_24h")):
            d[new] = f[col].reindex(days).replace([np.inf, -np.inf], np.nan)
        d["r72z"] = d["r72"] / (d["sig"] * math.sqrt(3))
        d["impulse"] = (d["r24"] / d["sig"]).abs()
        for k in FEATURES:
            d[f"P_{k}"] = trailing_pct(d[k]).to_numpy()
        d["norm"] = forward_norm(d["c"], d["sig"])
        d["vol_ann"] = d["sig"] * math.sqrt(365)
        d["size"] = (0.20 / d["vol_ann"]).clip(upper=2.0)
        out[s] = d
    return out


def screen(P, rc, draws, rng):
    rows = []
    for s, d in P.items():
        m = (d.index >= rc.SEL0) & (d.index < rc.END) & d["norm"].notna().to_numpy()
        rows.append(d.loc[m].assign(coin=s))
    A = pd.concat(rows)
    A["big"], A["up"] = A["norm"].abs() >= BIG, A["norm"] >= BIG
    A["month"] = A.index.tz_localize(None).to_period("M")
    months = sorted(A["month"].unique())
    res, pm, pd_ = {}, {}, {}
    pers = dict(half1=A.index < rc.HALF, half2=(A.index >= rc.HALF) & (A.index < rc.SEL1), test=A.index >= rc.SEL1)
    for k in FEATURES:
        for name, cond in ((f"{k}_low", A[f"P_{k}"] <= LOW), (f"{k}_high", A[f"P_{k}"] >= HIGH)):
            valid = A[f"P_{k}"].notna()
            on, off = cond & valid, ~cond & valid

            def by(mask, col=None):
                g = (A.loc[mask, col].astype(float) if col else pd.Series(1.0, index=A.index[mask])).groupby(A.loc[mask, "month"]).sum()
                return g.reindex(months).fillna(0.0).to_numpy()
            lift, p_l = boot_ratio_diff(by(on, "big"), by(on), by(off, "big"), by(off), draws, rng)
            bon, boff = on & A["big"], off & A["big"]
            dir_, p_d = boot_ratio_diff(by(bon, "up"), by(bon), by(boff, "up"), by(boff), draws, rng)
            per = {}
            for pn, pm_ in pers.items():
                a, b = bon.to_numpy() & pm_, boff.to_numpy() & pm_
                per[pn] = round(float(A["up"].to_numpy()[a].mean() - A["up"].to_numpy()[b].mean()), 3) if a.any() and b.any() else None
            pm[name], pd_[name] = p_l, p_d
            res[name] = dict(n=int(on.sum()), base_big=round(float(A.loc[off, "big"].mean()), 3), p_big=round(float(A.loc[on, "big"].mean()), 3), lift=round(lift, 3), p_lift=round(p_l, 4), n_big=int(bon.sum()),
                             up_share=round(float(A.loc[bon, "up"].mean()), 3), up_share_off=round(float(A.loc[boff, "up"].mean()), 3), dir_diff=round(dir_, 3), p_dir=round(p_d, 4), dir_periods=per,
                             no_big_share=round(float(1 - A.loc[on, "big"].mean()), 3))
    ql, qd = bh(pm), bh(pd_)
    for k, r in res.items():
        r["q_lift"], r["q_dir"] = round(ql[k], 4), round(qd[k], 4)
        v = [x for x in r["dir_periods"].values() if x is not None]
        r["dir_gate"] = bool(qd[k] <= 0.20 and len(v) == 3 and (all(x > 0 for x in v) or all(x < 0 for x in v)) and r["n_big"] >= MIN_BIG)
    return res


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
    rng = np.random.default_rng(20261109)
    P = panel(lab, ca)
    res = dict(schema_version="big_move_v1", costs=costs, screen=screen(P, rc, a.draws, rng), rules={}, posthoc={})
    print(json.dumps(res["screen"], ensure_ascii=False)[:3000], flush=True)

    def book(W, mode):
        parts = []
        for s in ca.REF:
            n, _, _ = ce.coin_book(lab.fr[s], W[s], pd.Series(1 / 3, index=days), mode, lab.wins.get(s) if mode == "maker" else None)
            x = s20.win(n, sr.START, sr.END)
            parts.append(x[(x.index >= rc.SEL0) & (x.index < rc.END)])
        return pd.concat(parts, axis=1).fillna(0).sum(axis=1)

    C = {s: d["c"].to_numpy() for s, d in P.items()}

    def net_fn(s, i, side):
        return side * (C[s][i + HOLD] / C[s][i] - 1) - ROUND_TRIP if i + HOLD < len(C[s]) else float("nan")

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
            W[s], ent = weights(SIG[s].reindex(d.index).fillna(0.0), d["size"])
            for i in ent:
                t = d.index[i]
                if rc.SEL0 <= t < rc.END:
                    trades.append(dict(coin=s, i=i, t=t, side=float(SIG[s].iloc[i]), norm=float(d["norm"].iloc[i])))
        x = book(W, "maker")
        tk = book(W, "taker")
        per = {k: (x[m].sum()) for k, m in dict(half1=x.index < rc.HALF, half2=(x.index >= rc.HALF) & (x.index < rc.SEL1), test=x.index >= rc.SEL1).items()}
        nets = [net_fn(q["coin"], q["i"], q["side"]) for q in trades]
        nets = [v for v in nets if np.isfinite(v)]
        rnd = rc.same_month_random(trades, net_fn, cand, reps=a.reps) if trades else np.array([np.nan])
        act = float(np.mean(nets)) if nets else float("nan")
        n = [q["norm"] * q["side"] for q in trades if np.isfinite(q["norm"])]
        sides = np.array([q["side"] for q in trades]) if trades else np.array([0.0])
        return dict(net=x, summary=dict(
            trades=len(trades), long_share=round(float(np.mean(sides > 0)), 3), by_coin={s: int(sum(q["coin"] == s for q in trades)) for s in P},
            perf=rc.perf(x), periods_sum_pct={k: round(float(v) * 100, 2) for k, v in per.items()}, sharpe_taker=round(rc.sharpe(tk), 2), p_mean_le_0=round(p_mean_le_zero(x, a.draws, rng), 4),
            trade_net_bps=round(act * 1e4, 1), random_net_bps=round(float(np.nanmean(rnd)) * 1e4, 1), random_p=round(float(np.mean(rnd >= act)), 4),
            hit=dict(big_right=round(float(np.mean(np.array(n) >= BIG)), 3), big_wrong=round(float(np.mean(np.array(n) <= -BIG)), 3), no_big=round(float(np.mean(np.abs(np.array(n)) < BIG)), 3)) if n else None,
            contribution=rc.contribution(x.reindex(sl.index).fillna(0.0), sl)))

    def decide(items, need_random_all=False):
        q = bh({k: v["summary"]["p_mean_le_0"] for k, v in items.items()})
        for k, v in items.items():
            r = v["summary"]
            one = need_random_all or max(r["long_share"], 1 - r["long_share"]) > 0.80
            r["q"] = round(q[k], 4)
            r["needs_random_control"] = bool(one)
            r["paper_watch"] = bool(r["p_mean_le_0"] <= 0.10 and q[k] <= 0.20 and all(x >= 0 for x in r["periods_sum_pct"].values()) and r["trades"] >= MIN_TRADES and (not one or r["random_p"] <= 0.10))

    items = {k: evaluate({s: fn(d) for s, d in P.items()}) for k, fn in RULES.items()}
    decide(items)
    res["rules"] = {k: v["summary"] for k, v in items.items()}
    print(json.dumps({k: {x: y for x, y in v.items() if x != "contribution"} for k, v in res["rules"].items()}, ensure_ascii=False, default=str), flush=True)

    gated = [k for k, v in res["screen"].items() if v["dir_gate"]]
    if gated:
        post = {}
        for k in gated:
            f, level = k.rsplit("_", 1)
            side = 1.0 if res["screen"][k]["dir_diff"] > 0 else -1.0
            post[k] = evaluate({s: pd.Series(np.where((d[f"P_{f}"] <= LOW) if level == "low" else (d[f"P_{f}"] >= HIGH), side, 0.0), index=d.index) for s, d in P.items()})
        decide(post, need_random_all=True)
        res["posthoc"] = {k: v["summary"] for k, v in post.items()}
        print("POSTHOC", json.dumps({k: {x: y for x, y in v.items() if x != "contribution"} for k, v in res["posthoc"].items()}, ensure_ascii=False, default=str), flush=True)
        pd.DataFrame({k: v["net"] for k, v in post.items()}).to_parquet(out / "posthoc_daily_net.parquet")
    pd.DataFrame({k: v["net"] for k, v in items.items()}).to_parquet(out / "rules_daily_net.parquet")
    (out / "big_move.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
