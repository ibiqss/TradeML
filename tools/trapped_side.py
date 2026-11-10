"""Trapped side: price moves against a side while that side adds open interest and pays funding (plan analysis/reports/trapped_side_20261110/PLAN_trapped_side.md).
Usage: python tools/trapped_side.py OUT_DIR [--reps 2000]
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
import big_move_study as b  # noqa: E402
import cell_dn_lv_alts as a  # noqa: E402

COINS = a.CORE + a.ALTS
P_MAX, Q_MAX = 0.10, 0.20
FAMILY = "trapped_side_v1"
PLAN = "analysis/reports/trapped_side_20261110/PLAN_trapped_side.md"


# ------------------------------------------------------------------ rules (pure; d has r72z, P_oi, funding)
def trapped_longs(d):
    return pd.Series(np.where((d["r72z"] <= -1) & (d["P_oi"] >= 0.80) & (d["funding"] > 0), -1.0, 0.0), index=d.index)


def trapped_shorts(d):
    return pd.Series(np.where((d["r72z"] >= 1) & (d["P_oi"] >= 0.80) & (d["funding"] < 0), 1.0, 0.0), index=d.index)


def longs_paying(d):
    return pd.Series(np.where((d["r72z"] <= -1) & (d["funding"] >= 1), -1.0, 0.0), index=d.index)


RULES = dict(TRAPPED_LONGS=trapped_longs, TRAPPED_SHORTS=trapped_shorts, LONGS_PAYING=longs_paying)


def frame(f, days):
    """cell_dn_lv_alts.coin_frame plus the 72 h return in daily sigmas."""
    d = a.coin_frame(f, days, pd.Series("NA", index=days))
    lc = np.log(f["close"])
    d["r72z"] = (lc - lc.shift(72)).reindex(days) / (d["sig"] * math.sqrt(3))
    return d


def decide(n, mean_net, p, q, p_random, period_means, mean_stress, group_means):
    gates = dict(min_trades=n >= a.MIN_TRADES, positive_and_significant=mean_net > 0 and p <= P_MAX and q <= Q_MAX, random_control=p_random <= P_MAX,
                 periods_nonnegative=all(v is not None and v >= 0 for v in period_means.values()), cost_stress=mean_stress > 0, groups_nonnegative=all(v is not None and v >= 0 for v in group_means.values()))
    return ("PAPER-IZLEME" if all(gates.values()) else "RED"), gates


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=2000)
    a_ = ap.parse_args()
    from scipy.stats import norm
    import crowd_economics as ce
    import crowd_serious20 as s20
    import crowd_stack_robust as sr
    import research_core as rc
    import research_eval as ev
    out = Path(a_.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{FAMILY}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; reports are not overwritten")
    rc.use_costs("REAL_USDT_BNB")
    L = rc.lab()
    days = L.days
    rng = np.random.default_rng(20261110)
    frames = {s: frame(L.fr[s], days) for s in COINS}
    pools, closes = {}, {}
    for s, d in frames.items():
        c = d["c"].to_numpy()
        ok = (d.index >= rc.SEL0) & (d.index < rc.END) & np.isfinite(c) & np.r_[np.isfinite(c[a.HOLD:]), np.zeros(a.HOLD, bool)]
        ix = pd.Series(np.flatnonzero(ok), index=d.index[ok])
        pools[s] = {p: g.to_numpy() for p, g in ix.groupby(ix.index.tz_convert(None).to_period("M"))}
        closes[s] = c
    sl = rc.sleeves()
    res, raw = dict(schema_version="trapped_side_v1", side_cost=a.SIDE_COST, rules={}), {}
    for name, fn in RULES.items():
        rows = []
        for s, d in frames.items():
            rows += [dict(coin=s, **q) for q in a.trades(d, fn, rc.SEL0, rc.END)]
        T = pd.DataFrame(rows)
        if T.empty:
            res["rules"][name] = dict(trades=0)
            continue
        t_stat, clusters = a.clustered_t(T["net"], T["t"])
        sims = a.random_control(rows, pools, closes, a_.reps, rng)
        masks = dict(half1=T["t"] < rc.HALF, half2=(T["t"] >= rc.HALF) & (T["t"] < rc.SEL1), test=T["t"] >= rc.SEL1)
        groups = dict(CORE=T["coin"].isin(a.CORE), ALTS=T["coin"].isin(a.ALTS))
        mean = lambda m: float(T.loc[m, "net"].mean()) if m.any() else None  # noqa: E731
        W = {s: b.weights(fn(d).reindex(d.index).fillna(0.0), d["size"], a.HOLD)[0] for s, d in frames.items()}
        old, ce.TAKER = ce.TAKER, a.SIDE_COST
        try:
            parts = []
            for s in COINS:
                n_, _, _ = ce.coin_book(L.fr[s], W[s], pd.Series(1 / len(COINS), index=days), "taker", None)
                x = s20.win(n_, sr.START, sr.END)
                parts.append(x[(x.index >= rc.SEL0) & (x.index < rc.END)])
        finally:
            ce.TAKER = old
        net = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        srt = np.sort(T["net"].to_numpy())[::-1]
        raw[name] = dict(T=T, net=net, p=float(1 - norm.cdf(t_stat)) if np.isfinite(t_stat) else 1.0, p_random=float(np.mean(sims >= T["net"].mean())), periods={k: mean(m) for k, m in masks.items()}, groups={k: mean(m) for k, m in groups.items()}, stress=float((T["gross"] - 2 * a.STRESS_COST).mean()))
        res["rules"][name] = dict(trades=len(T), entry_weeks=clusters, by_group={k: dict(trades=int(m.sum()), mean_net_bps=round(mean(m) * 1e4, 1) if mean(m) is not None else None) for k, m in groups.items()},
                                  by_coin=T.groupby("coin").size().to_dict(), mean_net_bps=round(float(T["net"].mean()) * 1e4, 1), median_net_bps=round(float(T["net"].median()) * 1e4, 1), win=round(float((T["net"] > 0).mean()), 3),
                                  t_weekly=round(t_stat, 2), p_weekly_one_sided=round(raw[name]["p"], 4), random_mean_net_bps=round(float(sims.mean()) * 1e4, 1), random_p=round(raw[name]["p_random"], 4),
                                  period_mean_net_bps={k: (round(v * 1e4, 1) if v is not None else None) for k, v in raw[name]["periods"].items()}, period_trades={k: int(m.sum()) for k, m in masks.items()},
                                  stress_mean_net_bps=round(raw[name]["stress"] * 1e4, 1), drop_best={str(k): round(float(srt[k:].mean()) * 1e4, 1) for k in (5, 10, 20) if k < len(srt)},
                                  by_year_mean_net_bps={int(y): round(float(v) * 1e4, 1) for y, v in T.groupby(T["t"].dt.year)["net"].mean().items()},
                                  daily=dict(perf=rc.perf(net), periods={k: v["sharpe"] for k, v in rc.periods(net).items()}, contribution=rc.contribution(net.reindex(sl.index).fillna(0.0), sl)))
    q = b.bh({k: v["p"] for k, v in raw.items()})
    commit, dirty = ev._git()
    at = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    for k, v in raw.items():
        r = res["rules"][k]
        r["q"] = round(q[k], 4)
        r["status"], r["gates"] = decide(r["trades"], float(v["T"]["net"].mean()), v["p"], q[k], v["p_random"], v["periods"], v["stress"], v["groups"])
        ev.append_ledger(ev.LEDGER, dict(at=at, name=k, family=FAMILY, source="trapped_side", plan=PLAN, code_sha=ev.hashlib.sha256(ev.inspect.getsource(RULES[k]).encode()).hexdigest()[:16], commit=commit, tool_dirty=dirty, hold=a.HOLD, posthoc=False, trades=r["trades"], sharpe=r["daily"]["perf"]["sharpe"], p=round(v["p"], 4), q=r["q"], dsr=None, status=r["status"], flags=[]))
        v["T"].to_csv(out / f"{k}_trades.csv", index=False)
    pd.DataFrame({k: v["net"] for k, v in raw.items()}).to_parquet(out / f"{FAMILY}_daily_net.parquet")
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)), flush=True)


if __name__ == "__main__":
    main()
