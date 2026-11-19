"""H1 fuel exhaustion (plan analysis/reports/f1_fuel_20261119/PLAN_f1_fuel.md).

Within a CROWD-F1 episode, Q(D) = FRAG(D) / max FRAG over the episode's days so far, where FRAG(D) is the crowd-side near-liquidation (within 10 %)
notional of Hyperliquid accounts below 100 k USD in the snapshot labelled D - 1. Flushed day: Q <= 0.5 (episode day k >= 2). Tests whether
F1's next-day return and remaining-run return are lower on flushed days. Hyperliquid data only up to 2026-10-14 (later days are the forward window).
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
import research_core as rc  # noqa: E402

PLAN = "analysis/reports/f1_fuel_20261119/PLAN_f1_fuel.md"
DAILY = ROOT / "analysis/reports/hl_positions_20261113/raw/daily.csv"
COINS = ("BTC", "ETH", "SOL")
SMALL = ("B1", "B2", "B3")
LAST = pd.Timestamp("2026-10-14", tz="UTC")
FLUSH = 0.5
SEED, DRAWS = 20261119, 2000


def episodes(w):
    """[(first index, last index, side)] of consecutive same-sign non-zero targets."""
    s = np.sign(np.nan_to_num(np.asarray(w, float)))
    out, i = [], 0
    while i < len(s):
        if s[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        out.append((i, j, int(s[i])))
        i = j + 1
    return out


def ratio_to_peak(values):
    """values[k] for episode days k = 0.. (nan = missing). Q[k] = values[k] / max(values[0..k]) for k >= 1 with a valid value and positive peak."""
    v = np.asarray(values, float)
    q = np.full(len(v), np.nan)
    peak = -np.inf
    for k in range(len(v)):
        if np.isfinite(v[k]):
            peak = max(peak, v[k])
            if k >= 1 and peak > 0:
                q[k] = v[k] / peak
    return q


def state_table():
    """Per (day label, coin): crowd-side building blocks from the snapshot of that day."""
    d = pd.read_csv(DAILY)
    d["day"] = pd.to_datetime(d["day"], utc=True)
    d = d[(d["bucket"] != "UNMATCHED") & (d["day"] <= LAST)]
    out = {}
    for (day, coin), g in d.groupby(["day", "coin"]):
        x = {(b, s): r for b, s, r in zip(g["bucket"], g["side"], g.to_dict("records"))}
        get = lambda b, s, k: float(x[(b, s)][k]) if (b, s) in x else 0.0  # noqa: E731
        out[(day, coin)] = dict(frag_long=sum(get(b, "long", "near10") for b in SMALL), frag_short=sum(get(b, "short", "near10") for b in SMALL),
                                small_long=sum(get(b, "long", "usd") for b in SMALL), small_short=sum(get(b, "short", "usd") for b in SMALL),
                                b5_long=get("B5", "long", "usd"), b5_short=get("B5", "short", "usd"))
    return out


def coin_days(state):
    """One row per F1 coin-day in the window with Q measures, R and RE."""
    L = rc.lab()
    days = L.days
    first = min(k[0] for k in state) + pd.Timedelta(days=1)
    rows = []
    for coin in COINS:
        w = rc.crowd_targets(coin, 0.75).reindex(days).fillna(0.0).to_numpy()
        c = L.fr[coin]["close"].reindex(days).to_numpy()
        for a, b, side in episodes(w):
            idx = [i for i in range(a, b + 1) if first <= days[i] <= LAST]
            if not idx:
                continue
            crowd = "long" if side < 0 else "short"
            ours = "short" if crowd == "long" else "long"
            def pick(i, f):
                st = state.get((days[i] - pd.Timedelta(days=1), coin))  # D - 1 snapshot: known before the 00:00 decision of D
                return np.nan if st is None else f(st)
            frag = [pick(i, lambda st: st[f"frag_{crowd}"]) for i in range(a, b + 1)]
            small = [pick(i, lambda st: st[f"small_{crowd}"]) for i in range(a, b + 1)]
            b5 = [pick(i, lambda st: st[f"b5_{ours}"] - st[f"b5_{crowd}"]) for i in range(a, b + 1)]
            qf, qs, qb = ratio_to_peak(frag), ratio_to_peak(small), ratio_to_peak(b5)
            end = b + 1 if b + 1 < len(c) else b
            for k, i in enumerate(range(a, b + 1)):
                if not (first <= days[i] <= LAST):
                    continue
                if i + 1 >= len(c) or not (np.isfinite(c[i]) and np.isfinite(c[i + 1])):
                    continue
                rows.append(dict(day=days[i], coin=coin, side=side, k=k + 1, ep=f"{coin}_{days[a]:%Y%m%d}", frag=frag[k], q=qf[k], q_small=qs[k], q_b5=qb[k],
                                 R=side * (c[i + 1] / c[i] - 1), RE=side * (c[end] / c[i] - 1)))
    X = pd.DataFrame(rows)
    X["week"] = (X["day"].dt.tz_convert(None) - pd.Timestamp("2020-01-06")).dt.days // 7
    return X


def boot_diff(X, col, flag, cluster, draws=DRAWS, seed=SEED):
    """Mean col on flag - mean col on not flag; bootstrap over clusters. Returns (diff, p_ge_0, ci90)."""
    rng = np.random.default_rng(seed)
    d0 = X.loc[X[flag], col].mean() - X.loc[~X[flag], col].mean()
    groups = [g for _, g in X.groupby(cluster)]
    out = []
    for _ in range(draws):
        S = pd.concat([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        if S[flag].any() and (~S[flag]).any():
            out.append(S.loc[S[flag], col].mean() - S.loc[~S[flag], col].mean())
    out = np.array(out)
    return float(d0), float((out >= 0).mean()), [float(np.quantile(out, 0.05)), float(np.quantile(out, 0.95))]


def boot_rho(X, a, b, draws=DRAWS, seed=SEED):
    rng = np.random.default_rng(seed)
    r0 = X[[a, b]].corr("spearman").iloc[0, 1]
    groups = [g for _, g in X.groupby("week")]
    out = [pd.concat([groups[j] for j in rng.integers(0, len(groups), len(groups))])[[a, b]].corr("spearman").iloc[0, 1] for _ in range(draws // 4)]
    return float(r0), [float(np.nanquantile(out, 0.05)), float(np.nanquantile(out, 0.95))]


def rule_sim(X):
    """F1 vs F1 flat from the first flushed day to the episode end, same book (maker model), on the Hyperliquid window."""
    import crowd_economics as ce
    import crowd_serious20 as s20
    import crowd_stack_robust as sr
    L = rc.lab()
    base, var = [], []
    for coin in COINS:
        w = rc.crowd_targets(coin, 0.75).reindex(L.days).fillna(0.0)
        v = w.copy()
        for ep, g in X[X["coin"] == coin].groupby("ep"):
            fl = g.loc[g["q"] <= FLUSH, "day"]
            if len(fl):
                v[(v.index >= fl.min()) & (v.index <= g["day"].max())] = 0.0
        for ww, acc in ((w, base), (v, var)):
            n, _, _ = ce.coin_book(L.fr[coin], ww, pd.Series(1 / 3, index=L.days), "maker", L.wins.get(coin))
            acc.append(s20.win(n, sr.START, sr.END))
    lo, hi = X["day"].min(), LAST + pd.Timedelta(days=1)
    out = {}
    for name, parts in (("F1", base), ("F1_exit_on_flush", var)):
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        x = x[(x.index >= lo) & (x.index <= hi)]
        eq = x.cumsum()
        out[name] = dict(days=int(len(x)), sharpe=round(rc.sharpe(x), 2), sum_pct=round(float(x.sum() * 100), 1), max_dd_pts=round(float((eq - eq.cummax()).min() * 100), 1))
    return out


def run(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    rc.use_costs()
    X = coin_days(state_table())
    V = X[(X["k"] >= 2) & X["q"].notna()].copy()
    V["flushed"] = V["q"] <= FLUSH
    mid = V["day"].sort_values().iloc[len(V) // 2]
    r4 = lambda x: round(float(x), 4)  # noqa: E731
    res = dict(schema_version="f1_fuel_v1", plan=PLAN, coin_days=int(len(X)), valid_k2=int(len(V)), flushed=int(V["flushed"].sum()),
               episodes=int(X["ep"].nunique()), window=[str(X["day"].min())[:10], str(LAST)[:10]], split=str(mid)[:10])
    d, p, ci = boot_diff(V, "R", "flushed", "week")
    halves = {h: r4(G.loc[G["flushed"], "R"].mean() - G.loc[~G["flushed"], "R"].mean()) for h, G in (("h1", V[V["day"] < mid]), ("h2", V[V["day"] >= mid]))}
    verdict = "SUPPORTED" if d < 0 and p <= 0.10 and all(v < 0 for v in halves.values()) else ("NOT_SUPPORTED" if d >= 0 else "INCONCLUSIVE")
    res["T1"] = dict(mean_R_flushed_bps=r4(V.loc[V["flushed"], "R"].mean() * 1e4), mean_R_not_bps=r4(V.loc[~V["flushed"], "R"].mean() * 1e4),
                     diff_bps=r4(d * 1e4), p_diff_ge_0=r4(p), ci90_bps=[r4(x * 1e4) for x in ci], halves_bps={h: r4(v * 1e4) for h, v in halves.items()},
                     by_side={str(sd): dict(n_flushed=int(G["flushed"].sum()), n_not=int((~G["flushed"]).sum()),
                                            diff_bps=r4((G.loc[G["flushed"], "R"].mean() - G.loc[~G["flushed"], "R"].mean()) * 1e4)) for sd, G in V.groupby("side")},
                     by_coin={cn: dict(n_flushed=int(G["flushed"].sum()), diff_bps=r4((G.loc[G["flushed"], "R"].mean() - G.loc[~G["flushed"], "R"].mean()) * 1e4))
                              for cn, G in V.groupby("coin")},
                     verdict=verdict)
    rho, rci = boot_rho(V, "q", "R")
    res["T2"] = dict(spearman_q_R=r4(rho), ci90=[r4(x) for x in rci], tertiles_bps={str(i): r4(G["R"].mean() * 1e4) for i, G in V.groupby(pd.qcut(V["q"].rank(method="first"), 3, labels=False))})  # ranks: many Q = 1 (new peaks)
    d3, p3, ci3 = boot_diff(V, "RE", "flushed", "ep")
    res["T3"] = dict(mean_RE_flushed_pct=r4(V.loc[V["flushed"], "RE"].mean() * 100), mean_RE_not_pct=r4(V.loc[~V["flushed"], "RE"].mean() * 100),
                     diff_pct=r4(d3 * 100), p_diff_ge_0=r4(p3), ci90_pct=[r4(x * 100) for x in ci3])
    sec = {}
    for col in ("q_small", "q_b5"):
        S = V[V[col].notna()].copy()
        S["f"] = S[col] <= FLUSH
        if S["f"].any() and (~S["f"]).any():
            ds, ps, cs = boot_diff(S, "R", "f", "week")
            sec[col] = dict(n_flagged=int(S["f"].sum()), n=int(len(S)), diff_bps=r4(ds * 1e4), p_diff_ge_0=r4(ps), ci90_bps=[r4(x * 1e4) for x in cs])
    res["secondary"] = sec
    res["rule_sim"] = rule_sim(X)
    X.to_csv(out_dir / "coin_days.csv", index=False)
    (out_dir / "f1_fuel.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "analysis/reports/f1_fuel_20261119/raw"))
    a = ap.parse_args()
    out = Path(a.out)
    if (out / "f1_fuel.json").exists():
        raise SystemExit("report exists; not overwritten")
    print(json.dumps(run(out), indent=1, default=str))


if __name__ == "__main__":
    main()
