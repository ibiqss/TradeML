"""Alpha validation execution E1-E4 (frozen candidates; historical diagnostics, not new OOS).

Plan: analysis/strategy_factory/ideas/alpha_validation_20261014/PLAN.md (commit d8d9fad5), written before results.

Usage: python tools/alpha_validation.py {e1,e2,e3,e4} OUT_DIR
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
import combo_context_study as cc  # noqa: E402
import crowd_basket as cb  # noqa: E402

SEED = 20261014
FULL = (pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC"))
SEL = (pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC"))
TEST = (pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC"))
WINDOWS = dict(selection=SEL, test=TEST, full=FULL)
NORMAL = __import__("statistics").NormalDist()


def cut(x, w):
    return x[(x.index >= w[0]) & (x.index < w[1])]


def sharpe(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean() / x.std(ddof=1) * math.sqrt(365)) if len(x) > 2 and x.std(ddof=1) > 0 else 0.0


def total(x):
    return float(np.prod(1 + np.asarray(x, dtype=float)) - 1)


def summary(x):
    eq = (1 + x).cumprod()
    return dict(total_pct=round(total(x) * 100, 1), sharpe=round(sharpe(x), 2), max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1),
                ann_mean_pct=round(float(x.mean() * 365 * 100), 1), days=int(len(x)))


def ols(y, X, lags=5):
    """OLS with intercept; returns coefficients and Newey-West t-stats."""
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv * n / (n - k)
    se = np.sqrt(np.diag(V))
    r2 = 1 - e.var() / y.var() if y.var() > 0 else 0.0
    return beta, beta / se, float(r2)


# ---------------------------------------------------------------- fast hourly book (identical to crowd_basket.daily_book)
class Book:
    def __init__(self, frames, cost=cb.COST):
        self.cost = cost
        self.coins = []
        for s in cc.SYMBOLS:
            f = frames[s]
            h0 = (f.index.hour == 0)
            idx0 = np.cumsum(h0) - 1
            self.coins.append(dict(r=f["close"].pct_change().fillna(0.0).to_numpy(), fund=f["fund_hourly"].to_numpy(), idx0=idx0, h0=h0, f=f))
        self.index = frames[cc.SYMBOLS[0]].index
        self.day = self.index.floor("D")

    def decisions(self, weight_fn):
        """Per coin, the weight at each hour-0 row (the daily decision vector)."""
        out = []
        for c in self.coins:
            w = pd.Series(weight_fn(c["f"]), index=c["f"].index)
            d = w.where(c["h0"]).ffill().fillna(0.0).to_numpy()[c["h0"]]
            out.append(d)
        return out

    def run(self, decs, cost=None, parts=False):
        cost = self.cost if cost is None else cost
        tot = np.zeros(len(self.index))
        held_all = []
        for c, d in zip(self.coins, decs):
            pos = np.where(c["idx0"] >= 0, np.asarray(d)[np.maximum(c["idx0"], 0)], 0.0) / 3
            held = np.concatenate([[0.0], pos[:-1]])
            dh = np.abs(np.diff(held, prepend=0.0))
            pnl = held * c["r"] - dh * cost - held * c["fund"]
            tot += pnl
            held_all.append(held)
        s = pd.Series(tot, index=self.index).groupby(self.day).sum()
        if parts:
            return s, held_all
        return s


# ---------------------------------------------------------------- E1
def circ_shift(decs, rng, D):
    k = int(rng.integers(60, D - 60))
    return [np.roll(d, k) for d in decs]


def run_shuffle(decs, rng):
    out = []
    for d in decs:
        d = np.asarray(d)
        cuts = np.flatnonzero(np.diff(d) != 0) + 1
        runs = np.split(d, cuts)
        order = rng.permutation(len(runs))
        out.append(np.concatenate([runs[i] for i in order]))
    return out


def block_boot(x, stat, rng, draws=5000, block=10):
    x = np.asarray(x)
    n = len(x)
    nb = int(math.ceil(n / block))
    vals = np.empty(draws)
    for i in range(draws):
        starts = rng.integers(0, n, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        vals[i] = stat(idx)
    return {"p05": float(np.quantile(vals, .05)), "p025": float(np.quantile(vals, .025)), "p50": float(np.median(vals)),
            "p95": float(np.quantile(vals, .95)), "p975": float(np.quantile(vals, .975))}


def e1(out):
    frames, _ = cc.build()
    bk = Book(frames)
    crowd_dec = bk.decisions(cb.crowd_ma200)
    crowd, held = bk.run(crowd_dec, parts=True)
    ref = cb.daily_book(frames, cb.crowd_ma200)
    repro = dict(max_abs_diff=float((crowd - ref.reindex(crowd.index)).abs().max()),
                 selection=summary(cut(ref, SEL)), test=summary(cut(ref, TEST)))
    ones = [np.ones_like(d) for d in crowd_dec]
    M = bk.run(ones)
    SHORT = bk.run([-o for o in ones])

    def trend_fn(f):
        c = f["close"]
        daily = c[c.index.hour == 0]
        return np.sign(daily - daily.rolling(200, min_periods=60).mean()).reindex(f.index).ffill().fillna(0.0).to_numpy()
    trend_dec = bk.decisions(trend_fn)
    TREND = bk.run(trend_dec)
    net_exp = pd.Series(sum(held), index=bk.index).groupby(bk.day).mean()
    gross_exp = pd.Series(sum(np.abs(h) for h in held), index=bk.index).groupby(bk.day).mean()
    df = pd.DataFrame(dict(crowd=crowd, M=M, SHORT=SHORT, TREND=TREND, net=net_exp, gross=gross_exp)).dropna()
    df = cut(df, FULL)
    sel = cut(df, SEL)
    k_short = sel["crowd"].std() / sel["SHORT"].std()
    k_trend = sel["crowd"].std() / sel["TREND"].std()
    res = dict(schema_version="alpha_validation_e1_v1", plan_commit="d8d9fad5", status="HISTORICAL_DIAGNOSTIC_NOT_NEW_OOS",
               reproduction=repro, scale=dict(short=round(float(k_short), 3), trend=round(float(k_trend), 3)), windows={})
    rng = np.random.default_rng(SEED)
    D = len(crowd_dec[0])
    null1 = [bk.run(circ_shift(crowd_dec, rng, D)) for _ in range(1000)]
    null2 = [bk.run(run_shuffle(crowd_dec, rng)) for _ in range(1000)]
    for wname, w in WINDOWS.items():
        x = cut(df, w)
        y = x["crowd"].to_numpy()
        m = x["M"].to_numpy()
        b1, t1, r2_1 = ols(y, m[:, None])
        b2, t2, r2_2 = ols(y, np.column_stack([m, x["TREND"].to_numpy()]))
        bud, tud, _ = ols(y, np.column_stack([np.maximum(m, 0), np.minimum(m, 0)]))
        crash = m <= np.quantile(m, .05)
        bc, tc, _ = ols(y[crash], m[crash][:, None], lags=0)
        explained = (b2[1] * m.mean() + b2[2] * x["TREND"].mean()) / y.mean() if y.mean() != 0 else None
        days = x.index
        top = {}
        order = np.argsort(y)
        logy = np.log1p(y)
        for k in (1, 3, 5, 10):
            yb = y.copy()
            yb[order[-k:]] = 0
            ybw = yb.copy()
            ybw[order[:k]] = 0
            top[str(k)] = dict(total_without_best_pct=round(total(yb) * 100, 1), total_without_best_and_worst_pct=round(total(ybw) * 100, 1),
                               best_days_share_of_log_return=round(float(logy[order[-k:]].sum() / logy.sum()), 2) if logy.sum() != 0 else None,
                               best_days=[str(days[i].date()) for i in order[-k:][::-1]] if k <= 5 else None)
        nulls = {}
        for nname, nl in (("N1_common_circular_shift", null1), ("N2_run_shuffle", null2)):
            sh = np.array([sharpe(cut(n, w).reindex(days).fillna(0).to_numpy()) for n in nl])
            tt = np.array([total(cut(n, w).reindex(days).fillna(0).to_numpy()) for n in nl])
            nulls[nname] = dict(null_sharpe_median=round(float(np.median(sh)), 2), null_sharpe_p95=round(float(np.quantile(sh, .95)), 2),
                                null_total_median_pct=round(float(np.median(tt)) * 100, 1), p_sharpe=round(float(np.mean(sh >= sharpe(y))), 4),
                                p_total=round(float(np.mean(tt >= total(y))), 4))
        rng_b = np.random.default_rng(SEED + 1)
        boot = dict(
            ann_mean_pct=block_boot(y, lambda i: y[i].mean() * 365 * 100, rng_b),
            sharpe=block_boot(y, lambda i: sharpe(y[i]), rng_b),
            total_pct=block_boot(y, lambda i: total(y[i]) * 100, rng_b),
            alpha_ann_pct_after_M_TREND=block_boot(y, lambda i: ols(y[i], np.column_stack([m[i], x["TREND"].to_numpy()[i]]), lags=0)[0][0] * 365 * 100, rng_b, draws=2000))
        boot = {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in boot.items()}
        res["windows"][wname] = dict(
            crowd=summary(x["crowd"]), market_long=summary(x["M"]),
            short_equal_risk=summary(x["SHORT"] * k_short), trend_equal_risk=summary(x["TREND"] * k_trend),
            exposure=dict(net_mean=round(float(x["net"].mean()), 3), net_share_days_short=round(float((x["net"] < -1e-9).mean()), 3),
                          net_share_days_long=round(float((x["net"] > 1e-9).mean()), 3), gross_mean=round(float(x["gross"].mean()), 3),
                          corr_net_exposure_with_market=round(float(np.corrcoef(x["net"], m)[0, 1]), 3)),
            beta=dict(unconditional=round(float(b1[1]), 3), unconditional_t=round(float(t1[1]), 2), r2=round(r2_1, 3),
                      up=round(float(bud[1]), 3), down=round(float(bud[2]), 3), up_t=round(float(tud[1]), 2), down_t=round(float(tud[2]), 2),
                      crash_days=int(crash.sum()), crash_beta=round(float(bc[1]), 3), crash_mean_crowd_pct=round(float(y[crash].mean() * 100), 2),
                      crash_mean_market_pct=round(float(m[crash].mean() * 100), 2), crash_mean_net_exposure=round(float(x["net"].to_numpy()[crash].mean()), 3),
                      crash_days_share_of_crowd_sum=round(float(y[crash].sum() / y.sum()), 2) if y.sum() != 0 else None),
            incremental_alpha=dict(alpha_ann_pct=round(float(b2[0] * 365 * 100), 1), alpha_nw_t=round(float(t2[0]), 2), beta_market=round(float(b2[1]), 3),
                                   beta_market_t=round(float(t2[1]), 2), beta_trend=round(float(b2[2]), 3), beta_trend_t=round(float(t2[2]), 2), r2=round(r2_2, 3),
                                   explained_share_of_mean_return=None if explained is None else round(float(explained), 3),
                                   corr_with_trend=round(float(np.corrcoef(y, x["TREND"])[0, 1]), 3), corr_with_short=round(float(np.corrcoef(y, x["SHORT"])[0, 1]), 3)),
            top_days=top, timing_nulls=nulls, bootstrap=boot)
        print(wname, json.dumps({k: res["windows"][wname][k] for k in ("crowd", "short_equal_risk", "trend_equal_risk", "exposure", "beta", "incremental_alpha", "timing_nulls")}, ensure_ascii=False), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "e1_crowd_attribution.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("reproduction", repro)


# ---------------------------------------------------------------- E2
HALVES = {"H1": (pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2024-07-01", tz="UTC")),
          "H2": (pd.Timestamp("2024-07-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC"))}


def half_of(t):
    return "H1" if t < HALVES["H2"][0] else "H2"


def s8_events(frames, H):
    """Exact replica of combo_context_study.part_a event selection for S8_squeeze_break."""
    ev, pools = [], {}
    for s in cc.SYMBOLS:
        f = frames[s][frames[s].index.hour % 4 == 0]
        f = f[(f.index >= HALVES["H1"][0]) & (f.index < cc.END)]
        side, mask = cc.states(f)["S8_squeeze_break"]
        squeeze = ((f["rv7_rv90_pct365"] <= 0.2) & (f["dvol_pct90"] <= 0.3)).fillna(False).to_numpy()
        fwd, fund = f[f"fwd_{H}"].to_numpy(), f[f"fund_fwd_{H}"].to_numpy()
        last = None
        for i in np.flatnonzero(mask.fillna(False).to_numpy()):
            t = f.index[i]
            if last is not None and t < last + pd.Timedelta(hours=H):
                continue
            if not np.isfinite(fwd[i]):
                continue
            sd = int(side.iloc[i])
            ev.append(dict(symbol=s, entry_time=t, exit_time=t + pd.Timedelta(hours=H), side=sd, gross=float(sd * fwd[i]),
                           fund=float(-sd * fund[i]), net=float(sd * fwd[i] - 0.002 - sd * fund[i])))
            last = t
        for hk, hw in HALVES.items():
            ok = squeeze & np.isfinite(fwd) & (f.index >= hw[0]) & (f.index < hw[1])
            pools[(s, hk)] = (f.index[ok], fwd[ok], fund[ok])
    return pd.DataFrame(ev).sort_values("entry_time").reset_index(drop=True), pools


def s8_null(ev, pools, rng, draws=1000):
    groups = ev.groupby([ev.symbol, ev.entry_time.map(half_of)])
    means = np.empty(draws)
    for k in range(draws):
        nets = []
        for (s, hk), g in groups:
            t, fwd, fund = pools[(s, hk)]
            pick = rng.choice(len(t), size=len(g), replace=len(t) < len(g))
            sd = g["side"].to_numpy()
            nets.append(sd * fwd[pick] - 0.002 - sd * fund[pick])
        means[k] = np.concatenate(nets).mean()
    return means


def k2c4_ledgers():
    import k2c4_core as core
    import k2c4_reeval as kr
    data = kr.load()
    decs = {s: core.decisions(a, a["_index"], s) for s, a in data.items()}
    configs = {"K2C4_joint_K2_168": (("K2", "C4"), {"K2": 168, "C4": 72}), "K2_72": (("K2",), {"K2": 72, "C4": 72}),
               "C4_72": (("C4",), {"K2": 72, "C4": 72})}
    out = {}
    for name, (use, hold) in configs.items():
        items = [(d, data[s]) for s, v in decs.items() for d in v if d["playbook"] in use]
        trades, _ = core.execute(items, hold, start=kr.START)
        rows = []
        for t in trades:
            if t["status"] == "PENDING":
                continue
            idx = data[t["symbol"]]["_index"]
            gross = t["side"] * (t["exit"] / t["entry"] - 1)
            rows.append(dict(playbook=t["playbook"], symbol=t["symbol"], side=t["side"], entry_time=t["entry_time"], exit_time=idx[t["exit_j"]],
                             status=t["status"], gross=gross, fund=gross - core.COST - t["net"], net=t["net"]))
        out[name] = (pd.DataFrame(rows).sort_values("entry_time").reset_index(drop=True), use, hold)
    return out, data, core


def k2c4_null(ev, use, hold, data, core, rng, draws=1000):
    groups = {}
    for _, r in ev.iterrows():
        key = (r.playbook, r.symbol, r.side, half_of(r.entry_time))
        groups[key] = groups.get(key, 0) + 1
    pools = {}
    for (p, s, side, hk), k in groups.items():
        a = data[s]
        idx = a["_index"]
        tsm = np.nan_to_num(a["tsmom"])
        ctx = (tsm <= -.5) if p == "K2" else (tsm * side >= .5)
        hw = HALVES[hk]
        pools[(p, s, side, hk)] = np.flatnonzero(ctx & (idx >= hw[0]) & (idx < hw[1]) & (np.arange(len(idx)) + hold[p] < len(idx)))
    means = np.empty(draws)
    for k in range(draws):
        items = []
        for (p, s, side, hk), n in groups.items():
            pool = pools[(p, s, side, hk)]
            for j in rng.choice(pool, size=n, replace=len(pool) < n):
                items.append((dict(playbook=p, symbol=s, j=int(j), time=data[s]["_index"][j], side=side), data[s]))
        tr, _ = core.execute(items, hold)
        nets = [t["net"] for t in tr if t["status"] != "PENDING"]
        means[k] = np.mean(nets) if nets else np.nan
    return means


def clusters(ev):
    cid, cur_end, c = [], None, -1
    for _, r in ev.sort_values("entry_time").iterrows():
        if cur_end is None or r.entry_time > cur_end:
            c += 1
            cur_end = r.exit_time
        else:
            cur_end = max(cur_end, r.exit_time)
        cid.append(c)
    return np.array(cid)


def event_report(ev, null_means, rng):
    ev = ev.sort_values("entry_time").reset_index(drop=True)
    ev["cluster"] = clusters(ev)
    net = ev["net"].to_numpy()
    cl = ev.groupby("cluster")["net"].agg(["sum", "size"])
    resid = (ev["net"] - net.mean()).groupby(ev["cluster"]).sum().to_numpy()
    G = len(resid)
    se = math.sqrt((resid ** 2).sum() * G / (G - 1)) / len(net) if G > 1 else float("nan")
    order = cl["sum"].sort_values(ascending=False).index
    top = {}
    for k in (1, 3, 5):
        keep = ~ev["cluster"].isin(order[:k])
        top[str(k)] = dict(events_removed=int((~keep).sum()), mean_net_bps_without=round(float(ev.loc[keep, "net"].mean() * 1e4), 1),
                           sum_net_pct_without=round(float(ev.loc[keep, "net"].sum() * 100), 1),
                           share_of_sum=round(float(cl["sum"].loc[order[:k]].sum() / ev["net"].sum()), 2) if ev["net"].sum() != 0 else None)
    ids = cl.index.to_numpy()
    boots = np.empty(5000)
    by = {c: g["net"].to_numpy() for c, g in ev.groupby("cluster")}
    for i in range(5000):
        pick = rng.choice(ids, size=len(ids), replace=True)
        boots[i] = np.concatenate([by[c] for c in pick]).mean()
    halves = {}
    for hk, hw in HALVES.items():
        h = ev[(ev.entry_time >= hw[0]) & (ev.entry_time < hw[1])]
        halves[hk] = dict(events=int(len(h)), clusters=int(h["cluster"].nunique()), mean_net_bps=round(float(h["net"].mean() * 1e4), 1) if len(h) else None)
    nm = null_means[np.isfinite(null_means)]
    return dict(
        events=int(len(ev)), by_symbol={s: int((ev.symbol == s).sum()) for s in cc.SYMBOLS}, by_side={"long": int((ev.side > 0).sum()), "short": int((ev.side < 0).sum())},
        independent_clusters=int(G), multi_coin_clusters=int((cl["size"] > 1).sum()), max_cluster_size=int(cl["size"].max()),
        mean_gross_bps=round(float(ev["gross"].mean() * 1e4), 1), mean_net_bps=round(float(net.mean() * 1e4), 1), median_net_bps=round(float(np.median(net) * 1e4), 1),
        win=round(float((net > 0).mean()), 2), cluster_t=round(float(net.mean() / se), 2) if se > 0 else None,
        cluster_boot_ci_bps=dict(p025=round(float(np.quantile(boots, .025) * 1e4), 1), p05=round(float(np.quantile(boots, .05) * 1e4), 1),
                                 p95=round(float(np.quantile(boots, .95) * 1e4), 1), p975=round(float(np.quantile(boots, .975) * 1e4), 1),
                                 share_le_0=round(float(np.mean(boots <= 0)), 4)),
        top_clusters=top, halves=halves,
        regime_matched_null=dict(draws=int(len(nm)), null_mean_bps_median=round(float(np.median(nm) * 1e4), 1), null_mean_bps_p95=round(float(np.quantile(nm, .95) * 1e4), 1),
                                 p_null_ge_real=round(float(np.mean(nm >= net.mean())), 4)))


def e2(out):
    rng = np.random.default_rng(SEED)
    frames, _ = cc.build()
    res = dict(schema_version="alpha_validation_e2_v1", plan_commit="d8d9fad5", status="HISTORICAL_DIAGNOSTIC_NOT_NEW_OOS", candidates={})
    ledgers = {}
    for H in (72, 24):
        ev, pools = s8_events(frames, H)
        name = f"S8_{H}"
        rep = event_report(ev, s8_null(ev, pools, rng), rng)
        res["candidates"][name] = rep
        ledgers[name] = ev
        print(name, json.dumps(rep, ensure_ascii=False, default=str), flush=True)
    del frames
    kl, data, core = k2c4_ledgers()
    for name, (ev, use, hold) in kl.items():
        rep = event_report(ev, k2c4_null(ev, use, hold, data, core, rng), rng)
        res["candidates"][name] = rep
        ledgers[name] = ev
        print(name, json.dumps(rep, ensure_ascii=False, default=str), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "e2_rare_events.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    led = pd.concat([v.assign(candidate=k) for k, v in ledgers.items()], ignore_index=True)
    led["cluster"] = np.concatenate([clusters(v.sort_values("entry_time")) for v in ledgers.values()])
    led.to_csv(out / "e2_event_ledger.csv", index=False)


# ---------------------------------------------------------------- E3
RTS = (10, 12, 15, 20, 40)


def corwin_schultz(h, l):
    """Corwin-Schultz high-low spread estimator on consecutive bar pairs (proxy, not a measurement)."""
    lh = np.log(h / l) ** 2
    beta = lh[:-1] + lh[1:]
    gamma = np.log(np.maximum(h[:-1], h[1:]) / np.minimum(l[:-1], l[1:])) ** 2
    k = 3 - 2 * math.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return np.maximum(s, 0)


def drift_book(bk, decs, cost):
    """Units fixed between daily decisions (position drifts with price); trades at each decision = target - drifted notional."""
    n = len(bk.index)
    E = 1.0
    N = np.zeros(3)
    eq = np.empty(n)
    traded = 0.0
    r = np.column_stack([c["r"] for c in bk.coins])
    fund = np.column_stack([c["fund"] for c in bk.coins])
    h0 = bk.coins[0]["h0"]
    idx0 = bk.coins[0]["idx0"]
    D = np.column_stack(decs)
    for t in range(n):
        if t > 0:
            pnl = (N * r[t]).sum() - (N * fund[t]).sum()
            N = N * (1 + r[t])
            E += pnl
        if h0[t]:
            target = D[idx0[t]] / 3 * E
            tr = np.abs(target - N).sum()
            E -= tr * cost
            traded += tr / E
            N = target
        eq[t] = E
    s = pd.Series(eq, index=bk.index)
    daily = s.groupby(bk.day).last()
    ret = daily.pct_change().fillna(daily.iloc[0] - 1)
    return ret, traded


def e3(out):
    res = dict(schema_version="alpha_validation_e3_v1", plan_commit="d8d9fad5", status="HISTORICAL_DIAGNOSTIC_NOT_NEW_OOS")
    res["fee_split"] = dict(model_cost_per_side_bps=10, exchange_taker_fee_bps=5.0, exchange_maker_fee_bps=2.0, assumed_slippage_per_side_bps=5.0,
                            source="Binance USDⓈ-M VIP0 ücret tablosu (dış bilgi, repoda yalnız analysis/strategy_factory/validation_harness.py:404-406 aynı oranları kullanıyor); "
                                   "kayma payı ölçüm değil varsayım (tools/intraday_engine.py docstring, docs/EXECUTION_ASSUMPTIONS.md)")
    snap = cc.SNAP
    depth, cs = {}, {}
    for s in cc.SYMBOLS:
        b = pd.read_parquet(snap / f"orderbook_context/{s}USDT_bookdepth_1h.parquet")
        b.index = pd.to_datetime(b["timestamp"])
        row = {}
        for band in ("0_2", "1_0"):
            ask, bid = b[f"book_ask_notional_{band}_min"], b[f"book_bid_notional_{band}_min"]
            side_min = np.minimum(ask, bid)
            row[band] = dict(coverage=round(float(side_min.notna().mean()), 3), median_usd=round(float(side_min.median()), 0),
                             p10_usd=round(float(side_min.quantile(.1)), 0),
                             by_year_median_usd={str(y): round(float(g.median()), 0) for y, g in side_min.groupby(side_min.index.year) if g.notna().any()})
            row[band]["order_to_depth_ratio_median"] = {f"equity_{e}": round(e / 3 / row[band]["median_usd"], 4) if row[band]["median_usd"] else None
                                                        for e in (10_000, 100_000, 1_000_000)}
        depth[s] = row
        p = pd.read_parquet(snap / f"historical/{s}USDT_5m.parquet", columns=["timestamp", "high", "low"])
        p.index = pd.to_datetime(p["timestamp"])
        p = p[p.index >= "2022-01-01"]
        sp = pd.Series(corwin_schultz(p["high"].to_numpy(float), p["low"].to_numpy(float)), index=p.index[:-1])
        cs[s] = dict(median_bps=round(float(sp.median() * 1e4), 2), mean_bps=round(float(sp.mean() * 1e4), 2),
                     by_year_median_bps={str(y): round(float(g.median() * 1e4), 2) for y, g in sp.groupby(sp.index.year)})
    res["depth_bands_min_side"] = depth
    res["corwin_schultz_5m_proxy"] = dict(note="yüksek frekansta oynaklıkla yukarı yanlı bir vekil; gerçek spread ölçümü değildir", by_coin=cs)
    print("depth", json.dumps(depth)[:800]); print("CS", cs, flush=True)

    frames, _ = cc.build()
    bk = Book(frames)
    sens = {}
    for name, fn in (("CROWD_MA200", cb.crowd_ma200), ("TOP_FOLLOW", cb.top_follow)):
        decs = bk.decisions(fn)
        sens[name] = {}
        for rt in RTS:
            d = bk.run(decs, cost=rt / 2 / 1e4)
            sens[name][f"rt{rt}"] = {w: summary(cut(d, rng)) for w, rng in WINDOWS.items()}
        cw = bk.run(decs, cost=cb.COST, parts=True)
        dr, traded = drift_book(bk, decs, cb.COST)
        held = cw[1]
        cw_turn = float(sum(np.abs(np.diff(h, prepend=0.0)).sum() for h in held))
        years = len(bk.day.unique()) / 365
        sens[name]["implicit_rebalancing"] = dict(
            constant_weight={w: summary(cut(cw[0], rng)) for w, rng in WINDOWS.items()},
            drifting_units={w: summary(cut(dr, rng)) for w, rng in WINDOWS.items()},
            turnover_per_year_equity_multiple=dict(constant_weight=round(cw_turn / years, 1), drifting_units=round(traded / years, 1)))
        print(name, json.dumps({k: v for k, v in sens[name].items()}, default=str)[:1500], flush=True)
    res["daily_rule_cost_sensitivity"] = sens
    led = pd.read_csv(out / "e2_event_ledger.csv")
    led["fund_pnl"] = led["net"] - led["gross"] + 0.002
    ev = {}
    for name, g in led.groupby("candidate"):
        ev[name] = {f"rt{rt}": round(float((g["gross"] + g["fund_pnl"] - rt / 1e4).mean() * 1e4), 1) for rt in RTS}
        ev[name]["events"] = int(len(g))
    res["event_cost_sensitivity_mean_net_bps"] = ev
    c5 = json.loads((ROOT / "analysis/strategy_factory/ideas/crowd_5m_20261014/crowd_5m.json").read_text(encoding="utf-8"))
    res["crowd_5m_cost_sensitivity_mean_net_bps"] = [
        dict(cell=f"W{c['W_bars']} k{c['k']} H{c['H_bars']}", selection_gross=c["taker"]["selection"]["gross_bps"], test_gross=c["taker"]["test"]["gross_bps"],
             test_n=c["taker"]["test"]["n"], **{f"test_rt{rt}": round(c["taker"]["test"]["gross_bps"] - rt, 1) for rt in RTS},
             **{f"selection_rt{rt}": round(c["taker"]["selection"]["gross_bps"] - rt, 1) for rt in RTS}) for c in c5["cells"]]
    print("events", ev, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "e3_execution.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


# ---------------------------------------------------------------- E4
K_GRID, L_GRID, DIRS = (0.25, 0.5, 1.0, 1.5), (1, 3, 7), (-1.0, 1.0)  # direction -1 = contrarian (the true rule)
TRUE_CELL = (0, 1, 0)  # (direction index, k index, L index)
COST_SIDE = 0.001


def daily_panel():
    frames, _ = cc.build()
    R, F = [], []
    for s in cc.SYMBOLS:
        f = frames[s]
        c = f["close"][f.index.hour == 0]
        fund = f["fund_hourly"].groupby(f.index.ceil("D")).sum()  # settlements in (day-1 00:00, day 00:00]
        r = c.pct_change()
        R.append(r)
        F.append(fund.reindex(r.index).fillna(0.0))
    R = pd.concat(R, axis=1)
    F = pd.concat(F, axis=1)
    R = cut(R, FULL).fillna(0.0)
    F = F.reindex(R.index).fillna(0.0)
    return R.index, R.to_numpy(), F.to_numpy()


def ar1(rng, n, m, phi=0.9):
    e = rng.standard_normal((n, m)) * math.sqrt(1 - phi ** 2)
    x = np.empty((n, m))
    x[0] = rng.standard_normal(m)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def smooth(x, L):
    if L == 1:
        return x
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), axis=0)
    out = np.empty_like(x)
    for t in range(len(x)):
        lo = max(0, t + 1 - L)
        out[t] = (c[t + 1] - c[lo]) / (t + 1 - lo)
    return out


def rule_pnl(w, R, F):
    """w[t] decided at day t close, held over day t+1. Returns daily pnl aligned to t+1 (first day 0)."""
    held = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])
    trade = np.abs(np.diff(np.vstack([np.zeros((1, w.shape[1])), w]), axis=0))
    trade = np.vstack([np.zeros((1, w.shape[1])), trade[:-1]])
    return ((held * (R - F)).sum(axis=1) - COST_SIDE * trade.sum(axis=1)) / 3


def tstat(x):
    x = np.asarray(x)
    return float(x.mean() / x.std(ddof=1) * math.sqrt(len(x))) if x.std(ddof=1) > 0 else 0.0


def family_eval(x, R, F, sel_mask, test_mask, smooths=None):
    sm = smooths or {L: smooth(x, L) for L in L_GRID}
    cells = {}
    for di, d in enumerate(DIRS):
        for ki, k in enumerate(K_GRID):
            for li, L in enumerate(L_GRID):
                z = sm[L]
                w = d * np.sign(z) * (np.abs(z) > k)
                p = rule_pnl(w, R, F)
                ps, pt = p[sel_mask], p[test_mask]
                cells[(di, ki, li)] = dict(sel_sharpe=sharpe(ps), sel_t=tstat(ps), test_total=total(pt), test_t=tstat(pt), full_sharpe=sharpe(p))
    def plateau(ix):
        vals = [cells[ix]["sel_sharpe"]]
        di, ki, li = ix
        for nb in ((di, ki - 1, li), (di, ki + 1, li), (di, ki, li - 1), (di, ki, li + 1)):
            if nb in cells:
                vals.append(cells[nb]["sel_sharpe"])
        return float(np.median(vals))
    pick = max(cells, key=plateau)
    return cells, pick


def e4(out):
    idx, R, F = daily_panel()
    n = len(idx)
    sel_mask = np.asarray(idx < SEL[1])
    test_mask = ~sel_mask
    rng = np.random.default_rng(SEED)
    true_w = lambda x: -np.sign(x) * (np.abs(x) > 0.5)

    # calibration of delta -> expected full-period Sharpe of the true rule
    deltas = np.linspace(0, 0.008, 17)
    cal = []
    for dl in deltas:
        v = []
        for _ in range(60):
            x = ar1(rng, n, 3)
            s = true_w(x)
            Rp = R + dl * np.vstack([np.zeros((1, 3)), s[:-1]])
            v.append(sharpe(rule_pnl(s, Rp, F)))
        cal.append(float(np.mean(v)))
    cal = np.array(cal)
    targets = {}
    for S in (0.5, 1.0, 1.5, 2.0):
        targets[S] = float(np.interp(S, cal, deltas))
    print("calibration", dict(zip([round(d, 4) for d in deltas], [round(c, 2) for c in cal])), targets, flush=True)

    T_test, T_sel = test_mask.sum() / 365, sel_mask.sum() / 365
    daily = {}
    for S, dl in [(0.0, 0.0)] + list(targets.items()):
        stats = dict(oracle_test_pos=0, oracle_test_t196=0, oracle_sel_t2=0, oracle_full_sharpe=[], pick_exact=0, pick_within1=0,
                     pick_sel_t2=0, pick_test_pos=0, accept_A=0, accept_B=0, accept_C=0, accept_A_true_rule=0)
        draws = 1000
        for _ in range(draws):
            x = ar1(rng, n, 3)
            s = true_w(x)
            Rp = R + dl * np.vstack([np.zeros((1, 3)), s[:-1]])
            cells, pick = family_eval(x, Rp, F, sel_mask, test_mask)
            o, p = cells[TRUE_CELL], cells[pick]
            stats["oracle_test_pos"] += o["test_total"] > 0
            stats["oracle_test_t196"] += o["test_t"] >= 1.96
            stats["oracle_sel_t2"] += o["sel_t"] >= 2
            stats["oracle_full_sharpe"].append(o["full_sharpe"])
            exact = pick == TRUE_CELL
            near = pick[0] == TRUE_CELL[0] and abs(pick[1] - TRUE_CELL[1]) <= 1 and abs(pick[2] - TRUE_CELL[2]) <= 1
            stats["pick_exact"] += exact
            stats["pick_within1"] += near
            stats["pick_sel_t2"] += p["sel_t"] >= 2
            stats["pick_test_pos"] += p["test_total"] > 0
            A = p["sel_t"] >= 2 and p["test_total"] > 0
            stats["accept_A"] += A
            stats["accept_A_true_rule"] += A and near
            stats["accept_B"] += p["sel_t"] >= 1.5 and p["test_total"] > 0
            stats["accept_C"] += p["sel_t"] >= 2
        fs = stats.pop("oracle_full_sharpe")
        row = {k: round(v / draws, 3) for k, v in stats.items()}
        row["delta_daily_bps"] = round(dl * 1e4, 2)
        row["oracle_full_sharpe_mean"] = round(float(np.mean(fs)), 2)
        if S > 0:
            row["theory"] = dict(P_sel_t2=round(NORMAL.cdf(S * math.sqrt(T_sel) - 2), 3), P_test_pos=round(NORMAL.cdf(S * math.sqrt(T_test)), 3),
                                 P_admission=round(NORMAL.cdf(S * math.sqrt(T_sel) - 2) * NORMAL.cdf(S * math.sqrt(T_test)), 3))
        daily[str(S)] = row
        print("daily", S, row, flush=True)

    # family-wise false acceptance under the null
    fam_rate = daily["0.0"]["accept_A"]
    camp = []
    for _ in range(500):
        hit = False
        for _ in range(20):
            x = ar1(rng, n, 3)
            cells, pick = family_eval(x, R, F, sel_mask, test_mask)
            p = cells[pick]
            if p["sel_t"] >= 2 and p["test_total"] > 0:
                hit = True
        camp.append(hit)
    fwer = dict(per_family_false_accept=fam_rate, campaign_M20_simulated=round(float(np.mean(camp)), 3),
                campaign_M180_extrapolated=round(1 - (1 - fam_rate) ** 180, 3))
    print("fwer", fwer, flush=True)

    # event family
    split = np.asarray(idx < HALVES["H2"][0])
    Q_GRID, H_GRID, TRUE_Q, TRUE_H = (2.0, 2.37, 2.75), (1, 3), 2.37, 3
    sd3 = float(np.std(R[:-3] + R[1:-2] + R[2:-1]))
    events = {}
    for de in (0, 50, 100, 200, 400):
        cnt = dict(true_pass=0, any_pass=0, true_pass_n100=0, true_n=[], true_clusters=[])
        draws = 500
        for _ in range(draws):
            u = rng.standard_normal((n, 3))
            inj = np.zeros((n, 3))
            for t, i in zip(*np.nonzero(u > TRUE_Q)):
                inj[t + 1:t + 1 + TRUE_H, i] += de / 1e4 / TRUE_H
            Rp = R + inj
            res_cells = {}
            for q in Q_GRID:
                for H in H_GRID:
                    nets, days, half = [], [], []
                    for i in range(3):
                        nxt = -1
                        for t in np.flatnonzero(u[:, i] > q):
                            if t <= nxt or t + H >= n:
                                continue
                            nets.append(Rp[t + 1:t + 1 + H, i].sum() - F[t + 1:t + 1 + H, i].sum() - 2 * COST_SIDE)
                            days.append(t)
                            half.append(split[t])
                            nxt = t + H
                    nets, days, half = np.array(nets), np.array(days), np.array(half)
                    if len(nets) < 3:
                        res_cells[(q, H)] = dict(p=1.0, t=0.0, ok_halves=False, n=len(nets), clusters=0)
                        continue
                    resid = pd.Series(nets - nets.mean(), index=days).groupby(level=0).sum().to_numpy()
                    var = (resid ** 2).sum() / len(nets) ** 2 * len(resid) / (len(resid) - 1)
                    t_ = float(nets.mean() / math.sqrt(var)) if var > 0 else 0.0
                    okh = all(((half == h).sum() >= 15 and nets[half == h].mean() > 0) for h in (True, False))
                    res_cells[(q, H)] = dict(p=float(2 * (1 - NORMAL.cdf(abs(t_)))), t=t_, ok_halves=okh, n=len(nets), clusters=len(np.unique(days)))
            from research.validation.research_statistics import adjusted_pvalues
            qv = adjusted_pvalues({f"{k[0]}|{k[1]}": v["p"] for k, v in res_cells.items()}, method="BH")
            passed = {k: (qv[f"{k[0]}|{k[1]}"] <= 0.10 and v["t"] > 0 and v["ok_halves"]) for k, v in res_cells.items()}
            tc = res_cells[(TRUE_Q, TRUE_H)]
            cnt["true_pass"] += passed[(TRUE_Q, TRUE_H)]
            cnt["any_pass"] += any(passed.values())
            cnt["true_pass_n100"] += passed[(TRUE_Q, TRUE_H)] and tc["n"] >= 100
            cnt["true_n"].append(tc["n"])
            cnt["true_clusters"].append(tc["clusters"])
        n_mean = float(np.mean(cnt.pop("true_n")))
        c_mean = float(np.mean(cnt.pop("true_clusters")))
        row = {k: round(v / draws, 3) for k, v in cnt.items()}
        row.update(true_cell_events_mean=round(n_mean, 1), true_cell_day_clusters_mean=round(c_mean, 1),
                   theory_t=round(de / 1e4 / (sd3 / math.sqrt(n_mean)), 2) if de else 0.0)
        events[str(de)] = row
        print("event", de, row, flush=True)
    res = dict(schema_version="alpha_validation_e4_v1", plan_commit="d8d9fad5", status="SYNTHETIC_POWER_STUDY",
               setup=dict(days=int(n), sel_years=round(float(T_sel), 2), test_years=round(float(T_test), 2), draws_daily=1000, draws_event=500,
                          grid=dict(k=K_GRID, L=L_GRID, directions=["contrarian(true)", "follow"]), true_cell="contrarian, k 0.5, L 1",
                          real_3day_return_sd_pct=round(sd3 * 100, 2)),
               calibration=dict(delta_grid=[round(d * 1e4, 1) for d in deltas], mean_oracle_sharpe=[round(c, 2) for c in cal], delta_for_target_bps={str(k): round(v * 1e4, 2) for k, v in targets.items()}),
               daily_family=daily, null_family_wise=fwer, event_family=events)
    out.mkdir(parents=True, exist_ok=True)
    (out / "e4_power.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, out = sys.argv[1], Path(sys.argv[2])
    {"e1": e1, "e2": e2, "e3": e3, "e4": e4}[cmd](out)
