"""What drives CROWD-F1: price-only controls, anatomy of the big days, forecast of the crowd (plan analysis/reports/mechanism_20261109/PLAN_mechanism.md).
Usage: python tools/crowd_mechanism.py OUT_DIR [--draws 300]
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
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_noise as cn  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_variants as cv  # noqa: E402
import research_core as rc  # noqa: E402
from crowd_behavior import at_entry, episodes  # noqa: E402
from crowd_critique_tests import rescaled  # noqa: E402
from crowd_signal_variants import MIN_TRAIN, TRAIN, weights  # noqa: E402
from gate_reeval import blocks, paired_gain  # noqa: E402

TH = 0.75
PAST = (1, 4, 24, 72, 168)
HOUR = pd.Timedelta(hours=1)


# ------------------------------------------------------------------ formulas
def trailing_active(mag, share):
    """True when mag is in the top `share` of its own previous TRAIN days (min MIN_TRAIN; False during the warm-up)."""
    m, p, out = mag.to_numpy(), share.to_numpy(), np.zeros(len(mag), bool)
    for i in range(len(m)):
        hist = m[max(0, i - TRAIN):i]
        hist = hist[np.isfinite(hist)]
        if len(hist) >= MIN_TRAIN and np.isfinite(m[i]) and np.isfinite(p[i]):
            out[i] = m[i] >= np.quantile(hist, 1 - p[i])
    return pd.Series(out, index=mag.index)


def trailing_share(active):
    """Share of active days over the previous TRAIN days (min MIN_TRAIN; 0.5 during the warm-up)."""
    a = active.astype(float)
    return a.shift(1).rolling(TRAIN, min_periods=MIN_TRAIN).mean().fillna(0.5)


def fitted_signal(z, X):
    """Part of z explained by X, fitted per day on the previous TRAIN days only; NaN during the warm-up."""
    out = pd.Series(np.nan, index=z.index)
    Z, A = z.to_numpy(), np.column_stack([np.ones(len(X)), X.to_numpy()])
    ok = np.isfinite(Z) & np.isfinite(A).all(axis=1)
    for i in range(len(Z)):
        tr = np.flatnonzero(ok[max(0, i - TRAIN):i]) + max(0, i - TRAIN)
        if np.isfinite(A[i]).all() and len(tr) >= MIN_TRAIN:
            beta, *_ = np.linalg.lstsq(A[tr], Z[tr], rcond=None)
            out.iloc[i] = float(A[i] @ beta)
    return out


def shuffle_sides(side, cell, rng):
    """New sides per episode: the observed sides permuted inside each cell. side, cell: per-episode arrays."""
    new = side.copy()
    for c in np.unique(cell):
        ix = np.flatnonzero(cell == c)
        new[ix] = rng.permutation(side[ix])
    return new


def walk_forward(X, y, h_days, min_days=365):
    """Monthly refit on all rows with t + h before the month start; prediction for that month's rows. NaN before min_days of training rows."""
    A = np.column_stack([np.ones(len(X)), X.to_numpy()])
    idx = X.index
    out = np.full(len(X), np.nan)
    ok = np.isfinite(A).all(axis=1) & np.isfinite(y.to_numpy())
    for m0 in pd.date_range(idx.min().normalize(), idx.max(), freq="MS", tz="UTC"):
        tr = ok & (idx + pd.Timedelta(days=h_days) < m0)
        te = (idx >= m0) & (idx < m0 + pd.offsets.MonthBegin(1)) & np.isfinite(A).all(axis=1)
        if tr.sum() >= min_days and te.any():
            beta, *_ = np.linalg.lstsq(A[tr], y.to_numpy()[tr], rcond=None)
            out[te] = A[te] @ beta
    return pd.Series(out, index=idx)


def oos_r2(y, pred):
    """1 - SSE(pred) / SSE(0) on the rows where both exist."""
    m = np.isfinite(y) & np.isfinite(pred)
    return float(1 - ((y[m] - pred[m]) ** 2).sum() / (y[m] ** 2).sum()) if m.any() else float("nan")


def z_mechanical_share(ratio, days, h, win=2160, minp=720):
    """Var(part of the z change that comes from the 90-day window moving) / Var(z change), at the days' rows."""
    mean, std = ratio.rolling(win, min_periods=minp).mean(), ratio.rolling(win, min_periods=minp).std()
    t = pd.DatetimeIndex(days)
    fut = t + pd.Timedelta(hours=h)
    z_now = ((ratio - mean) / std).reindex(t).to_numpy()
    z_fut = ((ratio - mean) / std).reindex(fut).to_numpy()
    frozen = ((ratio.reindex(fut).to_numpy() - mean.reindex(t).to_numpy()) / std.reindex(t).to_numpy())
    total, mech = z_fut - z_now, z_fut - frozen
    ok = np.isfinite(total) & np.isfinite(mech)
    return float(np.var(mech[ok]) / np.var(total[ok]))


# ------------------------------------------------------------------ study
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rc.use_costs("REAL_USDT_BNB")
    lab = rc.lab()
    days, grid = lab.days, lab.grid
    mask = (days >= rc.SEL0) & (days < rc.END)
    rng = np.random.default_rng(20261109)
    Z, REG, RAT, LR, F = {}, {}, {}, {}, {}
    for s in ca.REF:
        f = lab.fr[s]
        lc = np.log(f["close"])
        Z[s] = f["z24"].reindex(days)
        REG[s] = pd.Series(cv.regime(f), index=f.index).reindex(days)
        RAT[s] = cn.glob_ratio(s, grid)
        LR[s] = np.log(RAT[s])
        d = pd.DataFrame({f"r{h}": (lc - lc.shift(h)).reindex(days) for h in PAST})
        d["sig30"] = f["close"].reindex(days).pct_change(fill_method=None).rolling(30, min_periods=20).std()
        d["dz"] = Z[s] - f["z24"].shift(24).reindex(days)
        for c in ("oi_72h_z", "funding_z", "taker_buy_24h", "volume_z", "toptrader_z", "rv7_rv90", "tsmom"):
            d[c] = f[c].reindex(days).replace([np.inf, -np.inf], np.nan)  # zero OI prints give infinite log changes
        F[s] = d
    wbase = {s: weights(Z[s], REG[s]) for s in ca.REF}

    def coin(s, w):
        n, _, _ = ce.coin_book(lab.fr[s], w, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
        x = s20.win(n, sr.START, sr.END)
        return x[(x.index >= rc.SEL0) & (x.index < rc.END)]

    def book(W):
        return pd.concat([coin(s, W[s]) for s in ca.REF], axis=1).fillna(0).sum(axis=1)

    MASKS = dict(half1=lambda x: x.index < rc.HALF, half2=lambda x: (x.index >= rc.HALF) & (x.index < rc.SEL1), test=lambda x: x.index >= rc.SEL1)

    def stats(x):
        eq = np.r_[1.0, (1 + x).cumprod().to_numpy()]
        return dict(sharpe=round(rc.sharpe(x), 2), **{k: round(rc.sharpe(x[m(x)]), 2) for k, m in MASKS.items()}, annual_pct=round(float(eq[-1] ** (365 / len(x)) - 1) * 100, 1), max_dd_pct=round(float((eq / np.maximum.accumulate(eq) - 1).min()) * 100, 1))

    base = book(wbase)
    res = dict(schema_version="crowd_mechanism_v1", f1=stats(base), sanity_f1=float((base - rc.crowd(TH, "REAL_USDT_BNB").reindex(base.index)).abs().max()), s1={}, s2={}, s3={})
    print("F1", res["f1"], "sanity", res["sanity_f1"], flush=True)

    # S1 controls
    def sized(side, reg):
        v = side.to_numpy().astype(float)
        return pd.Series(v * np.where(v * reg.to_numpy() > 0, 1.0, 0.5), index=side.index)

    C = {n: {} for n in ("MOM24", "MOM72", "TREND_SMA", "PRICE_PROXY")}
    for s in ca.REF:
        d = F[s]
        share = trailing_share(wbase[s] != 0)
        for n, sig, mag in (("MOM24", np.sign(d["r24"]), (d["r24"] / d["sig30"]).abs()), ("MOM72", np.sign(d["r72"]), (d["r72"] / d["sig30"]).abs()), ("TREND_SMA", np.sign(REG[s]), (d["r24"] / d["sig30"]).abs())):
            C[n][s] = sized(sig.where(trailing_active(mag, share), 0.0).fillna(0.0), REG[s])
        C["PRICE_PROXY"][s] = weights(rescaled(fitted_signal(Z[s], d[[f"r{h}" for h in PAST]]), Z[s]), REG[s])
    nets = {n: book(W).reindex(base.index).fillna(0.0) for n, W in C.items()}
    res["s1"]["controls"] = {n: dict(**stats(x), corr_with_f1=round(float(x.corr(base)), 3), active_share=round(float(np.mean([(C[n][s] != 0)[mask].mean() for s in ca.REF])), 3)) for n, x in nets.items()}
    res["s1"]["f1_active_share"] = round(float(np.mean([(wbase[s] != 0)[mask].mean() for s in ca.REF])), 3)
    Xc = pd.DataFrame(nets)

    def alpha(m):
        b, t = rc.nw_ols(base[m].to_numpy(), Xc[m].to_numpy(), 10)
        fit = np.column_stack([np.ones(int(m.sum())), Xc[m].to_numpy()]) @ b
        y = base[m].to_numpy()
        return dict(alpha_annual_pct=round(float(b[0] * 365 * 100), 1), alpha_t=round(float(t[0]), 2), betas=dict(zip(Xc.columns, [round(float(v), 2) for v in b[1:]])), r2=round(float(1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 3))
    al = dict(all=alpha(pd.Series(True, index=base.index)), **{k: alpha(pd.Series(m(base), index=base.index)) for k, m in MASKS.items()})
    res["s1"]["spanning"] = al
    res["s1"]["independent_contribution"] = bool(al["all"]["alpha_t"] >= 2 and min(al[k]["alpha_annual_pct"] for k in MASKS) > 0)
    res["s1"]["vs_best_control"] = paired_gain(Xc[max(nets, key=lambda n: rc.sharpe(nets[n]))].to_numpy(), base.to_numpy())
    res["s1"]["best_control"] = max(nets, key=lambda n: rc.sharpe(nets[n]))
    print("S1", json.dumps(res["s1"])[:1500], flush=True)

    # S1 placebo: episode sides permuted inside (SMA regime, sign of the 24 h return) cells
    eps = {}
    for s in ca.REF:
        ep = episodes(Z[s])
        e = ep[ep >= 0]
        first = e.groupby(e).apply(lambda g: g.index[0])
        eps[s] = dict(ep=ep, side=-np.sign(Z[s].reindex(first.to_numpy()).to_numpy()), cell=(np.nan_to_num(REG[s].reindex(first.to_numpy()).to_numpy()) * 2 + np.nan_to_num(np.sign(F[s]["r24"].reindex(first.to_numpy()).to_numpy()))))
    sims = []
    for _ in range(a.draws):
        W = {}
        for s in ca.REF:
            e = eps[s]
            new = shuffle_sides(e["side"], e["cell"], rng)
            v = e["ep"].to_numpy()
            W[s] = sized(pd.Series(np.where(v >= 0, new[np.clip(v, 0, None)], 0.0), index=days), REG[s])
        sims.append(rc.sharpe(book(W)))
    sims = np.array(sims)
    res["s1"]["placebo_episode_sides"] = dict(draws=int(a.draws), mean=round(float(sims.mean()), 2), p95=round(float(np.quantile(sims, .95)), 2), max=round(float(sims.max()), 2), share_ge_f1=float(np.mean(sims >= rc.sharpe(base))))
    print("S1 placebo", res["s1"]["placebo_episode_sides"], flush=True)

    # S2 anatomy
    rows = []
    for s in ca.REF:
        d, w = F[s], wbase[s]
        ep = episodes(Z[s])
        age = ep.groupby(ep).cumcount().where(ep >= 0) + 1
        side = np.sign(w)
        rows.append(pd.DataFrame(dict(s=s, w=w, side=side, ep=ep, abs_z=Z[s].abs(), age=age, pile=np.sign(Z[s]) * d["dz"], r24=side * d["r24"], r72=side * d["r72"], tsmom=side * d["tsmom"], funding=side * d["funding_z"], oi=d["oi_72h_z"], rv=d["rv7_rv90"], volume=d["volume_z"], taker=side * (d["taker_buy_24h"] - 0.5)), index=days)[(w != 0) & mask])
    A = pd.concat(rows)
    feats = ["abs_z", "age", "pile", "r24", "r72", "tsmom", "funding", "oi", "rv", "volume", "taker"]
    g = A.groupby(A.index)
    D = g[feats].mean()
    D["n_active"] = g.size()
    D["all_same_side"] = (g["side"].sum().abs() == 3).astype(float)
    D["net_pct"] = base.reindex(D.index) * 100
    feats2 = ["n_active", "all_same_side", *feats]
    r2 = np.random.default_rng(99)

    def compare(idx, draws=2000):
        n = len(idx)
        cols = D[feats2].to_numpy()
        sim = np.array([np.nanmean(cols[r2.choice(len(D), n, replace=False)], axis=0) for _ in range(draws)])
        obs, ref = D.loc[idx, feats2].mean().to_numpy(), np.nanmean(cols, axis=0)
        p = (np.abs(sim - sim.mean(axis=0)) >= np.abs(obs - sim.mean(axis=0))).mean(axis=0)
        return {f: dict(group=round(float(obs[i]), 3), all_active=round(float(ref[i]), 3), p=round(float(p[i]), 4)) for i, f in enumerate(feats2)}
    order = D["net_pct"].sort_values(ascending=False)
    k5 = int(round(len(D) * .05))
    res["s2"] = dict(active_days=int(len(D)), groups=dict(top20=compare(order.index[:20]), bottom20=compare(order.index[-20:]), top5pct=compare(order.index[:k5]), bottom5pct=compare(order.index[-k5:])), n_top5pct=k5)
    btc = lab.fr["BTC"]["close"].reindex(days).pct_change(fill_method=None).shift(-1) * 100
    res["s2"]["top20_days"] = [dict(day=str(d.date()), net_pct=round(float(order[d]), 2), btc_ret_pct=round(float(btc[d]), 2), coins=A.loc[[d], "s"].tolist(), sides=A.loc[[d], "side"].tolist(), age=A.loc[[d], "age"].tolist()) for d in order.index[:20]]
    res["s2"]["top20_distinct_episodes"] = int(len({(r.s, r.ep) for d in order.index[:20] for r in A.loc[[d]].itertuples()}))
    res["s2"]["top20_share_of_net"] = round(float(order.iloc[:20].sum() / D["net_pct"].sum() * 100), 1)
    print("S2 top20 share", res["s2"]["top20_share_of_net"], "episodes", res["s2"]["top20_distinct_episodes"], flush=True)

    # S3 forecast
    specs = lambda d, x: dict(M2=pd.DataFrame(dict(x=x)), M3=d[[*[f"r{h}" for h in PAST], "rv7_rv90"]], M4=pd.concat([d[[*[f"r{h}" for h in PAST], "rv7_rv90", "dz"]], pd.DataFrame(dict(x=x, z=d["__z"]))], axis=1), M5=pd.concat([d[[*[f"r{h}" for h in PAST], "rv7_rv90", "dz", "oi_72h_z", "funding_z", "taker_buy_24h", "volume_z"]], pd.DataFrame(dict(x=x, z=d["__z"], top=d["toptrader_z"].fillna(0.0)))], axis=1))
    PRED, Y = {}, {}
    for h in (24, 72):
        rows = []
        for s in ca.REF:
            lr = LR[s]
            y = (lr.shift(-h) - lr).reindex(days)
            x = (lr - lr.rolling(2160, min_periods=720).mean()).reindex(days)
            d = F[s].assign(__z=Z[s])
            P = {k: walk_forward(v, y, h // 24) for k, v in specs(d, x).items()}
            P["M0"] = pd.Series(0.0, index=days)
            P["M1"] = (lr - lr.shift(h)).reindex(days)
            frame = pd.DataFrame(P).assign(y=y, s=s)
            rows.append(frame[frame["M2"].notna() & frame["y"].notna() & frame["M4"].notna() & (frame.index < rc.END)])
        Y[h] = pd.concat(rows).sort_index()
    res["s3"]["mechanical_share_of_z_change"] = {str(h): {s: round(z_mechanical_share(RAT[s], days[mask], h), 3) for s in ca.REF} for h in (24, 72)}
    gate = {}
    for h, T in Y.items():
        models = ("M1", "M2", "M3", "M4", "M5")
        y = T["y"].to_numpy()
        tab = dict(rows=int(len(T)), pooled={m: round(oos_r2(y, T[m].to_numpy()), 4) for m in models}, coins={s: {m: round(oos_r2(T.loc[T.s == s, "y"].to_numpy(), T.loc[T.s == s, m].to_numpy()), 4) for m in models} for s in ca.REF},
                   years={str(yr): {m: round(oos_r2(T.loc[T.index.year == yr, "y"].to_numpy(), T.loc[T.index.year == yr, m].to_numpy()), 4) for m in models} for yr in sorted(set(T.index.year))},
                   before_test={m: round(oos_r2(T.loc[T.index < rc.SEL1, "y"].to_numpy(), T.loc[T.index < rc.SEL1, m].to_numpy()), 4) for m in models}, test={m: round(oos_r2(T.loc[T.index >= rc.SEL1, "y"].to_numpy(), T.loc[T.index >= rc.SEL1, m].to_numpy()), 4) for m in models})
        best = max(("M2", "M3"), key=lambda m: tab["pooled"][m])
        un = sorted(set(T.index))
        pos = {d: i for i, d in enumerate(un)}
        day = T.index.map(pos).to_numpy()
        e4, eb, e0 = (y - T["M4"].to_numpy()) ** 2, (y - T[best].to_numpy()) ** 2, y ** 2
        s4, sb, s0 = np.bincount(day, e4, len(un)), np.bincount(day, eb, len(un)), np.bincount(day, e0, len(un))
        rb = np.random.default_rng(7)
        boot = []
        for _ in range(2000):
            ix = blocks(len(un), rb, 20)
            boot.append(float((sb[ix].sum() - s4[ix].sum()) / s0[ix].sum()))
        lo, hi = np.quantile(boot, [.05, .95])
        tab["increment_M4_over_best"] = dict(best=best, delta_r2=round(float(tab["pooled"]["M4"] - tab["pooled"][best]), 4), ci90=[round(float(lo), 4), round(float(hi), 4)])
        res["s3"][f"h{h}"] = tab
        gate[h] = bool(tab["pooled"]["M4"] > tab["pooled"][best] and lo > 0)
        print("S3 h", h, "R2", tab["pooled"], "before test", tab["before_test"], "test", tab["test"], tab["increment_M4_over_best"], flush=True)
    res["s3"]["gate_passed_h24"] = gate[24]
    print("mechanical", res["s3"]["mechanical_share_of_z_change"], "gate", gate, flush=True)

    # PnL stage: only when the forecast gate passes
    if gate[24]:
        T = Y[24]
        W, pair, rows = {}, {}, []
        for s in ca.REF:
            yhat = T.loc[T.s == s, "M4"].reindex(days)
            sp = np.sign(Z[s]) * yhat
            med = sp.shift(1).rolling(TRAIN, min_periods=MIN_TRAIN).median()
            ep = episodes(Z[s])
            lab_ = at_entry(pd.Series(np.where(sp.isna() | med.isna(), "missing", np.where(sp > med, "high", "low")), index=days), ep)
            W[s] = wbase[s].where(lab_.isin(("high", "missing")), 0.0)
            m = (Z[s].abs() >= TH) & mask
            fw = (lab.fr[s]["close"].shift(-24) / lab.fr[s]["close"] - 1).reindex(days)
            rows.append(pd.DataFrame(dict(ret=-np.sign(Z[s][m]) * fw[m] * 1e4, g=lab_[m])).dropna())
        G = pd.concat(rows).sort_index()
        res["s3"]["pnl"] = dict(groups={g: dict(n=int((G.g == g).sum()), mean_bps=round(float(G.ret[G.g == g].mean()), 1), t=round(rc.tstat_clustered(G.ret[G.g == g], G.index[G.g == g]), 2)) for g in ("high", "low")})
        x = book(W).reindex(base.index).fillna(0.0)
        g_ = paired_gain(base.to_numpy(), x.to_numpy())
        res["s3"]["pnl"].update(variant=stats(x), vs_f1=dict(**g_, **{k: round(rc.sharpe(x[m(x)]) - rc.sharpe(base[m(base)]), 3) for k, m in MASKS.items()}))
        v = res["s3"]["pnl"]["vs_f1"]
        res["s3"]["pnl"]["paper_watch"] = bool(g_["p_gain_le_0"] <= .10 and min(v["half1"], v["half2"], v["test"]) >= 0)
        print("S3 pnl", res["s3"]["pnl"], flush=True)
    (out / "crowd_mechanism.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
