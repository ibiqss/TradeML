"""Three research directions: D1 dynamic price impact, D2 dynamic beta residual, D3 distribution targets.

Plan: analysis/strategy_factory/ideas/three_directions_20261014/PLAN.md (commit 73324fb5), written before results.
All windows previously inspected: discovery/validation labels only, never confirmation.
Usage: python tools/three_directions.py OUT_DIR
"""
from __future__ import annotations

import itertools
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
from research.validation import staged_gates as sg  # noqa: E402

TRAIN = (pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2024-07-01", tz="UTC"))
TEST = (pd.Timestamp("2024-07-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC"))
FULL = (TRAIN[0], TEST[1])
WF_YEARS = (2023, 2024, 2025, 2026)
COSTS = {"rt20": 0.001, "rt40": 0.002}


def cut(x, w):
    return x[(x.index >= w[0]) & (x.index < w[1])]


def book(frames, weights, cost):
    """crowd_basket.daily_book accounting for arbitrary per-coin hourly weights (value at hour 0 held 24h)."""
    parts, gross = [], []
    for s in cc.SYMBOLS:
        f = frames[s]
        w = pd.Series(weights.get(s, np.zeros(len(f))), index=f.index).fillna(0.0)
        pos = w.where(f.index.hour == 0).ffill().fillna(0.0) / 3
        held = pos.shift(1).fillna(0.0)
        parts.append(held * f["close"].pct_change().fillna(0.0) - held.diff().abs().fillna(0.0) * cost - held * f["fund_hourly"])
        gross.append(held.abs())
    p = pd.concat(parts, axis=1).sum(axis=1)
    g = pd.concat(gross, axis=1).sum(axis=1)
    return p.groupby(p.index.floor("D")).sum(), g.groupby(g.index.floor("D")).mean()


def sharpe(d):
    return float(d.mean() / d.std() * math.sqrt(365)) if len(d) > 2 and d.std() > 0 else 0.0


def metrics(d, g, crowd):
    if len(d) == 0 or d.std() == 0:
        return dict(total_pct=0.0, sharpe=0.0, active=False)
    eq = (1 + d).cumprod()
    se = sg.newey_west_se(d.to_numpy(), 5)
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), ann_pct=round(float((eq.iloc[-1] ** (365 / len(d)) - 1) * 100), 1),
                sharpe=round(sharpe(d), 2), max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1),
                nw_t=round(float(d.mean() / se), 2) if se else None, mean_gross=round(float(g.reindex(d.index).mean()), 3),
                corr_crowd=round(float(d.corr(crowd.reindex(d.index).fillna(0))), 3),
                yearly_pct={str(y): round(float(((1 + x).prod() - 1) * 100), 1) for y, x in d.groupby(d.index.year)})


def evaluate(frames, weights_fn, crowd, label):
    out = {}
    for cn, c in COSTS.items():
        d, g = book(frames, weights_fn(), c)
        out[cn] = {w: metrics(cut(d, rng), g, crowd) for w, rng in (("train", TRAIN), ("seen_test", TEST), ("full", FULL))}
        if cn == "rt20":
            tr = cut(d, TRAIN)
            se = sg.newey_west_se(tr.to_numpy(), 5)
            disc = sg.discovery_status(mean_net_bps=float(tr.mean() * 1e4), cost_bps=float(c * 1e4), n_obs=len(tr), se_bps=se * 1e4 if se else None,
                                       se_method="newey_west")
            out["staged_discovery_train"] = dict(status=disc["status"], z=round(disc["z"], 2) if disc["z"] is not None else None)
    return out


def grid_select(points, score_window, dims):
    """points: {index tuple: daily series}; plateau median of Sharpe over +-1 neighbours."""
    sc = {ix: sharpe(cut(d, score_window)) for ix, d in points.items()}
    def plateau(ix):
        vals = [sc[ix]]
        for k in range(len(ix)):
            for st in (-1, 1):
                nb = list(ix)
                nb[k] += st
                if 0 <= nb[k] < dims[k]:
                    vals.append(sc[tuple(nb)])
        return float(np.median(vals))
    best = max(points, key=plateau)
    return best, plateau(best)


def walk_forward(points, dims):
    segs, picks = [], {}
    for y in WF_YEARS:
        lo, hi = pd.Timestamp(f"{y}-01-01", tz="UTC"), pd.Timestamp(f"{y + 1}-01-01", tz="UTC")
        ix, _ = grid_select(points, (TRAIN[0], lo), dims)
        picks[str(y)] = ix
        segs.append(cut(points[ix], (lo, min(hi, FULL[1]))))
    return pd.concat(segs), picks


# ---------------------------------------------------------------- D1
def d1(frames, crowd):
    flow, lam = {}, {}
    for s in cc.SYMBOLS:
        f = frames[s]
        raw = cc.read(cc.SNAP / f"historical/{s}USDT_1h.parquet", ["volume", "delta_volume"], shift=cc.HOUR).reindex(f.index)
        phi = raw["delta_volume"] / raw["volume"].rolling(720, min_periods=240).median()
        r = np.log(f["close"]).diff()
        flow[s] = phi
        for W in (72, 168, 336):
            l = r.rolling(W, min_periods=W // 2).cov(phi) / phi.rolling(W, min_periods=W // 2).var()
            lam[(s, W)] = l.rolling(2160, min_periods=720).rank(pct=True)
    Ws, Ls, TH = (72, 168, 336), (4, 24), ((0.2, 0.8), (0.3, 0.7))
    def wfn(Wi, Li, Ti, leg="both"):
        def fn():
            out = {}
            for s in cc.SYMBOLS:
                F = np.sign(flow[s].rolling(Ls[Li], min_periods=1).sum())
                p = lam[(s, Ws[Wi])]
                lo, hi = TH[Ti]
                fade = np.where(p >= hi, -F, 0.0) if leg in ("both", "fade") else 0.0
                follow = np.where(p <= lo, F, 0.0) if leg in ("both", "follow") else 0.0
                out[s] = np.nan_to_num(fade + follow)
            return out
        return fn
    dims = (3, 2, 2)
    pts = {ix: book(frames, wfn(*ix)(), COSTS["rt20"])[0] for ix in itertools.product(*(range(k) for k in dims))}
    ix, plat = grid_select(pts, TRAIN, dims)
    wf, picks = walk_forward(pts, dims)
    res = dict(selected=dict(W=Ws[ix[0]], L=Ls[ix[1]], thresholds=TH[ix[2]]), plateau_train_sharpe=round(plat, 2),
               grid_seen_test_sharpe_positive_share=round(float(np.mean([sharpe(cut(d, TEST)) > 0 for d in pts.values()])), 2),
               selected_eval=evaluate(frames, wfn(*ix), crowd, "D1a"),
               legs={leg: evaluate(frames, wfn(*ix, leg=leg), crowd, leg)["rt20"] for leg in ("fade", "follow")},
               walk_forward=dict(picks={y: dict(W=Ws[p[0]], L=Ls[p[1]], thresholds=TH[p[2]]) for y, p in picks.items()},
                                 rt20=metrics(wf, pd.Series(dtype=float), crowd)))
    # D1b: CROWD conditional on impact regime (no selection)
    def crowd_gate(high):
        def fn():
            out = {}
            for s in cc.SYMBOLS:
                w = np.asarray(cb.crowd_ma200(frames[s]), dtype=float)
                p = lam[(s, 168)].to_numpy()
                gate = (p >= 0.5) if high else (p < 0.5)
                out[s] = np.where(np.isfinite(p), w * gate, 0.0)
            return out
        return fn
    base = lambda: {s: np.asarray(cb.crowd_ma200(frames[s]), dtype=float) for s in cc.SYMBOLS}
    res["D1b_crowd_conditioning"] = dict(baseline=evaluate(frames, base, crowd, "base")["rt20"],
                                         only_high_impact=evaluate(frames, crowd_gate(True), crowd, "hi")["rt20"],
                                         only_low_impact=evaluate(frames, crowd_gate(False), crowd, "lo")["rt20"])
    return res


# ---------------------------------------------------------------- D2
def d2(frames, crowd):
    r = {s: np.log(frames[s]["close"]).diff() for s in cc.SYMBOLS}
    beta, z, resid = {}, {}, {}
    for s in ("ETH", "SOL"):
        for W in (168, 720):
            b = r[s].rolling(W, min_periods=W // 2).cov(r["BTC"]) / r["BTC"].rolling(W, min_periods=W // 2).var()
            eps = r[s] - b * r["BTC"]
            beta[(s, W)] = b
            resid[(s, W)] = eps
            for L in (24, 72):
                e = eps.rolling(L, min_periods=L).sum()
                z[(s, W, L)] = e / e.rolling(2160, min_periods=720).std()
    Ws, Ls, Ks = (168, 720), (24, 72), (1.5, 2.0)
    def wfn(Wi, Li, Ki, sign):
        def fn():
            out = {"BTC": np.zeros(len(frames["BTC"]))}
            for s in ("ETH", "SOL"):
                zz = z[(s, Ws[Wi], Ls[Li])].to_numpy()
                b = beta[(s, Ws[Wi])].to_numpy()
                sv = np.where(np.abs(zz) >= Ks[Ki], sign * -np.sign(zz), 0.0)
                sv = np.nan_to_num(sv) * np.isfinite(b)
                out[s] = sv
                out["BTC"] = out["BTC"] - np.nan_to_num(sv * b)
            return out
        return fn
    dims = (2, 2, 2)
    best = None
    grids = {}
    for sign, name in ((1, "reversal"), (-1, "continuation")):
        pts = {ix: book(frames, wfn(*ix, sign)(), COSTS["rt20"])[0] for ix in itertools.product(*(range(k) for k in dims))}
        ix, plat = grid_select(pts, TRAIN, dims)
        grids[name] = (pts, ix, plat)
        if best is None or plat > best[2]:
            best = (name, ix, plat, sign)
    name, ix, plat, sign = best
    pts = grids[name][0]
    wf, picks = walk_forward(pts, dims)
    # diagnostics: rank IC of z vs next-24h residual, by year and by beta-instability split
    ic = {}
    for s in ("ETH", "SOL"):
        W, L = Ws[ix[0]], Ls[ix[1]]
        zz = z[(s, W, L)]
        nxt = resid[(s, W)][::-1].rolling(24, min_periods=24).sum()[::-1].shift(-1)
        db = (beta[(s, W)] - beta[(s, W)].shift(168)).abs()
        dbp = db.rolling(2160, min_periods=720).rank(pct=True)
        df = pd.DataFrame(dict(z=zz, nxt=nxt, dbp=dbp))
        df = df[df.index.hour == 0].dropna()
        ic[s] = dict(by_year={str(y): round(float(g["z"].rank().corr(g["nxt"].rank())), 3) for y, g in df.groupby(df.index.year)},
                     unstable_beta=round(float(df[df.dbp >= 0.7]["z"].rank().corr(df[df.dbp >= 0.7]["nxt"].rank())), 3),
                     stable_beta=round(float(df[df.dbp < 0.7]["z"].rank().corr(df[df.dbp < 0.7]["nxt"].rank())), 3))
    return dict(direction_selected_on_train=name, plateau_train_sharpe=dict(reversal=round(grids["reversal"][2], 2), continuation=round(grids["continuation"][2], 2)),
                selected=dict(W=Ws[ix[0]], L=Ls[ix[1]], k=Ks[ix[2]]),
                grid_seen_test_sharpe_positive_share=round(float(np.mean([sharpe(cut(d, TEST)) > 0 for d in pts.values()])), 2),
                selected_eval=evaluate(frames, wfn(*ix, sign), crowd, "D2"),
                walk_forward=dict(picks={y: dict(W=Ws[p[0]], L=Ls[p[1]], k=Ks[p[2]]) for y, p in picks.items()}, rt20=metrics(wf, pd.Series(dtype=float), crowd)),
                rank_ic_z_vs_next24_residual=ic)


# ---------------------------------------------------------------- D3
FEATS = ["rv24_rv30", "rv7_rv90", "dvol_pct90", "funding_z", "oi_24h_z", "oi_72h_z", "crowd_z24", "toptrader_z", "taker_buy_24h", "premium_z",
         "basis_z", "ret_24h_z", "ret_72h_z", "tsmom", "volume_z", "dist_hi20", "dist_lo20"]


def d3_panel(frames):
    rows = []
    for s in cc.SYMBOLS:
        f = frames[s].copy()
        f["crowd_z24"] = f["global_ls_z"].rolling(24, min_periods=12).mean()
        lr = np.log(f["close"]).diff()
        sig = lr.rolling(720, min_periods=240).std() * math.sqrt(24)
        prev = np.log(f["close"] / f["close"].shift(24))
        nxt = np.log(f["close"].shift(-24) / f["close"])
        rv_next = lr[::-1].rolling(24, min_periods=24).std()[::-1].shift(-1) * math.sqrt(24)
        df = f[FEATS].copy()
        df["sig"], df["prev"], df["nxt"] = sig, prev, nxt
        df["big"] = (nxt.abs() >= sig).astype(float)
        df["cont"] = (np.sign(nxt) == np.sign(prev)).astype(float)
        df["impulse"] = prev.abs() >= 0.5 * sig
        df["logvol"] = np.log(rv_next / sig)
        df["symbol"] = s
        rows.append(df[df.index.hour == 0])
    p = pd.concat(rows).replace([np.inf, -np.inf], np.nan).dropna(subset=FEATS + ["sig", "prev", "nxt", "logvol"])
    return p[(p.index >= TRAIN[0]) & (p.index < FULL[1] - pd.Timedelta(days=1))]


def d3(frames, crowd):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = d3_panel(frames)
    t = p.index

    def fit_predict(train_mask, pred_mask):
        """Returns the prediction rows (panel order) with big / cont / logvol predictions attached."""
        tr, pr = p[train_mask], p[pred_mask].copy()
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(tr[FEATS], tr["big"])
        pr["p_big"] = m.predict_proba(pr[FEATS])[:, 1]
        ti = tr[tr["impulse"]]
        m2 = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(ti[FEATS], ti["cont"])
        pr["p_cont"] = m2.predict_proba(pr[FEATS])[:, 1]
        m3 = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(tr[FEATS], tr["logvol"])
        pr["p_logvol"] = m3.predict(pr[FEATS])
        return pr

    segs = []
    for y in WF_YEARS:
        lo, hi = pd.Timestamp(f"{y}-01-01", tz="UTC"), pd.Timestamp(f"{y + 1}-01-01", tz="UTC")
        # purge: training labels look 24h ahead, so rows within one day of the fold start are excluded
        trm = np.asarray(t < lo - pd.Timedelta(days=1))
        if trm.sum() < 200:  # features (e.g. top-trader ratio) start in 2023: no fold without enough history
            continue
        segs.append(fit_predict(trm, np.asarray((t >= lo) & (t < hi))))
    wf = pd.concat(segs)
    seen = fit_predict(np.asarray(t < TRAIN[1] - pd.Timedelta(days=1)), np.asarray(t >= TRAIN[1]))

    def skill(pr):
        r = {}
        for k, mask in (("big", np.ones(len(pr), bool)), ("cont", pr["impulse"].to_numpy())):
            yv, pp = pr[k].to_numpy()[mask], pr[f"p_{k}"].to_numpy()[mask]
            base = yv.mean()
            r[k] = dict(n=int(len(yv)), base_rate=round(float(base), 3), auc=round(float(roc_auc_score(yv, pp)), 3),
                        brier_skill=round(float(1 - np.mean((pp - yv) ** 2) / np.mean((base - yv) ** 2)), 4))
        yv, pv = pr["logvol"].to_numpy(), pr["p_logvol"].to_numpy()
        r["logvol_r2"] = round(float(1 - np.sum((yv - pv) ** 2) / np.sum((yv - yv.mean()) ** 2)), 3)
        return r

    res = dict(panel=dict(rows=int(len(p)), first=str(p.index.min()), last=str(p.index.max()), wf_years_used=sorted({int(y) for y in wf.index.year})),
               skill=dict(walk_forward_2023_2026=skill(wf), train_fit_seen_test=skill(seen),
                          walk_forward_by_year={str(y): skill(g) for y, g in wf.groupby(wf.index.year)}))

    def m1():
        out = {}
        for s in cc.SYMBOLS:
            c = wf[(wf["symbol"] == s) & wf["impulse"]]
            w = np.where(c["p_cont"] >= 0.55, np.sign(c["prev"]), np.where(c["p_cont"] <= 0.45, -np.sign(c["prev"]), 0.0))
            out[s] = pd.Series(w, index=c.index).reindex(frames[s].index).fillna(0.0).to_numpy()
        return out
    res["M1_continuation_fade"] = evaluate(frames, m1, crowd, "M1")
    res["M1_continuation_fade"]["note"] = "trades only from 2023 (walk-forward predictions); 'train' metrics therefore cover 2023-01 -> 2024-07"
    res["M1_continuation_fade"]["active_days_share"] = round(float(np.mean([(np.abs(v) > 0).mean() for v in m1().values()])), 3)

    def m2(scale=1.0):
        def fn():
            out = {}
            for s in cc.SYMBOLS:
                f = frames[s]
                v = wf[wf["symbol"] == s]
                pv = np.exp(v["p_logvol"]) * v["sig"]
                mult = (pv.expanding(min_periods=30).median() / pv).clip(0.5, 2.0)
                m = mult.reindex(f.index).ffill().fillna(1.0)
                out[s] = np.asarray(cb.crowd_ma200(f), dtype=float) * m.to_numpy() * scale
            return out
        return fn
    base = lambda: {s: np.asarray(cb.crowd_ma200(frames[s]), dtype=float) for s in cc.SYMBOLS}
    _, gb = book(frames, base(), COSTS["rt20"])
    _, gm = book(frames, m2()(), COSTS["rt20"])
    win = (pd.Timestamp("2023-01-01", tz="UTC"), TRAIN[1])
    scale = float(cut(gb, win).mean() / cut(gm, win).mean())
    res["M2_crowd_vol_sizing"] = dict(scale_to_baseline_gross=round(scale, 3), sized=evaluate(frames, m2(scale), crowd, "M2"),
                                      baseline=evaluate(frames, base, crowd, "base"),
                                      note="vol multiplier from walk-forward predictions (2023+); 2022 uses multiplier 1")
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, _ = cc.build()
    crowd = cb.daily_book(frames, cb.crowd_ma200)
    res = dict(schema_version="three_directions_v1", plan_commit="73324fb5", status="PREVIOUSLY_INSPECTED_HISTORY_DISCOVERY_ONLY")
    res["D1_dynamic_impact"] = d1(frames, crowd)
    print("D1", json.dumps(res["D1_dynamic_impact"], default=str)[:2500], flush=True)
    res["D2_dynamic_beta_residual"] = d2(frames, crowd)
    print("D2", json.dumps(res["D2_dynamic_beta_residual"], default=str)[:2500], flush=True)
    res["D3_distribution_targets"] = d3(frames, crowd)
    print("D3", json.dumps(res["D3_distribution_targets"], default=str)[:3000], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "three_directions.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
