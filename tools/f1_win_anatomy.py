"""Anatomy of the CROWD-F1 day (plan analysis/reports/f1_win_anatomy_20261112/PLAN_f1_win_anatomy.md). Descriptive: no rule, no ledger row.
Usage: python tools/f1_win_anatomy.py OUT_DIR [--draws 2000]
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

COINS = ("BTC", "ETH", "SOL")
H, RUN = 24, 4
CUTS = (0.10, 0.40, 0.60, 0.90)
GROUPS = ("worst10", "low", "mid", "high", "best10")
MEASURES = ("R", "dCROWD", "dOI", "OI_MIN", "TOP0", "dTOP", "LIQ_C", "LIQ_O", "BEST4", "dCROWD_NEXT")
LIQ_DAYS, LIQ_MIN_DAYS = 30, 20


# ------------------------------------------------------------------ pure parts
def window_measures(s, c, ratio, oi, top, i, h=H, run=RUN):
    """Measures of the window [i, i + h] on hourly arrays (value at index k = known at hour k). s = our side (+1 long, -1 short)."""
    if i + h >= len(c):
        return None
    cw, ow = c[i:i + h + 1], oi[i:i + h + 1]
    lg = lambda a, b: float(np.log(a / b)) if np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0 else float("nan")  # noqa: E731
    best = max((s * (cw[k + run] / cw[k] - 1) for k in range(h - run + 1)), default=float("nan")) if np.isfinite(cw).all() else float("nan")
    oi_path = np.log(ow / ow[0]) if np.isfinite(ow).all() and (ow > 0).all() else np.full(h + 1, np.nan)
    nxt = lg(ratio[i + 2 * h], ratio[i + h]) if i + 2 * h < len(ratio) else float("nan")
    return dict(R=float(s * (cw[-1] / cw[0] - 1)), dCROWD=-s * lg(ratio[i + h], ratio[i]), dOI=lg(oi[i + h], oi[i]), OI_MIN=float(np.nanmin(oi_path)) if np.isfinite(oi_path).any() else float("nan"),
                dTOP=s * lg(top[i + h], top[i]), BEST4=float(best), dCROWD_NEXT=-s * nxt)


def paths(s, c, ratio, oi, i, h=H):
    """Hourly paths from the entry: contra return, crowd ratio toward the crowd's side, open interest (all logs / fractions from hour 0)."""
    cw, rw, ow = c[i:i + h + 1], ratio[i:i + h + 1], oi[i:i + h + 1]
    return s * (cw / cw[0] - 1), -s * np.log(rw / rw[0]), np.log(ow / ow[0])


def liq_intensity(hourly, start, h=H, days=LIQ_DAYS, min_days=LIQ_MIN_DAYS):
    """Sum of the h hours from `start` divided by the median daily sum of the previous `days` days. NaN when the window has a missing hour,
    fewer than `min_days` complete prior days exist, or the median is zero. hourly: array labelled by hour start; start: position of t."""
    if start + h > len(hourly) or start - days * h < 0:
        return float("nan")
    w = hourly[start:start + h]
    if not np.isfinite(w).all():
        return float("nan")
    prior = hourly[start - days * h:start].reshape(days, h)
    d = prior.sum(axis=1)[np.isfinite(prior).all(axis=1)]
    med = float(np.median(d)) if len(d) >= min_days else float("nan")
    return float(w.sum() / med) if np.isfinite(med) and med > 0 else float("nan")


def group_labels(r, cuts=CUTS, names=GROUPS):
    """Quantile groups of r (NaN stays NaN)."""
    v = np.asarray(r, float)
    q = np.nanquantile(v, cuts)
    out = np.full(len(v), None, dtype=object)
    ok = np.isfinite(v)
    out[ok] = np.asarray(names, dtype=object)[np.searchsorted(q, v[ok], side="right")]
    return out


def fit(X, y):
    """OLS coefficients of y on [1, X] using complete rows."""
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float).reshape(len(y), -1)])
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    return np.linalg.lstsq(X[ok], np.asarray(y, float)[ok], rcond=None)[0]


def predict(beta, X):
    X = np.asarray(X, float).reshape(-1, len(beta) - 1)
    return beta[0] + X @ beta[1:]


def block_boot(stat, frame, key, draws, rng):
    """90 % interval of stat(frame) resampling whole blocks (rows sharing `key`) with replacement."""
    idx = {k: g.index.to_numpy() for k, g in frame.groupby(key)}
    keys = list(idx)
    vals = []
    for _ in range(draws):
        take = np.concatenate([idx[keys[j]] for j in rng.integers(len(keys), size=len(keys))])
        v = stat(frame.loc[take])
        if np.isfinite(v):
            vals.append(v)
    return (float(np.quantile(vals, 0.05)), float(np.quantile(vals, 0.95))) if vals else (float("nan"), float("nan"))


def period_of(t, half, sel1):
    return "half1" if t < half else ("half2" if t < sel1 else "test")


# ------------------------------------------------------------------ study
def raw_series(s, grid):
    import combo_context_study as cc
    import crowd_context_all as ca
    m = pd.read_parquet(ca.REFSNAP / f"futures_context/{s}USDT_metrics_5m.parquet", columns=["create_time", "sum_open_interest", "sum_toptrader_long_short_ratio", "count_long_short_ratio"])
    m.index = cc._utc(m["create_time"]) + pd.Timedelta(minutes=5)
    m = m.sort_index()
    return {k: cc.known(m[col].astype(float).dropna(), grid).to_numpy(float) for k, col in (("oi", "sum_open_interest"), ("top", "sum_toptrader_long_short_ratio"), ("ratio", "count_long_short_ratio"))}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "f1_win_anatomy.json"
    if path.exists():
        raise SystemExit(f"{path} exists; reports are not overwritten")
    import liquidations_edge as le
    import research_core as rc
    L = rc.lab()
    grid, rng = L.grid, np.random.default_rng(20261112)
    pos = pd.Series(np.arange(len(grid)), index=grid)
    rows, P = [], {}
    for s in COINS:
        f = L.fr[s]
        c, z24, tz = f["close"].to_numpy(float), f["z24"], f["toptrader_z"]
        raw = raw_series(s, grid)
        liq = le.hourly_liq(s).reindex(grid)  # labelled by hour start
        w = rc.crowd_targets(s).reindex(L.days)
        for t in L.days[(L.days >= rc.SEL0) & (L.days < rc.END)]:
            active = bool(w.get(t, 0.0) != 0)
            side = float(np.sign(w[t])) if active else float(-np.sign(z24.get(t, np.nan)))
            if not np.isfinite(side) or side == 0:
                continue
            i = int(pos[t])
            m = window_measures(side, c, raw["ratio"], raw["oi"], raw["top"], i)
            if m is None or not np.isfinite(m["R"]):
                continue
            crowd_col, other_col = ("LL", "LS") if side < 0 else ("LS", "LL")  # we are short -> the crowd is long -> its liquidations are long liquidations
            m.update(coin=s, t=t, active=active, side=side, z24=float(z24[t]), TOP0=float(side * tz[t]) if np.isfinite(tz[t]) else float("nan"),
                     LIQ_C=liq_intensity(liq[crowd_col].to_numpy(float), i), LIQ_O=liq_intensity(liq[other_col].to_numpy(float), i), period=period_of(t, rc.HALF, rc.SEL1))
            rows.append(m)
            if active:
                P[(s, t)] = paths(side, c, raw["ratio"], raw["oi"], i)
    T = pd.DataFrame(rows)
    A = T[T["active"]].reset_index(drop=True)
    A["group"] = group_labels(A["R"])
    I = T[~T["active"]].reset_index(drop=True)

    # usual reaction on inactive days, residuals on active days
    b_crowd = fit(I["R"], I["dCROWD"].to_numpy())
    b_oi = fit(np.column_stack([I["R"], I["R"].abs()]), I["dOI"].to_numpy())
    A["dCROWD_res"] = A["dCROWD"] - predict(b_crowd, A["R"])
    A["dOI_res"] = A["dOI"] - predict(b_oi, np.column_stack([A["R"], A["R"].abs()]))
    A["LIQ_DIFF"] = A["LIQ_C"] - A["LIQ_O"]
    A["TOP_SIDE"] = np.where(A["TOP0"].notna(), (A["TOP0"] > 0).astype(float), np.nan)
    A.to_csv(out / "coin_days.csv", index=False)

    r3 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 5)  # noqa: E731
    cols = MEASURES + ("dCROWD_res", "dOI_res", "LIQ_DIFF", "TOP_SIDE")
    res = dict(schema_version="f1_win_anatomy_v1", active_coin_days=int(len(A)), inactive_coin_days=int(len(I)), group_cut_R={str(q): r3(v) for q, v in zip(CUTS, np.nanquantile(A["R"], CUTS))},
               usual_reaction=dict(dCROWD=dict(a=r3(b_crowd[0]), b_R=r3(b_crowd[1])), dOI=dict(a=r3(b_oi[0]), b_R=r3(b_oi[1]), b_absR=r3(b_oi[2]))), groups={}, by_period={}, intervals={}, contrasts={})
    for g in GROUPS:
        G = A[A["group"] == g]
        res["groups"][g] = {k: dict(mean=r3(G[k].mean()), median=r3(G[k].median()), n=int(G[k].notna().sum())) for k in cols}
        res["by_period"][g] = {p: {k: r3(G.loc[G["period"] == p, k].mean()) for k in cols} | dict(n=int((G["period"] == p).sum())) for p in ("half1", "half2", "test")}
        res["intervals"][g] = {k: [r3(x) for x in block_boot(lambda d, k=k: d[k].mean(), G.dropna(subset=[k]), "t", a.draws, rng)] for k in ("dCROWD_res", "dOI_res", "dOI", "dCROWD", "LIQ_DIFF", "TOP0", "dTOP", "dCROWD_NEXT")}
        res["groups"][g]["best4_share_of_R"] = r3(G["BEST4"].sum() / G["R"].sum()) if G["R"].sum() != 0 else None
    res["all_active"] = {k: dict(mean=r3(A[k].mean()), median=r3(A[k].median()), n=int(A[k].notna().sum())) for k in cols}
    res["all_active"]["TOP_SIDE_interval"] = [r3(x) for x in block_boot(lambda d: d["TOP_SIDE"].mean(), A.dropna(subset=["TOP_SIDE"]), "t", a.draws, rng)]
    res["all_active"]["TOP_SIDE_by_period"] = {p: r3(A.loc[A["period"] == p, "TOP_SIDE"].mean()) for p in ("half1", "half2", "test")}
    res["all_active"]["R_when_top_with_us_vs_against"] = dict(with_us=r3(A.loc[A["TOP0"] > 0, "R"].mean()), against=r3(A.loc[A["TOP0"] <= 0, "R"].mean()), n_with=int((A["TOP0"] > 0).sum()), n_against=int((A["TOP0"] <= 0).sum()))
    diff = lambda k: (lambda d: d.loc[d["group"] == "best10", k].mean() - d.loc[d["group"] == "worst10", k].mean())  # noqa: E731
    for k in ("TOP0", "dTOP", "dCROWD_res", "dOI_res", "dOI", "LIQ_C", "dCROWD_NEXT"):
        D = A.dropna(subset=[k])
        res["contrasts"][f"best10_minus_worst10_{k}"] = dict(diff=r3(diff(k)(D)), interval=[r3(x) for x in block_boot(diff(k), D, "t", a.draws, rng)],
                                                              by_period={p: r3(diff(k)(D[D["period"] == p])) for p in ("half1", "half2", "test")})
    show = ["coin", "t", "side", "R", "dCROWD", "dOI", "OI_MIN", "TOP0", "dTOP", "LIQ_C", "LIQ_O", "BEST4"]
    res["best20"] = A.nlargest(20, "R")[show].assign(t=lambda d: d["t"].astype(str).str[:10]).round(4).to_dict("records")
    res["worst20"] = A.nsmallest(20, "R")[show].assign(t=lambda d: d["t"].astype(str).str[:10]).round(4).to_dict("records")
    res["paths"] = {}
    for g in ("best10", "worst10"):
        keys = [(r.coin, r.t) for r in A[A["group"] == g].itertuples()]
        arr = [np.nanmean(np.vstack([P[k][j] for k in keys]), axis=0) for j in range(3)]
        res["paths"][g] = dict(hours=list(range(0, H + 1, 2)), contra_return=[r3(x) for x in arr[0][::2]], crowd_toward_own_side=[r3(x) for x in arr[1][::2]], open_interest=[r3(x) for x in arr[2][::2]])
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")
    print("done", len(A), "active,", len(I), "inactive coin-days", flush=True)


if __name__ == "__main__":
    main()
